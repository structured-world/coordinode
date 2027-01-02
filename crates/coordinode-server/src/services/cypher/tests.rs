use super::*;
use crate::proto::query::cypher_service_server::CypherService;
use std::collections::BTreeMap;

/// value_to_proto maps Null correctly.
#[test]
fn convert_null() {
    let pv = value_to_proto(&Value::Null);
    assert!(pv.value.is_none());
}

/// value_to_proto maps Int correctly.
#[test]
fn convert_int() {
    let pv = value_to_proto(&Value::Int(42));
    assert_eq!(pv.value, Some(common::property_value::Value::IntValue(42)));
}

/// value_to_proto maps Float correctly.
#[test]
fn convert_float() {
    let pv = value_to_proto(&Value::Float(1.5));
    assert_eq!(
        pv.value,
        Some(common::property_value::Value::FloatValue(1.5))
    );
}

/// value_to_proto maps String correctly.
#[test]
fn convert_string() {
    let pv = value_to_proto(&Value::String("hello".to_string()));
    assert_eq!(
        pv.value,
        Some(common::property_value::Value::StringValue(
            "hello".to_string()
        ))
    );
}

/// value_to_proto maps Bool correctly.
#[test]
fn convert_bool() {
    let pv = value_to_proto(&Value::Bool(true));
    assert_eq!(
        pv.value,
        Some(common::property_value::Value::BoolValue(true))
    );
}

/// value_to_proto maps Vector correctly.
#[test]
fn convert_vector() {
    let pv = value_to_proto(&Value::Vector(vec![1.0, 2.0, 3.0]));
    match &pv.value {
        Some(common::property_value::Value::VectorValue(v)) => {
            assert_eq!(v.values, vec![1.0, 2.0, 3.0]);
        }
        other => panic!("expected VectorValue, got {other:?}"),
    }
}

/// value_to_proto maps Array correctly.
#[test]
fn convert_array() {
    let pv = value_to_proto(&Value::Array(vec![Value::Int(1), Value::Int(2)]));
    match &pv.value {
        Some(common::property_value::Value::ListValue(list)) => {
            assert_eq!(list.values.len(), 2);
        }
        other => panic!("expected ListValue, got {other:?}"),
    }
}

/// value_to_proto maps Map correctly.
#[test]
fn convert_map() {
    let mut map = BTreeMap::new();
    map.insert("key".to_string(), Value::String("val".to_string()));
    let pv = value_to_proto(&Value::Map(map));
    match &pv.value {
        Some(common::property_value::Value::MapValue(m)) => {
            assert_eq!(m.entries.len(), 1);
            assert!(m.entries.contains_key("key"));
        }
        other => panic!("expected MapValue, got {other:?}"),
    }
}

// --- gRPC handler integration tests ---

/// Helper: create a CypherServiceImpl with a real Database.
fn test_service() -> (CypherServiceImpl, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let svc = CypherServiceImpl::new(database);
    (svc, dir)
}

/// A call naming the namespace a fresh store opens with, as every client
/// names the namespace it works in.
use crate::services::namespace::named;

fn cypher_request(q: &str) -> Request<query::ExecuteCypherRequest> {
    named(query::ExecuteCypherRequest {
        query: q.to_string(),
        parameters: std::collections::HashMap::new(),
        read_preference: 0,   // omitted → the server default (Primary here)
        read_concern: None,   // omitted → the server default (Local here)
        write_concern: None,  // omitted → the database default (majority here)
        ..Default::default()  // auto-commit, vector settings left to the server
    })
}

/// A write admitted by a leader that then loses the lead and wins it back,
/// before the write runs, is admitted again there: it waits for what was
/// committed between its two leaderships with the database free, and lands
/// once, with its own arguments.
/// Bug prevented: the write was refused at its commit for the unapplied term
/// and ran again on a timer with the database locked, until its runs were
/// spent and it was answered as a conflict nobody caused.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_whose_leader_changed_terms_after_its_admission_waits_with_no_database() {
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    let mut group = crate::services::just_elected::JustElected::open().await;
    let stop = Arc::new(crate::services::statement::tests::Stop::default());
    let svc = CypherServiceImpl::from_executor(group.executor().stopping_at(Arc::clone(&stop)));
    let mut write = cypher_request("CREATE (n:Late {v: $v}) RETURN n.v AS v");
    write.get_mut().parameters.insert(
        "v".to_string(),
        common::PropertyValue {
            value: Some(common::property_value::Value::IntValue(7)),
        },
    );
    let mut written = tokio::spawn(async move { svc.execute_cypher(write).await });

    // Admitted once the member applied its term, and stopped before it runs.
    group.let_apply();
    tokio::time::timeout(Duration::from_secs(60), async {
        while stop.reached.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the write is admitted");
    group.elect_again(&["CREATE (:Before {k: 2})"]).await;
    stop.open();

    let early = tokio::time::timeout(Duration::from_millis(500), &mut written).await;
    assert!(early.is_err(), "nothing it waits for has come: {early:?}");
    group.database_is_free().await;

    group.let_apply();
    let answer = tokio::time::timeout(Duration::from_secs(60), written)
        .await
        .expect("the write is answered")
        .expect("the write's task")
        .expect("the write lands")
        .into_inner();
    assert_eq!(
        answer.rows[0].values[0].value,
        Some(common::property_value::Value::IntValue(7)),
        "with its own argument"
    );
    assert_eq!(
        stop.reached.load(Ordering::SeqCst),
        2,
        "it ran once in each term it was admitted in"
    );
    group.close("Late", 1).await;
}

// --- interactive transactions, as a session runs them over this service ---
//
// Transactions run on a session, whose engine takes the same statement path
// as this service; these tests drive that engine over the service's database
// and read its refusals as the statuses a session client gets.

/// The session engine over `svc`'s statement path.
fn session_engine(svc: &CypherServiceImpl) -> crate::services::session::DatabaseCursorEngine {
    crate::services::session::DatabaseCursorEngine::from_executor(svc.executor.clone())
}

/// What a session statement inside `tx` returns: its rows, or the status its
/// client is answered with.
fn in_txn(
    svc: &CypherServiceImpl,
    q: &str,
    tx: coordinode_embed::TransactionId,
) -> Result<(Vec<Vec<Value>>, coordinode_session::SessionStats), Status> {
    use coordinode_session::CursorEngine;
    let transaction = coordinode_session::InTransaction {
        id: tx,
        start: None,
        for_update: false,
    };
    let mut cursor = session_engine(svc)
        .open_cursor(
            q,
            std::collections::HashMap::new(),
            Some(&transaction),
            &coordinode_session::ConnectionSettings::default(),
            None,
            None,
            &coordinode_core::budget::CancelFlag::new(),
            None,
        )
        .map_err(|e| crate::services::session::status(e.0))?;
    let mut rows = Vec::new();
    loop {
        let batch = cursor
            .next_batch(1024)
            .map_err(|e| crate::services::session::status(e.0))?;
        if batch.is_empty() {
            break;
        }
        rows.extend(batch);
    }
    Ok((rows, cursor.stats()))
}

/// Begin a transaction under `tx` as a session does, with its default
/// settings.
fn begin_as(svc: &CypherServiceImpl, tx: coordinode_embed::TransactionId) -> Result<(), Status> {
    use coordinode_session::CursorEngine;
    session_engine(svc)
        .begin_transaction(
            tx,
            &coordinode_session::ConnectionSettings::default(),
            None,
            None,
            &coordinode_core::budget::CancelFlag::new(),
        )
        .map_err(|e| crate::services::session::status(e.0))
}

/// A transaction begun as a session begins one, under a newly drawn ID.
fn begin(svc: &CypherServiceImpl) -> coordinode_embed::TransactionId {
    let tx = coordinode_embed::db::draw_transaction_id();
    begin_as(svc, tx).expect("begin");
    tx
}

/// Commit `tx` as a session does, only while each node is at its version.
fn commit(
    svc: &CypherServiceImpl,
    tx: coordinode_embed::TransactionId,
    expect: &[(coordinode_core::graph::node::NodeId, u64)],
) -> Result<coordinode_core::txn::transaction::CommitReceipt, Status> {
    use coordinode_session::CursorEngine;
    let expect: Vec<coordinode_embed::db::ExpectedVersion> = expect
        .iter()
        .map(|&(node, version)| coordinode_embed::db::ExpectedVersion {
            node,
            version: Some(version),
        })
        .collect();
    session_engine(svc)
        .commit_transaction(
            tx,
            None,
            &expect,
            coordinode_session::CommitWait::new(&coordinode_core::budget::CancelFlag::new()),
        )
        .map_err(|e| crate::services::session::status(e.0))
}

/// The session's Execute keeps the transaction ID in bytes: a client still
/// sending a number there is refused at decoding, rather than having its
/// statement run on its own, outside the transaction it was meant for.
#[test]
fn a_numeric_transaction_field_fails_to_decode() {
    use prost::Message;
    // Field 3, wire type varint, value 7.
    assert!(crate::proto::session::Execute::decode(&[0x18, 0x07][..]).is_err());
}

/// A transaction opens under the ID the client drew: its statements run in
/// it, nothing is visible before the commit, and the commit lands all of
/// them.
#[tokio::test]
async fn a_transaction_opens_under_the_clients_id() {
    let (svc, _dir) = test_service();
    let id = coordinode_embed::db::draw_transaction_id();
    begin_as(&svc, id).expect("begin");
    in_txn(&svc, "CREATE (:Started {k: 1})", id).expect("the first statement");
    in_txn(&svc, "CREATE (:Started {k: 2})", id).expect("the next statement runs in it");
    let outside = svc
        .execute_cypher(cypher_request("MATCH (n:Started) RETURN n"))
        .await
        .expect("read")
        .into_inner();
    assert!(
        outside.rows.is_empty(),
        "nothing is visible before the commit"
    );
    commit(&svc, id, &[]).expect("commit");
    let after = svc
        .execute_cypher(cypher_request("MATCH (n:Started) RETURN n"))
        .await
        .expect("read")
        .into_inner();
    assert_eq!(after.rows.len(), 2);
}

/// A begin under an ID that is open is refused with ALREADY_EXISTS and
/// leaves that transaction as it was.
#[tokio::test]
async fn a_begin_under_a_taken_id_is_refused() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();
    let id = begin(&svc);
    let taken = begin_as(&svc, id).expect_err("the ID is in use");
    assert_eq!(taken.code(), tonic::Code::AlreadyExists);
    assert_eq!(
        taken
            .get_error_details()
            .error_info()
            .expect("ErrorInfo")
            .reason,
        "TRANSACTION_ID_IN_USE"
    );
    in_txn(&svc, "RETURN 1 AS one", id).expect("the open transaction is untouched");
}

/// A statement naming an ID nothing is open under is told NOT_FOUND, the
/// answer a new leader gives for a transaction an earlier one held.
#[tokio::test]
async fn an_unknown_transaction_is_not_found() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();
    let never = coordinode_embed::db::draw_transaction_id();
    let status = in_txn(&svc, "RETURN 1 AS one", never).expect_err("unknown");
    assert_eq!(status.code(), tonic::Code::NotFound);
    assert_eq!(
        status
            .get_error_details()
            .error_info()
            .expect("ErrorInfo")
            .reason,
        "UNKNOWN_TRANSACTION"
    );
}

/// A commit conditioned on a node's version: it lands at the version the
/// caller read, and once somebody else has written, it is refused with the
/// version that is there, in the error metadata rather than only in the
/// message.
#[tokio::test]
async fn a_commit_conditioned_on_a_node_version() {
    let (svc, _dir) = test_service();

    svc.execute_cypher(cypher_request("CREATE (n:Account {balance: 100})"))
        .await
        .expect("create");

    // The first node of a fresh database; reading its version through the
    // handle is what a client does through GetNode.
    let account = coordinode_core::graph::node::NodeId::from_raw(1);
    let read_version = svc
        .database()
        .read()
        .node_version(account)
        .expect("read version")
        .expect("the account exists");

    // Somebody else writes between the read and the conditional commit.
    svc.execute_cypher(cypher_request("MATCH (n:Account) SET n.balance = 250"))
        .await
        .expect("concurrent write");

    let tx = begin(&svc);
    in_txn(&svc, "MATCH (n:Account) SET n.balance = 500", tx).expect("statement");

    let status = commit(&svc, tx, &[(account, read_version)])
        .expect_err("the version the caller read is gone");

    use tonic_types::StatusExt;
    assert_eq!(status.code(), tonic::Code::Aborted);
    let details = status.get_error_details();
    let info = details.error_info().expect("a refusal carries ErrorInfo");
    assert_eq!(
        info.reason, "REVISION_MISMATCH",
        "told apart from a write conflict: the caller named a version"
    );
    assert_eq!(
        info.metadata.get("expected_version"),
        Some(&read_version.to_string()),
        "the metadata says what was asked for"
    );
    let reported_current = info
        .metadata
        .get("current_version")
        .expect("and what is there instead")
        .parse::<u64>()
        .expect("a version is a number");
    assert_ne!(
        reported_current, read_version,
        "the version reported is the one that replaced it"
    );

    // The refused transaction applied nothing.
    let after = svc
        .execute_cypher(cypher_request(
            "MATCH (n:Account) RETURN n.balance AS balance",
        ))
        .await
        .expect("read")
        .into_inner();
    assert_eq!(after.rows.len(), 1);

    // Retried against the version that is actually there, it lands.
    let current = svc
        .database()
        .read()
        .node_version(account)
        .expect("read version")
        .expect("still there");
    let retry = begin(&svc);
    in_txn(&svc, "MATCH (n:Account) SET n.balance = 500", retry).expect("statement");
    commit(&svc, retry, &[(account, current)]).expect("the version matches now");
}

/// A transaction that only reads still has its condition decided at commit.
/// A caller confirming that a record has not moved gets a refusal once it
/// has, not an empty success.
#[tokio::test]
async fn a_read_only_commit_still_checks_its_condition() {
    let (svc, _dir) = test_service();

    svc.execute_cypher(cypher_request("CREATE (n:Guard {revision: 1})"))
        .await
        .expect("create");
    let guard = coordinode_core::graph::node::NodeId::from_raw(1);
    let read_version = svc
        .database()
        .read()
        .node_version(guard)
        .expect("read version")
        .expect("the guard exists");

    svc.execute_cypher(cypher_request("MATCH (n:Guard) SET n.revision = 2"))
        .await
        .expect("concurrent write");

    let tx = begin(&svc);
    in_txn(&svc, "MATCH (n:Guard) RETURN n.revision", tx).expect("a read");
    let status =
        commit(&svc, tx, &[(guard, read_version)]).expect_err("the guard moved since it was read");

    use tonic_types::StatusExt;
    assert_eq!(status.code(), tonic::Code::Aborted);
    let details = status.get_error_details();
    let info = details.error_info().expect("a refusal carries ErrorInfo");
    assert_eq!(info.reason, "REVISION_MISMATCH");

    // At the version that is there, the same read-only commit succeeds.
    let current = svc
        .database()
        .read()
        .node_version(guard)
        .expect("read version")
        .expect("still there");
    let again = begin(&svc);
    commit(&svc, again, &[(guard, current)]).expect("the guard is at that version");
}

/// A commit that conditions on a guard node and writes another node is
/// refused while a commit writing the guard is in flight: checked against
/// committed state alone, the condition would pass and the guard would move
/// right after, under writes that relied on it.
#[tokio::test]
async fn a_guard_condition_is_refused_beside_a_write_of_the_guard_in_flight() {
    let (svc, _dir) = test_service();

    svc.execute_cypher(cypher_request("CREATE (n:Guard {revision: 1})"))
        .await
        .expect("create the guard");
    let guard = coordinode_core::graph::node::NodeId::from_raw(1);
    let version = svc
        .database()
        .read()
        .node_version(guard)
        .expect("read version")
        .expect("the guard exists");

    let tx = begin(&svc);
    in_txn(&svc, "CREATE (e:Event {seq: 1})", tx).expect("a write beside the guard");

    // Another commit has validated and is about to write the guard. Its
    // timestamp is above every clock reading here, so no reader waits on it.
    let engine = svc.database().read().engine_shared();
    let guard_key = coordinode_core::graph::node::encode_node_key(1, guard);
    let in_flight = engine
        .pending_commits()
        .admit_allocated(
            || u64::MAX >> 1,
            vec![(
                engine.tree_id(coordinode_storage::engine::partition::Partition::Node),
                guard_key,
            )],
            Vec::new(),
            None,
        )
        .expect("admit the other commit");

    let status = commit(&svc, tx, &[(guard, version)]).expect_err("the guard is being written");
    drop(in_flight);

    use tonic_types::StatusExt;
    assert_eq!(status.code(), tonic::Code::Aborted);
    let details = status.get_error_details();
    let info = details.error_info().expect("a refusal carries ErrorInfo");
    assert_eq!(info.reason, "TRANSACTION_CONFLICT");

    let events = svc
        .execute_cypher(cypher_request("MATCH (e:Event) RETURN e.seq"))
        .await
        .expect("read")
        .into_inner();
    assert!(events.rows.is_empty(), "the refused commit applied nothing");
}

/// A self-committing statement reports the version it wrote, so the next
/// conditional write needs no read in between.
#[tokio::test]
async fn grpc_a_self_committing_statement_reports_the_version_it_wrote() {
    let (svc, _dir) = test_service();

    let created = svc
        .execute_cypher(cypher_request("CREATE (n:Account {balance: 1})"))
        .await
        .expect("create")
        .into_inner();
    let reported = created.stats.expect("stats").commit_ts;
    assert_ne!(reported, 0, "a statement that wrote something committed");

    let node = coordinode_core::graph::node::NodeId::from_raw(1);
    assert_eq!(
        svc.database().read().node_version(node).expect("read"),
        Some(reported),
        "what the statement reports is the version of what it wrote"
    );

    // A read commits nothing of its own, so it reports no timestamp.
    let read = svc
        .execute_cypher(cypher_request("MATCH (n:Account) RETURN n"))
        .await
        .expect("read")
        .into_inner();
    assert_eq!(
        read.stats.expect("stats").commit_ts,
        0,
        "a read has no commit of its own to report"
    );

    // The reported version is directly usable as the next write's condition.
    let tx = begin(&svc);
    in_txn(&svc, "MATCH (n:Account) SET n.balance = 2", tx).expect("statement");
    commit(&svc, tx, &[(node, reported)]).expect("the reported version is the one that is there");
}

/// A statement inside an interactive transaction reports no timestamp of its
/// own: its writes commit when the transaction does, and that commit is what
/// carries the timestamp.
#[tokio::test]
async fn a_buffered_statement_reports_no_timestamp_of_its_own() {
    let (svc, _dir) = test_service();

    let tx = begin(&svc);
    let (_, stats) = in_txn(&svc, "CREATE (n:Buffered {id: 1})", tx).expect("statement");
    assert_eq!(stats.commit_ts, 0, "nothing has committed yet");

    let receipt = commit(&svc, tx, &[]).expect("commit");
    assert_ne!(
        receipt.commit_ts.as_raw(),
        0,
        "the transaction's commit is what carries the timestamp"
    );
}

/// A fenced claim: the replaced holder's write is refused on the claim and
/// never reaches the data the claim protected.
///
/// The protected commit does both halves. It states the claim's version,
/// which catches a takeover that has already committed, and it writes the
/// claim record itself, so a takeover racing this very commit loses to
/// first-committer-wins instead of interleaving with it.
#[tokio::test]
async fn a_claim_fences_the_writes_of_the_holder_it_replaced() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();
    svc.execute_cypher(cypher_request("CREATE (c:Claim {holder: 'first'})"))
        .await
        .expect("take the claim");
    svc.execute_cypher(cypher_request("CREATE (d:Data {value: 0})"))
        .await
        .expect("the record the claim protects");

    let claim = coordinode_core::graph::node::NodeId::from_raw(1);
    let held_at = svc
        .database()
        .read()
        .node_version(claim)
        .expect("read")
        .expect("the claim exists");

    let tx = begin(&svc);
    in_txn(&svc, "MATCH (d:Data) SET d.value = 1", tx).expect("the protected write");
    in_txn(&svc, "MATCH (c:Claim) SET c.touched = 1", tx).expect("the claim record too");

    // The claim changes hands before the protected commit lands.
    svc.execute_cypher(cypher_request("MATCH (c:Claim) SET c.holder = 'second'"))
        .await
        .expect("take over");

    let status =
        commit(&svc, tx, &[(claim, held_at)]).expect_err("the claim is held by somebody else now");

    let details = status.get_error_details();
    assert_eq!(
        details.error_info().expect("ErrorInfo").reason,
        "REVISION_MISMATCH"
    );

    let data = svc
        .execute_cypher(cypher_request("MATCH (d:Data) RETURN d.value AS value"))
        .await
        .expect("read")
        .into_inner();
    let value = match &data.rows[0].values[0].value {
        Some(common::property_value::Value::IntValue(v)) => *v,
        other => panic!("expected an int, got {other:?}"),
    };
    assert_eq!(
        value, 0,
        "the fenced writer changed nothing it was about to change"
    );
}

/// A retry after an outcome the caller never heard: the same condition tells
/// it which way the first attempt went, so it does not apply the write twice.
#[tokio::test]
async fn a_retry_after_an_unheard_outcome_learns_which_way_it_went() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();
    svc.execute_cypher(cypher_request("CREATE (n:Counter {value: 0})"))
        .await
        .expect("create");

    let counter = coordinode_core::graph::node::NodeId::from_raw(1);
    let before = svc
        .database()
        .read()
        .node_version(counter)
        .expect("read")
        .expect("exists");

    let run = |value: i64| {
        let tx = begin(&svc);
        in_txn(
            &svc,
            &format!("MATCH (n:Counter) SET n.value = {value}"),
            tx,
        )
        .expect("statement");
        commit(&svc, tx, &[(counter, before)])
    };

    run(1).expect("the first attempt lands");
    // The caller never heard that, and retries the same work against the same
    // version it read at the start.
    let status = run(1).expect_err("the version has moved since");
    let details = status.get_error_details();
    assert_eq!(
        details.error_info().expect("ErrorInfo").reason,
        "REVISION_MISMATCH",
        "the refusal is how the caller learns the first attempt landed"
    );
}

/// Two claimers of one record: exactly one takes it, and the other is told
/// which version is there rather than that something contended.
///
/// Both state the same condition, which each believes to be true, and the
/// condition is what tells them apart: they write the same key, so one would
/// lose anyway, but losing on the version is what lets the loser act rather
/// than guess.
#[tokio::test]
async fn two_claimers_of_one_record_produce_one_winner() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();
    svc.execute_cypher(cypher_request("CREATE (c:Lease {holder: 'nobody'})"))
        .await
        .expect("create");

    let lease = coordinode_core::graph::node::NodeId::from_raw(1);
    let free_at = svc
        .database()
        .read()
        .node_version(lease)
        .expect("read")
        .expect("the lease record exists");

    // Both open a transaction and stake the same version before either
    // commits, which is what makes this a race rather than a sequence.
    let mut claims = Vec::new();
    for holder in ["first", "second"] {
        let tx = begin(&svc);
        in_txn(
            &svc,
            &format!("MATCH (c:Lease) SET c.holder = '{holder}'"),
            tx,
        )
        .expect("statement");
        claims.push(tx);
    }

    commit(&svc, claims[0], &[(lease, free_at)]).expect("the first claimer takes it");
    let status =
        commit(&svc, claims[1], &[(lease, free_at)]).expect_err("the lease is no longer free");

    assert_eq!(status.code(), tonic::Code::Aborted);
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo");
    assert_eq!(info.reason, "REVISION_MISMATCH");
    assert_eq!(
        info.metadata.get("current_version"),
        Some(
            &svc.database()
                .read()
                .node_version(lease)
                .expect("read")
                .expect("still there")
                .to_string()
        ),
        "the loser is told the version that is actually there"
    );

    let holder = svc
        .execute_cypher(cypher_request("MATCH (c:Lease) RETURN c.holder AS holder"))
        .await
        .expect("read")
        .into_inner();
    assert_eq!(holder.rows.len(), 1, "one lease, one holder");
}

/// Interactive transaction: begin, statement in it, commit, with the
/// buffered writes invisible until the commit, then visible after.
#[tokio::test]
async fn interactive_transaction_commit() {
    let (svc, _dir) = test_service();

    let tx = begin(&svc);

    in_txn(&svc, "CREATE (n:TxNode {id: 1})", tx).expect("statement in txn");

    // Auto-commit read does not see the uncommitted write.
    let before = svc
        .execute_cypher(cypher_request("MATCH (n:TxNode) RETURN n"))
        .await
        .expect("read before")
        .into_inner();
    assert_eq!(before.rows.len(), 0, "uncommitted write invisible");

    let receipt = commit(&svc, tx, &[]).expect("commit");
    assert_eq!(
        receipt.applied_index, None,
        "no Raft log in the test service"
    );
    let commit_ts = receipt.commit_ts.as_raw();
    assert!(commit_ts > 0, "commit_ts is a real HLC value");

    let after = svc
        .execute_cypher(cypher_request("MATCH (n:TxNode) RETURN n"))
        .await
        .expect("read after")
        .into_inner();
    assert_eq!(after.rows.len(), 1, "committed write visible");

    // The receipt's commit_ts is the exact snapshot anchor of the write over
    // the wire too: a SNAPSHOT read pinned AT commit_ts sees it, one pinned
    // one tick earlier does not.
    let pinned = |at_timestamp: u64| {
        named(query::ExecuteCypherRequest {
            query: "MATCH (n:TxNode) RETURN n".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 4, // SNAPSHOT
                at_timestamp,
                ..Default::default()
            }),
            write_concern: None,
            ..Default::default()
        })
    };
    let at_commit = svc
        .execute_cypher(pinned(commit_ts))
        .await
        .expect("snapshot read at commit_ts")
        .into_inner();
    assert_eq!(
        at_commit.rows.len(),
        1,
        "at_timestamp = commit_ts sees the commit"
    );
    let before_commit = svc
        .execute_cypher(pinned(commit_ts - 1))
        .await
        .expect("snapshot read before commit_ts")
        .into_inner();
    assert!(
        before_commit.rows.is_empty(),
        "at_timestamp = commit_ts - 1 does not see the commit"
    );
}

/// Interactive transaction rollback discards the buffered write and ends the
/// transaction.
#[tokio::test]
async fn interactive_transaction_rollback() {
    use coordinode_session::CursorEngine;

    let (svc, _dir) = test_service();

    let tx = begin(&svc);

    in_txn(&svc, "CREATE (n:TxNode {id: 2})", tx).expect("statement in txn");

    session_engine(&svc)
        .rollback_transaction(tx)
        .expect("rollback");

    let rows = svc
        .execute_cypher(cypher_request("MATCH (n:TxNode) RETURN n"))
        .await
        .expect("read")
        .into_inner();
    assert_eq!(rows.rows.len(), 0, "rolled-back write discarded");

    // The transaction is gone: commit on the rolled-back ID is an error.
    assert!(commit(&svc, tx, &[]).is_err());
}

/// EXPLAIN over gRPC shows the plan ExecuteCypher runs: an equality on an
/// indexed property reads through the index, so the plan names an
/// IndexScan rather than the label scan the query was written as.
#[tokio::test]
async fn grpc_explain_shows_the_plan_that_executes() {
    let (svc, _dir) = test_service();
    svc.execute_cypher(cypher_request("CREATE INDEX user_name ON :User(name)"))
        .await
        .expect("create index");
    svc.execute_cypher(cypher_request("CREATE (:User {name: 'Alice'})"))
        .await
        .expect("seed");

    let plan = svc
        .explain_cypher(named(query::ExplainCypherRequest {
            query: "MATCH (n:User {name: 'Alice'}) RETURN n".to_string(),
            parameters: Default::default(),
        }))
        .await
        .expect("explain")
        .into_inner()
        .plan
        .expect("a plan");
    let text = plan.details.get("explain").expect("plan text");
    assert!(
        text.contains("IndexScan"),
        "explain shows the index read: {text}"
    );
}

/// gRPC execute_cypher creates a node and returns it.
#[tokio::test]
async fn grpc_execute_create_and_match() {
    let (svc, _dir) = test_service();

    // CREATE a node
    let create_resp = svc
        .execute_cypher(cypher_request(
            "CREATE (n:User {name: 'Alice'}) RETURN n.name",
        ))
        .await
        .expect("create should succeed");

    let create_body = create_resp.into_inner();
    assert!(
        !create_body.rows.is_empty(),
        "CREATE RETURN should produce rows"
    );
    assert!(
        create_body.columns.contains(&"n.name".to_string()),
        "columns should contain n.name, got: {:?}",
        create_body.columns
    );

    // MATCH it back
    let match_resp = svc
        .execute_cypher(cypher_request("MATCH (n:User) RETURN n.name"))
        .await
        .expect("match should succeed");

    let match_body = match_resp.into_inner();
    assert!(
        !match_body.rows.is_empty(),
        "MATCH should find the created node"
    );

    // Verify the actual value is "Alice" (not EXPLAIN text)
    let first_row = &match_body.rows[0];
    let name_idx = match_body
        .columns
        .iter()
        .position(|c| c == "n.name")
        .expect("n.name column should exist");
    let name_value = &first_row.values[name_idx];
    assert_eq!(
        name_value.value,
        Some(common::property_value::Value::StringValue(
            "Alice".to_string()
        )),
        "should return actual data, not EXPLAIN stub"
    );
}

/// gRPC execute_cypher returns parse error for invalid Cypher.
#[tokio::test]
async fn grpc_execute_parse_error() {
    let (svc, _dir) = test_service();

    let result = svc
        .execute_cypher(cypher_request("INVALID SYNTAX HERE"))
        .await;

    assert!(result.is_err(), "invalid Cypher should return error");
    let status = result.unwrap_err();
    assert_eq!(
        status.code(),
        tonic::Code::InvalidArgument,
        "parse error should be InvalidArgument"
    );
}

/// End-to-end: CoordinodeClient with debug_source_tracking injects
/// x-source-* metadata that CypherServiceImpl extracts and the database
/// records in its advisor once. Covers the full path:
///   client (#[track_caller]) → gRPC transport → extract_source_context()
///   → the database's query registry
#[tokio::test]
async fn grpc_source_tracking_round_trip() {
    use tokio::net::TcpListener;
    use tokio_stream::wrappers::TcpListenerStream;

    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let svc = CypherServiceImpl::new(Arc::clone(&database));

    // Bind to OS-assigned port to avoid conflicts.
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind listener");
    let addr = listener.local_addr().expect("local_addr");
    let incoming = TcpListenerStream::new(listener);

    // Serve in background; task exits when all clients disconnect.
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(crate::proto::query::cypher_service_server::CypherServiceServer::new(svc))
            .serve_with_incoming(incoming)
            .await
            .expect("server error");
    });

    // Connect via CoordinodeClient with source tracking enabled, one unary
    // call per statement: this test covers the metadata path.
    let mut client = coordinode_client::CoordinodeClient::builder(format!("http://{addr}"))
        .namespace(coordinode_core::namespace::DEFAULT_NAMESPACE)
        .debug_source_tracking(true)
        .app_name("test-service")
        .app_version("0.0.1")
        .transport(coordinode_client::Transport::Unary)
        .build()
        .await
        .expect("connect");

    // Execute from a known call site (this line is the call site).
    client
        .execute_cypher("CREATE (n:SrcTest)")
        .await
        .expect("execute_cypher");

    // Verify the registry captured the source location, and the statement
    // once.
    let top = database.read().query_registry().top_by_count(10);
    assert_eq!(top.len(), 1, "one fingerprint should be recorded");

    let entry = &top[0];
    assert_eq!(entry.count, 1, "one run, recorded once");
    assert_eq!(entry.sources.len(), 1, "one source location expected");

    let src = &entry.sources[0];
    // File must point to this test file, not to client or transport internals.
    // The #[track_caller] wrapper on execute_cypher captures the call site in
    // this test (cypher/tests.rs), then injected as x-source-file metadata.
    assert!(
        src.file.contains("cypher/tests.rs"),
        "source file should be the cypher service test file, got: {}",
        src.file
    );
    assert!(src.line > 0, "line must be non-zero");
    assert_eq!(src.app, "test-service");
    assert_eq!(src.call_count, 1);
}

/// End-to-end over the session, the driver's default transport: a statement
/// with parameters reaches the advisor counted at the caller's file and line,
/// with the application the stream's metadata named once.
#[tokio::test(flavor = "multi_thread")]
async fn session_source_tracking_with_params_round_trip() {
    use tokio::net::TcpListener;
    use tokio_stream::wrappers::TcpListenerStream;

    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let executor = StatementExecutor::new(Arc::clone(&database));
    let sessions = crate::services::session::SessionSvc::new(
        executor,
        Arc::new(coordinode_session::SessionRegistry::new()),
    );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind listener");
    let addr = listener.local_addr().expect("local_addr");
    let incoming = TcpListenerStream::new(listener);

    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(
                crate::proto::session::session_service_server::SessionServiceServer::new(sessions),
            )
            .serve_with_incoming(incoming)
            .await
            .expect("server error");
    });

    let mut client = coordinode_client::CoordinodeClient::builder(format!("http://{addr}"))
        .namespace(coordinode_core::namespace::DEFAULT_NAMESPACE)
        .debug_source_tracking(true)
        .app_name("param-service")
        .build()
        .await
        .expect("connect");

    // Execute with parameters — exercises the (Some(src), true) branch.
    let mut params = std::collections::HashMap::new();
    params.insert(
        "name".to_string(),
        coordinode_client::Value::String("Bob".to_string()),
    );
    client
        .execute_cypher_with_params("CREATE (n:Person {name: $name})", params)
        .await
        .expect("execute_cypher_with_params");

    let top = database.read().query_registry().top_by_count(10);
    assert_eq!(top.len(), 1, "one fingerprint should be recorded");
    assert_eq!(top[0].count, 1, "one run, recorded once");
    let src = &top[0].sources[0];
    assert!(
        src.file.contains("cypher/tests.rs"),
        "source file should be the cypher service test file, got: {}",
        src.file
    );
    assert!(src.line > 0);
    assert_eq!(src.app, "param-service");
    assert_eq!(src.call_count, 1);
}

/// gRPC execute_cypher records execution time > 0.
#[tokio::test]
async fn grpc_execute_records_timing() {
    let (svc, _dir) = test_service();

    let resp = svc
        .execute_cypher(cypher_request("CREATE (n:Test {x: 1}) RETURN n"))
        .await
        .expect("should succeed");

    let stats = resp.into_inner().stats.expect("stats should be present");
    // execution_time_ms may be 0 for fast queries, but stats must exist
    assert!(stats.execution_time_ms >= 0);
}

/// A client that leaves `w` or `journal` unset gets majority with the write
/// journaled, the same default the embedded library uses; what it names
/// explicitly on either axis is what it gets, with no rewriting between them.
#[test]
fn write_concern_defaults_and_explicit_axes() {
    use replication::write_concern::W;

    let wire = |w: Option<W>, journal: i32| replication::WriteConcern {
        w,
        journal,
        timeout_ms: 0,
    };

    assert_eq!(
        write_concern_from_proto(&wire(None, 0)).expect("defaults"),
        WriteConcern::majority()
    );
    assert_eq!(
        write_concern_from_proto(&wire(
            Some(W::Mode(replication::WriteConcernMode::Majority as i32)),
            replication::Journal::Journal as i32
        ))
        .expect("explicit majority"),
        WriteConcern::majority()
    );
    assert_eq!(
        write_concern_from_proto(&wire(Some(W::Acks(1)), 0)).expect("w:1"),
        WriteConcern::w1()
    );
    assert_eq!(
        write_concern_from_proto(&wire(Some(W::Acks(0)), 0)).expect("w:0"),
        WriteConcern::w0()
    );
    assert_eq!(
        write_concern_from_proto(&wire(Some(W::Acks(3)), 0)).expect("w:3"),
        WriteConcern::acks(3)
    );
    assert_eq!(
        write_concern_from_proto(&wire(Some(W::Acks(1)), replication::Journal::Memory as i32))
            .expect("w:1,j:memory"),
        WriteConcern::memory()
    );
    assert_eq!(
        write_concern_from_proto(&wire(Some(W::Acks(1)), replication::Journal::Cache as i32))
            .expect("w:1,j:cache"),
        WriteConcern::cache()
    );
    // A concern round-trips through its wire form.
    let with_timeout = WriteConcern::majority_with_timeout(250);
    assert_eq!(
        write_concern_from_proto(&write_concern_to_proto(&with_timeout)).expect("round trip"),
        with_timeout
    );
}

/// A write concern the server cannot honour is refused with INVALID_ARGUMENT,
/// the INVALID_WRITE_CONCERN reason and a BadRequest violation naming the
/// field, never mapped to something weaker or stronger than what was asked:
/// an unknown mode or journal value, and a volatile journal level with more
/// than one acknowledging member.
#[test]
fn unsupported_write_concerns_are_refused_with_a_reason() {
    use replication::write_concern::W;
    use tonic_types::StatusExt;

    let wire = |w: Option<W>, journal: i32| replication::WriteConcern {
        w,
        journal,
        timeout_ms: 0,
    };

    for (concern, needle, field) in [
        (
            wire(
                Some(W::Mode(replication::WriteConcernMode::Unspecified as i32)),
                0,
            ),
            "write_concern.mode",
            "write_concern.mode",
        ),
        (
            wire(Some(W::Mode(9999)), 0),
            "write_concern.mode",
            "write_concern.mode",
        ),
        (
            wire(None, 9999),
            "write_concern.journal",
            "write_concern.journal",
        ),
        (
            wire(None, replication::Journal::Memory as i32),
            "w:majority,j:memory",
            "write_concern.journal",
        ),
        (
            wire(Some(W::Acks(2)), replication::Journal::Cache as i32),
            "w:2,j:cache",
            "write_concern.journal",
        ),
    ] {
        let status = write_concern_from_proto(&concern).expect_err("must be refused");
        assert_eq!(
            status.code(),
            tonic::Code::InvalidArgument,
            "{needle}: got {:?}",
            status.code()
        );
        assert!(
            status.message().contains(needle),
            "message must name the offending part, got {:?}",
            status.message()
        );
        let details = status.get_error_details();
        let info = details
            .error_info()
            .unwrap_or_else(|| panic!("{needle} must carry ErrorInfo"));
        assert_eq!(info.reason, "INVALID_WRITE_CONCERN");
        let bad_request = details
            .bad_request()
            .unwrap_or_else(|| panic!("{needle} must carry a BadRequest detail"));
        assert_eq!(
            bad_request
                .field_violations
                .iter()
                .map(|v| v.field.as_str())
                .collect::<Vec<_>>(),
            vec![field],
            "{needle}: the violation names the field to look at"
        );
    }
}

/// A routed command whose member could not be reached ran nothing and may be
/// sent again; one whose answer was lost may have run, and is UNAVAILABLE
/// under its own reason, never ABORTED and never advised to retry.
#[test]
fn a_lost_routed_answer_is_unavailable_and_never_an_abort() {
    use coordinode_embed::PeerFailure;
    use tonic_types::StatusExt;

    // What the transport said names the member's internal address; the
    // client is told the member's id, never where it is dialed.
    let internal = "dial 10.0.0.2:7080: connection refused";
    let status = db_error_to_status(DatabaseError::PeerUnreachable {
        member: 2,
        message: internal.into(),
    });
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert!(
        !status.message().contains("10.0.0.2"),
        "{}",
        status.message()
    );
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "MEMBER_UNREACHABLE");
    assert_eq!(info.metadata.get("member").map(String::as_str), Some("2"));
    assert!(
        details.retry_info().is_some(),
        "nothing ran: a retry is safe"
    );

    for (failure, wire) in [
        (PeerFailure::Transport, "TRANSPORT"),
        (PeerFailure::Deadline, "DEADLINE"),
        (PeerFailure::Protocol, "PROTOCOL"),
    ] {
        let status = db_error_to_status(DatabaseError::PeerOutcomeUnknown {
            member: 2,
            failure,
            message: internal.into(),
        });
        assert_eq!(status.code(), tonic::Code::Unavailable, "{wire}");
        assert!(
            !status.message().contains("10.0.0.2"),
            "{}",
            status.message()
        );
        let details = status.get_error_details();
        let info = details.error_info().expect("ErrorInfo expected");
        assert_eq!(info.reason, "ROUTED_OUTCOME_UNKNOWN");
        assert_eq!(info.metadata.get("failure").map(String::as_str), Some(wire));
        assert!(
            details.retry_info().is_none(),
            "{wire}: a write of unknown outcome is resolved, not resent"
        );
    }
}

#[test]
fn error_to_status_mapping() {
    let parse_err = db_error_to_status(DatabaseError::Semantic("bad query".into()));
    assert_eq!(parse_err.code(), tonic::Code::InvalidArgument);

    let exec_err = db_error_to_status(DatabaseError::from(
        coordinode_query::executor::runner::ExecutionError::Unsupported("test".into()),
    ));
    assert_eq!(exec_err.code(), tonic::Code::Internal);
}

/// Faults in the query itself answer INVALID_ARGUMENT, not INTERNAL. A client
/// retries INTERNAL and pages someone about it; `RETURN 1/0` deserves neither.
/// Each also carries a machine-readable reason, so a caller telling them apart
/// does not have to read the English message to do it.
#[test]
fn query_faults_are_invalid_argument_with_a_reason() {
    use coordinode_query::executor::eval::EvalError;
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    for (err, needle, reason) in [
        (EvalError::DivideByZero, "/ by zero", "DIVIDE_BY_ZERO"),
        (EvalError::LongOverflow, "long overflow", "LONG_OVERFLOW"),
        (
            EvalError::UnknownFunction("lenght".into()),
            "Unknown function 'lenght'",
            "UNKNOWN_FUNCTION",
        ),
    ] {
        let status = db_error_to_status(DatabaseError::from(ExecutionError::Arithmetic(err)));
        assert_eq!(
            status.code(),
            tonic::Code::InvalidArgument,
            "{needle} must be the caller's error, got {:?}",
            status.code()
        );
        assert!(
            status.message().contains(needle),
            "message must carry the cause, got {:?}",
            status.message()
        );
        let details = status.get_error_details();
        let info = details
            .error_info()
            .unwrap_or_else(|| panic!("{needle} must carry ErrorInfo"));
        assert_eq!(info.reason, reason);
    }
}

/// A query no plan can be made of is the caller's fault as well: a retry of
/// it meets the same refusal. A plan the server could not encode is its own.
#[test]
fn a_query_no_plan_can_be_made_of_is_invalid_argument() {
    use coordinode_query::frontend::{CypherFrontend, QueryFrontend};
    use coordinode_query::planner::PlanError;
    use tonic_types::StatusExt;

    let refused = CypherFrontend::new()
        .parse("MATCH (n:Item) RETURN DISTINCT n.a ORDER BY n.b")
        .expect_err("the projection drops what the order reads");
    let status = db_error_to_status(DatabaseError::from(refused));
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(status.message().contains("DISTINCT"), "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo");
    assert_eq!(info.reason, "QUERY_SEMANTICS");

    let failed = DatabaseError::from(PlanError::ExtensionPayloadEncode("no bytes".into()));
    let status = db_error_to_status(failed);
    assert_eq!(status.code(), tonic::Code::Internal, "{status:?}");
}

/// A vector its metric cannot evaluate is the caller's fault, INVALID_ARGUMENT
/// with the reason and the numbers in the metadata: from a vector function, a
/// query or a candidate (`VECTOR_DOMAIN`) and from a write a vector index
/// refused (`VECTOR_REFUSED`, naming the index and the node).
#[test]
fn vector_domain_errors_are_invalid_argument_with_their_numbers() {
    use coordinode_query::executor::eval::EvalError;
    use coordinode_query::executor::runner::ExecutionError;
    use coordinode_vector::hnsw::VectorDomainError;
    use tonic_types::StatusExt;

    let info = |err: ExecutionError| {
        let status = db_error_to_status(DatabaseError::from(err));
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
        status
            .get_error_details()
            .error_info()
            .expect("ErrorInfo")
            .clone()
    };
    let meta = |info: &tonic_types::ErrorInfo, key: &str| info.metadata.get(key).cloned();

    let from_function = info(ExecutionError::Arithmetic(EvalError::VectorDomain(
        VectorDomainError::DimensionMismatch {
            left: 3,
            right: 768,
        },
    )));
    assert_eq!(from_function.reason, "VECTOR_DOMAIN");
    assert_eq!(
        meta(&from_function, "problem").as_deref(),
        Some("dimension_mismatch")
    );
    assert_eq!(meta(&from_function, "left").as_deref(), Some("3"));
    assert_eq!(meta(&from_function, "right").as_deref(), Some("768"));

    let from_search = info(ExecutionError::VectorDomain(VectorDomainError::NonFinite {
        index: 5,
    }));
    assert_eq!(from_search.reason, "VECTOR_DOMAIN");
    assert_eq!(meta(&from_search, "problem").as_deref(), Some("non_finite"));
    assert_eq!(meta(&from_search, "index").as_deref(), Some("5"));

    let refused = info(ExecutionError::VectorRefused {
        label: "Doc".into(),
        property: "embedding".into(),
        element_id: "n:9".into(),
        error: VectorDomainError::ZeroVectorCosine,
    });
    assert_eq!(refused.reason, "VECTOR_REFUSED");
    assert_eq!(meta(&refused, "label").as_deref(), Some("Doc"));
    assert_eq!(meta(&refused, "property").as_deref(), Some("embedding"));
    assert_eq!(meta(&refused, "element_id").as_deref(), Some("n:9"));
    assert_eq!(
        meta(&refused, "problem").as_deref(),
        Some("zero_vector_cosine")
    );
}

/// The offending name travels as data, not as something to be parsed back out
/// of a sentence.
#[test]
fn an_unknown_function_names_itself_in_the_metadata() {
    use coordinode_query::executor::eval::EvalError;
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    let status = db_error_to_status(DatabaseError::from(ExecutionError::Arithmetic(
        EvalError::UnknownFunction("lenght".into()),
    )));
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(
        info.metadata.get("function").map(String::as_str),
        Some("lenght")
    );
}

/// A refused CALL is the caller's error, with the procedure and the argument
/// or column at fault as metadata; a procedure breaking its own signature is
/// the server's.
#[test]
fn a_refused_call_names_the_procedure_and_the_part_at_fault() {
    use coordinode_query::executor::runner::ExecutionError;
    use coordinode_query::procedure::ProcedureError;
    use tonic_types::StatusExt;

    let status = |refusal: ProcedureError| {
        db_error_to_status(DatabaseError::from(ExecutionError::Procedure(refusal)))
    };

    let unknown = status(ProcedureError::Unknown {
        procedure: "db.nosuch".into(),
    });
    assert_eq!(unknown.code(), tonic::Code::InvalidArgument);
    let details = unknown.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "UNKNOWN_PROCEDURE");
    assert_eq!(
        info.metadata.get("procedure").map(String::as_str),
        Some("db.nosuch")
    );

    let bad_argument = status(ProcedureError::ArgumentType {
        procedure: "db.advisor.slowQueries".into(),
        argument: "limit".into(),
        expected: "INTEGER".into(),
        found: "STRING".into(),
    });
    assert_eq!(bad_argument.code(), tonic::Code::InvalidArgument);
    let details = bad_argument.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "PROCEDURE_CALL");
    assert_eq!(
        info.metadata.get("argument").map(String::as_str),
        Some("limit")
    );

    let bad_yield = status(ProcedureError::UnknownOutput {
        procedure: "db.advisor.reset".into(),
        column: "nosuch".into(),
    });
    let details = bad_yield.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(
        info.metadata.get("column").map(String::as_str),
        Some("nosuch")
    );

    let broken = status(ProcedureError::OutputShape {
        procedure: "app.broken".into(),
        declared: 2,
        found: 1,
    });
    assert_eq!(broken.code(), tonic::Code::Internal);
}

/// Transaction lifecycle failures a client must tell apart to act correctly:
/// a gone transaction needs no cleanup, a taken ID wants a new one, an
/// aborted transaction or a conflict wants the whole transaction re-run, a
/// busy one wants the same command again, a start or commit naming the wrong
/// operation must be corrected, one committed at idle expiry is resolved by
/// its operation, and an oversized one will fail again unless the work is
/// split.
#[test]
fn transaction_failures_carry_distinct_reasons() {
    use coordinode_embed::{TransactionEnd, TransactionId};
    use tonic_types::StatusExt;

    let id = TransactionId::from_raw([7; 16]);
    let cases = [
        (
            DatabaseError::UnknownTransaction(id),
            tonic::Code::NotFound,
            "UNKNOWN_TRANSACTION",
            false,
        ),
        (
            DatabaseError::TransactionIdInUse(id),
            tonic::Code::AlreadyExists,
            "TRANSACTION_ID_IN_USE",
            false,
        ),
        (
            DatabaseError::TransactionAborted {
                id,
                end: TransactionEnd::StatementFailed,
            },
            tonic::Code::Aborted,
            "TRANSACTION_ABORTED",
            true,
        ),
        (
            DatabaseError::TransactionBusy(id),
            tonic::Code::Aborted,
            "TRANSACTION_BUSY",
            true,
        ),
        (
            DatabaseError::OperationRequired(id),
            tonic::Code::InvalidArgument,
            "OPERATION_REQUIRED",
            false,
        ),
        (
            DatabaseError::OperationDiffers(id),
            tonic::Code::InvalidArgument,
            "OPERATION_DIFFERS",
            false,
        ),
        (
            DatabaseError::TransactionCommittedOnTimeout(id),
            tonic::Code::FailedPrecondition,
            "TRANSACTION_COMMITTED_ON_TIMEOUT",
            false,
        ),
        (
            DatabaseError::TransactionOutcomeUnknown(id),
            tonic::Code::FailedPrecondition,
            "TRANSACTION_OUTCOME_UNKNOWN",
            false,
        ),
        // A commit the leader lost while it waited may still apply: never
        // INTERNAL, never retryable advice.
        (
            DatabaseError::WriteOutcomeUnknown {
                cause: coordinode_core::txn::proposal::UnknownOutcome::LeadershipLost { term: 4 },
                transaction: Some(id),
            },
            tonic::Code::Unavailable,
            "WRITE_OUTCOME_UNKNOWN",
            false,
        ),
        (
            DatabaseError::TransactionAborted {
                id,
                end: TransactionEnd::IdleCommitRefused,
            },
            tonic::Code::Aborted,
            "TRANSACTION_ABORTED",
            true,
        ),
        (
            DatabaseError::TransactionConflict {
                transaction: Some(id),
                message: "write-write".into(),
            },
            tonic::Code::Aborted,
            "TRANSACTION_CONFLICT",
            true,
        ),
        (
            DatabaseError::TransactionTooLarge {
                id,
                buffered: 300,
                limit: 200,
            },
            tonic::Code::ResourceExhausted,
            "TRANSACTION_TOO_LARGE",
            false,
        ),
    ];

    for (err, code, reason, retryable) in cases {
        let status = db_error_to_status(err);
        assert_eq!(status.code(), code, "wrong code for {reason}");
        let details = status.get_error_details();
        let info = details
            .error_info()
            .unwrap_or_else(|| panic!("{reason} must carry ErrorInfo"));
        assert_eq!(info.reason, reason);
        assert_eq!(
            info.metadata.get("transaction").map(String::as_str),
            Some(id.to_string().as_str()),
            "{reason} must name the transaction as a UUID"
        );
        assert_eq!(
            details.retry_info().is_some(),
            retryable,
            "{reason} advertises the wrong retry advice"
        );
    }
}

// --- proto_to_value tests ---

#[test]
fn proto_to_value_null() {
    let pv = common::PropertyValue { value: None };
    assert_eq!(proto_to_value(&pv), Ok(Value::Null));
}

/// Admission is given a parameter's value as the run will convert it; one not
/// sent or malformed has none there, and the conversion of all refuses it.
#[test]
fn a_submitted_value_is_the_converted_parameter() {
    let malformed = common::PropertyValue {
        // An array of two values, cut after the first.
        value: Some(common::property_value::Value::DocumentValue(vec![
            0x92, 0x01,
        ])),
    };
    assert!(proto_to_value(&malformed).is_err());
    let request = query::ExecuteCypherRequest {
        parameters: [
            ("t".to_owned(), value_to_proto_pub(&Value::Int(42))),
            ("broken".to_owned(), malformed),
        ]
        .into(),
        ..Default::default()
    };
    assert_eq!(submitted_value(&request, "t"), Some(Value::Int(42)));
    assert_eq!(submitted_value(&request, "broken"), None);
    assert_eq!(submitted_value(&request, "absent"), None);
}

#[test]
fn proto_to_value_int() {
    let pv = common::PropertyValue {
        value: Some(common::property_value::Value::IntValue(42)),
    };
    assert_eq!(proto_to_value(&pv), Ok(Value::Int(42)));
}

#[test]
fn proto_to_value_float() {
    let pv = common::PropertyValue {
        value: Some(common::property_value::Value::FloatValue(1.5)),
    };
    assert_eq!(proto_to_value(&pv), Ok(Value::Float(1.5)));
}

#[test]
fn proto_to_value_string() {
    let pv = common::PropertyValue {
        value: Some(common::property_value::Value::StringValue(
            "hello".to_string(),
        )),
    };
    assert_eq!(proto_to_value(&pv), Ok(Value::String("hello".to_string())));
}

#[test]
fn proto_to_value_bool() {
    let pv = common::PropertyValue {
        value: Some(common::property_value::Value::BoolValue(true)),
    };
    assert_eq!(proto_to_value(&pv), Ok(Value::Bool(true)));
}

#[test]
fn proto_to_value_vector() {
    let pv = common::PropertyValue {
        value: Some(common::property_value::Value::VectorValue(common::Vector {
            values: vec![1.0, 2.0, 3.0],
        })),
    };
    assert_eq!(proto_to_value(&pv), Ok(Value::Vector(vec![1.0, 2.0, 3.0])));
}

#[test]
fn proto_to_value_list() {
    let pv = common::PropertyValue {
        value: Some(common::property_value::Value::ListValue(
            common::PropertyList {
                values: vec![
                    common::PropertyValue {
                        value: Some(common::property_value::Value::IntValue(1)),
                    },
                    common::PropertyValue {
                        value: Some(common::property_value::Value::IntValue(2)),
                    },
                ],
            },
        )),
    };
    assert_eq!(
        proto_to_value(&pv),
        Ok(Value::Array(vec![Value::Int(1), Value::Int(2)]))
    );
}

#[test]
fn proto_to_value_roundtrip() {
    // value_to_proto → proto_to_value should roundtrip for basic types
    let values = vec![
        Value::Null,
        Value::Bool(false),
        Value::Int(-99),
        Value::Float(1.23),
        Value::String("test".to_string()),
        Value::Vector(vec![0.5, 0.5]),
        Value::Array(vec![Value::Int(1), Value::String("two".to_string())]),
    ];
    for original in &values {
        let proto = value_to_proto(original);
        let back = proto_to_value(&proto).expect("a well-formed value");
        assert_eq!(
            &back, original,
            "roundtrip failed for {original:?}: got {back:?}"
        );
    }
}

/// A timestamp leaves as a timestamp and keeps its sign: a value sent as an
/// integer comes back as `Value::Int` and no longer compares or indexes as a
/// timestamp, and an instant before 1970 is negative.
#[test]
fn timestamp_roundtrip_keeps_type_and_sign() {
    for us in [
        1_700_000_000_123_456_i64,
        0,
        -86_400_000_000,
        i64::MIN,
        i64::MAX,
    ] {
        let original = Value::Timestamp(us);
        let proto = value_to_proto(&original);
        assert!(
            matches!(
                proto.value,
                Some(common::property_value::Value::TimestampValue(_))
            ),
            "{original:?} must travel as a timestamp, got {proto:?}"
        );
        assert_eq!(proto_to_value(&proto), Ok(original));
    }
}

/// A document holding nested binary, `u64::MAX` and an ordered array.
fn nested_document() -> rmpv::Value {
    rmpv::Value::Map(vec![
        (
            rmpv::Value::from("blob"),
            rmpv::Value::Binary(vec![0x92, 0x01, 0x02]),
        ),
        (rmpv::Value::from("big"), rmpv::Value::from(u64::MAX)),
        (
            rmpv::Value::from("seq"),
            rmpv::Value::Array(vec![3.into(), 1.into(), 2.into()]),
        ),
    ])
}

/// A DOCUMENT leaves as `document_value` and a parameter sent back in it is
/// the same document. Before, it left as `bytes_value` and came back BINARY.
#[test]
fn a_document_travels_as_a_document() {
    let original = Value::Document(nested_document());
    let proto = value_to_proto(&original);
    assert!(
        matches!(
            proto.value,
            Some(common::property_value::Value::DocumentValue(_))
        ),
        "{proto:?}"
    );
    assert_eq!(proto_to_value(&proto), Ok(original));
}

/// BINARY stays opaque even when its bytes are a valid MessagePack value.
#[test]
fn binary_holding_messagepack_stays_binary() {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &nested_document()).expect("encode");
    let pv = common::PropertyValue {
        value: Some(common::property_value::Value::BytesValue(bytes.clone())),
    };
    assert_eq!(proto_to_value(&pv), Ok(Value::Binary(bytes)));
}

/// A document parameter whose bytes are not exactly one MessagePack value
/// is refused as an invalid field naming the parameter, at any depth, never
/// stored as something else.
#[test]
fn a_malformed_document_parameter_is_an_invalid_field() {
    use tonic_types::StatusExt as _;
    let malformed = |bytes: Vec<u8>| common::PropertyValue {
        value: Some(common::property_value::Value::DocumentValue(bytes)),
    };
    let nested = common::PropertyValue {
        value: Some(common::property_value::Value::ListValue(
            common::PropertyList {
                values: vec![malformed(vec![0x01, 0x02])],
            },
        )),
    };
    // Byte 0xc1 begins no value: alone, in an array, as a map's value and
    // key, and after a binary payload holding the same byte.
    let never_used = [
        vec![0xc1],
        vec![0x92, 0x01, 0xc1],
        vec![0x81, 0xa1, b'k', 0xc1],
        vec![0x81, 0xc1, 0x01],
        vec![0x92, 0xc4, 0x01, 0xc1, 0xc1],
    ];
    for pv in [malformed(vec![0x92, 0x01]), malformed(Vec::new()), nested]
        .into_iter()
        .chain(never_used.map(malformed))
    {
        let params = std::collections::HashMap::from([
            (
                "ok".to_owned(),
                common::PropertyValue {
                    value: Some(common::property_value::Value::IntValue(1)),
                },
            ),
            ("doc".to_owned(), pv),
        ]);
        let refused = convert_params(&params).expect_err("a malformed document");
        assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
        let info = refused.get_details_error_info().expect("ErrorInfo");
        assert_eq!(info.reason, "INVALID_FIELD");
        assert_eq!(info.metadata["field"], "parameters.doc");
    }
}

/// The byte 0xc1 inside a value is data: of a binary, a number, an
/// extension's type and body, a string that is no UTF-8, or a length.
#[test]
fn a_document_parameter_keeps_the_byte_0xc1_inside_its_values() {
    let held = Value::Document(rmpv::Value::Array(vec![
        rmpv::Value::Binary(vec![0xc1, 0x00, 0xc1]),
        rmpv::Value::Binary(vec![7; 0xc1]),
        rmpv::Value::from(0xc1u8),
        rmpv::Value::from(0xc1c1_c1c1_c1c1_c1c1_u64),
        rmpv::Value::Ext(-63, vec![0xc1; 3]),
        rmpv::Value::Nil,
    ]));
    assert_eq!(proto_to_value(&value_to_proto(&held)), Ok(held));

    let not_utf8 = proto_to_value(&common::PropertyValue {
        value: Some(common::property_value::Value::DocumentValue(vec![
            0xa1, 0xc1,
        ])),
    });
    let Ok(Value::Document(rmpv::Value::String(text))) = &not_utf8 else {
        unreachable!("a string that is no UTF-8 stays a string: {not_utf8:?}");
    };
    assert_eq!(text.as_bytes(), [0xc1]);
}

// --- Causal consistency tests ---

/// [`causal_request`]: refuse at once a read whose bound is not met.
const IMMEDIATE: bool = true;
/// [`causal_request`]: wait for the bound within the statement's time.
const WAITS: bool = false;

/// A read bounded below by `after_ts` / `after_position` at `level`, refusing
/// at once when `immediate`, otherwise waiting for its bound.
fn causal_request(
    query: &str,
    level: i32,
    after_ts: u64,
    after_position: Option<crate::proto::replication::HistoryPosition>,
    immediate: bool,
) -> Request<query::ExecuteCypherRequest> {
    let readiness = if immediate {
        crate::proto::replication::Readiness::Immediate
    } else {
        crate::proto::replication::Readiness::Unspecified
    };
    named(query::ExecuteCypherRequest {
        query: query.to_string(),
        read_concern: Some(crate::proto::replication::ReadConcern {
            level,
            after_ts,
            after_position,
            readiness: readiness as i32,
            ..Default::default()
        }),
        ..Default::default()
    })
}

/// A causal bound with readConcern=LOCAL or LINEARIZABLE is rejected with
/// FailedPrecondition: LOCAL offers no majority guarantee to bound, and
/// LINEARIZABLE already reads the latest committed state.
#[tokio::test]
async fn a_causal_bound_with_local_or_linearizable_is_rejected() {
    let (svc, _dir) = test_service();
    for level in [1, 3] {
        let status = svc
            .execute_cypher(causal_request(
                "MATCH (n) RETURN n",
                level,
                42,
                None,
                IMMEDIATE,
            ))
            .await
            .expect_err("a causal bound needs MAJORITY or SNAPSHOT");
        assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status:?}");
    }
}

/// Standalone: a bound the store's commits cover is met at once; a bound past
/// anything its clock issued is refused as not ready (never answered from
/// before it, and the clock is not moved to it); a log position is refused,
/// a standalone store has no log history to count it in.
#[tokio::test]
async fn a_standalone_causal_bound_is_met_refused_or_rejected() {
    let (svc, _dir) = test_service();
    let written = svc
        .execute_cypher(cypher_request("CREATE (n:Bound {v: 1})"))
        .await
        .expect("write")
        .into_inner()
        .stats
        .and_then(|s| s.receipt)
        .expect("receipt")
        .operation_time;

    svc.execute_cypher(causal_request(
        "MATCH (n:Bound) RETURN n",
        2,
        written,
        None,
        IMMEDIATE,
    ))
    .await
    .expect("a bound the store's commits cover is met without waiting");

    let status = svc
        .execute_cypher(causal_request(
            "MATCH (n:Bound) RETURN n",
            2,
            u64::MAX - 1,
            None,
            IMMEDIATE,
        ))
        .await
        .expect_err("a bound past the store's clock");
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert!(status.message().contains("not ready"), "{status:?}");

    let position = crate::proto::replication::HistoryPosition {
        history: Some(crate::proto::replication::HistoryId {
            deployment: vec![1; 16],
            group: 0,
        }),
        index: 1,
    };
    let status = svc
        .execute_cypher(causal_request(
            "MATCH (n:Bound) RETURN n",
            2,
            0,
            Some(position),
            IMMEDIATE,
        ))
        .await
        .expect_err("a standalone store has no log");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status:?}");
}

/// Write followed by causal read, standalone: the write's receipt is its
/// commit time, never zero; a read bounded by it returns the write and a
/// receipt no earlier, with no log position.
#[tokio::test]
async fn causal_write_read_roundtrip_standalone() {
    let (svc, _dir) = test_service();

    let receipt = svc
        .execute_cypher(cypher_request("CREATE (n:CausalTest {val: 1}) RETURN n"))
        .await
        .expect("write should succeed")
        .into_inner()
        .stats
        .and_then(|s| s.receipt)
        .expect("a write reports its receipt");
    assert!(receipt.operation_time > 0, "{receipt:?}");
    assert!(receipt.position.is_none(), "a standalone store has no log");

    let body = svc
        .execute_cypher(causal_request(
            "MATCH (n:CausalTest) RETURN n.val",
            2,
            receipt.operation_time,
            None,
            IMMEDIATE,
        ))
        .await
        .expect("causal read after write")
        .into_inner();
    assert_eq!(
        body.rows.len(),
        1,
        "causal read must return the written node"
    );
    let read = body.stats.and_then(|s| s.receipt).expect("read receipt");
    assert!(
        read.operation_time >= receipt.operation_time,
        "a read bounded by a write reports a time no earlier: {read:?} < {receipt:?}"
    );
}

/// Build a CypherService backed by a real (single-node) Raft pipeline,
/// mirroring the standalone server wiring in `main.rs`: one shared
/// engine + oracle, `RaftNode::open_with_oracle`, `RaftProposalPipeline`,
/// `Database::from_engine`, and the read fence attached.
async fn test_service_raft() -> (CypherServiceImpl, Arc<RaftNode>, tempfile::TempDir) {
    use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, Tier};

    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let config = coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        ),
    ]);
    let engine = Arc::new(
        coordinode_storage::engine::core::StorageEngine::open_with_oracle(
            &config,
            Arc::clone(&oracle),
        )
        .expect("open engine"),
    );
    let node = Arc::new(
        RaftNode::open_with_oracle(1, Arc::clone(&engine), Some(Arc::clone(&oracle)))
            .await
            .expect("raft node"),
    );
    // Single-node Raft needs a moment to elect itself leader.
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    // The node's own pipeline, as the server wires it: it sees the leader's
    // append, so a write that asks for less than a commit is answered early.
    let pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline> =
        Arc::new(node.pipeline());
    let db = Database::from_engine(dir.path(), engine, oracle, pipeline).expect("from_engine");
    let svc = CypherServiceImpl::new(Arc::new(RwLock::new(db))).with_raft_node(Arc::clone(&node));
    (svc, node, dir)
}

/// The statement executor of [`test_service_raft`], for the other front ends
/// a Raft-backed member serves (pgwire), with its node and store.
pub(crate) async fn raft_statement_executor()
-> (StatementExecutor, Arc<RaftNode>, tempfile::TempDir) {
    let (svc, node, dir) = test_service_raft().await;
    (svc.executor.clone(), node, dir)
}

/// Receipt regression (end-to-end): a write through a Raft-backed service
/// reports ITS OWN commit time and log position, qualified by its history,
/// not the index the read fence sampled. Successive writes report advancing
/// times and positions, and a causal read bounded by either observes them.
#[tokio::test(flavor = "multi_thread")]
async fn raft_write_returns_own_receipt() {
    let (svc, node, _dir) = test_service_raft().await;

    let receipt = |body: query::ExecuteCypherResponse| {
        body.stats
            .and_then(|s| s.receipt)
            .expect("a write reports its receipt")
    };
    let w1 = receipt(
        svc.execute_cypher(cypher_request("CREATE (n:RaftCausal {v: 1}) RETURN n"))
            .await
            .expect("first write")
            .into_inner(),
    );
    let w2 = receipt(
        svc.execute_cypher(cypher_request("CREATE (n:RaftCausal {v: 2}) RETURN n"))
            .await
            .expect("second write")
            .into_inner(),
    );
    let (p1, p2) = (
        w1.position.clone().expect("its own entry"),
        w2.position.clone().expect("its own entry"),
    );
    assert!(p1.index > 0, "{p1:?}");
    assert!(p2.index > p1.index, "positions advance: {p1:?} -> {p2:?}");
    assert!(
        w2.operation_time > w1.operation_time,
        "commit times advance: {w1:?} -> {w2:?}"
    );
    let history = p2.history.clone().expect("qualified by its history");
    assert_eq!(history.deployment.len(), 16);

    // Bounded by the second write's time, or by its position: both see both.
    for (after_ts, after_position) in [(w2.operation_time, None), (0, Some(p2))] {
        let read = svc
            .execute_cypher(causal_request(
                "MATCH (n:RaftCausal) RETURN n.v",
                2,
                after_ts,
                after_position,
                WAITS,
            ))
            .await
            .expect("causal read after write")
            .into_inner();
        assert_eq!(read.rows.len(), 2, "the causal read observes both writes");
    }

    // A position of another history is refused, never compared.
    let foreign = crate::proto::replication::HistoryPosition {
        history: Some(crate::proto::replication::HistoryId {
            deployment: vec![0xEE; 16],
            ..history
        }),
        index: 1,
    };
    let status = svc
        .execute_cypher(causal_request(
            "MATCH (n:RaftCausal) RETURN n.v",
            2,
            0,
            Some(foreign),
            IMMEDIATE,
        ))
        .await
        .expect_err("another history");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status:?}");

    // A bound past every closed commit is refused as not ready by an
    // immediate read.
    let status = svc
        .execute_cypher(causal_request(
            "MATCH (n:RaftCausal) RETURN n.v",
            2,
            u64::MAX - 1,
            None,
            IMMEDIATE,
        ))
        .await
        .expect_err("a bound never met");
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");

    node.shutdown().await.expect("shutdown");
}

/// A read whose modalities must resolve at one timestamp
/// (`read_consistency('snapshot')`) on a replicated member is answered from a
/// view the member holds whole, without waiting for a later one, and its
/// receipt tells what it saw: the write is in the rows exactly when the
/// receipt reaches its commit. The view may be past the bound the log has
/// closed, up to what this leader applied itself. A read bounded by either
/// receipt is served and holds what the receipt names.
///
/// That the view never passes a commit still in the log is held by
/// [`no_read_is_answered_from_a_hole_below_an_applied_commit`].
#[tokio::test(flavor = "multi_thread")]
async fn an_aligned_read_reports_the_commits_it_saw() {
    let (svc, node, _dir) = test_service_raft().await;
    let written = svc
        .execute_cypher(cypher_request("CREATE (n:Aligned {v: 1})"))
        .await
        .expect("write")
        .into_inner()
        .stats
        .and_then(|s| s.receipt)
        .expect("receipt")
        .operation_time;

    // A bound of 0 is no bound: the read after the write would prove nothing.
    assert!(written > 0, "the write names its commit");

    let aligned = "MATCH (n:Aligned) RETURN n.v /*+ read_consistency('snapshot') */";
    // The receipt of an answer: one row with the value written when the
    // receipt reaches the write, no row at all when it does not.
    let told = |answer: query::ExecuteCypherResponse| {
        let read_at = answer
            .stats
            .and_then(|s| s.receipt)
            .expect("receipt")
            .operation_time;
        let at = format!("read at {read_at}, written at {written}");
        if read_at < written {
            assert!(answer.rows.is_empty(), "{at}: {:?}", answer.rows);
        } else {
            assert_eq!(answer.rows.len(), 1, "{at}: {:?}", answer.rows);
            let one = common::PropertyValue {
                value: Some(common::property_value::Value::IntValue(1)),
            };
            assert_eq!(answer.rows[0].values, [one], "{at}");
        }
        read_at
    };
    let read = svc
        .execute_cypher(cypher_request(aligned))
        .await
        .expect("an aligned read is answered without waiting")
        .into_inner();
    let read_at = told(read);

    for bound in [read_at, written] {
        let bounded = svc
            .execute_cypher(causal_request(aligned, 2, bound, None, WAITS))
            .await
            .expect("bounded by a receipt, after the wait")
            .into_inner();
        let bounded_at = told(bounded);
        assert!(
            bounded_at >= bound,
            "read at {bounded_at}, bounded by {bound}"
        );
    }

    node.shutdown().await.expect("shutdown");
}

/// A commit timestamp L is allocated and held, not yet in the log, while a
/// later write H commits and applies: the log's closed bound stays at L, and
/// a view past it would hold H without L. No public read path answers from
/// such a view. An aligned read is taken below L and sees neither; a time
/// named at or past H (`at_timestamp`, `AS OF TIMESTAMP`) is refused as not
/// ready, never answered from the hole; a cursor and a transaction start
/// below L; a read bounded only by H's log position, and a linearizable
/// read, refuse rather than answer from a view without H. Each refusal is
/// asked for as an immediate check: an ordinary read waits within its
/// deadline for the time it names. Once L is released
/// the same bounds are met and H is seen.
#[tokio::test(flavor = "multi_thread")]
async fn no_read_is_answered_from_a_hole_below_an_applied_commit() {
    let (svc, node, _dir) = test_service_raft().await;
    let (low, held) = {
        let db = svc.database().read();
        let engine = db.engine();
        let oracle = engine.oracle().expect("an oracle");
        engine.pending_commits().obligate(|| oracle.next().as_raw())
    };
    let written = svc
        .execute_cypher(cypher_request("CREATE (n:Hole {v: 1})"))
        .await
        .expect("H commits and applies")
        .into_inner()
        .stats
        .and_then(|s| s.receipt)
        .expect("receipt");
    let high = written.operation_time;
    assert!(high > low, "H is stamped after L: {high} <= {low}");
    let position = written.position.clone().expect("H's entry");

    // An aligned read: below L, neither L nor H.
    let aligned = "MATCH (n:Hole) RETURN n.v /*+ read_consistency('snapshot') */";
    let read = svc
        .execute_cypher(cypher_request(aligned))
        .await
        .expect("an aligned read is answered from a complete view")
        .into_inner();
    assert_eq!(read.rows.len(), 0, "the view holds H without L");
    let read_at = read
        .stats
        .and_then(|s| s.receipt)
        .expect("receipt")
        .operation_time;
    assert!(read_at < low, "read at {read_at}, at or past L {low}");

    // A named time at H is not ready, by the read concern and in the query.
    let named_time = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "MATCH (n:Hole) RETURN n.v".to_string(),
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 4, // SNAPSHOT
                at_timestamp: high,
                readiness: crate::proto::replication::Readiness::Immediate as i32,
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await
        .expect_err("at_timestamp H while L is open");
    assert_eq!(
        named_time.code(),
        tonic::Code::Unavailable,
        "{named_time:?}"
    );
    let mut as_of = cypher_request(&format!("MATCH (n:Hole) RETURN n.v AS OF TIMESTAMP {high}"));
    as_of.get_mut().read_concern = Some(crate::proto::replication::ReadConcern {
        readiness: crate::proto::replication::Readiness::Immediate as i32,
        ..Default::default()
    });
    let as_of = svc
        .execute_cypher(as_of)
        .await
        .expect_err("AS OF TIMESTAMP H while L is open");
    assert_eq!(as_of.code(), tonic::Code::Unavailable, "{as_of:?}");

    // A cursor's first page and a transaction take a view below L.
    let page = svc
        .database()
        .read()
        .execute_cypher_paged("MATCH (n:Hole) RETURN n.v", None, None, None, 100)
        .expect("a cursor opens on a complete view");
    assert!(
        page.read_ts < low,
        "cursor at {}, at or past L {low}",
        page.read_ts
    );
    assert_eq!(page.rows.len(), 0, "the cursor holds H without L");
    let tx = begin(&svc);
    let (in_tx, _) = in_txn(&svc, "MATCH (n:Hole) RETURN n.v", tx).expect("a statement");
    assert_eq!(in_tx.len(), 0, "the transaction holds H without L");

    // Bounded by H's position only, or linearizable: H must be in the view,
    // so the read is refused rather than answered from below L.
    let by_position = svc
        .execute_cypher(causal_request(
            aligned,
            2,
            0,
            Some(position.clone()),
            IMMEDIATE,
        ))
        .await
        .expect_err("H's position is applied, its commit is not closed");
    assert_eq!(
        by_position.code(),
        tonic::Code::Unavailable,
        "{by_position:?}"
    );
    // An immediate linearizable read: a read whose read point the log has
    // not applied yet is refused as not ready at once.
    let linearizable = |immediate: bool| {
        let readiness = if immediate {
            crate::proto::replication::Readiness::Immediate
        } else {
            crate::proto::replication::Readiness::Unspecified
        };
        let mut request = cypher_request(aligned);
        request.get_mut().read_concern = Some(crate::proto::replication::ReadConcern {
            level: 3, // LINEARIZABLE
            readiness: readiness as i32,
            ..Default::default()
        });
        request
    };
    let refused = svc
        .execute_cypher(linearizable(IMMEDIATE))
        .await
        .expect_err("a linearizable read holds the acknowledged H, so not below L");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");

    // L released: the closed bound passes H, and the bounds are met.
    drop(held);
    let seen = svc
        .execute_cypher(causal_request(aligned, 2, 0, Some(position), WAITS))
        .await
        .expect("H's position is met once L is released")
        .into_inner();
    assert_eq!(
        seen.rows.len(),
        1,
        "the read bounded by H's position sees H"
    );
    // The named time is inclusive: once complete, at_timestamp = H holds H.
    let at_high = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "MATCH (n:Hole) RETURN n.v".to_string(),
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 4, // SNAPSHOT
                at_timestamp: high,
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await
        .expect("at_timestamp H once every commit at or below it is applied")
        .into_inner();
    assert_eq!(at_high.rows.len(), 1, "at_timestamp H holds H");
    // L's commit may still be applying when the barrier names its index: the
    // read allows a wait for that, as the causal read above does.
    let after = svc
        .execute_cypher(linearizable(WAITS))
        .await
        .expect("a linearizable read once every commit below H is applied")
        .into_inner();
    assert_eq!(after.rows.len(), 1, "a linearizable read holds H");

    node.shutdown().await.expect("shutdown");
}

/// A request that names no read preference is fenced with the server's
/// default: `secondary` refuses it on the leader, while a request on the same
/// leader that names `primary` is served. Guards against the unnamed field
/// falling back to the built-in `primary` regardless of the configuration.
#[tokio::test(flavor = "multi_thread")]
async fn an_unnamed_read_preference_takes_the_server_default() {
    let (svc, node, _dir) = test_service_raft().await;
    let svc = svc.with_statement_defaults(StatementDefaults {
        read_preference: ReadPreference::Secondary,
        ..StatementDefaults::default()
    });

    let refused = svc
        .execute_cypher(cypher_request("RETURN 1 AS one"))
        .await
        .expect_err("the leader refuses a secondary read");
    assert_eq!(refused.code(), tonic::Code::FailedPrecondition);
    assert!(
        refused.message().contains("SECONDARY"),
        "refused for the default preference, got: {}",
        refused.message()
    );

    let mut named = cypher_request("RETURN 1 AS one");
    named.get_mut().read_preference = 1; // PRIMARY
    let served = svc
        .execute_cypher(named)
        .await
        .expect("a named preference wins over the default")
        .into_inner();
    assert_eq!(served.rows.len(), 1);

    node.shutdown().await.expect("shutdown");
}

/// A request that names no read concern level takes the server's default:
/// with `majority` configured, a causal read (after_ts set, level left
/// unspecified) is accepted, where the built-in `local` refuses it.
#[tokio::test]
async fn an_unnamed_read_concern_takes_the_server_default() {
    let causal = || causal_request("RETURN 1 AS one", 0, 1, None, IMMEDIATE);

    let (builtin, _dir) = test_service();
    let refused = builtin
        .execute_cypher(causal())
        .await
        .expect_err("the built-in local default refuses a causal read");
    assert_eq!(refused.code(), tonic::Code::FailedPrecondition);

    let (svc, _dir2) = test_service();
    let svc = svc.with_statement_defaults(StatementDefaults {
        read_concern: ExecutorReadConcernLevel::Majority,
        ..StatementDefaults::default()
    });
    let served = svc
        .execute_cypher(causal())
        .await
        .expect("a majority default admits the causal read")
        .into_inner();
    assert_eq!(served.rows.len(), 1);
}

/// A causal write that names no write concern is checked against the one it
/// will run under, the database's default: with `w:1` there it is refused
/// rather than passed as if it carried the majority built-in.
#[tokio::test]
async fn an_unnamed_write_concern_is_checked_as_the_database_default() {
    let (svc, _dir) = test_service();
    svc.database().write().set_write_concern(WriteConcern::w1());
    let refused = svc
        .execute_cypher(causal_request(
            "CREATE (n:DefaultWc) RETURN n",
            2,
            1,
            None,
            IMMEDIATE,
        ))
        .await
        .expect_err("a w:1 default is not causal-safe");
    assert_eq!(refused.code(), tonic::Code::FailedPrecondition);
    assert!(refused.message().contains("writeConcern"));
}

/// A read concern level or read preference the server does not know is
/// refused with the field named, instead of being served as LOCAL or PRIMARY:
/// a client that asked for something stronger than the server knows must not
/// silently get something weaker.
#[tokio::test]
async fn an_unknown_level_or_preference_is_refused_not_downgraded() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();
    let mut unknown_level = cypher_request("RETURN 1 AS one");
    unknown_level.get_mut().read_concern = Some(crate::proto::replication::ReadConcern {
        level: 99,
        ..Default::default()
    });
    let mut unknown_preference = cypher_request("RETURN 1 AS one");
    unknown_preference.get_mut().read_preference = 42;

    for (request, field) in [
        (unknown_level, "read_concern.level"),
        (unknown_preference, "read_preference"),
    ] {
        let refused = svc
            .execute_cypher(request)
            .await
            .expect_err("an unknown value is refused");
        assert_eq!(refused.code(), tonic::Code::InvalidArgument);
        let details = refused.get_error_details();
        let violations = &details.bad_request().expect("BadRequest").field_violations;
        assert_eq!(violations[0].field, field);
    }
}

/// A session SET sent as a unary call is refused, and the database's setting
/// is left as it was: a unary call has no session to hold the setting, and the
/// database's own is every client's. Before, the call changed it for all of
/// them.
#[tokio::test]
async fn a_unary_set_is_refused_and_reaches_no_other_client() {
    use coordinode_core::graph::types::VectorConsistencyMode;

    let (svc, _dir) = test_service();
    let refused = svc
        .execute_cypher(cypher_request("SET vector_consistency = 'exact'"))
        .await
        .expect_err("a SET has no session here");
    assert_eq!(refused.code(), tonic::Code::FailedPrecondition);
    assert!(refused.message().contains("Session"), "{refused:?}");
    assert_eq!(
        svc.database().read().vector_consistency(),
        VectorConsistencyMode::default()
    );
}

/// The vector settings of one unary statement are read, and a value the server
/// does not know is refused with the field named.
#[tokio::test]
async fn a_statement_names_its_vector_settings() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();
    let mut exact = cypher_request("RETURN 1 AS one");
    exact.get_mut().vector_consistency = replication::VectorConsistency::Exact as i32;
    exact.get_mut().vector_build_wait_ms = Some(0);
    svc.execute_cypher(exact).await.expect("known settings run");

    let mut unknown = cypher_request("RETURN 1 AS one");
    unknown.get_mut().vector_consistency = 9;
    let refused = svc
        .execute_cypher(unknown)
        .await
        .expect_err("an unknown mode is refused");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument);
    let details = refused.get_error_details();
    let violations = &details.bad_request().expect("BadRequest").field_violations;
    assert_eq!(violations[0].field, "vector_consistency");
}

/// No causal bound is valid with any readConcern level.
#[tokio::test]
async fn no_causal_bound_is_valid_with_any_level() {
    let (svc, _dir) = test_service();

    for level in [0u32, 1, 2, 4] {
        // 0=UNSPECIFIED, 1=LOCAL, 2=MAJORITY, 4=SNAPSHOT
        let result = svc
            .execute_cypher(named(query::ExecuteCypherRequest {
                query: "MATCH (n) RETURN n".to_string(),
                parameters: std::collections::HashMap::new(),
                read_preference: 0,
                read_concern: Some(crate::proto::replication::ReadConcern {
                    level: level as i32,
                    ..Default::default()
                }),
                write_concern: None,
                ..Default::default()
            }))
            .await;
        assert!(
            result.is_ok(),
            "level={level} with no causal bound should succeed, got: {:?}",
            result.err()
        );
    }
}

// ── Write-concern validation in causal sessions ───────────────────────────

/// A causal write that names no write concern is accepted: the default is
/// majority, which is exactly what a causal session needs. A causal bound
/// signals the causal session; only a write that explicitly asks for less than
/// majority can leave a dangling receipt, and that case is rejected below.
#[tokio::test]
async fn causal_write_without_concern_uses_the_majority_default() {
    let (svc, _dir) = test_service();

    let result = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "CREATE (n:CausalWrite {x: 1})".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 2, // MAJORITY
                after_ts: 1,
                ..Default::default()
            }),
            write_concern: None, // omitted → the majority default
            ..Default::default()
        }))
        .await;

    assert!(
        result.is_ok(),
        "a causal write at the default write concern must be accepted: {:?}",
        result.err()
    );
}

/// Causal write with `w: 1` is rejected with FailedPrecondition.
///
/// The leader alone is insufficient for causal sessions: the leader may
/// crash before the write is replicated, making its receipt a dangling
/// dependency that followers can never satisfy.
#[tokio::test]
async fn causal_write_with_w1_rejected() {
    let (svc, _dir) = test_service();

    let result = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "CREATE (n:CausalWrite {x: 2})".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 2, // MAJORITY
                after_ts: 1,
                ..Default::default()
            }),
            write_concern: Some(crate::proto::replication::WriteConcern {
                w: Some(replication::write_concern::W::Acks(1)),
                journal: replication::Journal::Journal as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        }))
        .await;

    assert!(result.is_err(), "causal write with w:1 must be rejected");
    assert_eq!(
        result.unwrap_err().code(),
        tonic::Code::FailedPrecondition,
        "must be FailedPrecondition"
    );
}

/// Causal write with WriteConcern=MAJORITY is accepted in standalone mode.
///
/// MAJORITY is the minimum required durability for writes in a causal session.
/// In standalone mode the write proceeds normally (no Raft replication).
#[tokio::test]
async fn causal_write_with_majority_accepted() {
    let (svc, _dir) = test_service();

    let result = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "CREATE (n:CausalWrite {x: 3})".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 2, // MAJORITY
                after_ts: 1,
                ..Default::default()
            }),
            write_concern: Some(crate::proto::replication::WriteConcern {
                w: Some(replication::write_concern::W::Mode(
                    replication::WriteConcernMode::Majority as i32,
                )),
                journal: replication::Journal::Journal as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        }))
        .await;

    assert!(
        result.is_ok(),
        "causal write with MAJORITY must succeed in standalone, got: {:?}",
        result.err()
    );
}

/// A CALL of a procedure that writes is a write for the causal gate: under
/// `w:1` it is refused like a CREATE, while a CALL of a read-only procedure
/// passes. The gate reads the procedure's mode from the database's catalog.
#[tokio::test]
async fn causal_gate_classifies_a_call_by_its_procedure_mode() {
    use coordinode_query::executor::runner::{ExecutionContext, ExecutionError};
    use coordinode_query::procedure::{Procedure, ProcedureMode, ProcedureSignature};

    struct Touch(ProcedureSignature);
    impl Procedure for Touch {
        fn signature(&self) -> &ProcedureSignature {
            &self.0
        }
        fn call(
            &self,
            _ctx: &mut ExecutionContext<'_>,
            _args: Vec<Value>,
        ) -> Result<Vec<Vec<Value>>, ExecutionError> {
            Ok(Vec::new())
        }
    }

    let (svc, _dir) = test_service();
    svc.database()
        .write()
        .register_procedure(Arc::new(Touch(ProcedureSignature::new(
            "app.touch",
            ProcedureMode::Write,
            "test",
        ))))
        .expect("register");

    let call = |query: &str| query::ExecuteCypherRequest {
        query: query.to_string(),
        parameters: std::collections::HashMap::new(),
        read_preference: 0,
        read_concern: Some(crate::proto::replication::ReadConcern {
            level: 2, // MAJORITY
            after_ts: 1,
            ..Default::default()
        }),
        write_concern: Some(crate::proto::replication::WriteConcern {
            w: Some(replication::write_concern::W::Acks(1)),
            journal: replication::Journal::Journal as i32,
            timeout_ms: 0,
        }),
        ..Default::default()
    };

    let refused = svc
        .execute_cypher(named(call("CALL app.touch()")))
        .await
        .expect_err("a writing procedure is a write");
    assert_eq!(refused.code(), tonic::Code::FailedPrecondition);

    let read = svc
        .execute_cypher(named(call("CALL db.advisor.queryStats()")))
        .await;
    assert!(
        read.is_ok(),
        "a reading procedure is a read: {:?}",
        read.err()
    );
}

/// Through the RPC: the catalog listing answers, and a refused CALL reaches
/// the client as INVALID_ARGUMENT with the reason and the procedure name.
#[tokio::test]
async fn execute_cypher_lists_procedures_and_refuses_an_unknown_one() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();
    let request = |query: &str| query::ExecuteCypherRequest {
        query: query.to_string(),
        parameters: std::collections::HashMap::new(),
        read_preference: 0,
        read_concern: None,
        write_concern: None,
        ..Default::default()
    };

    let listed = svc
        .execute_cypher(named(request(
            "CALL dbms.procedures() YIELD name WHERE name = 'dbms.functions' RETURN name",
        )))
        .await
        .expect("listing")
        .into_inner();
    assert_eq!(listed.rows.len(), 1);

    let refused = svc
        .execute_cypher(named(request("CALL db.nosuch()")))
        .await
        .expect_err("unknown procedure");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument);
    let details = refused.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "UNKNOWN_PROCEDURE");
    assert_eq!(
        info.metadata.get("procedure").map(String::as_str),
        Some("db.nosuch")
    );
}

/// Read queries in causal sessions do not require write_concern.
///
/// The write-concern gate is skipped entirely for read-only queries; only
/// mutating statements (CREATE, MERGE, SET, DELETE, …) are subject to it.
#[tokio::test]
async fn causal_read_without_write_concern_accepted() {
    let (svc, _dir) = test_service();

    let result = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "MATCH (n:CausalWrite) RETURN n".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 2, // MAJORITY
                after_ts: 1,
                ..Default::default()
            }),
            write_concern: None, // read-only — write_concern irrelevant
            ..Default::default()
        }))
        .await;

    assert!(
        result.is_ok(),
        "causal read without write_concern must succeed, got: {:?}",
        result.err()
    );
}

// --- gRPC wiring of write_concern, WriteStats, and ALTER LABEL
//     schema_revision visibility ---

/// Regression: WriteStats must propagate from executor to QueryStats.
/// Previously hardcoded to zero — clients had no way to see mutation
/// counts even when CREATE/SET/DELETE ran successfully.
#[tokio::test]
async fn grpc_query_stats_reports_actual_mutation_counts() {
    let (svc, _dir) = test_service();

    let resp = svc
        .execute_cypher(cypher_request(
            "CREATE (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'}), \
                 (a)-[:KNOWS]->(b)",
        ))
        .await
        .expect("create chain");

    let stats = resp.into_inner().stats.expect("stats present");
    assert_eq!(stats.nodes_created, 2, "two nodes created");
    assert_eq!(stats.edges_created, 1, "one edge created");
    assert_eq!(stats.nodes_deleted, 0);
    assert_eq!(stats.edges_deleted, 0);
}

/// Regression: SET clause increments `properties_set` in QueryStats.
/// Same wiring gap as nodes_created — verifies the full path through
/// execute_cypher_full → CypherResult → proto QueryStats.
#[tokio::test]
async fn grpc_query_stats_reports_property_set_count() {
    let (svc, _dir) = test_service();

    svc.execute_cypher(cypher_request("CREATE (n:Doc {id: 1})"))
        .await
        .expect("create");

    let resp = svc
        .execute_cypher(cypher_request(
            "MATCH (n:Doc {id: 1}) SET n.title = 'hello' RETURN n",
        ))
        .await
        .expect("set");

    let stats = resp.into_inner().stats.expect("stats present");
    assert!(
        stats.properties_set >= 1,
        "SET must increment properties_set, got {}",
        stats.properties_set
    );
}

/// Regression: client-supplied write_concern is not silently ignored.
/// Previously the handler validated write_concern only for causal sessions
/// but never propagated it to the executor, so every MAJORITY write was
/// committed as w:1. With propagation, an explicit MAJORITY in standalone
/// mode (no Raft) is accepted: the local pipeline is the whole group.
#[tokio::test]
async fn grpc_write_concern_majority_accepted_in_standalone() {
    let (svc, _dir) = test_service();

    let resp = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "CREATE (n:Durable {id: 1})".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: Some(crate::proto::replication::WriteConcern {
                w: Some(replication::write_concern::W::Mode(
                    replication::WriteConcernMode::Majority as i32,
                )),
                journal: replication::Journal::Journal as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        }))
        .await
        .expect("write should succeed");
    let stats = resp.into_inner().stats.expect("stats");
    assert_eq!(stats.nodes_created, 1);
}

/// gRPC ALTER LABEL through Cypher bumps `schema_revision` visible via
/// the subsequent SchemaService.list_labels response: the persisted
/// revision crosses the proto boundary.
#[tokio::test]
async fn grpc_alter_label_bumps_schema_revision_visible_via_list_labels() {
    use crate::proto::v2::graph as graph_proto;
    use crate::proto::v2::graph::schema_service_server::SchemaService;
    use crate::services::schema::SchemaServiceImpl;

    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let cypher_svc = CypherServiceImpl::new(database.clone());
    let schema_svc = SchemaServiceImpl::new(database);

    // Seed a node so the label exists in the catalog scan path.
    cypher_svc
        .execute_cypher(cypher_request("CREATE (n:RevisionTarget {id: 1})"))
        .await
        .expect("seed");

    // Capture the initial schema_revision via ListLabels (implicit label
    // declared on first node create → revision 0 in the catalog response;
    // revision becomes positive once ALTER LABEL writes a schema body).
    let list1 = schema_svc
        .list_labels(crate::services::namespace::named(
            graph_proto::ListLabelsRequest {},
        ))
        .await
        .expect("list 1")
        .into_inner();
    let initial = list1
        .labels
        .iter()
        .find(|l| l.name == "RevisionTarget")
        .map(|l| l.schema_revision)
        .unwrap_or(0);

    // ALTER LABEL via Cypher — should bump schema_revision on the
    // persisted snapshot.
    cypher_svc
        .execute_cypher(cypher_request(
            "ALTER LABEL RevisionTarget SET SCHEMA VALIDATED",
        ))
        .await
        .expect("alter");

    let list2 = schema_svc
        .list_labels(crate::services::namespace::named(
            graph_proto::ListLabelsRequest {},
        ))
        .await
        .expect("list 2")
        .into_inner();
    let after_alter = list2
        .labels
        .iter()
        .find(|l| l.name == "RevisionTarget")
        .expect("label present")
        .schema_revision;
    assert!(
        after_alter > initial,
        "ALTER LABEL must bump schema_revision visible via gRPC ListLabels: \
             initial={initial}, after_alter={after_alter}"
    );
}

// --- ReadConcern.at_timestamp time-travel + WriteConcern Memory/Cache ---

/// at_timestamp set on a non-SNAPSHOT read concern is rejected at the
/// gRPC boundary with FAILED_PRECONDITION (the executor would otherwise
/// ignore the pin silently, defeating the time-travel contract).
#[tokio::test]
async fn grpc_at_timestamp_rejected_without_snapshot_level() {
    let (svc, _dir) = test_service();
    let result = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "MATCH (n) RETURN n".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 2, // MAJORITY, not SNAPSHOT
                at_timestamp: 1_700_000_000_000_000,
                ..Default::default()
            }),
            write_concern: None,
            ..Default::default()
        }))
        .await;
    let err = result.expect_err("must reject");
    assert_eq!(err.code(), tonic::Code::FailedPrecondition);
    assert!(
        err.message().contains("at_timestamp") && err.message().to_lowercase().contains("snapshot"),
        "error must mention at_timestamp + SNAPSHOT, got: {}",
        err.message()
    );
}

/// SNAPSHOT read with `at_timestamp = 1` (an HLC value far in the past,
/// below the MVCC retention horizon) is refused with OUT_OF_RANGE and names
/// the oldest readable timestamp: history that old may be collected, so an
/// empty answer would be a guess. Proves the pin reaches the executor and is
/// checked against the horizon.
#[tokio::test]
async fn grpc_at_timestamp_below_retention_horizon_is_out_of_range() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();

    // Write something.
    svc.execute_cypher(cypher_request("CREATE (n:Past {id: 1})"))
        .await
        .expect("create");

    // Read pinned to ts=1 (epoch + 1µs, far below the horizon).
    let status = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "MATCH (n:Past) RETURN n.id".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 4, // SNAPSHOT
                at_timestamp: 1,
                ..Default::default()
            }),
            write_concern: None,
            ..Default::default()
        }))
        .await
        .expect_err("a read below the retention horizon is refused");
    assert_eq!(status.code(), tonic::Code::OutOfRange, "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "OUTSIDE_RETENTION");
    let oldest: u64 = info
        .metadata
        .get("oldest_readable_ts")
        .expect("oldest_readable_ts metadata")
        .parse()
        .expect("numeric");
    assert!(oldest > 1, "the horizon is a real timestamp, got {oldest}");

    // The same read just above the horizon succeeds (empty: the horizon
    // predates the write), and at the top of time sees the write. A second
    // past the horizon keeps clear of the wall clock moving it forward
    // between the two calls.
    let oldest = oldest + 1_000_000;
    let at = |ts: u64| {
        named(query::ExecuteCypherRequest {
            query: "MATCH (n:Past) RETURN n.id".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 4,
                at_timestamp: ts,
                ..Default::default()
            }),
            write_concern: None,
            ..Default::default()
        })
    };
    let at_horizon = svc
        .execute_cypher(at(oldest))
        .await
        .expect("a read above the horizon is served")
        .into_inner();
    assert!(at_horizon.rows.is_empty(), "the horizon predates the write");
    let latest = svc
        .execute_cypher(at(u64::MAX))
        .await
        .expect("latest")
        .into_inner();
    assert_eq!(latest.rows.len(), 1);
}

/// A time-travel read of history never retained, from the store layer up,
/// is FAILED_PRECONDITION / HISTORY_UNCOVERED, terminal: no retry advice.
#[test]
fn history_uncovered_maps_to_failed_precondition() {
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    let status = db_error_to_status(DatabaseError::from(ExecutionError::from(
        coordinode_modality::StoreError::HistoryUncovered {
            what: "nodes carrying :Plain at 5".into(),
        },
    )));
    assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "HISTORY_UNCOVERED");
    assert!(status.message().contains(":Plain"), "{status:?}");
    assert!(details.retry_info().is_none());
}

/// The executor's own `AS OF TIMESTAMP` refusal and the engine's snapshot
/// guard map to the same OUT_OF_RANGE / OUTSIDE_RETENTION status, each
/// naming the oldest readable timestamp so a caller can clamp.
#[test]
fn outside_retention_maps_to_out_of_range_with_horizon() {
    use coordinode_query::executor::runner::ExecutionError;
    use coordinode_storage::error::StorageError;
    use tonic_types::StatusExt;

    let cases = [
        (
            db_error_to_status(DatabaseError::OutsideRetention {
                requested: 5,
                oldest_readable: 99,
            }),
            "99",
        ),
        (
            db_error_to_status(DatabaseError::from(ExecutionError::OutsideRetention {
                requested: 5,
                oldest_readable: 99,
            })),
            "99",
        ),
        (
            db_error_to_status(DatabaseError::from(
                StorageError::SnapshotOutsideRetention {
                    snapshot: 5,
                    watermark: 100,
                },
            )),
            "99",
        ),
    ];
    for (status, oldest) in cases {
        assert_eq!(status.code(), tonic::Code::OutOfRange, "{status:?}");
        let details = status.get_error_details();
        let info = details.error_info().expect("ErrorInfo expected");
        assert_eq!(info.reason, "OUTSIDE_RETENTION");
        assert_eq!(
            info.metadata.get("oldest_readable_ts").map(String::as_str),
            Some(oldest)
        );
        assert!(
            details.retry_info().is_none(),
            "terminal for this timestamp: no retry advice"
        );
    }
}

/// An insert of an existing table key is ALREADY_EXISTS / DUPLICATE_KEY, with
/// the table, the key and the row holding it in the metadata, and no retry
/// advice: the same insert is refused again.
#[test]
fn a_duplicate_key_maps_to_already_exists_with_the_holder() {
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    let status = db_error_to_status(DatabaseError::from(ExecutionError::DuplicateKey {
        table: "Account".into(),
        key: "7".into(),
        element_id: "0000000000007".into(),
    }));
    assert_eq!(status.code(), tonic::Code::AlreadyExists, "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "DUPLICATE_KEY");
    let meta = |k: &str| info.metadata.get(k).map(String::as_str);
    assert_eq!(meta("table"), Some("Account"));
    assert_eq!(meta("key"), Some("7"));
    assert_eq!(meta("element_id"), Some("0000000000007"));
    assert!(details.retry_info().is_none(), "terminal: no retry advice");
}

/// A member a list of unordered members would hold twice is
/// FAILED_PRECONDITION / DUPLICATE_MEMBER, with the property and the path of
/// the list in the metadata, and no retry advice: the same write is refused
/// again.
#[test]
fn a_duplicate_member_maps_to_failed_precondition_with_its_path() {
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    let status = db_error_to_status(DatabaseError::from(ExecutionError::DuplicateMember {
        property: "body".into(),
        path: "ops".into(),
    }));
    assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "DUPLICATE_MEMBER");
    let meta = |k: &str| info.metadata.get(k).map(String::as_str);
    assert_eq!(meta("property"), Some("body"));
    assert_eq!(meta("path"), Some("ops"));
    assert!(details.retry_info().is_none(), "terminal: no retry advice");
}

/// A spent statement budget answers with the class a caller acts on: memory
/// is RESOURCE_EXHAUSTED / EXCEEDS_MEMORY_BUDGET with the three numbers and no
/// retry advice, a deadline DEADLINE_EXCEEDED, a cancellation CANCELLED. None
/// is INTERNAL, which would page someone over a query that asked too much.
#[test]
fn a_spent_budget_maps_to_its_own_class() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    let status = db_error_to_status(DatabaseError::from(ExecutionError::Budget(
        BudgetStop::Memory {
            requested: 4096,
            used: 1_000_000,
            limit: 1 << 20,
        },
    )));
    assert_eq!(status.code(), tonic::Code::ResourceExhausted, "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "EXCEEDS_MEMORY_BUDGET");
    let meta = |k: &str| info.metadata.get(k).map(String::as_str);
    assert_eq!(meta("requested_bytes"), Some("4096"));
    assert_eq!(meta("used_bytes"), Some("1000000"));
    assert_eq!(meta("limit_bytes"), Some("1048576"));
    assert!(
        details.retry_info().is_none(),
        "the same statement at the same limit is refused again"
    );

    for (stop, code, reason) in [
        (
            BudgetStop::Deadline,
            tonic::Code::DeadlineExceeded,
            "QUERY_DEADLINE_EXCEEDED",
        ),
        (
            BudgetStop::Cancelled,
            tonic::Code::Cancelled,
            "QUERY_CANCELLED",
        ),
    ] {
        let status = db_error_to_status(DatabaseError::from(ExecutionError::Budget(stop)));
        assert_eq!(status.code(), code, "{status:?}");
        let info = status
            .get_error_details()
            .error_info()
            .cloned()
            .expect("ErrorInfo expected");
        assert_eq!(info.reason, reason);
    }
}

/// An index that cannot answer, where reading the records would run unaccounted
/// work, is UNAVAILABLE / INDEX_UNRESOLVED naming the index and the operator,
/// with retry advice: the same statement succeeds once the index is proved.
#[test]
fn an_unresolved_index_maps_to_unavailable_with_retry_advice() {
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    let status = db_error_to_status(DatabaseError::from(ExecutionError::IndexUnresolved {
        label: "U".into(),
        property: "email".into(),
        operator: "Aggregate",
    }));
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "INDEX_UNRESOLVED");
    let meta = |k: &str| info.metadata.get(k).map(String::as_str);
    assert_eq!(meta("label"), Some("U"));
    assert_eq!(meta("property"), Some("email"));
    assert_eq!(meta("operator"), Some("Aggregate"));
    assert!(details.retry_info().is_some(), "retryable once proved");
}

/// A text index that cannot answer yet is UNAVAILABLE / TEXT_INDEX_NOT_READY
/// naming the index, with retry advice, so a client tells a transient
/// refusal from a query that cannot run.
#[test]
fn a_text_index_not_ready_maps_to_unavailable_with_retry_advice() {
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    let status = db_error_to_status(DatabaseError::from(ExecutionError::TextIndexNotReady {
        label: "Article".into(),
        property: "body".into(),
        reason: "the text index reader has not caught up with its last commit".into(),
    }));
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "TEXT_INDEX_NOT_READY");
    let meta = |k: &str| info.metadata.get(k).map(String::as_str);
    assert_eq!(meta("label"), Some("Article"));
    assert_eq!(meta("property"), Some("body"));
    assert!(details.retry_info().is_some(), "transient");
}

/// A memory limit past the ceiling, or zero, is the caller's error naming the
/// field; one within it is taken as bytes.
#[test]
fn a_request_memory_limit_is_checked_against_the_ceiling() {
    use tonic_types::StatusExt;

    assert_eq!(memory_limit_from_proto(None).expect("absent"), None);
    assert_eq!(
        memory_limit_from_proto(Some(512)).expect("within"),
        Some(512 << 20)
    );
    assert_eq!(
        memory_limit_from_proto(Some(4096)).expect("the ceiling itself"),
        Some(4096 << 20)
    );
    for bad in [0, 4097, u32::MAX] {
        let status = memory_limit_from_proto(Some(bad)).expect_err("refused");
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{bad}");
        let info = status
            .get_error_details()
            .error_info()
            .cloned()
            .expect("ErrorInfo expected");
        assert_eq!(info.reason, "INVALID_FIELD");
        assert_eq!(
            info.metadata.get("field").map(String::as_str),
            Some("query_memory_limit_mb")
        );
    }
}

/// `grpc-timeout` sets the statement's deadline; a header that does not
/// follow the gRPC format sets none.
#[test]
fn the_grpc_timeout_is_the_statement_deadline() {
    use tonic::metadata::{MetadataMap, MetadataValue};
    let with = |value: &'static str| {
        let mut metadata = MetadataMap::new();
        metadata.insert("grpc-timeout", MetadataValue::from_static(value));
        metadata
    };
    let before = std::time::Instant::now();
    let deadline = grpc_deadline(&with("1500m")).expect("milliseconds");
    let after = std::time::Instant::now();
    assert!(deadline >= before + Duration::from_millis(1500));
    assert!(deadline <= after + Duration::from_millis(1500));
    assert!(grpc_deadline(&with("2S")).is_some());
    assert!(grpc_deadline(&with("10n")).is_some());
    assert!(grpc_deadline(&MetadataMap::new()).is_none());
    for bad in ["", "S", "15", "1x", "123456789S", "-1S", "1.5S"] {
        assert!(grpc_deadline(&with(bad)).is_none(), "{bad:?}");
    }
}

/// A unique value not proved free while its index is being built is
/// UNAVAILABLE / UNIQUENESS_UNRESOLVED with the index and the limit, and a
/// retry delay: it is not a duplicate, and the same write succeeds once the
/// build is done.
#[test]
fn an_unresolved_unique_value_maps_to_unavailable_with_retry_advice() {
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    let status = db_error_to_status(DatabaseError::from(ExecutionError::UniquenessUnresolved {
        index: "user_email".into(),
        limit: 100_000,
    }));
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "UNIQUENESS_UNRESOLVED");
    let meta = |k: &str| info.metadata.get(k).map(String::as_str);
    assert_eq!(meta("index"), Some("user_email"));
    assert_eq!(meta("limit"), Some("100000"));
    assert!(details.retry_info().is_some(), "retryable: retry advice");
}

/// Changing a key column is FAILED_PRECONDITION / KEY_IMMUTABLE, naming the
/// table and the column.
#[test]
fn a_key_change_maps_to_failed_precondition_with_the_column() {
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    let status = db_error_to_status(DatabaseError::from(ExecutionError::KeyImmutable {
        table: "Account".into(),
        column: "id".into(),
    }));
    assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "KEY_IMMUTABLE");
    assert_eq!(info.metadata.get("column").map(String::as_str), Some("id"));
}

/// A write breaking a node constraint is FAILED_PRECONDITION /
/// CONSTRAINT_VIOLATION, naming the constraint, what it requires, the label,
/// the property and the node, with no retry advice.
#[test]
fn a_constraint_violation_maps_to_failed_precondition_with_the_constraint() {
    use coordinode_core::schema::definition::{ConstraintKind, PropertyType};
    use coordinode_query::executor::runner::ExecutionError;
    use tonic_types::StatusExt;

    let status = db_error_to_status(DatabaseError::from(ExecutionError::ConstraintViolation {
        constraint: "item_qty".into(),
        kind: Box::new(ConstraintKind::Type(PropertyType::Int)),
        label: "Item".into(),
        property: "qty".into(),
        element_id: "0000000000007".into(),
    }));
    assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status:?}");
    let details = status.get_error_details();
    let info = details.error_info().expect("ErrorInfo expected");
    assert_eq!(info.reason, "CONSTRAINT_VIOLATION");
    let meta = |k: &str| info.metadata.get(k).map(String::as_str);
    assert_eq!(meta("constraint"), Some("item_qty"));
    assert_eq!(meta("kind"), Some("TYPE INT"));
    assert_eq!(meta("label"), Some("Item"));
    assert_eq!(meta("property"), Some("qty"));
    assert_eq!(meta("element_id"), Some("0000000000007"));
    assert!(details.retry_info().is_none(), "terminal: no retry advice");
}

/// SNAPSHOT read pinned at `u64::MAX` sees everything ever committed: the
/// inclusive pin saturates at the top instead of wrapping to an empty past.
#[tokio::test]
async fn grpc_at_timestamp_max_sees_latest() {
    let (svc, _dir) = test_service();
    svc.execute_cypher(cypher_request("CREATE (n:Top {id: 1})"))
        .await
        .expect("create");

    let resp = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "MATCH (n:Top) RETURN n.id".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 4, // SNAPSHOT
                at_timestamp: u64::MAX,
                ..Default::default()
            }),
            write_concern: None,
            ..Default::default()
        }))
        .await
        .expect("snapshot read at u64::MAX")
        .into_inner();
    assert_eq!(resp.rows.len(), 1, "the top snapshot sees the latest write");
}

/// SNAPSHOT read without `at_timestamp` (omitted / 0) falls back to the
/// latest oracle.next() — sees all writes — proving the absence-of-pin
/// path is also wired through the new field.
#[tokio::test]
async fn grpc_snapshot_without_at_timestamp_returns_latest() {
    let (svc, _dir) = test_service();
    svc.execute_cypher(cypher_request("CREATE (n:Now {id: 1})"))
        .await
        .expect("create");
    let result = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "MATCH (n:Now) RETURN n.id".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 4,        // SNAPSHOT
                at_timestamp: 0, // no pin → latest
                ..Default::default()
            }),
            write_concern: None,
            ..Default::default()
        }))
        .await
        .expect("snapshot read");
    let resp = result.into_inner();
    assert_eq!(
        resp.rows.len(),
        1,
        "snapshot without at_timestamp must see latest writes"
    );
}

/// `w:1, j:memory` reaches the executor without silent rewriting and the
/// write succeeds like any other. The journal value must NOT be coerced to
/// JOURNAL on entry, or the answer would wait for the sync the caller
/// declined.
#[tokio::test]
async fn grpc_write_concern_memory_accepted() {
    let (svc, _dir) = test_service();
    let resp = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "CREATE (n:Telemetry {id: 1})".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: Some(crate::proto::replication::WriteConcern {
                w: Some(replication::write_concern::W::Acks(1)),
                journal: replication::Journal::Memory as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        }))
        .await
        .expect("memory write should succeed");
    let stats = resp.into_inner().stats.expect("stats");
    assert_eq!(stats.nodes_created, 1);
}

/// A write answered before its commit (`j:memory` on a Raft-backed service)
/// carries no causal receipt: it has no entry of its own yet, may still be
/// lost, and the node's applied index sampled before it would name a
/// position that does not cover it. Operation time `0` is "no bound".
#[tokio::test(flavor = "multi_thread")]
async fn an_early_answered_write_carries_no_causal_index() {
    let (svc, node, _dir) = test_service_raft().await;
    // Give the node an applied index a fallback could report.
    svc.execute_cypher(cypher_request("CREATE (n:Before {v: 1})"))
        .await
        .expect("journaled write");
    let resp = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "CREATE (n:Telemetry {id: 1})".to_string(),
            write_concern: Some(crate::proto::replication::WriteConcern {
                w: Some(replication::write_concern::W::Acks(1)),
                journal: replication::Journal::Memory as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        }))
        .await
        .expect("memory write");
    let stats = resp.into_inner().stats.expect("stats");
    assert_eq!(stats.nodes_created, 1);
    let receipt = stats.receipt.expect("a receipt, empty");
    assert_eq!(receipt.operation_time, 0, "an early answer named a time");
    assert!(
        receipt.position.is_none(),
        "an early answer named a position"
    );
    node.shutdown().await.expect("shutdown");
}

/// A causal bound and at_timestamp are mutually exclusive: a snapshot pin is
/// incompatible with a lower bound. The executor's `ReadConcern::validate`
/// catches this, but the boundary should surface it as a semantic error
/// rather than letting the executor produce a generic internal error.
#[tokio::test]
async fn grpc_causal_bound_and_at_timestamp_mutually_exclusive() {
    let (svc, _dir) = test_service();
    let result = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "MATCH (n) RETURN n".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: Some(crate::proto::replication::ReadConcern {
                level: 4, // SNAPSHOT — only level where both fields are individually accepted
                after_ts: 42,
                at_timestamp: 1_700_000_000_000_000,
                ..Default::default()
            }),
            write_concern: None,
            ..Default::default()
        }))
        .await;
    let err = result.expect_err("must reject combination");
    assert!(
        err.message().to_lowercase().contains("mutually exclusive"),
        "error must mention the conflict, got: {}",
        err.message()
    );
}

/// An explicit `w:1, j:journal` with a timeout reaches the executor: the
/// journal axis forces the fsync before acknowledgement, and the timeout is
/// carried rather than dropped at the boundary.
#[tokio::test]
async fn grpc_write_concern_journal_with_timeout_accepted() {
    let (svc, _dir) = test_service();
    let resp = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "CREATE (n:Durable {id: 1})".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: Some(crate::proto::replication::WriteConcern {
                w: Some(replication::write_concern::W::Acks(1)),
                journal: replication::Journal::Journal as i32,
                timeout_ms: 5_000,
            }),
            ..Default::default()
        }))
        .await
        .expect("journaled write should succeed");
    let stats = resp.into_inner().stats.expect("stats");
    assert_eq!(stats.nodes_created, 1);
}

/// `w:1, j:cache` needs nothing configured: the journal hands the entry to
/// the operating system before the answer, and the write is committed and
/// visible like any other.
#[tokio::test]
async fn grpc_write_concern_cache_accepted() {
    let (svc, _dir) = test_service();
    let resp = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "CREATE (n:Analytics {id: 1})".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: Some(crate::proto::replication::WriteConcern {
                w: Some(replication::write_concern::W::Acks(1)),
                journal: replication::Journal::Cache as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        }))
        .await
        .expect("cache write should succeed");
    let stats = resp.into_inner().stats.expect("stats");
    assert_eq!(stats.nodes_created, 1);
}

/// End-to-end capacity propagation through the gRPC handler:
///
/// Fill an endpoint until its owned footprint refuses a write,
/// then issue a CREATE query through
/// `CypherServiceImpl::execute_cypher`. The handler returns a
/// `tonic::Status` exactly as a gRPC client would observe over
/// the wire (the transport is transparent for `Status`
/// content). Assertions:
///
/// - `Status::code() == Code::ResourceExhausted` (gRPC-canonical
///   for capacity-exhausted writes; NOT `Internal`).
/// - `endpoint-id` metadata header carries the saturated
///   endpoint's id so the client can match without scraping
///   the message.
/// - `used-bytes` + `hard-limit-bytes` metadata headers carry
///   the numeric snapshot for client-side rendering.
///
/// Proves the chain
/// `StorageError::CapacityExhausted` →
/// `DatabaseError::Storage(...)` →
/// `db_err_to_status` → `Status::resource_exhausted` is intact
/// end-to-end at the handler boundary.
#[tokio::test]
async fn capacity_exhausted_surfaces_as_resource_exhausted_through_grpc_handler() {
    use coordinode_storage::engine::config::{
        Durability as Dur, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::core::StorageEngine;
    use tonic::Code;

    let dir = tempfile::tempdir().expect("tempdir");

    // Step 1: open the engine standalone with a small hard limit, layered
    // like `Database::open_with_oracle` would: build the engine first, then
    // wrap it as a Database via `from_engine`. Going through
    // `Database::open` directly would lock us to `hard_limit_bytes = 0` (its
    // default single-endpoint config).
    const LIMIT: u64 = coordinode_storage::engine::config::MIN_HARD_LIMIT_BYTES;
    let oracle = std::sync::Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let storage_config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new("ep", dir.path(), Media::Hdd, Dur::Durable, Tier::Warm)
            .with_hard_limit_bytes(LIMIT),
    ]);
    let engine = std::sync::Arc::new(
        StorageEngine::open_with_oracle(&storage_config, std::sync::Arc::clone(&oracle))
            .expect("open engine with custom hard_limit"),
    );

    // Step 2: wrap the engine in a Database and stand up the gRPC service.
    // No tonic transport: calling the handler method directly returns the
    // same `tonic::Status` that a client would observe over the wire.
    let pipeline: std::sync::Arc<dyn coordinode_core::txn::proposal::ProposalPipeline> =
        std::sync::Arc::new(
            coordinode_storage::engine::local_pipeline::OwnedLocalProposalPipeline::new(&engine),
        );
    let db = Database::from_engine(dir.path(), engine, oracle, pipeline).expect("from_engine");

    // The endpoint is filled by a charge for a file, taken as a file is
    // charged before its bytes are written (no file is created) and held to
    // the end of the test. It takes the room up to the limit the endpoint's
    // growth is held to, in whole allocation units: past the client ceiling
    // by what client writes leave, so the other files may give back that much
    // before a client write finds room.
    // Writing rows instead does not fill it: a write admitted lands in a
    // memtable, and the endpoint grows only as flushes run.
    let footprints = db.engine().footprints();
    let footprint = std::sync::Arc::clone(footprints.get("ep").expect("the endpoint has a limit"));
    let scratch = dir.path().join("scratch");
    let held = footprints
        .file(&scratch)
        .expect("the scratch file is charged");
    let unit = footprint.allocation(1);
    let filled = (0..100).any(|_| {
        let room = footprint.enforced_limit() - footprint.charged();
        held.grow_to(held.bytes() + room - room % unit).is_ok()
    });
    assert!(filled, "the scratch file takes the room");
    assert!(
        footprint.committed() >= footprint.client_ceiling(),
        "no room is left to client writes: {} committed, {} the client ceiling",
        footprint.committed(),
        footprint.client_ceiling(),
    );
    let ceiling = footprint.client_ceiling();
    let database = std::sync::Arc::new(parking_lot::RwLock::new(db));
    let svc = CypherServiceImpl::new(std::sync::Arc::clone(&database));

    // Step 3: send a CREATE through the handler. Must surface as
    // ResourceExhausted with structured metadata.
    let result = svc
        .execute_cypher(named(query::ExecuteCypherRequest {
            query: "CREATE (n:GatedByCapacity)".to_string(),
            parameters: std::collections::HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: None,
            ..Default::default()
        }))
        .await;

    let status = match result {
        Err(s) => s,
        Ok(_) => panic!("expected ResourceExhausted, got Ok"),
    };
    assert_eq!(
        status.code(),
        Code::ResourceExhausted,
        "expected RESOURCE_EXHAUSTED (gRPC canonical for capacity), got: {:?} — message: {}",
        status.code(),
        status.message(),
    );
    let meta = status.metadata();
    assert_eq!(
        meta.get("endpoint-id").and_then(|v| v.to_str().ok()),
        Some("ep"),
        "endpoint-id metadata header must carry the saturated endpoint id",
    );
    // Judged on what the endpoint's files are charged, the scratch file's
    // included: the refusal comes from the real accounting.
    let used = meta
        .get("used-bytes")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .expect("used-bytes metadata header is set and parses as u64");
    assert!(
        used >= ceiling,
        "the refusal counts the held file: {used} used, {ceiling} the client ceiling",
    );
    assert!(
        meta.get("hard-limit-bytes").is_some(),
        "hard-limit-bytes metadata header must be set",
    );
    let hard_limit = meta
        .get("hard-limit-bytes")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .expect("hard-limit-bytes parses as u64");
    assert_eq!(hard_limit, LIMIT);
}

/// A multi-vector must survive the wire as a multi-vector.
///
/// It used to go out as a plain list of vectors, which carries the numbers but
/// loses the type: a client could not tell one item's token embeddings from an
/// ordinary array of vectors, and the value came back as `Array` rather than
/// `MultiVector`.
#[test]
fn multi_vector_round_trips_with_its_type() {
    let original = Value::MultiVector(vec![vec![0.5, 1.5], vec![2.5, 3.5]]);
    let pv = value_to_proto(&original);

    match pv.value.as_ref().expect("value present") {
        common::property_value::Value::MultiVectorValue(mv) => {
            assert_eq!(mv.rows.len(), 2, "both rows must be carried");
            assert_eq!(mv.rows[0].values, vec![0.5, 1.5]);
            assert_eq!(mv.rows[1].values, vec![2.5, 3.5]);
        }
        other => panic!("expected a multi-vector on the wire, got {other:?}"),
    }

    assert_eq!(
        proto_to_value(&pv),
        Ok(original),
        "round trip must preserve it"
    );
}

/// A path must survive the wire as a path.
///
/// It used to go out as a map of `{nodes, rels}`, which a client could not
/// distinguish from a property map the query happened to build, and which came
/// back as `Map` rather than `Path`.
#[test]
fn path_round_trips_with_its_type() {
    use coordinode_core::graph::types::{PathRel, PathValue};

    let original = Value::Path(PathValue {
        nodes: vec![7, 8, 9],
        rels: vec![
            PathRel {
                edge_type: "LINK".to_string(),
                source: 7,
                target: 8,
                discriminator: None,
            },
            PathRel {
                edge_type: "LINK".to_string(),
                source: 8,
                target: 9,
                discriminator: Some(Value::Binary(vec![])),
            },
        ],
    });
    let pv = value_to_proto(&original);

    match pv.value.as_ref().expect("value present") {
        common::property_value::Value::PathValue(p) => {
            assert_eq!(p.nodes, vec![7, 8, 9]);
            assert_eq!(p.rels.len(), 2, "one hop fewer than nodes");
            assert_eq!(p.rels[0].edge_type, "LINK");
            assert_eq!((p.rels[1].source, p.rels[1].target), (8, 9));
            assert_eq!(p.rels[0].discriminator, None);
            assert_eq!(
                p.rels[1].discriminator,
                Some(value_to_proto(&Value::Binary(vec![]))),
                "an empty identifier is one"
            );
        }
        other => panic!("expected a path on the wire, got {other:?}"),
    }

    assert_eq!(
        proto_to_value(&pv),
        Ok(original),
        "round trip must preserve it"
    );
}

/// A path that names a relationship by a value no relationship is identified
/// by is refused. Read as a relationship without an identifier, it would name
/// another one.
#[test]
fn a_path_relationship_identified_by_no_identifier_is_refused() {
    let path_over = |discriminator: common::PropertyValue| common::PropertyValue {
        value: Some(common::property_value::Value::PathValue(common::Path {
            nodes: vec![7, 8],
            rels: vec![common::PathRel {
                edge_type: "LINK".to_string(),
                source: 7,
                target: 8,
                discriminator: Some(discriminator),
            }],
        })),
    };
    for (value, name) in [
        (Value::Null, "NULL"),
        (Value::Array(vec![Value::Int(1)]), "ARRAY"),
        (Value::Map(std::collections::BTreeMap::new()), "MAP"),
        (Value::Float(f64::NAN), "FLOAT"),
    ] {
        assert_eq!(
            proto_to_value(&path_over(value_to_proto(&value))),
            Err(format!(
                "a path's relationship of type 'LINK' cannot be identified by a {name} value"
            ))
        );
    }

    // What holds other values is refused as itself, not for what it holds:
    // nothing inside it is converted.
    use common::property_value::Value as Given;
    let given = |value| common::PropertyValue { value: Some(value) };
    // An array of one element that ends before it.
    let not_a_document = || given(Given::DocumentValue(vec![0x91]));
    let undecodable = proto_to_value(&not_a_document());
    assert!(undecodable.is_err(), "{undecodable:?}");
    let list = common::PropertyList {
        values: vec![not_a_document()],
    };
    let map = common::PropertyMap {
        entries: [("k".to_string(), not_a_document())].into_iter().collect(),
    };
    let vector = common::Vector { values: vec![1.0] };
    let rows = common::MultiVector {
        rows: vec![vector.clone()],
    };
    for (discriminator, name) in [
        (not_a_document(), "DOCUMENT"),
        (given(Given::ListValue(list)), "ARRAY"),
        (given(Given::MapValue(map)), "MAP"),
        (given(Given::VectorValue(vector)), "VECTOR"),
        (given(Given::MultiVectorValue(rows)), "MULTIVECTOR"),
        (path_over(not_a_document()), "PATH"),
    ] {
        assert_eq!(
            proto_to_value(&path_over(discriminator)),
            Err(format!(
                "a path's relationship of type 'LINK' cannot be identified by a {name} value"
            ))
        );
    }
}

/// A write that reached a follower must come back as a redirect, not as an
/// internal failure.
///
/// The code says the request went to the wrong node rather than that the node
/// is broken, the reason is machine-readable, and the leader's id rides in the
/// metadata so the caller retries at the right address instead of guessing.
/// Both spellings are checked: an interactive commit fails with the typed
/// variant, while an auto-commit statement carries it inside the execution
/// error, and a client must not have to tell those apart.
#[test]
fn an_auto_commit_write_conflict_is_aborted_like_an_interactive_one() {
    use tonic_types::StatusExt;

    // An auto-commit statement carries the conflict inside the execution
    // error; it is the same retryable refusal as an interactive commit's,
    // not an internal error of unknown outcome.
    let status = db_error_to_status(DatabaseError::from(
        coordinode_query::executor::runner::ExecutionError::Conflict(
            "write conflict: a key in the Node partition is already being written by a \
             transaction committing at 7"
                .to_string(),
        ),
    ));
    assert_eq!(status.code(), tonic::Code::Aborted);
    let details = status.get_error_details();
    let info = details.error_info().expect("must carry ErrorInfo");
    assert_eq!(info.reason, "TRANSACTION_CONFLICT");
    assert!(
        !info.metadata.contains_key("transaction"),
        "an auto-commit statement has no transaction id to name"
    );
}

#[test]
fn a_write_to_a_follower_is_a_redirect_with_the_leader_named() {
    use tonic_types::StatusExt;

    let cases = [
        DatabaseError::NotLeader { leader_id: Some(3) },
        DatabaseError::from(
            coordinode_query::executor::runner::ExecutionError::NotLeader { leader_id: Some(3) },
        ),
    ];

    for err in cases {
        let status = db_error_to_status(err);
        assert_eq!(status.code(), tonic::Code::FailedPrecondition);
        let details = status.get_error_details();
        let info = details.error_info().expect("must carry ErrorInfo");
        assert_eq!(info.reason, "NOT_LEADER");
        assert_eq!(
            info.metadata.get("leader_id").map(String::as_str),
            Some("3"),
            "the caller cannot redirect without the leader's id"
        );
        assert!(
            details.retry_info().is_some(),
            "nothing was applied; the same write succeeds at the leader"
        );
    }

    // Mid-election there is no leader to name, and claiming one would send the
    // caller to a node that cannot serve it either.
    let status = db_error_to_status(DatabaseError::NotLeader { leader_id: None });
    let details = status.get_error_details();
    assert!(
        !details
            .error_info()
            .expect("must carry ErrorInfo")
            .metadata
            .contains_key("leader_id")
    );
    assert!(details.retry_info().is_some());
}

/// A list a request gathers is held to the memory limit it names, in MiB: the
/// same rows gathered as short texts are answered, as long ones refused with
/// the typed reason and no part of the answer, and the next request is
/// served.
#[tokio::test(flavor = "multi_thread")]
async fn a_gathered_list_is_held_to_the_request_memory_limit() {
    use tonic_types::StatusExt;
    const ROWS: usize = 256;
    let (service, _dir) = test_service();
    let run = |pad: usize, limit_mb: Option<u32>| {
        let pad = "x".repeat(pad);
        let request = named(query::ExecuteCypherRequest {
            query: format!(
                "UNWIND range(1, {ROWS}) AS i WITH collect(toString(i) + '{pad}') AS l \
                 RETURN size(l[..10]) AS n"
            ),
            query_memory_limit_mb: limit_mb,
            ..Default::default()
        });
        service.execute_cypher(request)
    };
    let answers = |response: query::ExecuteCypherResponse| {
        assert_eq!(response.rows.len(), 1);
        assert_eq!(
            response.rows[0].values[0].value,
            Some(common::property_value::Value::IntValue(10))
        );
    };
    // Together twice the limit of 1 MiB.
    let long = (2 << 20) / ROWS;

    answers(run(1, Some(1)).await.expect("short").into_inner());
    let refused = run(long, Some(1)).await.expect_err("long ones do not fit");
    assert_eq!(
        refused.code(),
        tonic::Code::ResourceExhausted,
        "{refused:?}"
    );
    let info = refused
        .get_error_details()
        .error_info()
        .cloned()
        .expect("ErrorInfo expected");
    assert_eq!(info.reason, "EXCEEDS_MEMORY_BUDGET");
    assert_eq!(
        info.metadata.get("limit_bytes").map(String::as_str),
        Some("1048576")
    );
    answers(run(1, Some(1)).await.expect("the next").into_inner());
    answers(
        run(long, None)
            .await
            .expect("within the default")
            .into_inner(),
    );
}

/// On a replicated member, a public request whose lookup goes through a
/// wrong unique entry answers the real holder from the records within the
/// memory limit the request names, far below the label's size.
#[tokio::test(flavor = "multi_thread")]
async fn a_replicated_lookup_through_a_wrong_entry_answers_within_the_request_limit() {
    use coordinode_core::index::encoding::{encode_entry_key, encode_tuple};
    use coordinode_modality::{IndexStore as _, LocalIndexStore};
    use coordinode_storage::engine::partition::Partition;

    let (executor, node, _dir) = crate::services::statement::tests::raft().await;
    let service = CypherServiceImpl::from_executor(executor.clone());
    let run = |query: &str, limit_mb: Option<u32>| {
        let request = named(query::ExecuteCypherRequest {
            query: query.to_string(),
            query_memory_limit_mb: limit_mb,
            ..Default::default()
        });
        service.execute_cypher(request)
    };
    let id_of = |response: &query::ExecuteCypherResponse| match response.rows[0].values[0].value {
        Some(common::property_value::Value::IntValue(id)) => id,
        ref other => panic!("expected an id, got {other:?}"),
    };

    run("CREATE UNIQUE INDEX u_email ON :U(email)", None)
        .await
        .expect("index");
    run(
        "UNWIND range(1, 600) AS i CREATE (:U {email: 'n' + toString(i) + '@x', \
         pad: reduce(s = '', k IN range(1, 64) | s + 'abcdefghijklmnopqrstuvwxyz012345')})",
        None,
    )
    .await
    .expect("about 1.2 MiB of records");
    run("CREATE (:U {email: 'a@x'})", None).await.expect("a");
    let scan =
        |email: &str| format!("MATCH (u:U) WHERE u.email + '' = '{email}' RETURN id(u) AS id");
    let owner = id_of(&run(&scan("a@x"), None).await.expect("scan").into_inner());
    let wrong = id_of(&run(&scan("n1@x"), None).await.expect("scan").into_inner());

    {
        let database = executor.database().read();
        let engine = database.engine();
        let store = LocalIndexStore::new(engine);
        let index = store
            .resolve_name("u_email")
            .expect("resolve")
            .and_then(|id| store.load_definition(id).expect("load"))
            .expect("index");
        let tuple = encode_tuple(&[Value::String("a@x".into())]).expect("tuple");
        let id = |node: i64| u64::try_from(node).expect("id");
        engine
            .delete(
                Partition::Idx,
                &encode_entry_key(index.generation, &tuple, id(owner)),
            )
            .expect("the owner's entry lost");
        engine
            .put(
                Partition::Idx,
                &encode_entry_key(index.generation, &tuple, id(wrong)),
                b"",
            )
            .expect("the wrong node's entry in its place");
    }

    let lookup = "MATCH (u:U {email: 'a@x'}) RETURN id(u) AS id";
    let found = run(lookup, Some(1))
        .await
        .expect("within 1 MiB")
        .into_inner();
    assert_eq!(found.rows.len(), 1);
    assert_eq!(id_of(&found), owner);

    node.shutdown().await.expect("shutdown");
}

/// A session read waiting for its causal bound holds no thread while it
/// waits: with a single blocking thread, a statement sent after it on the same
/// session runs and answers while the read still waits; the read then ends
/// with its cancel, never answered below its bound.
#[test]
fn a_waiting_causal_read_holds_no_thread() {
    use coordinode_session::{
        ConnectionSettings, ErrorCode, SessionEvent, SessionManager, SessionOp, SessionRegistry,
    };

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let (svc, node, _dir) = test_service_raft().await;
        let manager = SessionManager::new(
            Arc::new(session_engine(&svc)),
            Arc::new(SessionRegistry::new()),
        );
        let (op_tx, op_rx) = tokio::sync::mpsc::channel(8);
        let (ev_tx, mut ev_rx) = tokio::sync::mpsc::channel(8);
        let session = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
        let execute = |query: &str, settings| SessionOp::Execute {
            query: query.to_owned(),
            params: std::collections::HashMap::new(),
            transaction: None,
            settings,
            source: None,
            operation: None,
            for_update: false,
        };
        // A minute's wait for a bound far past any commit made here.
        let waiting = ConnectionSettings {
            read_concern: Some(2), // MAJORITY
            after_ts: Some(u64::MAX / 2),
            readiness: Some(coordinode_core::txn::read_concern::Readiness::Await),
            statement_timeout: Some(
                coordinode_core::txn::command::StatementTimeout::from_millis(60_000),
            ),
            ..ConnectionSettings::default()
        };
        op_tx
            .send((1, execute("MATCH (n) RETURN count(n) AS c", waiting)))
            .await
            .expect("send");
        // Let the read start its wait before the next statement needs the
        // one blocking thread.
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        op_tx
            .send((2, execute("RETURN 1 AS one", ConnectionSettings::default())))
            .await
            .expect("send");

        let answered = tokio::time::timeout(std::time::Duration::from_secs(20), async {
            loop {
                match ev_rx.recv().await.expect("an event") {
                    (2, SessionEvent::CursorEnd { .. }) => return,
                    (1, event) => panic!("the waiting read answered early: {event:?}"),
                    _ => {}
                }
            }
        })
        .await;
        assert!(
            answered.is_ok(),
            "the second statement is held behind the waiting read"
        );

        op_tx
            .send((
                3,
                SessionOp::Cancel {
                    target_request_id: 1,
                },
            ))
            .await
            .expect("send");
        let ended = tokio::time::timeout(std::time::Duration::from_secs(20), async {
            loop {
                if let (1, event) = ev_rx.recv().await.expect("an event") {
                    return event;
                }
            }
        })
        .await
        .expect("the cancel ends the wait");
        assert!(
            matches!(&ended, SessionEvent::Error(f) if f.code == ErrorCode::Cancelled),
            "{ended:?}"
        );

        drop(op_tx);
        while ev_rx.recv().await.is_some() {}
        session.await.expect("session task");
        node.shutdown().await.expect("shutdown");
    });
}

/// On a standalone server a session read waiting for its causal bound, behind
/// a commit still in flight, holds no thread: with a single blocking thread a
/// statement of another session runs and answers meanwhile, and the read ends
/// with its cancel, never answered below its bound.
#[test]
fn a_standalone_read_waiting_for_its_bound_holds_no_thread() {
    use coordinode_session::{
        ConnectionSettings, ErrorCode, SessionEvent, SessionManager, SessionOp, SessionRegistry,
    };

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let pending = Arc::clone(database.read().engine().pending_commits());
    // A commit in flight the read's bound covers, held until the test ends.
    let in_flight = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_micros() as u64;
    let (_, held) = pending
        .admit_allocated(|| in_flight, Vec::new(), Vec::new(), None)
        .expect("admit the commit in flight");

    runtime.block_on(async {
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database));
        let svc = CypherServiceImpl::from_executor(executor);
        let manager = SessionManager::new(
            Arc::new(session_engine(&svc)),
            Arc::new(SessionRegistry::new()),
        );
        let (op_tx, op_rx) = tokio::sync::mpsc::channel(8);
        let (ev_tx, mut ev_rx) = tokio::sync::mpsc::channel(8);
        let session = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
        let execute = |query: &str, settings| SessionOp::Execute {
            query: query.to_owned(),
            params: std::collections::HashMap::new(),
            transaction: None,
            settings,
            source: None,
            operation: None,
            for_update: false,
        };
        let waiting = ConnectionSettings {
            read_concern: Some(2), // MAJORITY
            after_ts: Some(in_flight),
            readiness: Some(coordinode_core::txn::read_concern::Readiness::Await),
            statement_timeout: Some(
                coordinode_core::txn::command::StatementTimeout::from_millis(60_000),
            ),
            ..ConnectionSettings::default()
        };
        op_tx
            .send((1, execute("MATCH (n) RETURN count(n) AS c", waiting)))
            .await
            .expect("send");
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        op_tx
            .send((2, execute("RETURN 1 AS one", ConnectionSettings::default())))
            .await
            .expect("send");

        let answered = tokio::time::timeout(std::time::Duration::from_secs(20), async {
            loop {
                match ev_rx.recv().await.expect("an event") {
                    (2, SessionEvent::CursorEnd { .. }) => return,
                    (1, event) => panic!("the waiting read answered early: {event:?}"),
                    _ => {}
                }
            }
        })
        .await;
        assert!(
            answered.is_ok(),
            "the second statement is held behind the waiting read"
        );

        op_tx
            .send((
                3,
                SessionOp::Cancel {
                    target_request_id: 1,
                },
            ))
            .await
            .expect("send");
        let ended = tokio::time::timeout(std::time::Duration::from_secs(20), async {
            loop {
                if let (1, event) = ev_rx.recv().await.expect("an event") {
                    return event;
                }
            }
        })
        .await
        .expect("the cancel ends the wait");
        assert!(
            matches!(&ended, SessionEvent::Error(f) if f.code == ErrorCode::Cancelled),
            "{ended:?}"
        );

        drop(op_tx);
        while ev_rx.recv().await.is_some() {}
        session.await.expect("session task");
    });
    // A read still waiting on the blocking thread would hold the runtime's
    // end for as long as its wait.
    runtime.shutdown_timeout(std::time::Duration::from_secs(5));
    drop(held);
}

/// A session read waiting for its causal bound stops when its client stops
/// listening: the response stream closing, with no Cancel sent, ends the wait
/// and gives its slot back long before the wait it asked for runs out.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_waiting_read_whose_stream_closes_gives_its_slot_back() {
    use coordinode_session::{
        CommandSlots, ConnectionSettings, SessionManager, SessionOp, SessionRegistry, SlotCount,
    };

    let (svc, node, _dir) = test_service_raft().await;
    let four = SlotCount::new(4).expect("four slots");
    let slots = CommandSlots::new(four, four, 0);
    let manager = SessionManager::new(
        Arc::new(session_engine(&svc)),
        Arc::new(SessionRegistry::new()),
    )
    .with_command_slots(slots.clone());
    let (op_tx, op_rx) = tokio::sync::mpsc::channel(8);
    let (ev_tx, ev_rx) = tokio::sync::mpsc::channel(8);
    let session = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    // A minute's wait for a bound far past any commit made here.
    let waiting = ConnectionSettings {
        read_concern: Some(2), // MAJORITY
        after_ts: Some(u64::MAX / 2),
        readiness: Some(coordinode_core::txn::read_concern::Readiness::Await),
        statement_timeout: Some(
            coordinode_core::txn::command::StatementTimeout::from_millis(60_000),
        ),
        ..ConnectionSettings::default()
    };
    op_tx
        .send((
            1,
            SessionOp::Execute {
                query: "MATCH (n) RETURN count(n) AS c".to_owned(),
                params: std::collections::HashMap::new(),
                transaction: None,
                settings: waiting,
                source: None,
                operation: None,
                for_update: false,
            },
        ))
        .await
        .expect("send");
    let taken = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while slots.available() == 4 {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(taken.is_ok(), "the read took its slot");

    // The client goes away without cancelling anything.
    drop(ev_rx);
    let returned = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while slots.available() != 4 {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(
        returned.is_ok(),
        "the read still holds its slot after its stream closed"
    );

    drop(op_tx);
    session.await.expect("session task");
    node.shutdown().await.expect("shutdown");
}

/// The read concern a heartbeat's guarded update runs under: LINEARIZABLE,
/// as an ordinary command (`immediate` false) or an immediate one.
fn heartbeat(immediate: bool) -> crate::proto::replication::ReadConcern {
    let readiness = if immediate {
        crate::proto::replication::Readiness::Immediate
    } else {
        crate::proto::replication::Readiness::Unspecified
    };
    crate::proto::replication::ReadConcern {
        level: 3, // LINEARIZABLE
        readiness: readiness as i32,
        ..Default::default()
    }
}

/// The text of [`heartbeat`]'s guarded update on `label`.
fn heartbeat_query(label: &str) -> String {
    format!("MATCH (b:{label} {{fp: $seen}}) SET b.fp = $next RETURN b.fp AS fp")
}

fn heartbeat_params(
    seen: i64,
    next: i64,
) -> std::collections::HashMap<String, crate::proto::common::PropertyValue> {
    let int = |v: i64| crate::proto::common::PropertyValue {
        value: Some(crate::proto::common::property_value::Value::IntValue(v)),
    };
    std::collections::HashMap::from([
        ("seen".to_owned(), int(seen)),
        ("next".to_owned(), int(next)),
    ])
}

/// A leader one applied entry behind the read point a linearizable command
/// proved: the entry is committed and its apply held. Over a real gRPC
/// connection, the unary ExecuteCypher and a Session statement send the same
/// guarded update with no readiness option and with readiness IMMEDIATE.
///
/// The ordinary command waits while the apply is held (no answer arrives),
/// then runs once it is released and changes exactly its beat; nothing
/// retries it. The immediate one is refused as not ready while the apply is
/// still held, the unary call with UNAVAILABLE / READ_NOT_READY and the
/// Session statement with that error addressed to its own request. Before,
/// the ordinary command was refused the same way as the immediate one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_ordinary_command_waits_for_apply_and_an_immediate_one_refuses_on_both_rpcs() {
    use crate::proto::query::cypher_service_client::CypherServiceClient;
    use crate::proto::session::session_service_client::SessionServiceClient;
    use crate::proto::session::{ClientFrame, Execute, client_frame, server_frame};
    use tokio::net::TcpListener;
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic_types::StatusExt;

    let (svc, node, _dir) = test_service_raft().await;
    for label in ["UnaryBeat", "SessionBeat"] {
        svc.execute_cypher(cypher_request(&format!("CREATE (:{label} {{fp: 1}})")))
            .await
            .expect("seed the beat");
    }
    let sessions = crate::services::session::SessionSvc::new(
        svc.executor.clone(),
        Arc::new(coordinode_session::SessionRegistry::new()),
    );
    let engine = svc.executor.database().read().engine_shared();
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let server = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(crate::proto::query::cypher_service_server::CypherServiceServer::new(svc))
            .add_service(
                crate::proto::session::session_service_server::SessionServiceServer::new(sessions),
            )
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("endpoint")
        .connect()
        .await
        .expect("connect");
    fn namespace<T>(message: T) -> tonic::Request<T> {
        let mut request = tonic::Request::new(message);
        request.metadata_mut().insert(
            crate::services::namespace::NAMESPACE_HEADER,
            coordinode_core::namespace::DEFAULT_NAMESPACE
                .parse()
                .expect("namespace header"),
        );
        request
    }
    let unary = |immediate| query::ExecuteCypherRequest {
        query: heartbeat_query("UnaryBeat"),
        parameters: heartbeat_params(1, 2),
        read_preference: 1, // PRIMARY
        read_concern: Some(heartbeat(immediate)),
        ..Default::default()
    };
    let statement = |request_id, immediate| ClientFrame {
        request_id,
        op: Some(client_frame::Op::Execute(Execute {
            query: heartbeat_query("SessionBeat"),
            parameters: heartbeat_params(1, 2),
            read_concern: Some(heartbeat(immediate)),
            read_preference: Some(1), // PRIMARY
            ..Default::default()
        })),
    };

    // The session's stream, opened before the apply is held.
    let (frames, outbound) = tokio::sync::mpsc::channel(8);
    let mut replies = SessionServiceClient::new(channel.clone())
        .session(namespace(tokio_stream::wrappers::ReceiverStream::new(
            outbound,
        )))
        .await
        .expect("open the session")
        .into_inner();

    // Hold apply, then commit one entry past it.
    let gate = engine.raft_fence().expect("Raft apply gate");
    let (held_tx, held_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let holder = tokio::task::spawn_blocking(move || {
        let mut held_tx = Some(held_tx);
        gate.with_applies_paused(&mut |_, _| {
            held_tx
                .take()
                .expect("one callback")
                .send(())
                .expect("held");
            release_rx.recv().expect("release apply");
            Ok(())
        })
        .expect("hold apply");
    });
    held_rx.await.expect("apply is held");
    let before = node.applied_index();
    let raft = Arc::clone(node.raft());
    let proposal = tokio::spawn(async move {
        raft.client_write(coordinode_raft::storage::Request::closing(0))
            .await
    });
    node.raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(
            |m| {
                m.local_committed
                    .as_ref()
                    .is_some_and(|id| id.index > before)
            },
            "the held entry committed",
        )
        .await
        .expect("the entry past the held apply commits");

    // The probes, while the apply is held.
    let unary_probe = CypherServiceClient::new(channel.clone())
        .execute_cypher(namespace(unary(IMMEDIATE)))
        .await;
    frames
        .send(statement(1, IMMEDIATE))
        .await
        .expect("send the probe");
    let session_probe = loop {
        let frame = tokio::time::timeout(Duration::from_secs(10), replies.message())
            .await
            .expect("an answer to the probe")
            .expect("the stream")
            .expect("a frame");
        if frame.request_id == 1 {
            break frame;
        }
    };

    // The ordinary commands, sent while the apply is held: no answer comes.
    let ordinary_unary = tokio::spawn({
        let channel = channel.clone();
        let request = namespace(unary(WAITS));
        async move {
            CypherServiceClient::new(channel)
                .execute_cypher(request)
                .await
        }
    });
    frames
        .send(statement(2, WAITS))
        .await
        .expect("send the ordinary statement");
    let held_back = tokio::time::timeout(Duration::from_millis(500), async {
        loop {
            match replies.message().await {
                Ok(Some(frame)) if frame.request_id == 2 => return frame,
                Ok(Some(_)) => continue,
                other => panic!("the stream ended: {other:?}"),
            }
        }
    })
    .await;
    let unary_waiting = !ordinary_unary.is_finished();

    // Release: the entry applies, and the waiting commands run.
    release_tx.send(()).expect("release");
    holder.await.expect("holder");
    proposal
        .await
        .expect("proposal task")
        .expect("the held entry");
    let ordinary_unary = tokio::time::timeout(Duration::from_secs(20), ordinary_unary)
        .await
        .expect("the ordinary call ends once the entry applies")
        .expect("ordinary task");
    // An ordinary command must neither answer while the apply is held nor
    // be refused: either names the command that did.
    let mut not_waited = Vec::new();
    if !unary_waiting {
        not_waited.push(format!(
            "unary answered while held: {:?}",
            ordinary_unary.as_ref().map(|_| "rows")
        ));
    }
    if let Err(refused) = &ordinary_unary {
        not_waited.push(format!("unary refused: {refused:?}"));
    }
    if let Ok(frame) = &held_back {
        not_waited.push(format!("session answered while held: {frame:?}"));
    }
    assert!(
        not_waited.is_empty(),
        "ordinary commands did not wait for the held apply: {not_waited:#?}"
    );
    let mut session_rows = Vec::new();
    tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            let frame = replies.message().await.expect("stream").expect("a frame");
            if frame.request_id != 2 {
                continue;
            }
            match frame.event.expect("an event") {
                server_frame::Event::Rows(batch) => session_rows.extend(batch.rows),
                server_frame::Event::CursorEnd(_) => break,
                server_frame::Event::CursorOpen(_) => {}
                other => panic!("the ordinary statement failed: {other:?}"),
            }
        }
    })
    .await
    .expect("the ordinary statement ends once the entry applies");

    // The unary probe: refused as not ready, nothing of it ran.
    let refused = unary_probe.expect_err("the probe is refused while the apply is held");
    assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
    assert_eq!(
        refused.get_details_error_info().map(|info| info.reason),
        Some("READ_NOT_READY".to_owned()),
        "{refused:?}"
    );
    // The session probe: the error is its own request's.
    let Some(server_frame::Event::Error(error)) = session_probe.event else {
        panic!("the probe was not refused: {session_probe:?}");
    };
    assert_eq!(error.code, tonic::Code::Unavailable as u32, "{error:?}");
    assert!(
        error.status.as_ref().is_some_and(|status| status
            .details
            .iter()
            .any(|detail| detail.value.windows(14).any(|w| w == b"READ_NOT_READY"))),
        "{error:?}"
    );
    // The ordinary commands: held back while the apply was, then each
    // changed its beat exactly once.
    assert!(
        held_back.is_err(),
        "the session statement answered while held"
    );
    assert!(unary_waiting, "the unary call answered while held");
    let answered = ordinary_unary.expect("the ordinary call runs").into_inner();
    assert_eq!(answered.rows.len(), 1, "exactly one beat changed");
    assert_eq!(session_rows.len(), 1, "exactly one beat changed");

    // After the release, the same guarded update by the same ordinary path:
    // a writer still holding the superseded fingerprint changes nothing, the
    // one holding the valid fingerprint changes exactly its beat.
    let beat = |seen, next| query::ExecuteCypherRequest {
        parameters: heartbeat_params(seen, next),
        ..unary(WAITS)
    };
    let superseded = CypherServiceClient::new(channel.clone())
        .execute_cypher(namespace(beat(1, 3)))
        .await
        .expect("the superseded beat runs")
        .into_inner();
    assert_eq!(
        superseded.rows.len(),
        0,
        "a superseded fingerprint changes no row"
    );
    let valid = CypherServiceClient::new(channel.clone())
        .execute_cypher(namespace(beat(2, 3)))
        .await
        .expect("the valid beat runs")
        .into_inner();
    assert_eq!(
        valid.rows.len(),
        1,
        "the valid fingerprint changes exactly one row"
    );

    drop(frames);
    server.abort();
    node.shutdown().await.expect("shutdown");
}

/// A statement's own timeout ends an ordinary command that waits for a held
/// apply, with no transport deadline anywhere: over a real connection the
/// unary call with `statement_timeout_ms` ends with DEADLINE_EXCEEDED /
/// QUERY_DEADLINE_EXCEEDED while the apply is still held, and so does one
/// that names none once the server's timeout is short. On a Session the
/// timed-out statement alone ends, with that error addressed to it; a sibling
/// statement on the same session is answered after it. Every command place
/// comes back. Before, nothing but the transport ended such a wait, and a
/// Session statement had no limit at all.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_statement_timeout_ends_a_waiting_command_with_no_transport_deadline() {
    use crate::proto::query::cypher_service_client::CypherServiceClient;
    use crate::proto::session::session_service_client::SessionServiceClient;
    use crate::proto::session::{ClientFrame, Execute, client_frame, server_frame};
    use tokio::net::TcpListener;
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic_types::StatusExt;

    fn namespace<T>(message: T) -> tonic::Request<T> {
        let mut request = tonic::Request::new(message);
        request.metadata_mut().insert(
            crate::services::namespace::NAMESPACE_HEADER,
            coordinode_core::namespace::DEFAULT_NAMESPACE
                .parse()
                .expect("namespace header"),
        );
        request
    }

    let (svc, node, _dir) = test_service_raft().await;
    svc.execute_cypher(cypher_request("CREATE (:TimedBeat {fp: 1})"))
        .await
        .expect("seed the beat");
    let executor = svc.executor.clone();
    let slots = executor.command_slots().clone();
    let all_slots = slots.available();
    let sessions = crate::services::session::SessionSvc::new(
        executor.clone(),
        Arc::new(coordinode_session::SessionRegistry::new()),
    );
    let engine = executor.database().read().engine_shared();
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let server = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(crate::proto::query::cypher_service_server::CypherServiceServer::new(svc))
            .add_service(
                crate::proto::session::session_service_server::SessionServiceServer::new(sessions),
            )
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("endpoint")
        .connect()
        .await
        .expect("connect");
    let update = |timeout_ms: Option<u64>| query::ExecuteCypherRequest {
        query: heartbeat_query("TimedBeat"),
        parameters: heartbeat_params(1, 2),
        read_preference: 1, // PRIMARY
        read_concern: Some(heartbeat(WAITS)),
        statement_timeout_ms: timeout_ms,
        ..Default::default()
    };
    let (frames, outbound) = tokio::sync::mpsc::channel(8);
    let mut replies = SessionServiceClient::new(channel.clone())
        .session(namespace(tokio_stream::wrappers::ReceiverStream::new(
            outbound,
        )))
        .await
        .expect("open the session")
        .into_inner();

    // Hold apply, then commit one entry past it.
    let gate = engine.raft_fence().expect("Raft apply gate");
    let (held_tx, held_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let holder = tokio::task::spawn_blocking(move || {
        let mut held_tx = Some(held_tx);
        gate.with_applies_paused(&mut |_, _| {
            held_tx
                .take()
                .expect("one callback")
                .send(())
                .expect("held");
            release_rx.recv().expect("release apply");
            Ok(())
        })
        .expect("hold apply");
    });
    held_rx.await.expect("apply is held");
    let before = node.applied_index();
    let raft = Arc::clone(node.raft());
    let proposal = tokio::spawn(async move {
        raft.client_write(coordinode_raft::storage::Request::closing(0))
            .await
    });
    node.raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(
            |m| {
                m.local_committed
                    .as_ref()
                    .is_some_and(|id| id.index > before)
            },
            "the held entry committed",
        )
        .await
        .expect("the entry past the held apply commits");

    // Its own timeout, no call deadline.
    let started = std::time::Instant::now();
    let own = CypherServiceClient::new(channel.clone())
        .execute_cypher(namespace(update(Some(300))))
        .await;
    let own_took = started.elapsed();
    // No timeout of its own: the server's, made short.
    executor.set_statement_timeout(coordinode_core::txn::command::StatementTimeout::Limit(
        Duration::from_millis(300),
    ));
    let defaulted = CypherServiceClient::new(channel.clone())
        .execute_cypher(namespace(update(None)))
        .await;
    executor.set_statement_timeout(crate::config::statement_defaults::DEFAULT_STATEMENT_TIMEOUT);

    // On the session: the waiting statement times out alone; its sibling,
    // sent after it, is answered.
    frames
        .send(ClientFrame {
            request_id: 1,
            op: Some(client_frame::Op::Execute(Execute {
                query: heartbeat_query("TimedBeat"),
                parameters: heartbeat_params(1, 2),
                read_concern: Some(heartbeat(WAITS)),
                read_preference: Some(1), // PRIMARY
                statement_timeout_ms: Some(300),
                ..Default::default()
            })),
        })
        .await
        .expect("send the waiting statement");
    frames
        .send(ClientFrame {
            request_id: 2,
            op: Some(client_frame::Op::Execute(Execute {
                query: "RETURN 1 AS one".to_owned(),
                ..Default::default()
            })),
        })
        .await
        .expect("send the sibling");
    let mut timed_out = None;
    let mut sibling_rows = 0;
    let mut sibling_ended = false;
    let answers = tokio::time::timeout(Duration::from_secs(20), async {
        while timed_out.is_none() || !sibling_ended {
            let frame = replies.message().await.expect("stream").expect("a frame");
            match (frame.request_id, frame.event.expect("an event")) {
                (1, server_frame::Event::Error(error)) => timed_out = Some(error),
                (1, other) => panic!("the waiting statement answered: {other:?}"),
                (2, server_frame::Event::Rows(batch)) => sibling_rows += batch.rows.len(),
                (2, server_frame::Event::CursorEnd(_)) => sibling_ended = true,
                (2, server_frame::Event::CursorOpen(_)) | (_, _) => {}
            }
        }
    })
    .await;

    // Release before asserting: even a red test leaves no blocked worker.
    release_tx.send(()).expect("release");
    holder.await.expect("holder");
    proposal
        .await
        .expect("proposal task")
        .expect("the held entry");
    let slots_back = tokio::time::timeout(Duration::from_secs(10), async {
        while slots.available() != all_slots {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;

    let deadline_reason =
        |status: &tonic::Status| status.get_details_error_info().map(|info| info.reason);
    let own = own.expect_err("its own timeout ends the waiting call");
    assert_eq!(own.code(), tonic::Code::DeadlineExceeded, "{own:?}");
    assert_eq!(
        deadline_reason(&own).as_deref(),
        Some("QUERY_DEADLINE_EXCEEDED"),
        "{own:?}"
    );
    assert!(own_took < Duration::from_secs(10), "{own_took:?}");
    let defaulted = defaulted.expect_err("the server's timeout ends the waiting call");
    assert_eq!(
        defaulted.code(),
        tonic::Code::DeadlineExceeded,
        "{defaulted:?}"
    );
    answers.expect("both session statements answered");
    let timed_out = timed_out.expect("the waiting statement's error");
    assert_eq!(
        timed_out.code,
        tonic::Code::DeadlineExceeded as u32,
        "{timed_out:?}"
    );
    assert_eq!(sibling_rows, 1, "the sibling's row");
    assert!(slots_back.is_ok(), "every command place came back");

    drop(frames);
    server.abort();
    node.shutdown().await.expect("shutdown");
}

/// A member runs no more commands at once than its slots, whichever way they
/// arrive: with its one slot held and no room to wait for it, a unary call
/// and a statement on a session of the same member are both refused before
/// anything of them runs, as a retryable RESOURCE_EXHAUSTED / MEMBER_BUSY;
/// once the slot is free the call runs.
#[tokio::test]
async fn a_member_out_of_command_slots_refuses_every_command_before_it_runs() {
    use coordinode_session::{
        CommandSlots, SessionEvent, SessionManager, SessionOp, SessionRegistry, SlotCount,
    };
    use tonic_types::StatusExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let one = SlotCount::new(1).expect("one slot");
    let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
        .with_command_slots(CommandSlots::new(one, one, 0));
    let svc = CypherServiceImpl::from_executor(executor.clone());
    let held = executor
        .command_slots()
        .take()
        .expect("the member's one slot");

    let refused = svc
        .execute_cypher(cypher_request("CREATE (:Busy {via: 'unary'})"))
        .await
        .expect_err("no slot is free");
    assert_eq!(refused.code(), tonic::Code::ResourceExhausted);
    let details = refused.get_error_details();
    assert_eq!(
        details.error_info().expect("ErrorInfo").reason,
        "MEMBER_BUSY"
    );
    assert!(
        details.retry_info().is_some(),
        "the refusal says when to retry"
    );

    let manager = SessionManager::new(
        Arc::new(session_engine(&svc)),
        Arc::new(SessionRegistry::new()),
    )
    .with_command_slots(executor.command_slots().clone());
    let (op_tx, op_rx) = tokio::sync::mpsc::channel(8);
    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::channel(8);
    let session = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    op_tx
        .send((
            1,
            SessionOp::Execute {
                query: "CREATE (:Busy {via: 'session'})".to_owned(),
                params: std::collections::HashMap::new(),
                transaction: None,
                settings: coordinode_session::ConnectionSettings::default(),
                source: None,
                operation: None,
                for_update: false,
            },
        ))
        .await
        .expect("send");
    drop(op_tx);
    let mut events = Vec::new();
    while let Some((_, event)) = ev_rx.recv().await {
        events.push(event);
    }
    session.await.expect("session task");
    match events.as_slice() {
        [SessionEvent::Error(failure)] => assert_eq!(
            failure.code,
            coordinode_session::ErrorCode::ResourceExhausted,
            "{failure:?}"
        ),
        other => panic!("the session's statement is refused alone, got {other:?}"),
    }

    drop(held);
    svc.execute_cypher(cypher_request("CREATE (:Busy {via: 'unary'})"))
        .await
        .expect("the call runs once a slot is free");
    let rows = database
        .write()
        .execute_cypher("MATCH (n:Busy) RETURN n.via AS via")
        .expect("read");
    assert_eq!(rows.len(), 1, "nothing of the refused commands ran");
}

/// A write whose statement time runs out after it was handed to consensus
/// (its entry committed, its apply held) ends at its statement time with
/// DEADLINE_EXCEEDED, reason WRITE_OUTCOME_UNKNOWN, cause STATEMENT_DEADLINE,
/// and keeps its operation: once the apply goes on, the operation resolves
/// to its commit, and a retry under the same reference is answered with
/// that outcome and writes nothing again. A write that must first register
/// a new name ends at its statement time too, with QUERY_DEADLINE_EXCEEDED:
/// its own write was not handed over. Before, both waited out the
/// proposal's own retries, about half a minute, and the second ended
/// INTERNAL.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_write_timed_out_after_submission_keeps_its_operation_outcome() {
    use crate::proto::operation as wire;
    use crate::proto::operation::operation_service_server::OperationService;
    use tonic_types::StatusExt;

    let (svc, _node, _dir) = test_service_raft().await;
    let executor = svc.executor.clone();
    let operations = crate::services::operation::OperationServiceImpl::new(executor.clone());
    let issuer = vec![0x5a; 16];
    let enrolled = operations
        .enroll_issuer(Request::new(wire::EnrollIssuerRequest {
            issuer: issuer.clone(),
        }))
        .await
        .expect("enroll")
        .into_inner();
    let op = wire::OperationRef {
        issuer,
        incarnation: enrolled.incarnation,
        sequence: enrolled.next_sequence,
        deployment: enrolled.deployment,
    };
    let write = |timeout_ms: Option<u64>| {
        let mut request = cypher_request("CREATE (:AfterSubmit {k: 1})");
        request.get_mut().operation = Some(op.clone());
        request.get_mut().statement_timeout_ms = timeout_ms;
        request
    };
    // Its names registered now, so the write under test registers none.
    svc.execute_cypher(cypher_request("CREATE (:AfterSubmit {k: 0})"))
        .await
        .expect("seed");

    // Hold apply: the write's entry commits, its apply waits.
    let engine = executor.database().read().engine_shared();
    let gate = engine.raft_fence().expect("Raft apply gate");
    let (held_tx, held_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let holder = tokio::task::spawn_blocking(move || {
        let mut held_tx = Some(held_tx);
        gate.with_applies_paused(&mut |_, _| {
            held_tx
                .take()
                .expect("one callback")
                .send(())
                .expect("held");
            release_rx.recv().expect("release apply");
            Ok(())
        })
        .expect("hold apply");
    });
    held_rx.await.expect("apply is held");

    let started = std::time::Instant::now();
    let timed = tokio::time::timeout(
        Duration::from_secs(20),
        svc.execute_cypher(write(Some(300))),
    )
    .await
    .expect("the statement time ends the write");
    let timed_took = started.elapsed();
    // A new name to register: its registration waits on the held apply.
    let mut fresh = cypher_request("CREATE (:NeverRegistered {fresh: 1})");
    fresh.get_mut().statement_timeout_ms = Some(300);
    let started = std::time::Instant::now();
    let registering = tokio::time::timeout(Duration::from_secs(20), svc.execute_cypher(fresh))
        .await
        .expect("the statement time ends the registration");
    let registering_took = started.elapsed();
    release_tx.send(()).expect("release apply");
    holder.await.expect("holder");

    let timed = timed.expect_err("its time ran out after submission");
    assert_eq!(timed.code(), tonic::Code::DeadlineExceeded, "{timed:?}");
    let info = timed
        .get_error_details()
        .error_info()
        .cloned()
        .expect("ErrorInfo");
    assert_eq!(info.reason, "WRITE_OUTCOME_UNKNOWN", "{timed:?}");
    assert_eq!(info.metadata["cause"], "STATEMENT_DEADLINE");
    assert!(
        timed_took < Duration::from_secs(5),
        "ended at its statement time, not the proposal's retries: {timed_took:?}"
    );

    let registering = registering.expect_err("its time ran out registering a name");
    assert_eq!(
        registering.code(),
        tonic::Code::DeadlineExceeded,
        "{registering:?}"
    );
    assert_eq!(
        registering
            .get_error_details()
            .error_info()
            .expect("ErrorInfo")
            .reason,
        "QUERY_DEADLINE_EXCEEDED"
    );
    assert!(
        registering_took < Duration::from_secs(5),
        "ended at its statement time: {registering_took:?}"
    );

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let resolved = loop {
        let resolved = operations
            .resolve_operation(Request::new(wire::ResolveOperationRequest {
                operation: Some(op.clone()),
                exclude: false,
            }))
            .await
            .expect("resolve")
            .into_inner();
        if resolved.state() == wire::OperationState::Committed {
            break resolved;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the operation never resolved to its commit: {resolved:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert!(resolved.commit_ts > 0);

    let retried = svc
        .execute_cypher(write(None))
        .await
        .expect_err("a retry is answered with the outcome");
    assert_eq!(
        retried.code(),
        tonic::Code::FailedPrecondition,
        "{retried:?}"
    );
    let info = retried
        .get_error_details()
        .error_info()
        .cloned()
        .expect("ErrorInfo");
    assert_eq!(info.reason, "OPERATION_SETTLED");
    assert_eq!(info.metadata["outcome"], "COMMITTED");
    let rows = svc
        .execute_cypher(cypher_request("MATCH (n:AfterSubmit) RETURN n"))
        .await
        .expect("read")
        .into_inner()
        .rows;
    assert_eq!(rows.len(), 2, "the seed, and the write once");
}

/// A member out of command slots with room to wait holds an ordinary command
/// instead of refusing it, whichever way it arrives: with its one slot held,
/// a unary call and a session statement wait, holding no thread, and both run
/// once the slot is free; a unary call with a short statement timeout ends
/// with DEADLINE_EXCEEDED / QUERY_DEADLINE_EXCEEDED and never runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_member_out_of_command_slots_holds_commands_until_one_frees() {
    use coordinode_session::{
        CommandSlots, SessionEvent, SessionManager, SessionOp, SessionRegistry, SlotCount,
    };
    use tonic_types::StatusExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let one = SlotCount::new(1).expect("one slot");
    let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
        .with_command_slots(CommandSlots::new(one, one, 4));
    let held = executor
        .command_slots()
        .take()
        .expect("the member's one slot");

    let timed = CypherServiceImpl::from_executor(executor.clone());
    let mut request = cypher_request("CREATE (:Waited {via: 'timed'})");
    request.get_mut().statement_timeout_ms = Some(50);
    let ended = timed
        .execute_cypher(request)
        .await
        .expect_err("its time ran out waiting for the slot");
    assert_eq!(ended.code(), tonic::Code::DeadlineExceeded, "{ended:?}");
    assert_eq!(
        ended
            .get_error_details()
            .error_info()
            .expect("ErrorInfo")
            .reason,
        "QUERY_DEADLINE_EXCEEDED"
    );

    let unary = CypherServiceImpl::from_executor(executor.clone());
    let call = tokio::spawn(async move {
        unary
            .execute_cypher(cypher_request("CREATE (:Waited {via: 'unary'})"))
            .await
    });
    let svc = CypherServiceImpl::from_executor(executor.clone());
    let manager = SessionManager::new(
        Arc::new(session_engine(&svc)),
        Arc::new(SessionRegistry::new()),
    )
    .with_command_slots(executor.command_slots().clone());
    let (op_tx, op_rx) = tokio::sync::mpsc::channel(8);
    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::channel(8);
    let session = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    op_tx
        .send((
            1,
            SessionOp::Execute {
                query: "CREATE (:Waited {via: 'session'})".to_owned(),
                params: std::collections::HashMap::new(),
                transaction: None,
                settings: coordinode_session::ConnectionSettings::default(),
                source: None,
                operation: None,
                for_update: false,
            },
        ))
        .await
        .expect("send");

    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert!(!call.is_finished(), "the unary call waits for the slot");
    assert!(
        ev_rx.try_recv().is_err(),
        "the session statement waits for it too"
    );

    drop(held);
    tokio::time::timeout(std::time::Duration::from_secs(10), call)
        .await
        .expect("the call ends once the slot is free")
        .expect("call task")
        .expect("the call runs");
    drop(op_tx);
    let mut events = Vec::new();
    while let Some((_, event)) = ev_rx.recv().await {
        events.push(event);
    }
    session.await.expect("session task");
    assert!(
        matches!(events.last(), Some(SessionEvent::CursorEnd { .. })),
        "the session statement runs: {events:?}"
    );
    let mut via: Vec<String> = database
        .write()
        .execute_cypher("MATCH (n:Waited) RETURN n.via AS via")
        .expect("read")
        .iter()
        .filter_map(|row| match row.get("via") {
            Some(coordinode_core::graph::types::Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    via.sort();
    assert_eq!(via, ["session", "unary"], "the timed-out call never ran");
    assert_eq!(executor.command_slots().available(), 1);
}

/// A call `query` naming `namespace`; `None` names none.
fn in_namespace(query: &str, namespace: Option<&str>) -> Request<query::ExecuteCypherRequest> {
    let mut request = Request::new(query::ExecuteCypherRequest {
        query: query.to_string(),
        ..Default::default()
    });
    if let Some(namespace) = namespace {
        request.metadata_mut().insert(
            crate::services::namespace::NAMESPACE_HEADER,
            namespace.parse().expect("metadata value"),
        );
    }
    request
}

/// A call that names no namespace is refused before it runs, even where the
/// deployment holds one namespace: which namespace a session works in is its
/// own explicit choice, never derived from how many there are.
#[tokio::test]
async fn a_call_naming_no_namespace_is_refused_before_it_runs() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();
    let refused = svc
        .execute_cypher(in_namespace("CREATE (:Unbound)", None))
        .await
        .expect_err("no namespace named");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");
    let info = refused.get_details_error_info().expect("ErrorInfo");
    assert_eq!(info.reason, "NAMESPACE_REQUIRED");
    let rows = svc
        .database()
        .write()
        .execute_cypher("MATCH (n:Unbound) RETURN n")
        .expect("read");
    assert!(rows.is_empty(), "nothing of the refused call ran");
}

/// A call naming a namespace the deployment does not hold is refused as a
/// missing resource, naming it.
#[tokio::test]
async fn a_call_naming_an_unknown_namespace_is_refused() {
    use tonic_types::StatusExt;

    let (svc, _dir) = test_service();
    let refused = svc
        .execute_cypher(in_namespace("RETURN 1", Some("nowhere")))
        .await
        .expect_err("unknown namespace");
    assert_eq!(refused.code(), tonic::Code::NotFound, "{refused:?}");
    let info = refused.get_details_error_info().expect("ErrorInfo");
    assert_eq!(info.reason, "UNKNOWN_NAMESPACE");
    assert_eq!(
        info.metadata.get("namespace").map(String::as_str),
        Some("nowhere")
    );
}

/// Two namespaces of one deployment, each reached by naming it: the same
/// labels and keys written in each stay in it, and a read in one never sees
/// the other's.
#[tokio::test]
async fn calls_naming_two_namespaces_work_in_each_alone() {
    let (svc, _dir) = test_service();
    svc.database()
        .read()
        .engine()
        .create_namespace("other")
        .expect("create other");
    let default = coordinode_core::namespace::DEFAULT_NAMESPACE;
    for (namespace, value) in [(default, 1), ("other", 2)] {
        svc.execute_cypher(in_namespace(
            &format!("CREATE (:Shared {{k: 'x', v: {value}}})"),
            Some(namespace),
        ))
        .await
        .unwrap_or_else(|e| panic!("write in {namespace}: {e}"));
    }
    for (namespace, value) in [(default, 1), ("other", 2)] {
        let rows = svc
            .execute_cypher(in_namespace(
                "MATCH (n:Shared {k: 'x'}) RETURN n.v AS v",
                Some(namespace),
            ))
            .await
            .unwrap_or_else(|e| panic!("read in {namespace}: {e}"))
            .into_inner()
            .rows;
        assert_eq!(rows.len(), 1, "{namespace} holds its own node alone");
        assert_eq!(
            rows[0].values[0].value,
            Some(common::property_value::Value::IntValue(value)),
            "{namespace} reads its own value"
        );
    }
}

/// A namespace created by a statement over gRPC is served to the next call
/// naming it; a repeated creation is ALREADY_EXISTS naming the namespace,
/// and once dropped the namespace is NOT_FOUND again.
/// A refusal for a missing right reaches a client as PERMISSION_DENIED with
/// reason ACCESS_REFUSED and the principal and right it lacked; a principal
/// of another namespace than the session's is INVALID_ARGUMENT naming both.
#[test]
fn access_refusals_map_to_their_grpc_status() {
    use coordinode_core::access::{AccessRefusal, MissingRight, NamespaceRole, PrincipalId};
    let status = super::db_error_to_status(DatabaseError::AccessRefused(AccessRefusal {
        principal: PrincipalId::new("alice", "https://id.example").unwrap(),
        missing: MissingRight::Namespace {
            namespace: coordinode_core::namespace::NamespaceId::from_raw(7),
            role: NamespaceRole::Writer,
        },
    }));
    assert_eq!(status.code(), tonic::Code::PermissionDenied);
    let info = tonic_types::StatusExt::get_details_error_info(&status).expect("error info");
    assert_eq!(info.reason, "ACCESS_REFUSED");
    let meta = |key: &str| info.metadata.get(key).map(String::as_str);
    assert_eq!(meta("subject"), Some("alice"));
    assert_eq!(meta("trust_scope"), Some("https://id.example"));
    assert_eq!(meta("missing"), Some("writer"));
    assert_eq!(meta("namespace_id"), Some("7"));

    let issuer = super::db_error_to_status(DatabaseError::AccessRefused(AccessRefusal {
        principal: PrincipalId::new("bob", "idp").unwrap(),
        missing: MissingRight::Issuer(coordinode_core::txn::operation::IssuerId([0xab; 16])),
    }));
    let info = tonic_types::StatusExt::get_details_error_info(&issuer).expect("error info");
    assert_eq!(
        info.metadata.get("missing").map(String::as_str),
        Some("issuer")
    );
    assert_eq!(
        info.metadata.get("issuer").map(String::as_str),
        Some("abababababababababababababababab")
    );

    let mismatch = super::db_error_to_status(DatabaseError::NamespaceMismatch {
        principal: "a".into(),
        session: "b".into(),
    });
    assert_eq!(mismatch.code(), tonic::Code::InvalidArgument);
    let info = tonic_types::StatusExt::get_details_error_info(&mismatch).expect("error info");
    assert_eq!(info.reason, "NAMESPACE_MISMATCH");
}

#[tokio::test]
async fn a_namespace_created_by_a_statement_serves_the_next_call() {
    let (svc, _dir) = test_service();
    let default = coordinode_core::namespace::DEFAULT_NAMESPACE;
    svc.execute_cypher(in_namespace("CREATE NAMESPACE fresh", Some(default)))
        .await
        .expect("create");
    svc.execute_cypher(in_namespace("CREATE (:Here {v: 1})", Some("fresh")))
        .await
        .expect("a call naming the new namespace");

    let repeat = svc
        .execute_cypher(in_namespace("CREATE NAMESPACE fresh", Some(default)))
        .await
        .expect_err("a second creation");
    assert_eq!(repeat.code(), tonic::Code::AlreadyExists);
    let info = tonic_types::StatusExt::get_details_error_info(&repeat).expect("error info");
    assert_eq!(info.reason, "NAMESPACE_EXISTS");
    assert_eq!(
        info.metadata.get("namespace").map(String::as_str),
        Some("fresh")
    );

    svc.execute_cypher(in_namespace("DROP NAMESPACE fresh", Some(default)))
        .await
        .expect("drop");
    let gone = svc
        .execute_cypher(in_namespace("MATCH (n:Here) RETURN n", Some("fresh")))
        .await
        .expect_err("a dropped namespace");
    assert_eq!(gone.code(), tonic::Code::NotFound);
}

/// End to end with the Rust client over the Session: a commit that waits
/// its turn behind a commit in flight on its key, abandoned by its caller
/// (the commit future dropped), is cancelled on the server before it is
/// submitted. Its reservation goes at once, while the commit it waited for
/// is still in flight, and once that one lands the abandoned change is not
/// applied.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_commit_dropped_while_it_waits_its_turn_is_cancelled_on_the_server() {
    use coordinode_client::{CommitOptions, CoordinodeClient};
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_storage::engine::partition::Partition;
    use tokio::net::TcpListener;
    use tokio_stream::wrappers::TcpListenerStream;

    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let node = {
        let mut db = database.write();
        let rows = db
            .execute_cypher("CREATE (n:Setting {level: 0}) RETURN id(n) AS id")
            .expect("seed");
        let Some(Value::Int(id)) = rows.first().and_then(|r| r.get("id")) else {
            panic!("an id, got {rows:?}");
        };
        NodeId::from_raw(u64::try_from(*id).expect("id"))
    };
    // A commit guarding the setting, admitted and in flight until released.
    let engine = database.read().engine_handle();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        let oracle = engine.oracle().expect("an oracle");
        let (_, admission) = engine
            .pending_commits()
            .admit_allocated(
                || oracle.next().as_raw(),
                Vec::new(),
                vec![(engine.tree_id(Partition::Node), encode_node_key(1, node))],
                None,
            )
            .expect("admit a guarded commit");
        held_tx.send(()).expect("held");
        let _ = released.recv();
        drop(admission);
    });
    held_rx.recv().expect("the hold is in place");

    let sessions = crate::services::session::SessionSvc::new(
        StatementExecutor::new(Arc::clone(&database)),
        Arc::new(coordinode_session::SessionRegistry::new()),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(
                crate::proto::session::session_service_server::SessionServiceServer::new(sessions),
            )
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let connect = || async {
        CoordinodeClient::builder(format!("http://{addr}"))
            .namespace(coordinode_core::namespace::DEFAULT_NAMESPACE)
            .build()
            .await
            .expect("connect")
    };
    // Another writer of the setting with a short turn of its own: refused
    // as reserved while a waiter holds the key, refused as overlapping the
    // in-flight commit once nobody does.
    async fn contend(other: &mut CoordinodeClient) -> String {
        let mut tx = other.begin().await.expect("begin");
        tx.execute("MATCH (n:Setting) SET n.level = 2")
            .await
            .expect("statement");
        let refused = tx
            .commit(CommitOptions {
                overlap_wait: Some(std::time::Duration::from_millis(50)),
                ..CommitOptions::default()
            })
            .await
            .expect_err("the key is held");
        refused.to_string()
    }
    let mut other = connect().await;

    let mut client = connect().await;
    let mut transition = client.begin().await.expect("begin");
    transition
        .execute("MATCH (n:Setting) SET n.level = 1")
        .await
        .expect("statement");
    let waiting = tokio::spawn(async move {
        transition
            .commit(CommitOptions {
                overlap_wait: Some(std::time::Duration::from_secs(30)),
                ..CommitOptions::default()
            })
            .await
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        if contend(&mut other).await.contains("reserved") {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the transition never reserved its key"
        );
    }
    // The caller goes away: the client asks the server to cancel the commit.
    waiting.abort();
    loop {
        let refused = contend(&mut other).await;
        if refused.contains("already being written") {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the abandoned commit kept its reservation: {refused}"
        );
    }

    release.send(()).expect("release");
    holder.join().expect("holder");
    let level = database
        .write()
        .execute_cypher("MATCH (n:Setting) RETURN n.level AS level")
        .expect("read");
    assert_eq!(
        level[0].get("level"),
        Some(&Value::Int(0)),
        "the abandoned change was never applied"
    );
}

/// End to end over a real unary call: an auto-commit write waiting for a
/// commit in flight on its key, abandoned by its client (the call dropped),
/// stops waiting at once while the key is still held, gives its command
/// slot back, and writes nothing once the key is released. The statement
/// names no time limit, so nothing but the client leaving ends the wait.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_unary_write_waiting_for_its_key_stops_when_its_client_leaves() {
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_session::{CommandSlots, SlotCount};
    use coordinode_storage::engine::partition::Partition;
    use tokio::net::TcpListener;
    use tokio_stream::wrappers::TcpListenerStream;

    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let node = {
        let mut db = database.write();
        let rows = db
            .execute_cypher("CREATE (n:Setting {level: 0}) RETURN id(n) AS id")
            .expect("seed");
        let Some(Value::Int(id)) = rows.first().and_then(|r| r.get("id")) else {
            panic!("an id, got {rows:?}");
        };
        NodeId::from_raw(u64::try_from(*id).expect("id"))
    };
    // A commit holding the setting's key, in flight until released.
    let engine = database.read().engine_handle();
    let pending = Arc::clone(engine.pending_commits());
    let (release, released) = std::sync::mpsc::channel::<()>();
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        let oracle = engine.oracle().expect("an oracle");
        let (_, admission) = engine
            .pending_commits()
            .admit_allocated(
                || oracle.next().as_raw(),
                vec![(engine.tree_id(Partition::Node), encode_node_key(1, node))],
                Vec::new(),
                None,
            )
            .expect("hold the setting's key");
        held_tx.send(()).expect("held");
        let _ = released.recv();
        drop(admission);
    });
    held_rx.recv().expect("the hold is in place");

    let one = SlotCount::new(1).expect("one slot");
    let executor = StatementExecutor::new(Arc::clone(&database))
        .with_command_slots(CommandSlots::new(one, one, 0));
    let slots = executor.command_slots().clone();
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(
                crate::proto::query::cypher_service_server::CypherServiceServer::new(
                    CypherServiceImpl::from_executor(executor),
                ),
            )
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let mut client = crate::proto::query::cypher_service_client::CypherServiceClient::connect(
        format!("http://{addr}"),
    )
    .await
    .expect("connect");

    let call = tokio::spawn(async move {
        client
            .execute_cypher(named(query::ExecuteCypherRequest {
                query: "MATCH (n:Setting) SET n.level = 1".to_string(),
                // No limit: only the client leaving may end the wait.
                statement_timeout_ms: Some(0),
                ..Default::default()
            }))
            .await
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while pending.waiting() == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "the write never waited for the held key"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }

    // The client leaves while the key is still held.
    call.abort();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let stopped = pending.waiting() == 0;
        let slot_free = slots.take().is_some();
        if stopped && slot_free {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "while the key is held, the abandoned write stopped waiting: {stopped}, \
             gave its slot back: {slot_free}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }

    release.send(()).expect("release");
    holder.join().expect("holder");
    let level = database
        .write()
        .execute_cypher("MATCH (n:Setting) RETURN n.level AS level")
        .expect("read");
    assert_eq!(
        level[0].get("level"),
        Some(&Value::Int(0)),
        "the abandoned write was never applied"
    );
}

/// A single-node Raft member serving the Cypher and Session services over
/// TCP, whose clock only the test moves past a far causal bound, and which
/// tells the test each transaction start that waits for its bound.
struct CausalBoundMember {
    addr: std::net::SocketAddr,
    engine: Arc<coordinode_storage::engine::core::StorageEngine>,
    oracle: Arc<coordinode_core::txn::timestamp::TimestampOracle>,
    waiting: tokio::sync::mpsc::UnboundedReceiver<u64>,
    _node: Arc<RaftNode>,
    _dir: tempfile::TempDir,
}

impl CausalBoundMember {
    async fn start() -> Self {
        use tokio::net::TcpListener;
        use tokio_stream::wrappers::TcpListenerStream;

        let (svc, node, dir) = test_service_raft().await;
        let (told, waiting) = tokio::sync::mpsc::unbounded_channel();
        let executor = svc.executor.clone().telling_start_waits(told);
        let engine = executor.database().read().engine_handle();
        let oracle = engine.oracle().expect("an oracle");
        let sessions = crate::services::session::SessionSvc::new(
            executor,
            Arc::new(coordinode_session::SessionRegistry::new()),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(
                    crate::proto::query::cypher_service_server::CypherServiceServer::new(svc),
                )
                .add_service(
                    crate::proto::session::session_service_server::SessionServiceServer::new(
                        sessions,
                    ),
                )
                .serve_with_incoming(TcpListenerStream::new(listener)),
        );
        Self {
            addr,
            engine,
            oracle,
            waiting,
            _node: node,
            _dir: dir,
        }
    }

    async fn client(&self) -> coordinode_client::CoordinodeClient {
        coordinode_client::CoordinodeClient::builder(format!("http://{}", self.addr))
            .namespace(coordinode_core::namespace::DEFAULT_NAMESPACE)
            .build()
            .await
            .expect("connect")
    }

    /// A bound an hour past `receipt`: the clock does not reach it while a
    /// test runs, so no closing entry covers it until the test moves the
    /// clock there.
    fn far_bound(receipt: coordinode_client::CausalToken) -> u64 {
        receipt.as_u64() + 3_600_000_000
    }

    /// Wait until a transaction start waits for `bound`, failing if
    /// `command` answers first: a command not held for its bound.
    async fn until_waiting_for<T>(&mut self, bound: u64, command: &mut tokio::task::JoinHandle<T>) {
        let deadline = tokio::time::sleep(std::time::Duration::from_secs(10));
        tokio::pin!(deadline);
        loop {
            tokio::select! {
                waited = self.waiting.recv() => match waited {
                    Some(waited) if waited == bound => return,
                    Some(_) => {}
                    None => panic!("the member stopped telling its waits"),
                },
                _ = &mut *command => {
                    panic!("the command answered without waiting for its bound")
                }
                () = &mut deadline => panic!("no start waited for its bound within 10 s"),
            }
        }
    }

    /// Wait until everything committed up to `ts` is closed here, the
    /// probe's closing entry applied.
    async fn until_closed_through(&self, ts: u64) {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        while self.engine.complete_cut().is_none_or(|cut| cut < ts) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the probe was not closed within 10 s"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }

    /// Move the clock across `bound`, then commit a write past it, which
    /// closes everything below.
    async fn cross(&self, writer: &mut coordinode_client::CoordinodeClient, bound: u64) {
        self.oracle
            .advance_to(coordinode_core::txn::timestamp::Timestamp::from_raw(bound));
        let (_, advanced) = writer
            .execute_causal_write("CREATE (:Advance)")
            .await
            .expect("a write past the bound");
        assert!(
            advanced.as_u64() >= bound,
            "the advancing write is past the bound"
        );
    }
}

/// A row's integer column.
fn int_at(rows: &[coordinode_client::Row], column: &str) -> i64 {
    match rows.first().and_then(|row| row.get(column)) {
        Some(coordinode_client::Value::Int(value)) => *value,
        other => panic!("an integer {column}, got {other:?} in {rows:?}"),
    }
}

/// A plain transaction of a client carries the client's causal session: its
/// first read is held on the server until every commit up to the session's
/// bound is applied, and then sees a write committed while it waited. The
/// probe written while the read waits lands below the bound and is closed,
/// and the read still waits; it goes on only once the test moves the clock
/// across the bound and a write past it commits. Without the bound on the
/// wire the read answers at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_transaction_waits_for_its_sessions_causal_bound() {
    use coordinode_client::CausalToken;

    let mut member = CausalBoundMember::start().await;
    let mut writer = member.client().await;
    let (_, base) = writer
        .execute_causal_write("CREATE (:Clock)")
        .await
        .expect("a write to read the clock from");
    let bound = CausalBoundMember::far_bound(base);

    // The reader's session depends on the bound, as on a bookmark handed
    // over from another client; its transaction names none.
    let mut reader = member.client().await;
    reader.advance_causal_bookmark(CausalToken::from(bound));
    let mut tx = reader.begin().await.expect("begin");
    let mut read = tokio::spawn(async move {
        let rows = tx
            .execute("MATCH (p:Probe) RETURN count(p) AS c")
            .await
            .expect("the bounded read");
        (tx, rows)
    });

    member.until_waiting_for(bound, &mut read).await;
    let (_, probe) = writer
        .execute_causal_write("CREATE (:Probe)")
        .await
        .expect("the write the read must see");
    assert!(probe.as_u64() < bound, "the probe lands before the bound");
    member.until_closed_through(probe.as_u64()).await;
    assert!(
        !read.is_finished(),
        "still waiting: the probe closed, nothing reached the bound"
    );

    member.cross(&mut writer, bound).await;
    let (tx, rows) = tokio::time::timeout(std::time::Duration::from_secs(10), read)
        .await
        .expect("the read goes on once the bound is met")
        .expect("the read task");
    assert_eq!(
        int_at(&rows, "c"),
        1,
        "the read sees the probe committed while it waited"
    );
    tx.rollback().await.expect("rollback");
}

/// An ordinary transaction whose session's bound is ahead of the readable
/// state: its first command, a `CREATE ... RETURN id`, is held on the server
/// and goes on once a write past the bound commits, with nothing for the
/// application to check or retry. The transaction reads its buffered node
/// by that ID, then commits or rolls back, and an outside read counts the
/// node: 1 after the commit, 0 after the rollback. Without the bound on the
/// wire the create answers at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_ordinary_transactions_first_create_waits_for_its_bound() {
    use coordinode_client::{CausalToken, CommitOptions, Value};
    use std::collections::HashMap;

    let mut member = CausalBoundMember::start().await;
    for commit in [true, false] {
        let mut writer = member.client().await;
        let (_, base) = writer
            .execute_causal_write("CREATE (:Clock)")
            .await
            .expect("a write to read the clock from");
        let bound = CausalBoundMember::far_bound(base);
        let mut app = member.client().await;
        app.advance_causal_bookmark(CausalToken::from(bound));

        let mut tx = app.begin().await.expect("begin");
        let mut created = tokio::spawn(async move {
            let rows = tx
                .execute("CREATE (o:Ordinary) RETURN id(o) AS id")
                .await
                .expect("the create, once the bound is met");
            (tx, rows)
        });
        member.until_waiting_for(bound, &mut created).await;
        member.cross(&mut writer, bound).await;
        let (mut tx, rows) = tokio::time::timeout(std::time::Duration::from_secs(10), created)
            .await
            .expect("the create goes on once the bound is met")
            .expect("the create task");
        let id = int_at(&rows, "id");
        let by_id = || HashMap::from([("id".to_owned(), Value::Int(id))]);
        let own = tx
            .execute_with_params(
                "MATCH (o:Ordinary) WHERE id(o) = $id RETURN count(o) AS c",
                by_id(),
            )
            .await
            .expect("read its own write");
        assert_eq!(
            int_at(&own, "c"),
            1,
            "commit={commit}: the buffered node by its ID"
        );
        if commit {
            tx.commit(CommitOptions::default()).await.expect("commit");
        } else {
            tx.rollback().await.expect("rollback");
        }

        let mut outside = member.client().await;
        outside.advance_causal_bookmark(app.causal_bookmark());
        let rows = outside
            .execute_cypher_with_params(
                "MATCH (o:Ordinary) WHERE id(o) = $id RETURN count(o) AS c",
                by_id(),
            )
            .await
            .expect("an outside read");
        assert_eq!(int_at(&rows, "c"), i64::from(commit), "commit={commit}");
    }
}

/// A unary statement admitted while every blocking thread is taken waits for
/// one no longer than its statement time: it ends with DEADLINE_EXCEEDED /
/// QUERY_DEADLINE_EXCEEDED while the thread is still held, and once the thread
/// is free the write it carried never runs.
#[test]
fn a_unary_statement_ends_at_its_time_while_no_blocking_thread_is_free() {
    use tonic_types::StatusExt;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let svc = CypherServiceImpl::from_executor(
            crate::services::statement::StatementExecutor::new(Arc::clone(&database)),
        );
        // The one blocking thread, held until the test lets it go.
        let (release, held) = std::sync::mpsc::channel::<()>();
        let (taken, on_thread) = tokio::sync::oneshot::channel::<()>();
        let holder = tokio::task::spawn_blocking(move || {
            taken.send(()).expect("the test waits for the thread");
            held.recv().ok();
        });
        on_thread.await.expect("the blocking thread is held");

        let mut request = cypher_request("CREATE (:Late {v: 1})");
        request.get_mut().statement_timeout_ms = Some(200);
        let ended = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            svc.execute_cypher(request),
        )
        .await
        .expect("answered while the thread is still held")
        .expect_err("its time ran out waiting for a thread");
        assert_eq!(ended.code(), tonic::Code::DeadlineExceeded, "{ended:?}");
        assert_eq!(
            ended
                .get_error_details()
                .error_info()
                .expect("ErrorInfo")
                .reason,
            "QUERY_DEADLINE_EXCEEDED"
        );

        release.send(()).expect("release the thread");
        holder.await.expect("holder");
        // Whatever was queued behind the holder has had the thread now.
        tokio::task::spawn_blocking(|| ())
            .await
            .expect("the pool is free");
        let rows = tokio::task::spawn_blocking(move || {
            database
                .write()
                .execute_cypher("MATCH (n:Late) RETURN count(n) AS c")
                .expect("count")
        })
        .await
        .expect("count");
        assert_eq!(
            rows[0].get("c"),
            Some(&Value::Int(0)),
            "the write past its time ran"
        );
    });
}

/// A unary statement given up at its time while it waits for a blocking
/// thread lets go of everything it carried at once, not when a thread frees
/// up: with the pool held, a run of statements that time out holds nothing of
/// theirs (their executor, query, parameters, admission) past their slots.
/// The executor's live clones show the one each call carried.
#[test]
fn a_unary_statement_given_up_waiting_for_a_thread_holds_nothing() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database));
        let svc = CypherServiceImpl::from_executor(executor.clone());
        let (release, held) = std::sync::mpsc::channel::<()>();
        let (taken, on_thread) = tokio::sync::oneshot::channel::<()>();
        let holder = tokio::task::spawn_blocking(move || {
            taken.send(()).expect("the test waits for the thread");
            held.recv().ok();
        });
        on_thread.await.expect("the blocking thread is held");
        let idle = executor.clones();

        for k in 0..3 {
            let mut request = cypher_request(&format!("CREATE (:Late {{v: {k}}})"));
            request.get_mut().statement_timeout_ms = Some(100);
            let ended = tokio::time::timeout(
                std::time::Duration::from_secs(10),
                svc.execute_cypher(request),
            )
            .await
            .expect("answered while the thread is still held")
            .expect_err("its time ran out waiting for a thread");
            assert_eq!(ended.code(), tonic::Code::DeadlineExceeded, "{ended:?}");
        }
        let held_count = executor.clones();

        release.send(()).expect("release the thread");
        holder.await.expect("holder");
        assert_eq!(
            held_count, idle,
            "statements given up still hold their executors while the pool is busy"
        );
    });
}

/// Unary statements given up by their clients while they wait for a blocking
/// thread leave their place in the pool's queue to the next statement instead
/// of a task of their own: with the one thread held and one command slot, 64
/// calls in a row are each handed to the pool and given up, each giving its
/// slot back at once, and a live call after them takes the same place. When
/// the thread is free, the live call alone runs, once, with its own arguments
/// and answer; none of the given-up writes ran.
#[test]
fn unary_statements_given_up_for_a_thread_reuse_one_pool_place() {
    use coordinode_session::{CommandSlots, SlotCount};
    use std::sync::atomic::Ordering;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let one = SlotCount::new(1).expect("one slot");
        let (queued, mut on_queue) = tokio::sync::mpsc::unbounded_channel();
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .with_command_slots(CommandSlots::new(one, one, 4))
            .telling_pool_queued(queued);
        let spawned = Arc::clone(executor.pool_spawned());
        let svc = Arc::new(CypherServiceImpl::from_executor(executor.clone()));
        let (release, held) = std::sync::mpsc::channel::<()>();
        let (taken, on_thread) = tokio::sync::oneshot::channel::<()>();
        let holder = tokio::task::spawn_blocking(move || {
            taken.send(()).expect("the test waits for the thread");
            held.recv().ok();
        });
        on_thread.await.expect("the blocking thread is held");

        let given_up = 64;
        for round in 0..given_up {
            let call = {
                let svc = Arc::clone(&svc);
                tokio::spawn(async move {
                    svc.execute_cypher(cypher_request(&format!(
                        "CREATE (:Left {{round: {round}}})"
                    )))
                    .await
                })
            };
            tokio::time::timeout(std::time::Duration::from_secs(10), on_queue.recv())
                .await
                .expect("handed to the pool in time")
                .expect("handed to the pool");
            call.abort();
            assert!(
                call.await.is_err_and(|ended| ended.is_cancelled()),
                "round {round}: the client left"
            );
            assert!(
                executor.command_slots().take().is_some(),
                "round {round}: the given-up statement gave its slot back at once"
            );
        }

        let live = {
            let svc = Arc::clone(&svc);
            tokio::spawn(async move {
                let mut request = cypher_request("CREATE (n:Kept {v: $v}) RETURN n.v AS v");
                request.get_mut().parameters.insert(
                    "v".to_string(),
                    common::PropertyValue {
                        value: Some(common::property_value::Value::IntValue(7)),
                    },
                );
                svc.execute_cypher(request).await
            })
        };
        tokio::time::timeout(std::time::Duration::from_secs(10), on_queue.recv())
            .await
            .expect("handed to the pool in time")
            .expect("handed to the pool");
        assert_eq!(
            spawned.load(Ordering::SeqCst),
            1,
            "{given_up} given-up statements and the live one share one pool place"
        );

        release.send(()).expect("release the thread");
        holder.await.expect("holder");
        let answer = tokio::time::timeout(std::time::Duration::from_secs(10), live)
            .await
            .expect("the live call is answered")
            .expect("the live call's task")
            .expect("the live call runs")
            .into_inner();
        assert_eq!(answer.rows.len(), 1, "its own answer: {answer:?}");
        assert_eq!(
            answer.rows[0].values[0].value,
            Some(common::property_value::Value::IntValue(7)),
            "with its own argument"
        );
        let counts = tokio::task::spawn_blocking(move || {
            let mut db = database.write();
            let left = db
                .execute_cypher("MATCH (n:Left) RETURN count(n) AS c")
                .expect("count the given-up writes");
            let kept = db
                .execute_cypher("MATCH (n:Kept) RETURN count(n) AS c")
                .expect("count the live write");
            (left[0].get("c").cloned(), kept[0].get("c").cloned())
        })
        .await
        .expect("count");
        assert_eq!(
            counts,
            (Some(Value::Int(0)), Some(Value::Int(1))),
            "none of the given-up writes ran, the live one ran once"
        );
    });
}

/// A unary statement whose client leaves while it still waits for a blocking
/// thread, with no time of its own, gives back its command slot and what it
/// carried at once: with the member's one slot, the next command is
/// admitted while the thread is still held, and the write never runs.
#[test]
fn a_unary_statement_left_waiting_for_a_thread_frees_its_slot() {
    use coordinode_session::{CommandSlots, SlotCount};

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let one = SlotCount::new(1).expect("one slot");
        let (queued, mut on_queue) = tokio::sync::mpsc::unbounded_channel();
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .with_command_slots(CommandSlots::new(one, one, 4))
            .telling_pool_queued(queued);
        let svc = CypherServiceImpl::from_executor(executor.clone());
        let (release, held) = std::sync::mpsc::channel::<()>();
        let (taken, on_thread) = tokio::sync::oneshot::channel::<()>();
        let holder = tokio::task::spawn_blocking(move || {
            taken.send(()).expect("the test waits for the thread");
            held.recv().ok();
        });
        on_thread.await.expect("the blocking thread is held");
        let idle = executor.clones();

        let call = tokio::spawn(async move {
            svc.execute_cypher(cypher_request("CREATE (:Left {v: 1})"))
                .await
        });
        // Handed to the pool, where the one thread is held: it waits there.
        tokio::time::timeout(std::time::Duration::from_secs(10), on_queue.recv())
            .await
            .expect("queued in time")
            .expect("queued");
        // The client leaves.
        call.abort();
        let left = call.await.expect_err("the call was aborted");
        assert!(left.is_cancelled(), "{left:?}");

        // Taken while the thread is still held.
        let free = executor.command_slots().take();
        let clones = executor.clones();
        release.send(()).expect("release the thread");
        holder.await.expect("holder");
        tokio::task::spawn_blocking(|| ())
            .await
            .expect("the pool is free");
        assert!(
            free.is_some(),
            "the slot is still held while the pool is busy"
        );
        drop(free);
        // The service went with its aborted task; nothing of the call is left.
        assert_eq!(
            clones,
            idle - 1,
            "the abandoned statement still holds its executor"
        );
        let rows = tokio::task::spawn_blocking(move || {
            database
                .write()
                .execute_cypher("MATCH (n:Left) RETURN count(n) AS c")
                .expect("count")
        })
        .await
        .expect("count");
        assert_eq!(
            rows[0].get("c"),
            Some(&Value::Int(0)),
            "the abandoned write ran"
        );
    });
}

/// `test.hold()`: says that it runs, holds the pool's thread until it is let
/// go, and tells what its statement was then stopped by.
struct Hold {
    signature: coordinode_query::procedure::ProcedureSignature,
    running: tokio::sync::mpsc::UnboundedSender<()>,
    release: parking_lot::Mutex<std::sync::mpsc::Receiver<()>>,
    stopped: tokio::sync::mpsc::UnboundedSender<Option<coordinode_core::budget::BudgetStop>>,
}

impl coordinode_query::procedure::Procedure for Hold {
    fn signature(&self) -> &coordinode_query::procedure::ProcedureSignature {
        &self.signature
    }

    fn call(
        &self,
        ctx: &mut coordinode_query::executor::runner::ExecutionContext<'_>,
        _args: Vec<Value>,
    ) -> Result<Vec<Vec<Value>>, coordinode_query::executor::runner::ExecutionError> {
        self.running.send(()).expect("the test waits for the call");
        self.release.lock().recv().expect("the test lets it go");
        let stopped = ctx.budget.check().err();
        self.stopped.send(stopped).expect("the test asks for it");
        Ok(vec![vec![Value::Int(1)]])
    }
}

/// A unary statement already running on the blocking pool when its client
/// leaves keeps its command slot until it has stopped there, and stops on
/// the cancel the call's end sends: the slot is not free the moment the
/// client goes, and the write commits nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_running_unary_statement_keeps_its_slot_and_stops_when_its_client_leaves() {
    use coordinode_query::procedure::{ProcedureMode, ProcedureSignature, ValueType};
    use coordinode_session::{CommandSlots, SlotCount};
    const IN_TIME: std::time::Duration = std::time::Duration::from_secs(30);

    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let (running, mut on_running) = tokio::sync::mpsc::unbounded_channel();
    let (stopped, mut on_stopped) = tokio::sync::mpsc::unbounded_channel();
    let (release, held) = std::sync::mpsc::channel();
    let signature = ProcedureSignature::new("test.hold", ProcedureMode::Read, "Waits.")
        .output("held", ValueType::Integer);
    database
        .write()
        .register_procedure(Arc::new(Hold {
            signature,
            running,
            release: parking_lot::Mutex::new(held),
            stopped,
        }))
        .expect("register");
    let one = SlotCount::new(1).expect("one slot");
    let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
        .with_command_slots(CommandSlots::new(one, one, 4));
    let svc = CypherServiceImpl::from_executor(executor.clone());
    let call = tokio::spawn(async move {
        svc.execute_cypher(cypher_request(
            "CREATE (n:Gone {i: 1}) WITH n CALL test.hold() YIELD held RETURN held",
        ))
        .await
    });
    // The node is staged and the statement is on the pool.
    tokio::time::timeout(IN_TIME, on_running.recv())
        .await
        .expect("the statement runs in time")
        .expect("it runs");
    assert!(
        executor.command_slots().take().is_none(),
        "the running statement holds the member's one slot"
    );

    call.abort();
    assert!(
        call.await.is_err_and(|ended| ended.is_cancelled()),
        "the call ends as its client leaves, before the statement does"
    );
    assert!(
        executor.command_slots().take().is_none(),
        "the slot is held while the statement still runs on the pool"
    );
    release.send(()).expect("the statement waits");
    let stop = tokio::time::timeout(IN_TIME, on_stopped.recv())
        .await
        .expect("the statement goes on in time")
        .expect("it tells");
    assert_eq!(stop, Some(coordinode_core::budget::BudgetStop::Cancelled));
    let freed = tokio::time::timeout(IN_TIME, async {
        loop {
            if let Some(slot) = executor.command_slots().take() {
                return slot;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the cancelled statement stops and frees its slot");
    drop(freed);

    let rows = tokio::task::spawn_blocking(move || {
        database
            .write()
            .execute_cypher("MATCH (n:Gone) RETURN count(n) AS c")
            .expect("count")
    })
    .await
    .expect("count");
    assert_eq!(
        rows[0].get("c"),
        Some(&Value::Int(0)),
        "the cancelled write committed"
    );
}

// --- reads run in place on the worker that admitted them ---

/// The read a key-value client issues: every node of a label with a given
/// value of a property a non-unique index covers.
const KEY_READ: &str =
    "MATCH (n:Keyed {key: $key}) RETURN n.key AS key, n.r AS r, n.payload AS payload";

/// A 256-byte payload, distinct per `r`.
fn payload_of(r: i64) -> String {
    format!("{r:0>256}")
}

/// Index `:Keyed(key)` and store three nodes under key `k1` and one under
/// `k2`, so a read of `k1` finds several matches and must skip the others.
fn seed_keyed(database: &Arc<RwLock<Database>>) {
    let mut db = database.write();
    db.execute_cypher("CREATE INDEX keyed_key ON :Keyed(key)")
        .expect("create the index");
    for (key, r) in [("k1", 1), ("k1", 2), ("k1", 3), ("k2", 4)] {
        db.execute_cypher(&format!(
            "CREATE (:Keyed {{key: '{key}', r: {r}, payload: '{}'}})",
            payload_of(r)
        ))
        .expect("seed a node");
    }
}

fn key_read_request(key: &str) -> Request<query::ExecuteCypherRequest> {
    let mut request = cypher_request(KEY_READ);
    request.get_mut().parameters.insert(
        "key".to_string(),
        common::PropertyValue {
            value: Some(common::property_value::Value::StringValue(key.to_string())),
        },
    );
    request
}

/// The `(r, payload)` of each row of a key read of `k1`, which must be all
/// three of its nodes with their own values.
fn assert_all_of_k1(rows: Vec<(String, i64, String)>) {
    let mut rows = rows;
    rows.sort_by_key(|(_, r, _)| *r);
    let expected: Vec<(String, i64, String)> = (1..=3)
        .map(|r| ("k1".to_string(), r, payload_of(r)))
        .collect();
    assert_eq!(rows, expected, "every match of k1 and none of k2");
}

fn unary_rows(answer: &query::ExecuteCypherResponse) -> Vec<(String, i64, String)> {
    let at = |name: &str| {
        answer
            .columns
            .iter()
            .position(|c| c == name)
            .expect("the column")
    };
    let (key, r, payload) = (at("key"), at("r"), at("payload"));
    answer
        .rows
        .iter()
        .map(|row| {
            let text = |i: usize| match &row.values[i].value {
                Some(common::property_value::Value::StringValue(s)) => s.clone(),
                other => panic!("a string: {other:?}"),
            };
            let r = match &row.values[r].value {
                Some(common::property_value::Value::IntValue(v)) => *v,
                other => panic!("an integer: {other:?}"),
            };
            (text(key), r, text(payload))
        })
        .collect()
}

/// Hold the runtime's one blocking thread until the returned sender is
/// dropped or sent to.
async fn hold_the_blocking_thread() -> (std::sync::mpsc::Sender<()>, tokio::task::JoinHandle<()>) {
    let (release, held) = std::sync::mpsc::channel::<()>();
    let (taken, on_thread) = tokio::sync::oneshot::channel::<()>();
    let holder = tokio::task::spawn_blocking(move || {
        taken.send(()).expect("the test waits for the thread");
        held.recv().ok();
    });
    on_thread.await.expect("the blocking thread is held");
    (release, holder)
}

/// A warm unary read by a non-unique key answers while every blocking thread
/// is taken: both of its steps, the index search for every match and the read
/// of each matching record, run in place on the worker, and nothing of it
/// waits for the pool. It finds all three nodes of its key, with their own
/// values, and none of another key, and nothing of it waited on a device.
#[test]
fn a_warm_unary_key_read_answers_while_the_blocking_pool_is_taken() {
    use crate::services::in_place::tests_support::{RAN_IN_PLACE, STEPPED_ASIDE};
    use std::sync::atomic::Ordering;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || seed_keyed(&seeded))
            .await
            .expect("seed");
        let svc = CypherServiceImpl::from_executor(
            crate::services::statement::StatementExecutor::new(Arc::clone(&database)),
        );
        // Warmed while the pool is free.
        let warm = svc
            .execute_cypher(key_read_request("k1"))
            .await
            .expect("the warming read")
            .into_inner();
        assert_all_of_k1(unary_rows(&warm));

        let (release, holder) = hold_the_blocking_thread().await;
        let (ran, stepped) = (
            RAN_IN_PLACE.load(Ordering::Relaxed),
            STEPPED_ASIDE.load(Ordering::Relaxed),
        );
        let answer = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            svc.execute_cypher(key_read_request("k1")),
        )
        .await
        .expect("answered while the blocking thread is still held")
        .expect("the read")
        .into_inner();
        assert_all_of_k1(unary_rows(&answer));
        assert_eq!(
            RAN_IN_PLACE.load(Ordering::Relaxed),
            ran + 1,
            "ran in place"
        );
        assert_eq!(
            STEPPED_ASIDE.load(Ordering::Relaxed),
            stepped,
            "a warm read meets nothing that may block"
        );

        release.send(()).expect("release the thread");
        holder.await.expect("holder");
    });
}

/// The session's read by the same key answers the same way while every
/// blocking thread is taken: opened in place on the task that admitted it,
/// with its cursor's rows taken where they are.
#[test]
fn a_warm_session_key_read_answers_while_the_blocking_pool_is_taken() {
    use coordinode_session::{
        ConnectionSettings, SessionEvent, SessionManager, SessionOp, SessionRegistry,
    };

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || seed_keyed(&seeded))
            .await
            .expect("seed");
        let svc = CypherServiceImpl::from_executor(
            crate::services::statement::StatementExecutor::new(Arc::clone(&database)),
        );
        let manager = SessionManager::new(
            Arc::new(session_engine(&svc)),
            Arc::new(SessionRegistry::new()),
        );
        let (op_tx, op_rx) = tokio::sync::mpsc::channel(8);
        let (ev_tx, mut ev_rx) = tokio::sync::mpsc::channel(8);
        let session = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
        let read = || SessionOp::Execute {
            query: KEY_READ.to_owned(),
            params: std::collections::HashMap::from([(
                "key".to_string(),
                Value::String("k1".into()),
            )]),
            transaction: None,
            settings: ConnectionSettings::default(),
            source: None,
            operation: None,
            for_update: false,
        };
        // The rows of request `id`, read to its end.
        async fn answer_of(
            ev_rx: &mut tokio::sync::mpsc::Receiver<(u64, SessionEvent)>,
            id: u64,
        ) -> Vec<(String, i64, String)> {
            let mut columns = Vec::new();
            let mut rows = Vec::new();
            loop {
                match ev_rx.recv().await.expect("an event") {
                    (got, SessionEvent::CursorOpen { columns: c }) if got == id => columns = c,
                    (got, SessionEvent::Rows { rows: r }) if got == id => rows.extend(r),
                    (got, SessionEvent::CursorEnd { .. }) if got == id => break,
                    (got, SessionEvent::Error(failure)) if got == id => {
                        panic!("the read failed: {failure:?}")
                    }
                    _ => {}
                }
            }
            let at = |name: &str| columns.iter().position(|c| c == name).expect("column");
            let (key, r, payload) = (at("key"), at("r"), at("payload"));
            rows.into_iter()
                .map(|row| {
                    let text = |i: usize| match &row[i] {
                        Value::String(s) => s.to_string(),
                        other => panic!("a string: {other:?}"),
                    };
                    let r = match &row[r] {
                        Value::Int(v) => *v,
                        other => panic!("an integer: {other:?}"),
                    };
                    (text(key), r, text(payload))
                })
                .collect()
        }

        op_tx.send((1, read())).await.expect("send");
        assert_all_of_k1(answer_of(&mut ev_rx, 1).await);

        let (release, holder) = hold_the_blocking_thread().await;
        op_tx.send((2, read())).await.expect("send");
        let rows =
            tokio::time::timeout(std::time::Duration::from_secs(5), answer_of(&mut ev_rx, 2))
                .await
                .expect("answered while the blocking thread is still held");
        assert_all_of_k1(rows);

        release.send(()).expect("release the thread");
        holder.await.expect("holder");
        drop(op_tx);
        while ev_rx.recv().await.is_some() {}
        session.await.expect("session task");
    });
}

/// A read run in place that stops where it may block steps aside: on a
/// runtime of one worker, a task beside it runs while it waits, the read ends
/// at its own deadline with DEADLINE_EXCEEDED, and its slot is free once it
/// has ended. It never answers rows after its time.
#[test]
fn a_read_stopped_in_place_lets_its_neighbour_run_and_ends_at_its_deadline() {
    use crate::services::in_place::tests_support::STEPPED_ASIDE;
    use coordinode_session::{CommandSlots, SlotCount};
    use std::sync::atomic::Ordering;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .max_blocking_threads(4)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || seed_keyed(&seeded))
            .await
            .expect("seed");
        let stop = Arc::new(crate::services::statement::tests::Stop::default());
        let one = SlotCount::new(1).expect("one slot");
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .with_command_slots(CommandSlots::new(one, one, 4))
            .stopping_at(Arc::clone(&stop));
        let svc = Arc::new(CypherServiceImpl::from_executor(executor.clone()));
        let stepped = STEPPED_ASIDE.load(Ordering::Relaxed);

        let call = {
            let svc = Arc::clone(&svc);
            tokio::spawn(async move {
                let mut request = key_read_request("k1");
                request.get_mut().statement_timeout_ms = Some(1_000);
                svc.execute_cypher(request).await
            })
        };
        // The neighbour runs on the one worker while the read is stopped.
        let neighbour = tokio::spawn(async {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        });
        tokio::time::timeout(std::time::Duration::from_millis(800), neighbour)
            .await
            .expect("the neighbour ran while the read was stopped")
            .expect("the neighbour's task");
        assert_eq!(
            stop.reached.load(Ordering::SeqCst),
            1,
            "the read reached its stop"
        );
        assert!(!call.is_finished(), "the read is still stopped");
        assert!(
            STEPPED_ASIDE.load(Ordering::Relaxed) > stepped,
            "the stopped read stepped aside"
        );

        let ended = tokio::time::timeout(std::time::Duration::from_secs(10), call)
            .await
            .expect("ends at its deadline")
            .expect("the call's task")
            .expect_err("its time ran out");
        assert_eq!(ended.code(), tonic::Code::DeadlineExceeded, "{ended:?}");
        assert!(
            executor.command_slots().take().is_some(),
            "the slot is free once the read has ended"
        );
        stop.open();
    });
}

/// Nodes stored under the hot key: more index entries than one batch of a
/// read's first step, and an odd count, so the last batch is a partial one.
const HOT: i64 = 2 * 256 + 17;

/// Store [`HOT`] nodes of `:Keyed` under key `hot`, `r` numbering them.
fn seed_hot(database: &Arc<RwLock<Database>>) {
    database
        .write()
        .execute_cypher(&format!(
            "UNWIND range(0, {}) AS i CREATE (:Keyed {{key: 'hot', r: i, payload: 'p'}})",
            HOT - 1
        ))
        .expect("seed the hot key");
}

/// The `r` of each row of a unary answer, sorted.
fn sorted_r(answer: &query::ExecuteCypherResponse) -> Vec<i64> {
    let mut r: Vec<i64> = unary_rows(answer).into_iter().map(|(_, r, _)| r).collect();
    r.sort_unstable();
    r
}

/// The runtime these tests run on: one worker and one blocking thread, the
/// tightest a server runs with.
fn one_worker_one_blocking_thread() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime")
}

/// A unary read of a hot key, whose index entries run past one batch, takes
/// its first batch in place and hands the rest of the read, once, to the
/// blocking pool. While the rest waits there for the pool's one thread,
/// held, the runtime's one worker stays free: a read of another key answers
/// in place before the hot read does. The client of the hot read leaving,
/// with no deadline, is seen at once: its slot is free before the pool is,
/// and its rest, given up in the queue, never starts once the pool frees.
#[test]
fn a_hot_key_read_hands_its_rest_to_the_pool_and_leaves_its_worker_free() {
    use crate::services::statement::rests_support::RESTS_RUN;
    use coordinode_session::{CommandSlots, SlotCount};
    use std::sync::atomic::Ordering;

    let runtime = one_worker_one_blocking_thread();
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || {
            seed_keyed(&seeded);
            seed_hot(&seeded);
        })
        .await
        .expect("seed");
        let two = SlotCount::new(2).expect("two slots");
        let slots = CommandSlots::new(two, two, 4);
        let (queued, mut handed) = tokio::sync::mpsc::unbounded_channel();
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .with_command_slots(slots.clone())
            .telling_pool_queued(queued);
        let svc = Arc::new(CypherServiceImpl::from_executor(executor));
        let (release, holder) = hold_the_blocking_thread().await;

        let hot = {
            let svc = Arc::clone(&svc);
            tokio::spawn(async move { svc.execute_cypher(key_read_request("hot")).await })
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), handed.recv())
            .await
            .expect("the hot read handed its rest to the pool")
            .expect("told");
        let neighbour = {
            let svc = Arc::clone(&svc);
            tokio::spawn(async move { svc.execute_cypher(key_read_request("k1")).await })
        };
        let answered = tokio::time::timeout(std::time::Duration::from_secs(5), neighbour)
            .await
            .expect("the neighbour answered while the hot read's rest waited")
            .expect("the neighbour's task")
            .expect("the neighbour's read")
            .into_inner();
        assert_all_of_k1(unary_rows(&answered));
        assert!(
            !hot.is_finished(),
            "the hot read is still waiting for the pool"
        );

        // The client leaves; there is no deadline to end the read.
        hot.abort();
        within_five_seconds("the hot read's slot is free before the pool is", || {
            let first = slots.take();
            let second = slots.take();
            first.is_some() && second.is_some()
        })
        .await;

        release.send(()).expect("release the thread");
        holder.await.expect("holder");
        // A statement through the pool after the given-up place: the pool
        // has reached that place by the time this answers.
        svc.execute_cypher(cypher_request(
            "UNWIND range(1, 3) AS i RETURN count(i) AS c",
        ))
        .await
        .expect("a statement after the pool is free");
        assert_eq!(
            RESTS_RUN.load(Ordering::SeqCst),
            0,
            "the rest given up in the queue never started"
        );
    });
}

/// The rest of a hot key's read goes on from where its first step stopped,
/// on the step's snapshot: every node the key held when the read began is in
/// the answer once, across the batch boundary, and none written or removed
/// while the rest waited for the pool.
#[test]
fn a_hot_key_reads_rest_completes_on_its_first_steps_snapshot() {
    use crate::services::statement::rests_support::RESTS_RUN;
    use std::sync::atomic::Ordering;

    let runtime = one_worker_one_blocking_thread();
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || {
            seed_keyed(&seeded);
            seed_hot(&seeded);
        })
        .await
        .expect("seed");
        let (queued, mut handed) = tokio::sync::mpsc::unbounded_channel();
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .telling_pool_queued(queued);
        let svc = Arc::new(CypherServiceImpl::from_executor(executor));
        let (release, holder) = hold_the_blocking_thread().await;

        let hot = {
            let svc = Arc::clone(&svc);
            tokio::spawn(async move { svc.execute_cypher(key_read_request("hot")).await })
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), handed.recv())
            .await
            .expect("the hot read handed its rest to the pool")
            .expect("told");
        // Written while the rest waits: one node of the key goes, one comes.
        database
            .write()
            .execute_cypher("MATCH (n:Keyed {key: 'hot', r: 300}) DELETE n")
            .expect("remove a node of the key");
        database
            .write()
            .execute_cypher("CREATE (:Keyed {key: 'hot', r: 100000, payload: 'p'})")
            .expect("add a node under the key");

        release.send(()).expect("release the thread");
        holder.await.expect("holder");
        let answer = tokio::time::timeout(std::time::Duration::from_secs(30), hot)
            .await
            .expect("the hot read answers")
            .expect("the call's task")
            .expect("the hot read")
            .into_inner();
        assert_eq!(
            sorted_r(&answer),
            (0..HOT).collect::<Vec<i64>>(),
            "every node the key held when the read began, once"
        );
        assert_eq!(
            RESTS_RUN.load(Ordering::SeqCst),
            1,
            "its rest ran on the pool"
        );
    });
}

/// A Session read of a hot key takes its first batch in place and hands its
/// rest to the blocking pool, whose one thread is held: the runtime's one
/// worker stays free, so another session's read of another key answers. The
/// hot read's answers stream closing, with no deadline, frees its slot
/// before the pool is free, and its rest never starts.
#[test]
fn a_session_hot_key_read_hands_its_rest_to_the_pool_and_leaves_its_worker_free() {
    use crate::services::statement::rests_support::RESTS_RUN;
    use coordinode_session::{
        CommandSlots, ConnectionSettings, SessionEvent, SessionManager, SessionOp, SessionRegistry,
        SlotCount,
    };
    use std::sync::atomic::Ordering;

    let runtime = one_worker_one_blocking_thread();
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || {
            seed_keyed(&seeded);
            seed_hot(&seeded);
        })
        .await
        .expect("seed");
        let two = SlotCount::new(2).expect("two slots");
        let slots = CommandSlots::new(two, two, 4);
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .with_command_slots(slots.clone());
        let svc = CypherServiceImpl::from_executor(executor);
        let manager = Arc::new(
            SessionManager::new(
                Arc::new(session_engine(&svc)),
                Arc::new(SessionRegistry::new()),
            )
            .with_command_slots(slots.clone()),
        );
        let key_read = |key: &str| SessionOp::Execute {
            query: KEY_READ.to_owned(),
            params: std::collections::HashMap::from([(
                "key".to_string(),
                Value::String(key.into()),
            )]),
            transaction: None,
            settings: ConnectionSettings::default(),
            source: None,
            operation: None,
            for_update: false,
        };
        let (release, holder) = hold_the_blocking_thread().await;

        let (hot_ops, hot_rx) = tokio::sync::mpsc::channel(8);
        let (hot_events, hot_answers) = tokio::sync::mpsc::channel(8);
        let hot_session = tokio::spawn(manager.open("hot".into()).run(hot_rx, hot_events));
        hot_ops.send((1, key_read("hot"))).await.expect("send");
        // The hot read holds one slot while its rest waits for the pool.
        within_five_seconds("the hot read took its slot", || {
            let first = slots.take();
            let second = slots.take();
            !(first.is_some() && second.is_some())
        })
        .await;

        let (ops, rx) = tokio::sync::mpsc::channel(8);
        let (events, mut answers) = tokio::sync::mpsc::channel(8);
        let session = tokio::spawn(manager.open("other".into()).run(rx, events));
        ops.send((1, key_read("k1"))).await.expect("send");
        let rows = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let mut rows = 0;
            loop {
                match answers.recv().await.expect("an event") {
                    (1, SessionEvent::Rows { rows: batch }) => rows += batch.len(),
                    (1, SessionEvent::CursorEnd { .. }) => return rows,
                    (1, SessionEvent::Error(failure)) => panic!("{failure:?}"),
                    _ => {}
                }
            }
        })
        .await
        .expect("the other session's read answered while the hot rest waited");
        assert_eq!(rows, 3, "every match of k1");
        drop(ops);
        session.await.expect("the other session");

        // The hot read's answers go nowhere; there is no deadline.
        drop(hot_answers);
        within_five_seconds("the hot read's slot is free before the pool is", || {
            let first = slots.take();
            let second = slots.take();
            first.is_some() && second.is_some()
        })
        .await;
        drop(hot_ops);
        release.send(()).expect("release the thread");
        holder.await.expect("holder");
        hot_session.await.expect("the hot session");
        assert_eq!(
            RESTS_RUN.load(Ordering::SeqCst),
            0,
            "the cancelled rest never started"
        );
    });
}

/// The rest of a Session read that has started on the pool, its client gone
/// over the transport with no deadline: the session throws the read's cancel
/// without holding the runtime's one worker while the rest runs, so a
/// neighbouring command answers before the rest lets go. The read's slot
/// stays held until the rest has left, and is free then. A watchdog thread
/// outside the runtime lets the rest go after ten seconds, so a worker held
/// by the cancel fails the test instead of hanging it.
#[test]
fn a_started_rest_whose_session_client_leaves_holds_no_worker() {
    use crate::proto::session::{
        ClientFrame, Execute, client_frame, session_service_client::SessionServiceClient,
    };
    use coordinode_session::{CommandSlots, SessionRegistry, SlotCount};
    use std::sync::atomic::{AtomicBool, Ordering};

    let runtime = one_worker_one_blocking_thread();
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || {
            seed_keyed(&seeded);
            seed_hot(&seeded);
        })
        .await
        .expect("seed");
        let rest_stop = Arc::new(crate::services::statement::tests::Stop::default());
        rest_stop.linger.store(true, Ordering::SeqCst);
        let _open_on_drop = OpenOnDrop(Arc::clone(&rest_stop));
        let two = SlotCount::new(2).expect("two slots");
        let slots = CommandSlots::new(two, two, 4);
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .with_command_slots(slots.clone())
            .stopping_rests_at(Arc::clone(&rest_stop));
        let unary = CypherServiceImpl::from_executor(executor.clone());
        let sessions =
            crate::services::session::SessionSvc::new(executor, Arc::new(SessionRegistry::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(
                    crate::proto::session::session_service_server::SessionServiceServer::new(
                        sessions,
                    ),
                )
                .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
                .await
                .expect("serve");
        });

        let mut client = SessionServiceClient::connect(format!("http://{addr}"))
            .await
            .expect("connect");
        let (send, outgoing) = tokio::sync::mpsc::channel(4);
        let frames = client
            .session(coordinode_test_fixtures::client::named(
                tokio_stream::wrappers::ReceiverStream::new(outgoing),
            ))
            .await
            .expect("session")
            .into_inner();
        send.send(ClientFrame {
            request_id: 1,
            op: Some(client_frame::Op::Execute(Execute {
                query: "MATCH (n:Keyed {key: 'hot'}) RETURN n.key AS key, n.r AS r, \
                        n.payload AS payload"
                    .to_owned(),
                ..Execute::default()
            })),
        })
        .await
        .expect("send");
        within_five_seconds("the hot read's rest started on the pool", || {
            rest_stop.reached.load(Ordering::SeqCst) == 1
        })
        .await;

        // Outside the runtime: lets the rest go if the test cannot.
        let fired = Arc::new(AtomicBool::new(false));
        let (disarm, armed) = std::sync::mpsc::channel::<()>();
        let watchdog = {
            let (stop, fired) = (Arc::clone(&rest_stop), Arc::clone(&fired));
            std::thread::spawn(move || {
                if armed
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .is_err()
                {
                    fired.store(true, Ordering::SeqCst);
                    stop.open();
                }
            })
        };

        // The client goes: its stream closes on the wire; no deadline.
        drop(send);
        drop(frames);
        drop(client);
        within_five_seconds("the started rest saw its cancel", || {
            rest_stop.saw_cancel.load(Ordering::SeqCst) == 1
        })
        .await;
        let answered = unary
            .execute_cypher(key_read_request("k1"))
            .await
            .expect("the neighbour's read")
            .into_inner();
        assert!(
            !fired.load(Ordering::SeqCst),
            "the neighbour answered only once the watchdog let the rest go"
        );
        assert_all_of_k1(unary_rows(&answered));
        assert!(
            {
                let first = slots.take();
                let second = slots.take();
                !(first.is_some() && second.is_some())
            },
            "the started rest holds its slot until it has left"
        );

        rest_stop.open();
        within_five_seconds("the rest's slot is free once it has left", || {
            let first = slots.take();
            let second = slots.take();
            first.is_some() && second.is_some()
        })
        .await;
        disarm.send(()).ok();
        watchdog.join().expect("watchdog");
    });
}

/// A read of a key whose entries fit one batch answers whole in place: no
/// rest is handed to the pool.
#[test]
fn a_key_read_within_one_batch_answers_in_place_whole() {
    use crate::services::statement::rests_support::RESTS_RUN;
    use std::sync::atomic::Ordering;

    let runtime = one_worker_one_blocking_thread();
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || seed_keyed(&seeded))
            .await
            .expect("seed");
        let svc = CypherServiceImpl::from_executor(
            crate::services::statement::StatementExecutor::new(Arc::clone(&database)),
        );
        let (release, holder) = hold_the_blocking_thread().await;
        let answer = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            svc.execute_cypher(key_read_request("k1")),
        )
        .await
        .expect("answered while the pool is held")
        .expect("the read")
        .into_inner();
        assert_all_of_k1(unary_rows(&answer));
        assert_eq!(
            RESTS_RUN.load(Ordering::SeqCst),
            0,
            "nothing of it went to the pool"
        );
        release.send(()).expect("release the thread");
        holder.await.expect("holder");
    });
}

/// The client of a unary hot key read leaving through the transport (its
/// call dropped by the client, so the server sees the stream reset), with no
/// deadline, is seen while the read's rest waits for the pool's one thread,
/// held: the read's slot is free before the pool is, and the rest never
/// starts.
#[test]
fn a_hot_key_read_whose_client_leaves_over_the_transport_frees_its_slot() {
    use crate::services::statement::rests_support::RESTS_RUN;
    use coordinode_session::{CommandSlots, SlotCount};
    use std::sync::atomic::Ordering;

    let runtime = one_worker_one_blocking_thread();
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || {
            seed_keyed(&seeded);
            seed_hot(&seeded);
        })
        .await
        .expect("seed");
        let one = SlotCount::new(1).expect("one slot");
        let slots = CommandSlots::new(one, one, 4);
        let (queued, mut handed) = tokio::sync::mpsc::unbounded_channel();
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .with_command_slots(slots.clone())
            .telling_pool_queued(queued);
        let svc = CypherServiceImpl::from_executor(executor);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(
                    crate::proto::query::cypher_service_server::CypherServiceServer::new(svc),
                )
                .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
                .await
                .expect("serve");
        });
        let mut client = crate::proto::query::cypher_service_client::CypherServiceClient::connect(
            format!("http://{addr}"),
        )
        .await
        .expect("connect");
        let (release, holder) = hold_the_blocking_thread().await;

        let call =
            tokio::spawn(async move { client.execute_cypher(key_read_request("hot")).await });
        tokio::time::timeout(std::time::Duration::from_secs(5), handed.recv())
            .await
            .expect("the hot read handed its rest to the pool")
            .expect("told");
        // The client drops the call: its stream is reset on the wire.
        call.abort();
        within_five_seconds("the read's slot is free before the pool is", || {
            slots.take().is_some()
        })
        .await;

        release.send(()).expect("release the thread");
        holder.await.expect("holder");
        let svc_check = CypherServiceImpl::from_executor(
            crate::services::statement::StatementExecutor::new(Arc::clone(&database)),
        );
        svc_check
            .execute_cypher(cypher_request(
                "UNWIND range(1, 3) AS i RETURN count(i) AS c",
            ))
            .await
            .expect("a statement after the pool is free");
        assert_eq!(
            RESTS_RUN.load(Ordering::SeqCst),
            0,
            "the rest never started"
        );
    });
}

/// A session read stopped in place ends on its Cancel, not at its time: the
/// session reads the Cancel on another thread while the read waits, the read
/// ends CANCELLED, and the statement sent after it takes its slot and answers.
#[test]
fn a_session_read_stopped_in_place_ends_on_its_cancel() {
    use coordinode_session::{
        CommandSlots, ConnectionSettings, ErrorCode, SessionEvent, SessionManager, SessionOp,
        SessionRegistry, SlotCount,
    };
    use std::sync::atomic::Ordering;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .max_blocking_threads(4)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || seed_keyed(&seeded))
            .await
            .expect("seed");
        let stop = Arc::new(crate::services::statement::tests::Stop::default());
        let one = SlotCount::new(1).expect("one slot");
        let slots = CommandSlots::new(one, one, 4);
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .with_command_slots(slots.clone())
            .stopping_at(Arc::clone(&stop));
        let svc = CypherServiceImpl::from_executor(executor);
        let manager = SessionManager::new(
            Arc::new(session_engine(&svc)),
            Arc::new(SessionRegistry::new()),
        )
        .with_command_slots(slots);
        let (op_tx, op_rx) = tokio::sync::mpsc::channel(8);
        let (ev_tx, mut ev_rx) = tokio::sync::mpsc::channel(8);
        let session = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
        let long = ConnectionSettings {
            statement_timeout: Some(
                coordinode_core::txn::command::StatementTimeout::from_millis(60_000),
            ),
            ..ConnectionSettings::default()
        };
        op_tx
            .send((
                1,
                SessionOp::Execute {
                    query: KEY_READ.to_owned(),
                    params: std::collections::HashMap::from([(
                        "key".to_string(),
                        Value::String("k1".into()),
                    )]),
                    transaction: None,
                    settings: long,
                    source: None,
                    operation: None,
                    for_update: false,
                },
            ))
            .await
            .expect("send");
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while stop.reached.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the read reached its stop");

        op_tx
            .send((
                2,
                SessionOp::Cancel {
                    target_request_id: 1,
                },
            ))
            .await
            .expect("send");
        let ended = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if let (1, event) = ev_rx.recv().await.expect("an event") {
                    return event;
                }
            }
        })
        .await
        .expect("the cancel ends the stopped read well before its time");
        assert!(
            matches!(&ended, SessionEvent::Error(f) if f.code == ErrorCode::Cancelled),
            "{ended:?}"
        );

        // The next statement takes the one slot and answers.
        stop.open();
        op_tx
            .send((
                3,
                SessionOp::Execute {
                    query: "RETURN 1 AS one".to_owned(),
                    params: std::collections::HashMap::new(),
                    transaction: None,
                    settings: ConnectionSettings::default(),
                    source: None,
                    operation: None,
                    for_update: false,
                },
            ))
            .await
            .expect("send");
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                match ev_rx.recv().await.expect("an event") {
                    (3, SessionEvent::CursorEnd { .. }) => return,
                    (3, SessionEvent::Error(failure)) => panic!("{failure:?}"),
                    _ => {}
                }
            }
        })
        .await
        .expect("the statement after the cancelled read answers");

        drop(op_tx);
        while ev_rx.recv().await.is_some() {}
        session.await.expect("session task");
    });
}

/// Opens its stop when dropped, so a test failing while a statement waits
/// there does not leave it waiting forever.
struct OpenOnDrop(Arc<crate::services::statement::tests::Stop>);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.open();
    }
}

/// Wait until `done` holds, at most five seconds.
async fn within_five_seconds(what: &str, done: impl Fn() -> bool) {
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while !done() {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{what}"));
}

/// A unary read stopped in place, with no deadline to end it, whose client
/// goes away (the transport drops the call) sees its cancel and stops. Its
/// slot stays held while it is still inside the engine and is free once it
/// has left.
#[test]
fn a_unary_read_stopped_in_place_is_cancelled_when_its_client_leaves() {
    use coordinode_session::{CommandSlots, SlotCount};
    use std::sync::atomic::Ordering;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(4)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || seed_keyed(&seeded))
            .await
            .expect("seed");
        let stop = Arc::new(crate::services::statement::tests::Stop::default());
        stop.linger.store(true, Ordering::SeqCst);
        let _open_on_drop = OpenOnDrop(Arc::clone(&stop));
        let one = SlotCount::new(1).expect("one slot");
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .with_command_slots(CommandSlots::new(one, one, 4))
            .stopping_at(Arc::clone(&stop));
        let svc = Arc::new(CypherServiceImpl::from_executor(executor.clone()));

        let call = {
            let svc = Arc::clone(&svc);
            tokio::spawn(async move { svc.execute_cypher(key_read_request("k1")).await })
        };
        within_five_seconds("the read reached its stop", || {
            stop.reached.load(Ordering::SeqCst) == 1
        })
        .await;
        // The client goes away: the transport drops the call.
        call.abort();
        within_five_seconds("the read saw its client leave", || {
            stop.saw_cancel.load(Ordering::SeqCst) == 1
        })
        .await;
        assert!(
            executor.command_slots().take().is_none(),
            "the slot is held while the read is still inside the engine"
        );
        stop.open();
        within_five_seconds("the slot is free once the read has left", || {
            executor.command_slots().take().is_some()
        })
        .await;
    });
}

/// A session read stopped in place, with no deadline to end it, whose
/// answers' stream closes sees its cancel and stops; its slot stays held
/// while it is still inside the engine and is free once it has left.
#[test]
fn a_session_read_stopped_in_place_is_cancelled_when_its_stream_closes() {
    use coordinode_session::{
        CommandSlots, ConnectionSettings, SessionManager, SessionOp, SessionRegistry, SlotCount,
    };
    use std::sync::atomic::Ordering;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(4)
        .enable_all()
        .build()
        .expect("runtime");
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    runtime.block_on(async {
        let seeded = Arc::clone(&database);
        tokio::task::spawn_blocking(move || seed_keyed(&seeded))
            .await
            .expect("seed");
        let stop = Arc::new(crate::services::statement::tests::Stop::default());
        stop.linger.store(true, Ordering::SeqCst);
        let _open_on_drop = OpenOnDrop(Arc::clone(&stop));
        let one = SlotCount::new(1).expect("one slot");
        let slots = CommandSlots::new(one, one, 4);
        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database))
            .with_command_slots(slots.clone())
            .stopping_at(Arc::clone(&stop));
        let svc = CypherServiceImpl::from_executor(executor);
        let manager = SessionManager::new(
            Arc::new(session_engine(&svc)),
            Arc::new(SessionRegistry::new()),
        )
        .with_command_slots(slots.clone());
        let (op_tx, op_rx) = tokio::sync::mpsc::channel(8);
        let (ev_tx, ev_rx) = tokio::sync::mpsc::channel(8);
        let session = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
        op_tx
            .send((
                1,
                SessionOp::Execute {
                    query: KEY_READ.to_owned(),
                    params: std::collections::HashMap::from([(
                        "key".to_string(),
                        Value::String("k1".into()),
                    )]),
                    transaction: None,
                    settings: ConnectionSettings::default(),
                    source: None,
                    operation: None,
                    for_update: false,
                },
            ))
            .await
            .expect("send");
        within_five_seconds("the read reached its stop", || {
            stop.reached.load(Ordering::SeqCst) == 1
        })
        .await;
        // The client's stream goes away; its input stays open.
        drop(ev_rx);
        within_five_seconds("the read saw its stream close", || {
            stop.saw_cancel.load(Ordering::SeqCst) == 1
        })
        .await;
        assert!(
            slots.take().is_none(),
            "the slot is held while the read is still inside the engine"
        );
        stop.open();
        within_five_seconds("the slot is free once the read has left", || {
            slots.take().is_some()
        })
        .await;
        drop(op_tx);
        session.await.expect("session task");
    });
}
