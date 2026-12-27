use std::time::Instant;

use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_modality::{IndexState, IndexStore as _, LocalIndexStore};
use coordinode_query::index::{BuildPhase, BuildState, BuildStatus};
use coordinode_raft::proposal::RaftProposalPipeline;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::Deployment;
use coordinode_test_fixtures::alloc_port;

use super::*;
use crate::db::StatementOptions;

/// The CA the members of these tests are issued their identities by.
static PKI: std::sync::LazyLock<coordinode_test_fixtures::TestPki> =
    std::sync::LazyLock::new(coordinode_test_fixtures::TestPki::new);

struct Member {
    db: Arc<parking_lot::RwLock<Database>>,
    node: Arc<RaftNode>,
    port: u16,
    /// Held so the resumer keeps running: a dropped sender stops it.
    _stop: watch::Sender<bool>,
    _dir: tempfile::TempDir,
}

/// Open member `node_id` on `port`: the founder of a group, or a node
/// joining `founder`'s, which adds it as a learner; a joiner's database
/// opens once its namespace has arrived.
async fn open_member(node_id: u64, port: u16, founder: Option<&Member>) -> Member {
    let dir = tempfile::tempdir().unwrap();
    let oracle = Arc::new(TimestampOracle::new());
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let deployment = Deployment::open_with_oracle(&config, Arc::clone(&oracle)).unwrap();
    // A founder starts the store's namespace; a joiner receives its group's.
    let engine = Arc::new(match founder {
        None => deployment.single_store().unwrap(),
        Some(_) => deployment.member_engine(),
    });
    let listen: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let connections = PKI.connections(node_id);
    let node = Arc::new(match founder {
        None => RaftNode::open_cluster(
            node_id,
            Arc::clone(&engine),
            listen,
            format!("127.0.0.1:{port}"),
            connections,
        )
        .await
        .unwrap(),
        Some(founder) => {
            let enrollment = founder
                .node
                .enrollment(format!("127.0.0.1:{}", founder.port))
                .unwrap();
            let node = RaftNode::open_joining(
                node_id,
                Arc::clone(&engine),
                listen,
                connections,
                enrollment,
            )
            .await
            .unwrap();
            await_leader(founder).await;
            founder
                .node
                .add_node(node_id, format!("127.0.0.1:{port}"), PKI.identity(node_id))
                .await
                .unwrap();
            let mut applied = node.subscribe_applied();
            while !engine.try_bind().unwrap() {
                applied.changed().await.unwrap();
            }
            node
        }
    });
    let pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline> =
        Arc::new(RaftProposalPipeline::new(Arc::clone(node.raft())));
    let db = Database::from_engine(dir.path(), engine, oracle, pipeline).unwrap();
    let db = Arc::new(parking_lot::RwLock::new(db));
    let stop = watch::Sender::new(false);
    spawn_index_build_resumer(Arc::clone(&db), Arc::clone(&node), None, stop.subscribe());
    Member {
        db,
        node,
        port,
        _stop: stop,
        _dir: dir,
    }
}

/// The build of the index named `name` as `member` lists it, once `accept`
/// holds for it.
async fn await_build(
    member: &Member,
    name: &str,
    accept: impl Fn(&BuildStatus) -> bool,
) -> BuildStatus {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let found = {
            let db = member.db.read();
            let id = LocalIndexStore::new(db.engine())
                .resolve_name(name)
                .unwrap();
            db.index_build_status()
                .unwrap()
                .into_iter()
                .find(|s| s.record.as_ref().is_some_and(|r| Some(r.index) == id) && accept(s))
        };
        if let Some(status) = found {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "the build of {name} never got there"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn is_published(s: &BuildStatus) -> bool {
    s.record.as_ref().map(|r| &r.state) == Some(&BuildState::Published)
}

async fn await_leader(member: &Member) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while member.node.current_leader() != Some(member.node.node_id()) {
        assert!(Instant::now() < deadline, "never led");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Start `CREATE INDEX <name> ON :User(<property>)` on `member` in a thread
/// of its own, as a client whose statement waits for the build.
fn create_index(
    member: &Member,
    name: &str,
    property: &str,
) -> std::thread::JoinHandle<Result<(), String>> {
    let db = Arc::clone(&member.db);
    let statement = format!("CREATE INDEX {name} ON :User({property})");
    std::thread::spawn(move || {
        db.read()
            .execute_cypher_shared(&statement, None, None, None, None)
            .map(|_| ())
            .map_err(|e| e.to_string())
    })
}

/// Hand the lead from `from`, whose build of `name` waits behind a
/// transaction older than its index, to `to`, and wait for `to` to publish
/// the index. The executor on `from` stays fenced off; its statement learns
/// the published outcome once the older transaction ends.
async fn hand_over_a_held_build(from: &Member, to: &Member, name: &str, property: &str) {
    let older = from.db.read().begin_transaction().unwrap();
    let created = create_index(from, name, property);
    let held = await_build(from, name, |s| {
        s.phase == Some(BuildPhase::AwaitingOlderTransactions)
    })
    .await;
    await_build(to, name, |s| {
        s.generation == held.generation
            && matches!(
                s.record.as_ref().map(|r| &r.state),
                Some(BuildState::Running { .. })
            )
    })
    .await;

    // A transfer is a request: on a busy host it can outlive an election
    // timeout, and `from`, which stops sending heartbeats while it hands
    // over, then stands again and wins. It is asked again until `to` leads.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match from.node.transfer_leadership_to(to.node.node_id()).await {
            Ok(()) => break,
            Err(coordinode_raft::cluster::RaftNodeError::TransferSuperseded { leader, .. })
                if leader == from.node.node_id() => {}
            Err(coordinode_raft::cluster::RaftNodeError::TransferTimeout { .. }) => {}
            Err(e) => panic!("handing the lead to {}: {e}", to.node.node_id()),
        }
        assert!(
            Instant::now() < deadline,
            "the lead never reached {}",
            to.node.node_id()
        );
    }
    await_build(to, name, is_published).await;
    from.db.read().rollback_transaction(older).unwrap();
    let statement = tokio::task::spawn_blocking(move || created.join().unwrap())
        .await
        .unwrap();
    assert_eq!(
        statement,
        Ok(()),
        "the old leader's statement learns the outcome"
    );

    for member in [from, to] {
        await_build(member, name, is_published).await;
        let db = member.db.read();
        let store = LocalIndexStore::new(db.engine());
        let id = store.resolve_name(name).unwrap().unwrap();
        assert_eq!(
            store.load_definition(id).unwrap().unwrap().state,
            IndexState::Ready
        );
    }
}

/// A repair a build makes on the leader is a replicated write: a follower
/// holds the renamed value, the build's repair record and count, and the
/// index the build published, with each node's own value.
#[tokio::test(flavor = "multi_thread")]
async fn a_repair_on_the_leader_reaches_a_follower() {
    let (p1, p2) = (alloc_port(), alloc_port());
    let m1 = open_member(1, p1, None).await;
    let m2 = open_member(2, p2, Some(&m1)).await;
    m1.node.change_membership(vec![1, 2]).await.unwrap();
    m1.db
        .write()
        .execute_cypher("CREATE (:User {email: 'same@x'}), (:User {email: 'same@x'})")
        .unwrap();

    let db = Arc::clone(&m1.db);
    let rows = tokio::task::spawn_blocking(move || {
        db.read().execute_cypher_shared(
            "CREATE UNIQUE INDEX user_email ON :User(email) ON DUPLICATE RENAME email",
            None,
            None,
            None,
            None,
        )
    })
    .await
    .unwrap()
    .unwrap();
    let operation = match rows.rows.first().and_then(|r| r.get("operation")) {
        Some(coordinode_core::graph::types::Value::Int(op)) => {
            coordinode_query::index::GenerationId::from_raw(u64::try_from(*op).unwrap())
        }
        other => panic!("operation: {other:?}"),
    };
    await_build(&m2, "user_email", is_published).await;

    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let repairs = m2.db.read().index_build_repairs(operation).unwrap();
        if repairs.len() == 1 {
            let new = repairs[0].new.clone();
            let rows = m2
                .db
                .write()
                .execute_cypher(&format!("MATCH (u:User) WHERE u.email = '{new}' RETURN u"))
                .unwrap();
            assert_eq!(rows.len(), 1, "the follower holds the renamed node");
            let same = m2
                .db
                .write()
                .execute_cypher("MATCH (u:User) WHERE u.email = 'same@x' RETURN u")
                .unwrap();
            assert_eq!(same.len(), 1, "one holder keeps the value");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the repair never reached the follower"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// A unique build that repaired one duplicate and was published while the
/// leader still owed its log an earlier timestamp: every entry since closes
/// nothing past that one.
struct PublishedUnderABound {
    held: HeldBound,
    owed_at: u64,
    follower: Member,
    /// Held so the group keeps its leader.
    leader: Member,
    operation: coordinode_query::index::GenerationId,
    repair: coordinode_query::index::DuplicateRepairRecord,
    /// The commit that renamed the node, as the follower holds it.
    version: u64,
}

/// The timestamp a leader owes its log, and the statement answered only once
/// the leader's view covers what it published, which that timestamp prevents.
/// Dropped, it lets the statement go on, whatever ended the test.
struct HeldBound {
    owed: coordinode_storage::engine::pending::Unlogged,
    created: std::thread::JoinHandle<Result<(), crate::DatabaseError>>,
}

impl HeldBound {
    /// Let the bounds pass the timestamp, then take the statement's answer.
    async fn release(self) {
        let Self { owed, created } = self;
        drop(owed);
        tokio::task::spawn_blocking(move || created.join().unwrap())
            .await
            .unwrap()
            .unwrap();
    }
}

impl PublishedUnderABound {
    async fn build() -> Self {
        let (p1, p2) = (alloc_port(), alloc_port());
        let leader = open_member(1, p1, None).await;
        let follower = open_member(2, p2, Some(&leader)).await;
        leader.node.change_membership(vec![1, 2]).await.unwrap();
        leader
            .db
            .write()
            .execute_cypher("CREATE (:User {email: 'same@x'}), (:User {email: 'same@x'})")
            .unwrap();

        // The build waits here, before it reads a node, until the timestamp
        // is owed.
        let older = leader.db.read().begin_transaction().unwrap();
        let db = Arc::clone(&leader.db);
        let created = std::thread::spawn(move || {
            db.read()
                .execute_cypher_shared(
                    "CREATE UNIQUE INDEX user_email ON :User(email) ON DUPLICATE RENAME email",
                    None,
                    None,
                    None,
                    None,
                )
                .map(drop)
        });
        let waiting = await_build(&leader, "user_email", |s| {
            s.phase == Some(BuildPhase::AwaitingOlderTransactions)
        })
        .await;
        let written = leader.db.read().causal_receipt();
        covered(&follower, written).await;

        let engine = leader.db.read().engine_shared();
        let oracle = Arc::clone(leader.db.read().oracle());
        let (owed_at, owed) = engine.pending_commits().obligate(|| oracle.next().as_raw());
        let held = HeldBound { owed, created };
        leader.db.read().rollback_transaction(older).unwrap();
        await_build(&follower, "user_email", is_published).await;

        let (repair, version) = {
            let db = follower.db.read();
            // As applied, which the follower's view does not hold yet.
            let mut repairs = LocalIndexStore::new(db.engine())
                .list_repairs(waiting.generation)
                .unwrap();
            assert_eq!(repairs.len(), 1, "one duplicate: {repairs:?}");
            let repair = repairs.remove(0);
            let node = coordinode_core::graph::node::NodeId::from_raw(repair.node);
            let version = db.node_version(node).unwrap().unwrap();
            (repair, version)
        };
        Self {
            held,
            owed_at,
            follower,
            leader,
            operation: waiting.generation,
            repair,
            version,
        }
    }
}

/// Wait until every view `member` takes holds the commits at or below `ts`.
async fn covered(member: &Member, ts: u64) {
    let whole = {
        let db = member.db.read();
        let engine = db.engine();
        engine
            .pending_commits()
            .whole_above(ts, engine.view_scope())
    };
    tokio::time::timeout(Duration::from_secs(30), whole)
        .await
        .expect("the member's view reaches the commit");
}

/// What a member's ordinary lookup of a repaired value found, and what the
/// snapshot that lookup read holds by other ways.
#[derive(Debug, PartialEq, Eq)]
struct RepairRead {
    /// How many nodes the lookup by the new value found.
    new_found: usize,
    /// How many a lookup by the old value finds on that snapshot.
    old_found: usize,
    /// The nodes with the new value, told from every node's own.
    new_scanned: usize,
    /// The repaired node's value, read by its id.
    by_id: Option<String>,
    /// Whether the node is there in the version the repair wrote.
    repaired_version: bool,
}

/// Look `repair`'s new value up on `member` as any client would, naming no
/// bound and in no transaction, then read the same snapshot by the old value,
/// by a scan and by the node's id. The snapshot is returned too.
fn read_repair(
    member: &Member,
    repair: &coordinode_query::index::DuplicateRepairRecord,
    version: u64,
) -> (RepairRead, u64) {
    use coordinode_core::graph::types::Value;
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};

    let db = member.db.read();
    let wanted = |value: Value| {
        Some(std::collections::HashMap::from([(
            "wanted".to_owned(),
            value,
        )]))
    };
    let (found, hold) = db
        .execute_cypher_shared_held(
            "MATCH (u:User) WHERE u.email = $wanted RETURN u",
            wanted(Value::String(repair.new.clone())),
            None,
            &StatementOptions::default(),
        )
        .unwrap();
    // Exclusive: a named timestamp includes the commit at it.
    let snapshot = hold.snapshot().unwrap();
    let there = StatementOptions {
        read_concern: Some(ReadConcern {
            level: ReadConcernLevel::Snapshot,
            at_timestamp: Some(snapshot - 1),
            ..ReadConcern::default()
        }),
        ..StatementOptions::default()
    };
    let emails = |filter: &str, value: Value| -> Vec<Option<String>> {
        let query = format!("MATCH (u:User) {filter} RETURN u.email AS email");
        let (read, _) = db
            .execute_cypher_shared_held(&query, wanted(value), None, &there)
            .unwrap();
        read.rows
            .iter()
            .map(|row| match row.get("email") {
                Some(Value::String(email)) => Some(email.clone()),
                _ => None,
            })
            .collect()
    };
    let old = Value::String(repair.old.clone());
    let id = Value::Int(i64::try_from(repair.node).unwrap());
    let node = coordinode_core::graph::node::NodeId::from_raw(repair.node);
    let read = RepairRead {
        new_found: found.rows.len(),
        old_found: emails("WHERE u.email = $wanted", old).len(),
        new_scanned: emails("", Value::Null)
            .iter()
            .filter(|email| email.as_deref() == Some(repair.new.as_str()))
            .count(),
        by_id: emails("WHERE id(u) = $wanted", id)
            .into_iter()
            .next()
            .flatten(),
        repaired_version: db.node_version_held(&hold, node).unwrap() == Some(version),
    };
    (read, snapshot)
}

/// A follower shows a build published, with its repair recorded, while its
/// view still ends before the repair: the leader owes its log an earlier
/// timestamp, so no entry closes past it. An ordinary lookup there answers
/// whole at the earlier view; once the view covers the repair, the same
/// lookup finds the renamed node, and one node keeps the old value.
#[tokio::test(flavor = "multi_thread")]
async fn a_published_repair_is_read_once_the_followers_view_covers_it() {
    let published = PublishedUnderABound::build().await;
    let PublishedUnderABound {
        follower,
        repair,
        version,
        owed_at,
        ..
    } = &published;
    assert!(version > owed_at, "the repair is past what is owed");

    let (before, snapshot) = read_repair(follower, repair, *version);
    assert!(
        snapshot <= *version,
        "the view ends at {snapshot}, before the repair at {version}"
    );
    assert_eq!(
        before,
        RepairRead {
            new_found: 0,
            old_found: 2,
            new_scanned: 0,
            by_id: Some(repair.old.clone()),
            repaired_version: false,
        }
    );

    let PublishedUnderABound {
        follower,
        leader: _leader,
        repair,
        version,
        held,
        ..
    } = published;
    held.release().await;
    covered(&follower, version).await;
    let (after, snapshot) = read_repair(&follower, &repair, version);
    assert!(
        snapshot > version,
        "the view ends at {snapshot}, past the repair at {version}"
    );
    assert_eq!(
        after,
        RepairRead {
            new_found: 1,
            old_found: 1,
            new_scanned: 1,
            by_id: Some(repair.new.clone()),
            repaired_version: true,
        }
    );
}

/// One statement listing a build's repairs and reading the nodes they name
/// reads both on one snapshot: a repair it lists is in the node it reads.
/// Bug prevented: the records came from the latest state and the nodes from
/// the statement's view, so a follower paired a repair with the value it had
/// replaced.
#[tokio::test(flavor = "multi_thread")]
async fn a_statement_reads_repairs_and_their_nodes_on_one_snapshot() {
    use coordinode_core::graph::types::Value;

    let PublishedUnderABound {
        follower,
        leader: _leader,
        operation,
        repair,
        version,
        held,
        ..
    } = PublishedUnderABound::build().await;
    let listed = || -> Vec<(Value, Value)> {
        let query = format!(
            "CALL db.indexBuildRepairs({}) YIELD node, newValue \
             MATCH (u:User) WHERE id(u) = node \
             RETURN newValue, u.email AS email",
            operation.as_raw()
        );
        let db = follower.db.read();
        db.execute_cypher_shared(&query, None, None, None, None)
            .unwrap()
            .rows
            .iter()
            .map(|row| (row["newValue"].clone(), row["email"].clone()))
            .collect()
    };
    assert_eq!(listed(), [], "the view ends before the repair");

    held.release().await;
    covered(&follower, version).await;
    let new = Value::String(repair.new);
    assert_eq!(listed(), [(new.clone(), new)]);
}

/// A repair a member lists is there for the client's next ordinary lookup on
/// it, which names no bound: the listing shows what the member's view holds,
/// not what it has merely applied.
/// Bug prevented: a follower listed a repair its view did not cover yet, and
/// the lookup by the new value that followed found nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_repair_a_member_lists_is_found_by_the_next_lookup() {
    let PublishedUnderABound {
        follower,
        leader: _leader,
        operation,
        repair,
        version,
        held,
        ..
    } = PublishedUnderABound::build().await;
    // The calls a client makes one after the other: the listing, then the
    // lookups by the new value and by the old one. All three are taken
    // before any is judged, so a disagreement shows whole.
    let read = || {
        let listed = follower.db.read().index_build_repairs(operation).unwrap();
        let found = |email: &str| {
            follower
                .db
                .write()
                .execute_cypher(&format!(
                    "MATCH (u:User) WHERE u.email = '{email}' RETURN u"
                ))
                .unwrap()
                .len()
        };
        (listed.len(), found(&repair.new), found(&repair.old))
    };
    assert_eq!(read(), (0, 0, 2), "applied, and past the view");

    held.release().await;
    covered(&follower, version).await;
    assert_eq!(read(), (1, 1, 1), "within the view");
}

/// A build the leader held when it handed the lead over is finished by the
/// new leader. The lead then moves back with another build held, and the
/// first member, leading for the second time, finishes that one: the
/// resumer looks on every lead, not only the first.
#[tokio::test(flavor = "multi_thread")]
async fn every_new_leader_finishes_the_build_the_old_one_held() {
    let (p1, p2) = (alloc_port(), alloc_port());
    let m1 = open_member(1, p1, None).await;
    let m2 = open_member(2, p2, Some(&m1)).await;
    m1.node.change_membership(vec![1, 2]).await.unwrap();
    m1.db
        .write()
        .execute_cypher(
            "CREATE (:User {email: 'a@x', name: 'A'}), (:User {email: 'b@x', name: 'B'})",
        )
        .unwrap();

    hand_over_a_held_build(&m1, &m2, "user_email", "email").await;
    await_leader(&m2).await;
    hand_over_a_held_build(&m2, &m1, "user_name", "name").await;

    let rows = m1
        .db
        .write()
        .execute_cypher("MATCH (u:User) WHERE u.email = 'a@x' AND u.name = 'A' RETURN u")
        .unwrap();
    assert_eq!(rows.len(), 1);
}

/// Wait until `tx` has ended, at most a deadline far past any reaper pass:
/// the reaper runs on a busy host's schedule, so a fixed sleep would measure
/// the host rather than the reaper.
async fn until_ended(db: &Arc<parking_lot::RwLock<Database>>, tx: crate::TransactionId) {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while db.read().interactive_end_of(&tx).is_none() && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Whether `tx` was ended by the idle timeout: its commit is refused as such.
fn idle_expired(db: &Arc<parking_lot::RwLock<Database>>, tx: crate::TransactionId) -> bool {
    matches!(
        db.read().commit_transaction(tx),
        Err(crate::DatabaseError::TransactionAborted {
            end: crate::TransactionEnd::IdleExpired,
            ..
        })
    )
}

/// A transaction the client walked away from is rolled back by the reaper
/// alone, with no later begin to trigger a sweep: it pins a snapshot and
/// buffered writes for as long as it stays open. The reaper then stops when
/// told to.
#[tokio::test(flavor = "multi_thread")]
async fn an_abandoned_transaction_is_rolled_back_without_further_traffic() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.set_interactive_idle_timeout(Duration::from_millis(50));
    let tx = db.begin_transaction().unwrap();
    db.execute_in_transaction(tx, "CREATE (n:Abandoned {k: 1})", None)
        .unwrap();
    let database = Arc::new(parking_lot::RwLock::new(db));

    let stop = watch::Sender::new(false);
    let reaper = spawn_idle_reaper(
        Arc::clone(&database),
        Arc::new(tokio::sync::Notify::new()),
        Duration::from_millis(20),
        stop.subscribe(),
    );
    until_ended(&database, tx).await;
    stop.send_replace(true);
    tokio::time::timeout(Duration::from_secs(5), reaper)
        .await
        .expect("the reaper stops when told to")
        .unwrap();

    assert!(
        idle_expired(&database, tx),
        "the idle transaction is still open after the reaper ran"
    );
    let rows = database
        .write()
        .execute_cypher("MATCH (n:Abandoned) RETURN n")
        .unwrap();
    assert!(rows.is_empty(), "the abandoned write took effect");
}

/// With no transaction open the reaper sleeps until one begins; the begin hook
/// wakes it, and the transaction opened then is still reaped once idle.
#[tokio::test(flavor = "multi_thread")]
async fn a_transaction_begun_while_the_reaper_sleeps_is_reaped() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).unwrap();
    db.set_interactive_idle_timeout(Duration::from_millis(50));
    let begun = Arc::new(tokio::sync::Notify::new());
    let hook = Arc::clone(&begun);
    db.set_interactive_begun_hook(Arc::new(move || hook.notify_one()));
    let database = Arc::new(parking_lot::RwLock::new(db));

    let stop = watch::Sender::new(false);
    let reaper = spawn_idle_reaper(
        Arc::clone(&database),
        begun,
        Duration::from_millis(20),
        stop.subscribe(),
    );
    // The reaper has found nothing open and is waiting for a begin.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let tx = database.read().begin_transaction().unwrap();
    until_ended(&database, tx).await;
    stop.send_replace(true);
    reaper.await.unwrap();

    assert!(
        idle_expired(&database, tx),
        "the transaction begun while the reaper slept is still open"
    );
}
