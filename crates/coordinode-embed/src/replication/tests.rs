use coordinode_core::graph::types::Value;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, Tier};

use super::*;

/// The CA the members of these tests are issued their identities by.
static PKI: std::sync::LazyLock<coordinode_test_fixtures::TestPki> =
    std::sync::LazyLock::new(coordinode_test_fixtures::TestPki::new);

fn storage(dir: &std::path::Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

/// Runs the write `query`; the receipt of its commit.
fn written(db: &ReplicatedDatabase, query: &str) -> u64 {
    let written = db
        .database()
        .write()
        .execute_cypher_full(query, None, None, None, None)
        .unwrap();
    written
        .commit_ts()
        .unwrap_or_else(|| panic!("{query}: committed nothing"))
}

/// The rows of `query` in the view a read takes that names no time, or in one
/// holding the commit at `after_ts`.
///
/// A write is read back by its receipt. The first node created after an open
/// makes the member take its next range of node ids in the background, and
/// that write, stamped earlier, can still be on its way through the log: a
/// read that names no time may then answer from below both.
fn read(
    db: &ReplicatedDatabase,
    query: &str,
    after_ts: Option<u64>,
) -> Vec<coordinode_query::executor::Row> {
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};
    let bounded = after_ts.map(|after_ts| ReadConcern {
        level: ReadConcernLevel::Majority,
        after_ts: Some(after_ts),
        ..ReadConcern::default()
    });
    let read = db
        .database()
        .write()
        .execute_cypher_full(query, None, None, bounded, None);
    read.unwrap().rows
}

/// A member alone needs no node certificate: it is its group's only voter
/// from its first open, leads, takes writes through its replicated pipeline,
/// and serves no network surface.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_alone_leads_and_takes_writes() {
    let dir = tempfile::tempdir().unwrap();
    let db = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    assert_eq!(db.leader(), Some(1));
    assert!(db.local_addr().is_none(), "no listener without peers");
    assert!(db.identity().is_none(), "no node identity without peers");

    let receipt = written(&db, "CREATE (:Thing {k: 1})");
    let rows = read(&db, "MATCH (t:Thing) RETURN t.k", Some(receipt));
    assert_eq!(rows.len(), 1);
    assert!(db.version_report().read_only.is_none(), "it serves writes");
    db.shutdown().await.unwrap();
}

/// A host holding the database (a write guard on its own clone of the
/// handle) does not hold the member's shutdown back: the consensus stops
/// while the guard is still held, and the shutdown ends once it is let go.
#[tokio::test(flavor = "multi_thread")]
async fn a_host_holding_the_database_does_not_hold_the_shutdown_back() {
    let dir = tempfile::tempdir().unwrap();
    let db = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    let node = Arc::clone(db.member().node());

    let (held_tx, held) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let holder = {
        let database = Arc::clone(db.database());
        std::thread::spawn(move || {
            let guard = database.write();
            held_tx.send(()).unwrap();
            // Let go on the test's word, or once the test is gone.
            released.recv().ok();
            drop(guard);
        })
    };
    held.recv().unwrap();

    let shutdown = tokio::spawn(db.shutdown());
    let stopped =
        tokio::time::timeout(std::time::Duration::from_secs(10), node.consensus_stopped()).await;
    // Let go before judging, so a shutdown held back does not hang the test.
    release.send(()).unwrap();
    holder.join().unwrap();
    match stopped {
        Ok(None) => {}
        Ok(Some(fatal)) => panic!("the consensus stopped on a fatal error: {fatal}"),
        Err(_) => panic!("the consensus did not stop while the host held the database"),
    }
    drop(node);
    tokio::time::timeout(std::time::Duration::from_secs(30), shutdown)
        .await
        .expect("the shutdown ends once the database is let go")
        .unwrap()
        .unwrap();
}

/// A member with peers and no address to serve them on is refused before
/// its store is opened: nothing would answer the group.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_with_peers_and_no_listener_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut options = MemberOptions::new(1);
    options.peering = Some(Peering {
        security: PKI.context(1),
        advertise: "127.0.0.1:1".to_string(),
        founding: Founding::Form { deployment: None },
        timeouts: PeerTimeouts::default(),
    });
    let refused = ReplicatedDatabase::open(&storage(dir.path()), options, None).await;
    assert!(
        matches!(refused, Err(ReplicationError::Listener { .. })),
        "refused for want of a listener, got {:?}",
        refused.as_ref().err()
    );
    // The store was never opened: the same directory opens at once.
    let reopened = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    reopened.shutdown().await.unwrap();
}

/// An open, non-replicated database becomes a member of a group on the same
/// store while the host runs: what it committed, through its journal and not
/// yet flushed, is all there under the replicated handle, which leads and
/// takes the next write through the log.
#[tokio::test(flavor = "multi_thread")]
async fn a_running_database_becomes_a_member_on_the_same_store() {
    let dir = tempfile::tempdir().unwrap();
    let mut alone = Database::open(dir.path()).unwrap();
    alone
        .execute_cypher("CREATE (:Before {k: 1}), (:Before {k: 2})")
        .unwrap();

    let db =
        ReplicatedDatabase::from_database(alone, &storage(dir.path()), MemberOptions::new(1), None)
            .await
            .unwrap();
    assert_eq!(db.leader(), Some(1));
    let before = db
        .database()
        .write()
        .execute_cypher("MATCH (n:Before) RETURN n")
        .unwrap();
    assert_eq!(before.len(), 2, "what the database held is all there");
    db.database()
        .write()
        .execute_cypher("CREATE (:After {k: 1})")
        .unwrap();
    db.shutdown().await.unwrap();

    // Reopened as a member, the store holds both, and its journal is gone:
    // the consensus log is what it opens from now.
    let db = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    for label in ["Before", "After"] {
        let rows = db
            .database()
            .write()
            .execute_cypher(&format!("MATCH (n:{label}) RETURN n"))
            .unwrap();
        assert!(!rows.is_empty(), "{label} survives the reopen");
    }
    db.shutdown().await.unwrap();
}

/// A member alone that stopped before its log closed its last commit shows
/// that commit to the first read after it opens again: the commit is in the
/// store, and so in the view.
/// Bug prevented: the read stood on the bound closed before the stop, and an
/// acknowledged write was missing until the next closing entry.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_reopened_before_its_log_closed_a_commit_shows_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    db.database()
        .write()
        .execute_cypher("CREATE (:Before {k: 1})")
        .unwrap();
    // A timestamp taken and never logged keeps every bound of this run below
    // the next commit, as a stop right after that commit does.
    let engine = Arc::clone(&db.member.engine);
    let (held_at, held) = engine
        .pending_commits()
        .obligate(|| db.member.oracle.next().as_raw());
    db.database()
        .write()
        .execute_cypher("CREATE (:Before {k: 2})")
        .unwrap();
    assert!(
        engine.closure_frontier() <= held_at,
        "the last commit is not closed"
    );
    drop(engine);
    db.shutdown().await.unwrap();
    drop(held);

    let db = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    let applied = db.member.engine.applied_commit_ceiling();
    assert!(
        applied.is_some_and(|applied| applied > held_at),
        "the commit is in the store: {applied:?}, past {held_at}"
    );
    assert_eq!(befores(&db.database().read()), (2, 2));
    db.shutdown().await.unwrap();
}

/// On a leader, two writes of one node by one caller, one after the other, are
/// both taken while a slow commit stamped before them is in flight: the second
/// waits for a view that holds the first.
/// Bug prevented: it waited for the log alone, spent its runs while the slow
/// commit held every view below the first write, and answered a conflict.
#[tokio::test(flavor = "multi_thread")]
async fn a_leaders_write_outwaits_a_slow_commit_below_the_one_before_it() {
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_storage::engine::partition::Partition;

    let dir = tempfile::tempdir().unwrap();
    let db = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    let created = written(&db, "CREATE (:Round {k: 0})");
    // The writes below name no bound, so they start only once the node is in
    // every view to come: see [`read`].
    let seen = rounds(&db, Some(created));
    assert_eq!(seen.len(), 1, "the node is in view: {seen:?}");
    let engine = Arc::clone(&db.member.engine);
    let elsewhere = encode_node_key(0, NodeId::from_raw(u64::MAX >> 16));
    let (_ts, slow) = engine
        .pending_commits()
        .admit_allocated(
            || db.member.oracle.next().as_raw(),
            Vec::new(),
            vec![(engine.tree_id(Partition::Node), elsewhere)],
            None,
        )
        .unwrap();
    let last = std::thread::scope(|scope| {
        scope.spawn(move || {
            // Several times what six doubling retries from 2 ms wait.
            std::thread::sleep(std::time::Duration::from_millis(500));
            drop(slow);
        });
        written(&db, "MATCH (r:Round) SET r.k = r.k + 1");
        written(&db, "MATCH (r:Round) SET r.k = r.k + 1")
    });
    drop(engine);
    let kept: Vec<i64> = rounds(&db, Some(last)).iter().map(|(k, _)| *k).collect();
    assert_eq!(kept, [2], "both writes stand");
    db.shutdown().await.unwrap();
}

/// The `Round` nodes of `db`, by `k` with the id of each, in the view of
/// [`read`].
fn rounds(db: &ReplicatedDatabase, after_ts: Option<u64>) -> Vec<(i64, i64)> {
    let query = "MATCH (r:Round) RETURN r.k AS k, id(r) AS id ORDER BY k";
    read(db, query, after_ts)
        .iter()
        .map(|row| match (&row["k"], &row["id"]) {
            (Value::Int(k), Value::Int(id)) => (*k, *id),
            other => panic!("a round and its id: {other:?}"),
        })
        .collect()
}

/// A member that has shut down has let go of its store: the host reopens the
/// same directory at once, every time, and finds what it wrote in the first
/// read, before any new write.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_that_shut_down_has_released_its_store() {
    let dir = tempfile::tempdir().unwrap();
    // The rounds written so far with their ids, and the last commit.
    let mut kept: Vec<(i64, i64)> = Vec::new();
    let mut last: Option<u64> = None;
    for round in 0..8 {
        let db = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
            .await
            .unwrap_or_else(|e| panic!("round {round}: the store is still held: {e}"));
        let engine = &db.member.engine;
        let reopened = format!(
            "round {round}: reopened over the commit at {last:?}, applied through {:?}, settled \
             view {:?}, closed bound {}",
            engine.applied_commit_ceiling(),
            engine.settled_view(),
            engine.closure_frontier()
        );
        assert_eq!(rounds(&db, None), kept, "{reopened}");

        let receipt = written(&db, &format!("CREATE (:Round {{k: {round}}})"));
        let all = rounds(&db, Some(receipt));
        let (new, earlier) = all.split_last().expect("the round just written");
        assert_eq!(earlier, kept, "round {round}: the earlier rounds");
        assert_eq!(new.0, round, "round {round}: the round just written");
        assert!(
            earlier.iter().all(|(_, id)| *id != new.1),
            "round {round}: the id {} is handed out again",
            new.1
        );
        kept = all;
        last = Some(receipt);
        db.shutdown().await.unwrap();
    }
}

/// A store written without replication, its journal kept in segments of two
/// entries, holding five nodes written one statement each.
fn standalone_store(dir: &std::path::Path) -> StorageConfig {
    let mut config = storage(dir);
    config.oplog_segment_max_entries = 2;
    let mut alone = Database::open_with_config(config.clone()).unwrap();
    for k in 0..5 {
        alone
            .execute_cypher(&format!("CREATE (:Before {{k: {k}}})"))
            .unwrap();
    }
    config
}

/// How many `Before` nodes `db` holds, by a scan and by its label count: an
/// entry applied twice shows in the count.
fn befores(db: &Database) -> (usize, u64) {
    let rows = db
        .execute_cypher_shared("MATCH (n:Before) RETURN n", None, None, None, None)
        .unwrap()
        .rows
        .len();
    let counted = db
        .label_counts()
        .unwrap()
        .get("Before")
        .copied()
        .unwrap_or(0);
    (rows, counted)
}

/// A retirement that finished before the host first opened the store as a
/// member leaves a store outside any group still: the host may go back to
/// opening it without replication, keep writing, and later grow it.
#[tokio::test(flavor = "multi_thread")]
async fn a_store_retired_but_never_opened_as_a_member_is_still_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let config = standalone_store(dir.path());
    assert!(
        coordinode_storage::engine::core::Deployment::retire_embedded_journal(&config).unwrap()
    );

    let reopened = config.clone();
    tokio::task::spawn_blocking(move || {
        let mut alone = Database::open_with_config(reopened).unwrap();
        assert_eq!(befores(&alone), (5, 5));
        alone.execute_cypher("CREATE (:Before {k: 5})").unwrap();
    })
    .await
    .unwrap();

    let db = ReplicatedDatabase::open(&config, MemberOptions::new(1), None)
        .await
        .unwrap();
    assert_eq!(befores(&db.database().read()), (6, 6));
    db.shutdown().await.unwrap();
}

/// What the old path answered is kept across the transition and what it did
/// not commit is not: a j:memory write already answered is in the member's
/// store once, a transaction still open on the handle is discarded with it,
/// and the member takes writes through its log at once.
#[tokio::test(flavor = "multi_thread")]
async fn the_transition_keeps_answered_writes_and_drops_open_transactions() {
    use coordinode_core::txn::write_concern::WriteConcern;

    let dir = tempfile::tempdir().unwrap();
    let mut alone = Database::open(dir.path()).unwrap();
    alone.set_write_concern(WriteConcern::memory());
    alone.execute_cypher("CREATE (:Before {k: 0})").unwrap();
    alone.set_write_concern(WriteConcern::default());
    let open = alone.begin_transaction().unwrap();
    alone
        .execute_in_transaction(open, "CREATE (:Unsubmitted {k: 1})", None)
        .unwrap();

    let db =
        ReplicatedDatabase::from_database(alone, &storage(dir.path()), MemberOptions::new(1), None)
            .await
            .unwrap();
    assert_eq!(befores(&db.database().read()), (1, 1));
    let unsubmitted = db
        .database()
        .write()
        .execute_cypher("MATCH (n:Unsubmitted) RETURN n")
        .unwrap();
    assert!(
        unsubmitted.is_empty(),
        "an uncommitted transaction survived"
    );
    db.database()
        .write()
        .execute_cypher("CREATE (:Before {k: 1})")
        .unwrap();
    db.shutdown().await.unwrap();

    let db = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None)
        .await
        .unwrap();
    assert_eq!(befores(&db.database().read()), (2, 2));
    db.shutdown().await.unwrap();
}

/// The timing a member was opened with is readable from the handle.
#[tokio::test(flavor = "multi_thread")]
async fn the_timing_profile_is_visible_on_the_handle() {
    let dir = tempfile::tempdir().unwrap();
    let mut options = MemberOptions::new(1);
    options.timing = ElectionTiming::PERSONAL_FLEET;
    let db = ReplicatedDatabase::open(&storage(dir.path()), options, None)
        .await
        .unwrap();
    assert_eq!(db.timing(), ElectionTiming::PERSONAL_FLEET);
    db.shutdown().await.unwrap();
}

/// A store that a member alone filled and closed, to be opened again.
async fn filled(dir: &std::path::Path) {
    let db = ReplicatedDatabase::open(&storage(dir), MemberOptions::new(1), None)
        .await
        .unwrap();
    db.database()
        .write()
        .execute_cypher("CREATE (:Kept {k: 1}), (:Kept {k: 2}), (:Kept {k: 3})")
        .unwrap();
    db.shutdown().await.unwrap();
}

/// The `k` of every `:Kept` node, in order, as [`read`] finds them.
fn kept(db: &ReplicatedDatabase, after_ts: Option<u64>) -> Vec<Value> {
    let rows = read(db, "MATCH (n:Kept) RETURN n.k AS k ORDER BY k", after_ts);
    rows.iter().map(|row| row["k"].clone()).collect()
}

/// `db` holds what [`filled`] wrote and takes a write at once.
fn assert_serves(db: &ReplicatedDatabase) {
    assert_eq!(db.leader(), Some(1));
    let numbers = |to| (1..=to).map(Value::Int).collect::<Vec<_>>();
    assert_eq!(kept(db, None), numbers(3), "what was stored before");
    let receipt = written(db, "CREATE (:Kept {k: 4})");
    assert_eq!(kept(db, Some(receipt)), numbers(4), "with the write after");
}

/// Opens the store of [`filled`] again, giving the member `ready_within`. It
/// leads by a committed vote and is one entry behind its log until the sender
/// lets it go on.
async fn reopening(
    dir: &std::path::Path,
    ready_within: Duration,
) -> (
    tokio::task::JoinHandle<Result<ReplicatedDatabase, ReplicationError>>,
    tokio::sync::oneshot::Sender<()>,
) {
    let (reached, release) = coordinode_raft::storage::ApplyPause::at_term_of_next_opened();
    let storage = storage(dir);
    let mut options = MemberOptions::new(1);
    options.sole_voter_ready_timeout = ready_within;
    let opening =
        tokio::spawn(async move { ReplicatedDatabase::open(&storage, options, None).await });
    let reached = tokio::time::timeout(Duration::from_secs(60), reached)
        .await
        .expect("the member comes to the entry that opens its term");
    if reached.is_err() {
        // The member is gone, and what its open came to tells why.
        let ended = opening.await.unwrap().err().map(|e| e.to_string());
        panic!("the open ended before the entry that opens the term: {ended:?}");
    }
    (opening, release)
}

/// Runs `work` on a runtime of its own with worker threads, which a statement
/// run from async code needs.
async fn on_workers<F: Future<Output = ()>>(work: impl FnOnce() -> F + Send + 'static) {
    let run = move || {
        let workers = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        workers.block_on(work());
    };
    tokio::task::spawn_blocking(run).await.unwrap();
}

/// Reopens the store of [`filled`] with a minute to get ready, holds the
/// apply back for `delay` and checks that the one open stays pending through
/// it and then returns a member that serves.
async fn assert_waits_through(delay: Duration) {
    let dir = tempfile::tempdir().unwrap();
    filled(dir.path()).await;
    let (mut opening, release) = reopening(dir.path(), Duration::from_secs(60)).await;

    let ended = tokio::time::timeout(delay, &mut opening).await;
    if let Ok(ended) = ended {
        let failure = ended.unwrap().err().map(|e| e.to_string());
        panic!("the open ended before the apply went on: {failure:?}");
    }
    release.send(()).unwrap();
    let db = opening.await.unwrap().unwrap();
    assert_serves(&db);
    db.shutdown().await.unwrap();
}

/// A member alone that leads again but has not applied its log yet is waited
/// for: the open stays pending, and returns a member that has the data and
/// takes a write once the apply has caught up.
#[tokio::test(flavor = "multi_thread")]
async fn a_reopen_waits_for_a_slow_apply() {
    assert_waits_through(Duration::from_millis(300)).await;
}

/// The time a host gives the open is the only bound on it.
/// Bug prevented: the open gave up after 10 s of its own, whatever time the
/// host had for it.
#[tokio::test(flavor = "multi_thread")]
async fn a_reopen_outlasts_the_default_wait_when_given_more() {
    let default = MemberOptions::new(1).sole_voter_ready_timeout;
    assert_eq!(default, Duration::from_secs(10));
    assert_waits_through(default + Duration::from_secs(1)).await;
}

/// An open that runs out of time tells what it was waiting for, and leaves a
/// store that opens whole once the delay is over.
/// Bug prevented: a member that led and only lagged behind its log was
/// reported as one that did not become the leader.
#[tokio::test]
async fn a_reopen_out_of_time_tells_the_apply_from_the_election() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().to_owned();
    on_workers(move || async move { filled(&store).await }).await;
    let given = Duration::from_secs(60);
    let (opening, release) = reopening(dir.path(), given).await;

    // The time runs out only now that the apply is held, however long the
    // host took to get there: a paused clock goes on by itself to the next
    // timer once nothing else is left to do.
    tokio::time::pause();
    let ended = opening.await.unwrap();
    tokio::time::resume();
    match ended {
        Err(ReplicationError::Consensus(RaftNodeError::NotReady {
            waited,
            cause: NotReady::LogUnapplied { applied, last_log },
        })) => {
            assert_eq!(waited, given);
            assert!(applied < Some(last_log), "{applied:?} of {last_log}");
        }
        other => panic!("not a member behind its log: {:?}", other.err()),
    }
    // The apply under way still holds the store, which is not taken from it.
    let refused = ReplicatedDatabase::open(&storage(dir.path()), MemberOptions::new(1), None).await;
    assert!(
        matches!(
            refused,
            Err(ReplicationError::Storage(
                coordinode_storage::error::StorageError::StoreInUse { .. }
            ))
        ),
        "{:?}",
        refused.err()
    );

    release.send(()).unwrap();
    let store = dir.path().to_owned();
    on_workers(move || async move {
        let reopened = async {
            loop {
                match ReplicatedDatabase::open(&storage(&store), MemberOptions::new(1), None).await
                {
                    // Let go of by the member that ran out of time in a moment.
                    Err(ReplicationError::Storage(
                        coordinode_storage::error::StorageError::StoreInUse { .. },
                    )) => tokio::time::sleep(Duration::from_millis(5)).await,
                    opened => return opened.unwrap(),
                }
            }
        };
        let db = tokio::time::timeout(Duration::from_secs(30), reopened)
            .await
            .expect("the store is let go of once the apply ends");
        assert_serves(&db);
        db.shutdown().await.unwrap();
    })
    .await;
}
