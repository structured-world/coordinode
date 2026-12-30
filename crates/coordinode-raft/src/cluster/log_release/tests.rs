use std::time::Duration;

use super::*;
use crate::cluster::RaftNode;
use crate::limited_store::{LIMIT, give_room_back, limited_engine, take_all_room};
use crate::storage::{CommittedLeaderId, Entry, LogId, LogStore, TypeConfig};
use coordinode_core::txn::proposal::{
    Mutation, PartitionId, ProposalIdGenerator, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_storage::engine::footprint::Admit;
use coordinode_storage::engine::partition::Partition;
use openraft::entry::EntryPayload;
use openraft::storage::{IOFlushed, RaftLogStorage};
use openraft::type_config::TypeConfigExt;

mod trees_without_a_bound;

/// A write no store under [`LIMIT`] has room for.
fn refuse_a_write(engine: &StorageEngine) {
    assert!(matches!(
        engine.footprints().admit(2 * LIMIT, Admit::Client),
        Err(StorageError::CapacityExhausted { .. })
    ));
}

/// What is released follows what the snapshot covers, what openraft already
/// gave up, what the trees and the latest checkpoint still need, and where
/// the segments end. Entries named to openraft past any of these would be
/// forgotten by it and stay on disk, and a snapshot that frees no segment
/// would flush the whole store for nothing.
#[tokio::test]
async fn only_whole_segments_nothing_needs_are_released() {
    let (_dir, engine) = limited_engine(5);
    let mut store = LogStore::open(Arc::clone(&engine)).expect("open the log");
    let log = store.oplog_handle();
    let id = |index| {
        LogId::new(
            CommittedLeaderId {
                term: 1,
                node_id: 0,
            },
            index,
        )
    };
    // Sealed 1..=5 and 6..=10, active 11..=12.
    let entries = (1..=12).map(|index| Entry {
        log_id: id(index),
        payload: EntryPayload::Blank,
    });
    let (tx, rx) = TypeConfig::oneshot();
    store
        .append(entries, IOFlushed::signal(tx))
        .await
        .expect("append");
    rx.await.expect("answered").expect("durable");
    let sealed = log.manager().lock().expect("log").sealed_segment_count();
    assert_eq!(sealed, 2, "five entries a segment");
    let at = |snapshot, applied| {
        release(&engine, log.purge(), Standing { snapshot, applied }).expect("release")
    };

    // No tree records holding anything yet.
    assert_eq!(at(None, None), Release::Nothing, "nothing applied");
    assert_eq!(at(None, Some(4)), Release::Nothing, "a part of a segment");
    assert_eq!(at(None, Some(5)), Release::Compact);
    assert_eq!(
        at(Some(12), Some(12)),
        Release::Nothing,
        "a new snapshot would cover no more"
    );
    engine.set_raft_log_keep_from(5);
    assert_eq!(
        at(None, Some(12)),
        Release::Nothing,
        "the checkpoint needs entry 5"
    );
    engine.set_raft_log_keep_from(u64::MAX);

    engine.reset_raft_coverage(8, &[]).expect("coverage");
    assert_eq!(at(Some(12), Some(12)), Release::Purge(5));
    assert_eq!(
        at(Some(4), Some(4)),
        Release::Nothing,
        "the snapshot ends inside the segment"
    );
    assert_eq!(
        at(Some(4), Some(12)),
        Release::Compact,
        "a newer snapshot reaches the segment's end"
    );

    // openraft gives entries up while a checkpoint still needs the first.
    engine.set_raft_log_keep_from(0);
    store.purge(id(3)).await.expect("kept, not fatal");
    engine.set_raft_log_keep_from(u64::MAX);
    assert_eq!(
        at(Some(12), Some(12)),
        Release::Purge(5),
        "openraft still counts on the rest of the segment"
    );
    engine.set_raft_log_keep_from(0);
    store.purge(id(7)).await.expect("kept, not fatal");
    assert_eq!(
        at(Some(12), Some(12)),
        Release::Nothing,
        "the checkpoint needs it all"
    );
    engine.set_raft_log_keep_from(u64::MAX);
    assert_eq!(at(Some(12), Some(12)), Release::Finish);

    log.purge().finish(&engine).expect("finish");
    let sealed = log.manager().lock().expect("log").sealed_segment_count();
    assert_eq!(sealed, 1, "6..=10 holds entries still needed");
    assert_eq!(at(Some(12), Some(12)), Release::Nothing, "it is finished");
}

/// A write refused before anybody waits for refusals starts the work once
/// somebody does, and only once. A member opened on a full store refuses its
/// first write before its task first runs, and may refuse no other.
#[tokio::test]
async fn a_refusal_before_the_first_wait_is_kept() {
    let (_dir, engine) = limited_engine(1);
    let refusals = Refusals::listen(&engine).expect("a limit");
    refuse_a_write(&engine);
    refuse_a_write(&engine);

    tokio::time::timeout(Duration::from_secs(10), refusals.next())
        .await
        .expect("the refusal is kept");
    let again = tokio::time::timeout(Duration::from_millis(10), refusals.next()).await;
    assert!(again.is_err(), "both refusals are one look");
}

/// A member under [`LIMIT`] that leads and seals a segment an entry.
async fn leader(engine: &Arc<StorageEngine>) -> RaftNode {
    let node = RaftNode::single_node(Arc::clone(engine))
        .await
        .expect("bootstrap");
    node.raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(|m| m.current_leader == Some(1), "it leads")
        .await
        .expect("leader");
    // The one entry a new leader appends on its own, at any moment after it
    // leads: recorded here, it takes no index between a test's own writes.
    until("the leader records its version", || {
        node.version.pair_to_record().is_none()
    })
    .await;
    node
}

fn write(node: &RaftNode, ids: &ProposalIdGenerator, n: u64) {
    node.pipeline()
        .propose_and_wait(&RaftProposal {
            id: ids.next(),
            mutations: coordinode_storage::engine::scope::store_unit([Mutation::Put {
                partition: PartitionId::Node,
                key: format!("node:1:{n}").into_bytes(),
                value: b"v".to_vec(),
            }]),
            commit_ts: Timestamp::from_raw(100 * n),
            start_ts: Timestamp::from_raw(100 * n - 1),
            bypass_rate_limiter: false,
        })
        .expect("propose");
}

fn sealed(node: &RaftNode) -> usize {
    node.oplog
        .manager()
        .lock()
        .expect("log")
        .sealed_segment_count()
}

fn assert_written(engine: &StorageEngine, writes: std::ops::RangeInclusive<u64>) {
    for n in writes {
        let key = format!("node:1:{n}");
        assert!(
            engine
                .get(Partition::Node, key.as_bytes())
                .expect("read")
                .is_some(),
            "write {n} is in the tables"
        );
    }
}

/// A leader's record a hard limit refuses asks the store for room once,
/// however often it looks, and finds room once there is some; the next
/// refusal asks again. A wait for free space alone asks for nothing and does
/// not count as asking. Bug prevented: every report of the Raft instance
/// counted as a refused write, and a full leader compacted its log over and
/// over.
#[test]
fn a_record_waiting_for_room_asks_for_it_once() {
    use core::sync::atomic::{AtomicUsize, Ordering};

    let (dir, engine) = limited_engine(1);
    let scratch = dir.path().join("scratch");
    let taken = take_all_room(&engine, &scratch);
    let asked = Arc::new(AtomicUsize::new(0));
    engine.footprints().on_squeeze({
        let asked = Arc::clone(&asked);
        move || {
            asked.fetch_add(1, Ordering::SeqCst);
        }
    });
    let mut room = crate::cluster::RoomForRecord::default();

    let asked = || asked.load(Ordering::SeqCst);
    let space = engine.space();

    space.set_reserve(u64::MAX, u64::MAX);
    assert!(!room.found(space), "the disk is below its reserve");
    assert_eq!(asked(), 0, "making room under the limit frees no disk");
    space.set_reserve(0, 0);
    assert!(!room.found(space), "the limit alone refuses it now");
    assert_eq!(asked(), 1, "the first refusal by the limit");
    assert!(!room.found(space), "it still does");
    assert_eq!(asked(), 1, "a look asks for nothing");

    give_room_back(&engine, &scratch, taken);
    assert!(room.found(space), "there is room again");
    let _taken = take_all_room(&engine, &scratch);
    let before = asked();
    assert!(!room.found(space), "full once more");
    assert_eq!(asked(), before + 1, "another refusal");
}

/// A write a hard limit refuses makes the member compact its log and drop
/// the segments the tables then hold, though neither the count nor the bytes
/// of the log reached a threshold. Before, a member under a small limit kept
/// its whole log and refused every write from then on.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_write_gives_back_the_log_the_tables_hold() {
    let (_dir, engine) = limited_engine(1);
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();
    for n in 1..=5 {
        write(&node, &ids, n);
    }
    assert!(sealed(&node) >= 4, "one entry a segment");
    let applied = node.applied_index();

    refuse_a_write(&engine);

    node.raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(
            |m| m.purged.is_some_and(|id| id.index + 1 >= applied),
            "all but the active segment is purged",
        )
        .await
        .expect("the log is given back");
    assert_eq!(sealed(&node), 0, "every sealed segment is gone");
    assert_written(&engine, 1..=5);
    node.shutdown().await.expect("shutdown");
}

/// Segments openraft gave up while the store had no room to record it go at
/// the next refused write once the store has room for its own work, with no
/// further commit. openraft names no entry twice, so the member would keep
/// them until its log grew, which a full store does not let it do.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_write_finishes_a_purge_put_off_for_lack_of_room() {
    let (dir, engine) = limited_engine(1);
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();
    for n in 1..=5 {
        write(&node, &ids, n);
    }
    let covered = snapshot(&node).await;
    // Not flushed yet: the purge has to make room for its flush. The segment
    // of the first is sealed and not given up: it takes a snapshot more.
    write(&node, &ids, 6);
    write(&node, &ids, 7);
    let kept = sealed(&node);
    assert!(kept >= 6, "one entry a segment");

    let scratch = dir.path().join("scratch");
    let taken = take_all_room(&engine, &scratch);
    node.raft()
        .trigger()
        .purge_log(covered)
        .await
        .expect("purge");
    node.raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(
            |m| m.purged.is_some_and(|id| id.index == covered),
            "openraft gave the entries up",
        )
        .await
        .expect("the member goes on");
    assert_eq!(sealed(&node), kept, "the store had no room to purge");

    give_room_back(&engine, &scratch, taken);
    let applied = node.applied_index();
    refuse_a_write(&engine);
    let gone = async {
        while sealed(&node) > 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(10), gone)
        .await
        .expect("the segments given up are gone, and the one behind them");
    assert_eq!(node.applied_index(), applied, "nothing was committed");
    assert_written(&engine, 1..=7);
    node.shutdown().await.expect("shutdown");
}

/// Have openraft hold a snapshot at what `node` applied; the index it covers.
/// The flush before it takes as long as the disk does; once it is over,
/// openraft has the snapshot within a bound.
async fn snapshot(node: &RaftNode) -> u64 {
    use crate::storage::LAST_PERSISTED;

    LAST_PERSISTED.lock().take();
    let covering = node.compaction.cover(&node.raft, node.applied_index());
    let mut covering = core::pin::pin!(covering);
    let flushed = async {
        while LAST_PERSISTED.lock().is_none() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    let covered = tokio::select! {
        covered = covering.as_mut() => covered,
        () = flushed => tokio::time::timeout(Duration::from_secs(10), covering.as_mut())
            .await
            .expect("openraft holds the snapshot once the store is flushed"),
    };
    match covered.expect("the member runs") {
        Compacted::Through(through) => through,
        Compacted::NoRoom => unreachable!("the store has room"),
    }
}

/// Wait until openraft reports the entries through `through` purged, which it
/// does once the storage is done; the last one purged.
async fn purged(node: &RaftNode, through: u64) -> u64 {
    let metrics = node
        .raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(
            |m| m.purged.is_some_and(|id| id.index >= through),
            "the entries are purged",
        )
        .await
        .expect("the log is given back");
    metrics.purged.expect("purged").index
}

/// A log of which only a flush gives anything back: the snapshot covers
/// nothing that is left, and three whole segments behind it are applied. No
/// write is refused for it, so the work has not begun and owes nothing. A
/// refusal here would have it look again after the purge and, when the next
/// write is in by then, flush the store beside the test.
async fn applied_behind_the_snapshot(node: &RaftNode, ids: &ProposalIdGenerator) {
    for n in 1..=3 {
        write(node, ids, n);
    }
    let covered = snapshot(node).await;
    // Seals the segment of the last entry covered.
    write(node, ids, 4);
    node.raft()
        .trigger()
        .purge_log(covered)
        .await
        .expect("purge");
    assert_eq!(purged(node, covered).await, covered);
    assert_eq!(sealed(node), 0, "nothing the snapshot covers is left");
    for n in 5..=7 {
        write(node, ids, n);
    }
    assert_eq!(sealed(node), 3, "one entry a segment");
    assert_eq!(snapshot_through(node), Some(covered), "no newer one");
}

/// A namespace closed for being idle keeps, in its trees, the bound it was
/// closed with, while the log is purged past it for the others. The member
/// starts again all the same: it resumes past the purge, with every write of
/// both namespaces and the closed one's trees taking new ones. Before, the
/// restart took the lowest bound of any tree, a point the log no longer
/// reaches, for what the member had applied.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_restarts_past_a_purge_over_a_closed_namespace() {
    use coordinode_core::namespace::NamespaceId;
    use coordinode_core::txn::proposal::{MetadataCommand, in_namespace};
    use coordinode_storage::engine::config::StorageConfig;
    use coordinode_storage::engine::core::Deployment;

    let dir = tempfile::TempDir::new().expect("dir");
    let mut config = StorageConfig::single_directory(dir.path());
    config.oplog_segment_max_entries = 1;
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();
    let propose = |node: &RaftNode, ts: u64, mutations: Vec<Mutation>| {
        node.pipeline()
            .propose_and_wait(&RaftProposal {
                id: ids.next(),
                mutations,
                commit_ts: Timestamp::from_raw(ts),
                start_ts: Timestamp::from_raw(ts - 1),
                bypass_rate_limiter: false,
            })
            .expect("propose");
    };
    let put = |namespace: NamespaceId, key: &[u8]| {
        in_namespace(
            namespace,
            [Mutation::Put {
                partition: PartitionId::Node,
                key: key.to_vec(),
                value: key.to_vec(),
            }],
        )
    };
    let held = |engine: &StorageEngine, namespace: NamespaceId, key: &[u8]| {
        let bound = engine.deployment().engine(namespace).expect("bind");
        let value = bound.get(Partition::Node, key).expect("read");
        value.is_some_and(|value| *value == *key)
    };

    propose(
        &node,
        100,
        coordinode_storage::engine::scope::store_unit([Mutation::Command(
            MetadataCommand::CreateNamespace {
                name: "idle".into(),
                token: coordinode_storage::engine::metadata::namespace_token(),
                storage: Default::default(),
            },
        )]),
    );
    let own = engine.namespace();
    let idle = engine.deployment().namespace_id("idle").expect("idle");
    propose(&node, 200, put(idle, b"early"));
    // The snapshot gives the idle namespace's trees the bound they keep; the
    // write after it is theirs past that bound.
    let bounded = snapshot(&node).await;
    propose(&node, 201, put(idle, b"idle"));
    let last_of_idle = node.applied_index();
    let base = {
        let bound = engine.deployment().engine(idle).expect("bind");
        let coverage = engine.raft_coverage().expect("coverage");
        coverage.base_of(bound.tree_id(Partition::Node))
    };
    assert_eq!(base, Some(bounded + 1), "the bound the trees close with");
    until("the idle namespace closes", || {
        let deployment = engine.deployment();
        deployment.close_idle_namespaces().expect("pass");
        !deployment.namespace_is_open(idle)
    })
    .await;

    for n in 1..=5 {
        propose(&node, 201 + n, put(own, format!("busy-{n}").as_bytes()));
    }
    let covered = snapshot(&node).await;
    // Seals the segment of the last entry covered.
    propose(&node, 300, put(own, b"last"));
    let applied = node.applied_index();
    let before = sealed(&node);
    node.raft()
        .trigger()
        .purge_log(covered)
        .await
        .expect("purge");
    let purged = purged(&node, covered).await;
    assert!(purged > last_of_idle, "the purge ends before the closing");
    assert!(sealed(&node) < before, "no segment went");
    assert!(
        !engine.deployment().namespace_is_open(idle),
        "the purge opened the idle namespace"
    );
    node.shutdown().await.expect("shutdown");
    drop(node);
    drop(engine);

    let deployment = Deployment::open(&config).expect("reopen the store");
    let engine = Arc::new(deployment.engine(own).expect("bind"));
    let written = |engine: &StorageEngine| {
        for key in [b"early".as_slice(), b"idle"] {
            assert!(held(engine, idle, key), "{key:?} of the idle one");
        }
        for n in 1..=5 {
            let key = format!("busy-{n}");
            assert!(held(engine, own, key.as_bytes()), "{key}");
        }
        assert!(held(engine, own, b"last"));
    };
    // Before anything is replayed: no entry below the purge can come back.
    written(&engine);
    let node = RaftNode::open(1, Arc::clone(&engine))
        .await
        .expect("the member starts past the purge");
    assert!(
        node.applied_index() >= applied,
        "resumed at {}, below {applied}",
        node.applied_index()
    );
    node.raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(|m| m.current_leader == Some(1), "it leads again")
        .await
        .expect("leader");
    propose(&node, 400, put(idle, b"again"));
    assert!(held(&engine, idle, b"again"));
    written(&engine);
    node.shutdown().await.expect("shutdown");
}

/// Wait until `reached` holds; `what` names it.
async fn until(what: &str, reached: impl Fn() -> bool) {
    let waiting = async {
        while !reached() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(10), waiting)
        .await
        .expect(what);
}

/// The entry through which openraft holds a snapshot.
fn snapshot_through(node: &RaftNode) -> Option<u64> {
    use openraft::rt::watch::WatchReceiver as _;

    let metrics = node.raft().metrics();
    let snapshot = metrics.borrow_watched().snapshot;
    snapshot.map(|id| id.index)
}

/// While no write is refused the work sleeps through everything the member
/// commits, and the next refusal wakes it. Bug prevented: at rest it listened
/// to openraft's metrics and woke on every one of their updates, though no
/// update could give it anything to do.
#[tokio::test(flavor = "multi_thread")]
async fn commits_do_not_wake_the_work_until_a_write_is_refused() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Wake, Waker};

    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let (_dir, engine) = limited_engine(1);
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();

    let hold = EngineHold::new(Arc::clone(&engine), "log release test");
    let busy = EngineWork::default();
    // Takes the refusals over from the node's own work.
    let mut work = Box::pin(release_when_refused(
        Refusals::listen(&engine),
        node.raft(),
        &node.compaction,
        &hold,
        node.oplog.purge(),
        &busy,
    ));
    let woken = Arc::new(Count(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&woken));
    assert!(
        work.as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending(),
        "nothing is refused"
    );

    for n in 1..=5 {
        write(&node, &ids, n);
    }
    let applied = node.applied_index();
    node.raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(
            |m| m.last_applied.is_some_and(|id| id.index >= applied),
            "the writes are reported",
        )
        .await
        .expect("applied");
    assert_eq!(woken.0.load(Ordering::SeqCst), 0, "the commits woke it");

    refuse_a_write(&engine);
    assert_eq!(woken.0.load(Ordering::SeqCst), 1, "the refusal wakes it");

    drop(work);
    drop(hold);
    node.shutdown().await.expect("shutdown");
}

/// One refused write gives back both what the last snapshot covers and the
/// applied segments behind it, up to what the latest checkpoint needs, and
/// not past it. Bug prevented: the work ended with the first part, and a
/// member refused no second write kept the rest.
#[tokio::test(flavor = "multi_thread")]
async fn one_refused_write_gives_back_the_log_up_to_the_checkpoint() {
    let (_dir, engine) = limited_engine(1);
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();
    for n in 1..=3 {
        write(&node, &ids, n);
    }
    let covered = snapshot(&node).await;
    for n in 4..=8 {
        write(&node, &ids, n);
    }
    let applied = node.applied_index();
    let needed = covered + 2;
    engine.set_raft_log_keep_from(needed);

    refuse_a_write(&engine);

    assert_eq!(purged(&node, needed - 1).await, needed - 1);
    let kept = usize::try_from(applied - needed).expect("a few");
    assert_eq!(sealed(&node), kept, "one for each entry before the last");
    assert_eq!(node.applied_index(), applied, "nothing was committed");

    engine.set_raft_log_keep_from(u64::MAX);
    refuse_a_write(&engine);
    purged(&node, applied - 1).await;
    assert_eq!(sealed(&node), 0, "the checkpoint needs them no more");
    assert_written(&engine, 1..=8);
    node.shutdown().await.expect("shutdown");
}

/// A write refused while the log is compacted through less gives back all
/// that was applied by then. Bug prevented: only what the compaction under
/// way covered went, and nothing looked at the log again.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_refused_during_a_snapshot_build_gives_back_what_it_misses() {
    use crate::storage::BUILD_GATE;

    let (_dir, engine) = limited_engine(1);
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();
    write(&node, &ids, 1);
    let before = snapshot(&node).await;
    write(&node, &ids, 2);
    let covered = node.applied_index();

    let builds = BUILD_GATE.reached();
    let held = BUILD_GATE.hold();
    // Nobody waits for it: it goes on by itself.
    let (compaction, raft) = (node.compaction.clone(), Arc::clone(&node.raft));
    let asked = tokio::spawn(async move { compaction.cover(&raft, covered).await });
    until("a flush is held", || BUILD_GATE.reached() == builds + 1).await;
    asked.abort();
    for n in 3..=6 {
        write(&node, &ids, n);
    }
    let applied = node.applied_index();

    refuse_a_write(&engine);
    assert_eq!(snapshot_through(&node), Some(before), "none is done");

    drop(held);

    // What the held flush covers goes, and then the rest, by one more flush.
    purged(&node, covered).await;
    purged(&node, applied - 1).await;
    assert_eq!(BUILD_GATE.reached(), builds + 2, "one more flush");
    assert_eq!(sealed(&node), 0, "every sealed segment is gone");
    assert_eq!(node.applied_index(), applied, "nothing was committed");
    assert_written(&engine, 1..=6);
    node.shutdown().await.expect("shutdown");
}

/// What came of the refusals: how often the store was flushed for them, how
/// often that found no room, and what the last one ended with.
#[derive(Debug)]
#[expect(dead_code, reason = "read in the message of a failed wait")]
struct Seen {
    flushes: u64,
    put_off: u64,
    last_persisted: Option<String>,
    snapshot: Option<u64>,
    paused_by_free_space: bool,
}

fn seen(node: &RaftNode, engine: &StorageEngine) -> Seen {
    Seen {
        flushes: crate::storage::BUILD_GATE.reached(),
        put_off: crate::storage::PUT_OFF_GATE.reached(),
        last_persisted: crate::storage::LAST_PERSISTED.lock().clone(),
        snapshot: snapshot_through(node),
        paused_by_free_space: engine.space().is_paused_by_free_space(),
    }
}

/// Wait until `what` holds, and tell what was seen when it does not.
async fn reached(node: &RaftNode, engine: &StorageEngine, name: &str, what: impl Fn() -> bool) {
    let waiting = async {
        while !what() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let came = tokio::time::timeout(Duration::from_secs(10), waiting).await;
    assert!(came.is_ok(), "{name}: {:?}", seen(node, engine));
}

/// A write refused once there is room again gives the log back, though the
/// flush that found none has not been answered yet. Bug prevented: the
/// refusal was spent on a request openraft ignored while it counted that
/// build as under way, the build reported nothing the work waits for, and a
/// member refused no further write kept its whole log.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_refused_before_a_put_off_build_ends_gives_the_log_back() {
    use crate::storage::{BUILD_GATE, PUT_OFF_GATE};

    let (dir, engine) = limited_engine(1);
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();
    // What openraft gave up before would be removed first, which takes room.
    applied_behind_the_snapshot(&node, &ids).await;
    let applied = node.applied_index();
    let builds = BUILD_GATE.reached();
    let put_off = PUT_OFF_GATE.reached();

    let building = BUILD_GATE.hold();
    let scratch = dir.path().join("scratch");
    let taken = take_all_room(&engine, &scratch);
    refuse_a_write(&engine);
    reached(&node, &engine, "a build begins", || {
        BUILD_GATE.reached() > builds
    })
    .await;
    let held = PUT_OFF_GATE.hold();
    drop(building);
    reached(&node, &engine, "it finds no room", || {
        PUT_OFF_GATE.reached() > put_off
    })
    .await;
    assert_eq!(PUT_OFF_GATE.reached(), put_off + 1, "put off once");
    assert_eq!(BUILD_GATE.reached(), builds + 1, "one flush so far");

    give_room_back(&engine, &scratch, taken);
    refuse_a_write(&engine);
    drop(held);

    // No other write is refused.
    let given_back = node
        .raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(
            |m| m.purged.is_some_and(|id| id.index + 1 >= applied),
            "the log is given back",
        )
        .await;
    assert!(given_back.is_ok(), "{:?}", seen(&node, &engine));
    assert_eq!(sealed(&node), 0, "every sealed segment is gone");
    assert_eq!(BUILD_GATE.reached(), builds + 2, "one more flush");
    assert_eq!(node.applied_index(), applied, "nothing was committed");
    assert_written(&engine, 1..=7);
    node.shutdown().await.expect("shutdown");
}

/// Without room for a snapshot a refused write has the store flushed for one
/// and no more until the next is refused: trying again at once would flush a
/// full store over and over. Once there is room, one refused write gives the log back.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_write_without_room_asks_for_one_snapshot() {
    use crate::storage::{BUILD_GATE, PUT_OFF_GATE};

    /// How long nothing may be flushed to tell that the work rests.
    const REST: Duration = Duration::from_millis(500);

    let (dir, engine) = limited_engine(1);
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();
    applied_behind_the_snapshot(&node, &ids).await;
    let kept = sealed(&node);

    let scratch = dir.path().join("scratch");
    let taken = take_all_room(&engine, &scratch);
    // Each refused write is one look at the log, and one flush refused.
    for _ in 0..2 {
        let (flushes, put_off) = (BUILD_GATE.reached(), PUT_OFF_GATE.reached());
        refuse_a_write(&engine);
        reached(&node, &engine, "a flush finds no room", || {
            PUT_OFF_GATE.reached() > put_off
        })
        .await;
        tokio::time::sleep(REST).await;
        assert_eq!(PUT_OFF_GATE.reached(), put_off + 1, "refused once");
        assert_eq!(BUILD_GATE.reached(), flushes + 1, "and tried once");
    }
    assert_eq!(sealed(&node), kept, "nothing went");

    give_room_back(&engine, &scratch, taken);
    let applied = node.applied_index();
    refuse_a_write(&engine);
    purged(&node, applied - 1).await;
    assert_eq!(sealed(&node), 0, "every sealed segment is gone");
    assert_eq!(node.applied_index(), applied, "nothing was committed");
    assert_written(&engine, 1..=7);
    node.shutdown().await.expect("shutdown");
}
