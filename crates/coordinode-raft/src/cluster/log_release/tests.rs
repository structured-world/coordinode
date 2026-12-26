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
    let covered = node.applied_index();
    node.raft().trigger().snapshot().await.expect("snapshot");
    node.raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(
            |m| m.snapshot.is_some_and(|id| id.index >= covered),
            "the snapshot covers the writes",
        )
        .await
        .expect("snapshot");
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
async fn snapshot(node: &RaftNode) -> u64 {
    let applied = node.applied_index();
    node.raft().trigger().snapshot().await.expect("snapshot");
    let metrics = node
        .raft()
        .wait(Some(Duration::from_secs(10)))
        .metrics(
            |m| m.snapshot.is_some_and(|id| id.index >= applied),
            "the snapshot covers the writes",
        )
        .await
        .expect("snapshot");
    metrics.snapshot.expect("a snapshot").index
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

/// A write refused while a snapshot of less is being built gives back all
/// that was applied by then: openraft ignores the request for another
/// snapshot meanwhile. Bug prevented: only what the build under way covered
/// went, and nothing looked at the log again.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_refused_during_a_snapshot_build_gives_back_what_it_misses() {
    use crate::storage::BUILD_GATE;
    use core::sync::atomic::Ordering;

    let (_dir, engine) = limited_engine(1);
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();
    write(&node, &ids, 1);
    let before = snapshot(&node).await;
    write(&node, &ids, 2);
    let covered = node.applied_index();

    let builds = BUILD_GATE.reached();
    let held = BUILD_GATE.hold();
    node.raft().trigger().snapshot().await.expect("snapshot");
    until("a build is held", || BUILD_GATE.reached() == builds + 1).await;
    for n in 3..=6 {
        write(&node, &ids, n);
    }
    let applied = node.applied_index();

    let asked = SNAPSHOTS_ASKED.load(Ordering::SeqCst);
    refuse_a_write(&engine);
    until("another snapshot is asked for", || {
        SNAPSHOTS_ASKED.load(Ordering::SeqCst) == asked + 1
    })
    .await;
    // openraft takes requests in turn: once it answers this one it has taken
    // the one for a snapshot, and the build under way is still held.
    node.raft()
        .with_raft_state(|_| ())
        .await
        .expect("the member runs");
    assert_eq!(snapshot_through(&node), Some(before), "none is done");
    assert_eq!(BUILD_GATE.reached(), builds + 1, "no other build started");

    drop(held);

    // What the held build covers goes, and then the rest, by one more build.
    purged(&node, covered).await;
    purged(&node, applied - 1).await;
    assert_eq!(BUILD_GATE.reached(), builds + 2, "one more build");
    assert_eq!(sealed(&node), 0, "every sealed segment is gone");
    assert_eq!(node.applied_index(), applied, "nothing was committed");
    assert_written(&engine, 1..=6);
    node.shutdown().await.expect("shutdown");
}

/// What openraft was asked and what came of it, told apart by event: a
/// request it ignored made no builder, one it took did, and that build then
/// found no room or was done.
#[derive(Debug)]
#[expect(dead_code, reason = "read in the message of a failed wait")]
struct Seen {
    asked: u64,
    builders: u64,
    built_or_building: u64,
    put_off: u64,
    /// Builds that reached the gate after finding no room.
    put_off_gate: u64,
    last_persisted: Option<String>,
    snapshot: Option<u64>,
    paused_by_free_space: bool,
}

fn seen(node: &RaftNode, engine: &StorageEngine) -> Seen {
    use core::sync::atomic::Ordering;

    Seen {
        asked: SNAPSHOTS_ASKED.load(Ordering::SeqCst),
        builders: crate::storage::BUILDERS_MADE.load(Ordering::SeqCst),
        built_or_building: crate::storage::BUILD_GATE.reached(),
        put_off: *node.snapshots_put_off.borrow(),
        put_off_gate: crate::storage::PUT_OFF_GATE.reached(),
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

/// Until openraft has dealt with every request sent before: it takes them in
/// turn, and hands the state machine a build it starts before it takes the
/// next one, which the state machine too takes in turn.
async fn requests_dealt_with(node: &RaftNode) {
    node.raft()
        .with_raft_state(|_| ())
        .await
        .expect("the member runs");
    node.raft()
        .with_state_machine(|_| Box::pin(async {}))
        .await
        .expect("the state machine runs");
}

/// A write refused once there is room again gives the log back, though a
/// build that found none has not ended for openraft yet, which ignores the
/// request for another meanwhile. Bug prevented: the refusal was spent on
/// the ignored request, the build put off reported nothing the work waits
/// for, and a member refused no further write kept its whole log.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_refused_before_a_put_off_build_ends_gives_the_log_back() {
    use crate::storage::{BUILD_GATE, BUILDERS_MADE, PUT_OFF_GATE};
    use core::sync::atomic::Ordering;

    let (dir, engine) = limited_engine(1);
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();
    for n in 1..=3 {
        write(&node, &ids, n);
    }
    // Nothing the snapshot covers is left, so only a new one gives any back:
    // what openraft gave up before would be removed first, which takes room.
    let covered = snapshot(&node).await;
    write(&node, &ids, 4);
    refuse_a_write(&engine);
    purged(&node, covered).await;
    for n in 5..=7 {
        write(&node, &ids, n);
    }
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
    assert_eq!(BUILD_GATE.reached(), builds + 1, "one build so far");

    give_room_back(&engine, &scratch, taken);
    let asked = SNAPSHOTS_ASKED.load(Ordering::SeqCst);
    let builders = BUILDERS_MADE.load(Ordering::SeqCst);
    refuse_a_write(&engine);
    reached(&node, &engine, "another snapshot is asked for", || {
        SNAPSHOTS_ASKED.load(Ordering::SeqCst) > asked
    })
    .await;
    requests_dealt_with(&node).await;
    assert_eq!(
        BUILDERS_MADE.load(Ordering::SeqCst),
        builders,
        "openraft ignores it while the build put off has not ended"
    );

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
    assert_eq!(BUILD_GATE.reached(), builds + 2, "one more build");
    assert_eq!(node.applied_index(), applied, "nothing was committed");
    assert_written(&engine, 1..=7);
    node.shutdown().await.expect("shutdown");
}

/// Without room for a snapshot a refused write asks for one and no more
/// until the next is refused: asking again at once would flush a full store
/// over and over. Once there is room, one refused write gives the log back.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_write_without_room_asks_for_one_snapshot() {
    /// How long none may be asked for to tell that the work rests.
    const REST: Duration = Duration::from_millis(500);

    let (dir, engine) = limited_engine(1);
    let node = leader(&engine).await;
    let ids = ProposalIdGenerator::new();
    for n in 1..=3 {
        write(&node, &ids, n);
    }
    // Nothing the snapshot covers is left, so only a new one gives any back.
    let covered = snapshot(&node).await;
    write(&node, &ids, 4);
    refuse_a_write(&engine);
    purged(&node, covered).await;
    for n in 5..=7 {
        write(&node, &ids, n);
    }
    let kept = sealed(&node);
    assert!(kept >= 3, "one entry a segment");

    let mut put_off = node.snapshots_put_off.clone();
    put_off.mark_unchanged();
    let scratch = dir.path().join("scratch");
    // Taking the last of the room is itself refused, a few times.
    let taken = take_all_room(&engine, &scratch);
    refuse_a_write(&engine);
    tokio::time::timeout(Duration::from_secs(10), put_off.changed())
        .await
        .expect("a snapshot is asked for")
        .expect("the member runs");
    let resting = async { while tokio::time::timeout(REST, put_off.changed()).await.is_ok() {} };
    tokio::time::timeout(Duration::from_secs(10), resting)
        .await
        .expect("the refusals are over");

    let before = *put_off.borrow_and_update();
    let rested = seen(&node, &engine);
    refuse_a_write(&engine);
    let told = tokio::time::timeout(Duration::from_secs(10), put_off.changed()).await;
    assert!(
        matches!(told, Ok(Ok(()))),
        "a snapshot is asked for and finds no room: at rest {rested:?}, now {:?}",
        seen(&node, &engine)
    );
    tokio::time::sleep(REST).await;
    assert_eq!(*put_off.borrow_and_update(), before + 1);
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
