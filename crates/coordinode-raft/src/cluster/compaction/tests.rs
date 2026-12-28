use core::sync::atomic::Ordering;
use std::io::Read;
use std::path::Path;
use std::time::Duration;

use super::*;
use crate::cluster::{Enrollment, RaftNode};
use crate::limited_store::{limited_config, limited_engine};
use crate::snapshot::SnapshotData;
use crate::storage::{BUILD_GATE, HeldBuilds, PERSIST_FAILS, Snapshot, Vote};
use coordinode_core::txn::proposal::{
    Mutation, PartitionId, ProposalIdGenerator, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_test_fixtures::{TestPki, alloc_port, member_engine_at};

const WAIT: Duration = Duration::from_secs(20);

fn key(n: u64) -> Vec<u8> {
    format!("node:1:{n}").into_bytes()
}

/// Commit one row; the last entry applied after it.
fn write(node: &RaftNode, ids: &ProposalIdGenerator, n: u64) -> u64 {
    let ts = 100 * n;
    node.pipeline()
        .propose_and_wait(&RaftProposal {
            id: ids.next(),
            mutations: coordinode_storage::engine::scope::store_unit([Mutation::Put {
                partition: PartitionId::Node,
                key: key(n),
                value: b"v".to_vec(),
            }]),
            commit_ts: Timestamp::from_raw(ts),
            start_ts: Timestamp::from_raw(ts - 1),
            bypass_rate_limiter: false,
        })
        .expect("write");
    node.applied_index()
}

async fn cover(node: &RaftNode, target: u64) -> Compacted {
    tokio::time::timeout(WAIT, node.compaction.cover(&node.raft, target))
        .await
        .expect("in time")
        .expect("the member runs")
}

async fn until(what: &str, holds: impl Fn() -> bool) {
    let waiting = async {
        while !holds() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(WAIT, waiting).await.expect(what);
}

/// Callers that gave up waiting for their turn leave no flush behind, and a
/// caller whose entry was covered meanwhile flushes nothing more. Bug
/// prevented: on a full store every checkpoint its caller had given up
/// flushed all the trees again, one after another.
#[tokio::test(flavor = "multi_thread")]
async fn callers_gone_and_entries_covered_flush_nothing() {
    let (_dir, engine) = limited_engine(10_000);
    let node = RaftNode::single_node(engine).await.expect("bootstrap");
    let ids = ProposalIdGenerator::new();
    let first = write(&node, &ids, 1);

    let flushes = BUILD_GATE.reached();
    let held = BUILD_GATE.hold();
    let ask = |target| {
        let (compaction, raft) = (node.compaction.clone(), Arc::clone(&node.raft));
        async move { compaction.cover(&raft, target).await }
    };
    let begun = tokio::spawn(ask(first));
    until("a flush is held", || BUILD_GATE.reached() == flushes + 1).await;

    // Past what is being flushed, so each would have to flush in its turn.
    let later = write(&node, &ids, 2);
    for _ in 0..3 {
        let given_up = tokio::time::timeout(Duration::from_millis(20), ask(later)).await;
        assert!(given_up.is_err(), "it waits for its turn");
    }
    // Covered by the one begun, for which nobody waits either.
    begun.abort();
    let covered = tokio::spawn(ask(first));
    drop(held);

    let covered = tokio::time::timeout(WAIT, covered).await.expect("in time");
    let Compacted::Through(through) = covered.expect("joined").expect("the member runs") else {
        unreachable!("the store has room");
    };
    assert!(
        (first..later).contains(&through),
        "the one begun: {through}"
    );
    assert_eq!(BUILD_GATE.reached(), flushes + 1, "one flush for them all");

    assert!(matches!(cover(&node, later).await, Compacted::Through(t) if t >= later));
    assert_eq!(BUILD_GATE.reached(), flushes + 2, "a later entry takes one");
    node.shutdown().await.expect("shutdown");
}

/// What `leader` would send a member that lacks its log, received beside the
/// store at `engine`.
async fn snapshot_for(leader: &RaftNode, engine: &StorageEngine) -> (Vote, Snapshot) {
    let raft = leader.raft();
    let vote = raft
        .with_raft_state(|state| *state.vote_ref())
        .await
        .expect("the leader runs");
    let snapshot = raft.get_snapshot().await.expect("pin").expect("applied");
    let SnapshotData::Pinned { mut transfer, .. } = snapshot.snapshot else {
        unreachable!("a snapshot to send is the pinned store");
    };
    let mut bytes = Vec::new();
    transfer.read_to_end(&mut bytes).expect("stream the store");
    let target = crate::snapshot::receive_target(&crate::snapshot::snapshot_dir(engine));
    let store = coordinode_storage::engine::store_transfer::receive_store(
        &mut bytes.as_slice(),
        &target,
        || false,
    )
    .expect("receive the store");
    let received = Snapshot {
        meta: snapshot.meta,
        snapshot: SnapshotData::Received(store),
    };
    (vote, received)
}

/// The member a group forms around, whose store brings the namespace the
/// others get with its catalog.
async fn founder(path: &Path, pki: &TestPki, port: u16) -> RaftNode {
    let engine = StorageEngine::open(&limited_config(path)).expect("open the store");
    RaftNode::open_cluster(
        1,
        Arc::new(engine),
        format!("127.0.0.1:{port}").parse().expect("addr"),
        format!("http://127.0.0.1:{port}"),
        pki.connections(1),
    )
    .await
    .expect("form")
}

/// A member that began to flush for a snapshot of its own, and got a later one
/// from its leader meanwhile.
struct Overtaken {
    leader: RaftNode,
    member: RaftNode,
    /// The last entry of the leader's snapshot.
    through: u64,
    held: HeldBuilds,
    flushing: tokio::task::JoinHandle<Result<Compacted, Stopped>>,
    _dirs: [tempfile::TempDir; 2],
}

/// The call that brings the later snapshot is dropped once openraft has it:
/// the turn still lasts until it is installed.
async fn overtaken() -> Overtaken {
    let dirs = [tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap()];
    let (pki, port) = (TestPki::new(), alloc_port());
    let leader = founder(dirs[0].path(), &pki, port).await;
    let ids = ProposalIdGenerator::new();
    let store = member_engine_at(dirs[1].path());
    let member = RaftNode::open_joining(
        2,
        Arc::clone(&store),
        format!("127.0.0.1:{}", alloc_port()).parse().expect("addr"),
        pki.connections(2),
        Enrollment {
            deployment: leader.deployment().expect("its deployment"),
            authorities: vec![pki.target(1, format!("127.0.0.1:{port}"))],
        },
    )
    .await
    .expect("open the member");

    let first = write(&leader, &ids, 1);
    let (vote, snapshot) = snapshot_for(&leader, &store).await;
    let turn = member.compaction.publication().turn().await;
    turn.install(member.raft(), vote, snapshot, ())
        .await
        .expect("install the first");
    assert_eq!(cover(&member, first).await, Compacted::Through(first));

    let through = write(&leader, &ids, 2);
    let (vote, snapshot) = snapshot_for(&leader, &store).await;
    let flushes = BUILD_GATE.reached();
    let held = BUILD_GATE.hold();
    let (compaction, raft) = (member.compaction.clone(), Arc::clone(&member.raft));
    let flushing = tokio::spawn(async move { compaction.cover(&raft, first + 1).await });
    until("a flush is held", || BUILD_GATE.reached() == flushes + 1).await;

    // Polled once, which hands it over, and dropped.
    let turn = member.compaction.publication().turn().await;
    let mut installing = Box::pin(turn.install(member.raft(), vote, snapshot, ()));
    assert!(futures_util::poll!(installing.as_mut()).is_pending());
    drop(installing);
    drop(member.compaction.publication().turn().await);
    let held_now = snapshot_through(member.raft()).await;
    assert_eq!(
        held_now.expect("the member runs"),
        Some(through),
        "the turn lasted until it was openraft's"
    );
    let row = store.get(Partition::Node, &key(2)).expect("read");
    assert_eq!(row.as_deref(), Some(b"v".as_slice()), "and installed");
    Overtaken {
        leader,
        member,
        through,
        held,
        flushing,
        _dirs: dirs,
    }
}

/// The leader's snapshot arrives while the member flushes for one of its own:
/// what was flushed is not published over it, and the compaction answers with
/// the leader's.
#[tokio::test(flavor = "multi_thread")]
async fn a_leader_snapshot_takes_the_place_of_one_being_flushed() {
    let at = overtaken().await;
    drop(at.held);
    let answer = tokio::time::timeout(WAIT, at.flushing).await;
    let answer = answer.expect("in time").expect("joined");
    assert_eq!(
        answer.expect("the member runs"),
        Compacted::Through(at.through),
        "the leader's"
    );
    assert_eq!(
        at.member.snapshot_builds(),
        0,
        "the flushed one is not told"
    );
    at.member.shutdown().await.expect("shutdown the member");

    // The leader compacts still.
    let covered = cover(&at.leader, at.through).await;
    assert!(matches!(covered, Compacted::Through(t) if t >= at.through));
    assert!(at.leader.snapshot_builds.load(Ordering::Relaxed) > 0);
    at.leader.shutdown().await.expect("shutdown the leader");
}

/// A flush that fails stops the member and is told to who asked for it, though
/// the leader's snapshot covers the entry by then. Bug prevented: the leader's
/// snapshot was taken for the answer, and the failure went unheard until
/// another compaction, which could put its own outcome in its place.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_flush_stops_the_member_under_a_leader_snapshot() {
    let at = overtaken().await;
    PERSIST_FAILS.store(true, Ordering::SeqCst);
    // Asked for before the failure is out. Whether it waits for its turn by
    // then or not, it finds the member stopped.
    let asked = {
        let (compaction, raft) = (at.member.compaction.clone(), Arc::clone(&at.member.raft));
        let later = at.through + 1;
        tokio::spawn(async move { compaction.cover(&raft, later).await })
    };
    drop(at.held);

    let answer = tokio::time::timeout(WAIT, at.flushing).await;
    let failed = answer.expect("in time").expect("joined");
    let failed = failed.expect_err("the flush failed").to_string();
    assert!(failed.contains("the disk is gone"), "{failed}");
    // Told only once the member stopped: nobody finds it running after.
    let running = {
        use openraft::async_runtime::watch::WatchReceiver as _;
        at.member
            .raft()
            .metrics()
            .borrow_watched()
            .running_state
            .clone()
    };
    assert!(running.is_err(), "the member stopped");
    let next = tokio::time::timeout(WAIT, asked).await;
    assert!(next.expect("in time").expect("joined").is_err());
    assert_eq!(at.member.snapshot_builds(), 0, "nothing is told as done");

    // What a member already stopped answers is not what is asked here.
    if let Err(e) = at.member.shutdown().await {
        eprintln!("shutdown of the stopped member: {e}");
    }
    at.leader.shutdown().await.expect("shutdown the leader");
}

/// A compaction waiting for its turn, or for its flush, ends when the member
/// stops, and does not keep the engine.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_that_stops_ends_the_compactions_waiting() {
    let (_dir, engine) = limited_engine(10_000);
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");
    let first = write(&node, &ProposalIdGenerator::new(), 1);

    let flushes = BUILD_GATE.reached();
    let held = BUILD_GATE.hold();
    let ask = || {
        let (compaction, raft) = (node.compaction.clone(), Arc::clone(&node.raft));
        tokio::spawn(async move { compaction.cover(&raft, first).await })
    };
    let flushing = ask();
    until("a flush is held", || BUILD_GATE.reached() == flushes + 1).await;
    let waiting = ask();

    let release = async {
        node.raft().shutdown().await.expect("stop the instance");
        drop(held);
    };
    let (stopped, ()) =
        tokio::time::timeout(WAIT, async { tokio::join!(node.shutdown(), release) })
            .await
            .expect("in time");
    stopped.expect("shutdown");
    for asked in [flushing, waiting] {
        let answer = tokio::time::timeout(WAIT, asked).await.expect("in time");
        assert!(answer.expect("joined").is_err(), "told that it stopped");
    }
    drop(node);
    until("the store is let go", || Arc::strong_count(&engine) == 1).await;
    assert_eq!(
        BUILD_GATE.reached(),
        flushes + 1,
        "nothing was flushed after"
    );
}
