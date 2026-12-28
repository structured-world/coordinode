//! A leader's snapshot on its way to a member that is slow to take it.

use core::sync::atomic::Ordering;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::proposal::{
    Mutation, PartitionId, ProposalIdGenerator, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::footprint::OVER_LIMIT_ALLOWANCE;
use coordinode_storage::engine::partition::Partition;
use coordinode_test_fixtures::{TestPki, alloc_port, member_engine};
use coordinode_wire::peer::PeerTimeouts;
use openraft::async_runtime::watch::WatchReceiver as _;

use super::transfer_log::{FAILED, OPEN, RECEIVED};
use super::{Enrollment, PeerConnections, RaftNode};
use crate::limited_store::{give_room_back, limited_config, log_steps, take_all_room};
use crate::snapshot::{ROOM_WAITS, snapshot_dir};
use crate::storage::RECEIVE_GATE;

const WAIT: Duration = Duration::from_secs(60);

/// What the leader gives a call to a peer here, and a receive that takes
/// several times as long: the disk of a member answers when it does.
const CALL: Duration = Duration::from_secs(1);
const SLOW: Duration = Duration::from_secs(4);

/// The room left to a member short of it: enough for its own records, half of
/// the least an install is taken to need.
const LEFT: u64 = OVER_LIMIT_ALLOWANCE / 2;

async fn until(what: &str, holds: impl Fn() -> bool, stands: impl Fn() -> String) {
    let waiting = async {
        while !holds() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let waited = tokio::time::timeout(WAIT, waiting).await;
    assert!(waited.is_ok(), "{what}\n{}", stands());
}

fn raft_stands(node: &RaftNode) -> String {
    let metrics = node.raft().metrics();
    let metrics = metrics.borrow_watched();
    format!("{:?}, {}", metrics.running_state, *metrics)
}

/// The stores the member behind `engine` holds received or half received.
fn received_stores(engine: &StorageEngine) -> usize {
    match std::fs::read_dir(snapshot_dir(engine)) {
        Ok(entries) => entries.count(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
        Err(e) => unreachable!("read the snapshot directory: {e}"),
    }
}

/// A group of one with a row in its store, and a member not of it yet.
struct Rig {
    pki: TestPki,
    leader: RaftNode,
    member: RaftNode,
    /// The member's store.
    engine: Arc<StorageEngine>,
    leader_port: u16,
    member_port: u16,
    /// Through where the leader's log is gone: a member behind it is brought
    /// there by a snapshot alone.
    purged: u64,
    dirs: [tempfile::TempDir; 2],
}

const ROW: &[u8] = b"node:1:1";

async fn lead(path: &Path, pki: &TestPki, port: u16) -> RaftNode {
    let engine = StorageEngine::open(&limited_config(path)).expect("open the leader's store");
    let timeouts = PeerTimeouts {
        call: CALL,
        ..PeerTimeouts::default()
    };
    let connections = PeerConnections::new(pki.context(1)).with_timeouts(timeouts);
    RaftNode::open_cluster(
        1,
        Arc::new(engine),
        format!("127.0.0.1:{port}").parse().expect("addr"),
        format!("http://127.0.0.1:{port}"),
        Arc::new(connections),
    )
    .await
    .expect("lead")
}

impl Rig {
    async fn new() -> Self {
        log_steps();
        let dirs = [
            tempfile::tempdir().expect("tempdir"),
            tempfile::tempdir().expect("tempdir"),
        ];
        let (pki, leader_port, member_port) = (TestPki::new(), alloc_port(), alloc_port());
        let leader = lead(dirs[0].path(), &pki, leader_port).await;
        let written = leader.pipeline().propose_and_wait(&RaftProposal {
            id: ProposalIdGenerator::new().next(),
            mutations: coordinode_storage::engine::scope::store_unit([Mutation::Put {
                partition: PartitionId::Node,
                key: ROW.to_vec(),
                value: b"v".to_vec(),
            }]),
            commit_ts: Timestamp::from_raw(100),
            start_ts: Timestamp::from_raw(99),
            bypass_rate_limiter: false,
        });
        written.expect("write");
        // Taken before the checkpoint, and once the metrics it goes by tell
        // of it: what the leader writes of its own while the checkpoint is
        // made is not in it, and the log is purged no further than it.
        let last = leader.applied_index();
        let raft = leader.raft();
        let told = || {
            let applied = raft.metrics().borrow_watched().last_applied;
            applied.is_some_and(|id| id.index >= last)
        };
        until("the row is applied", told, || raft_stands(&leader)).await;
        // Only a snapshot brings a member the row now.
        leader.checkpoint().await.expect("checkpoint");
        raft.trigger().purge_log(last).await.expect("purge");
        let purged = || {
            let purged = raft.metrics().borrow_watched().purged;
            purged.is_some_and(|id| id.index >= last)
        };
        until("the log is purged", purged, || raft_stands(&leader)).await;

        let engine = member_engine(&limited_config(dirs[1].path()));
        let member = RaftNode::open_joining(
            2,
            Arc::clone(&engine),
            format!("127.0.0.1:{member_port}").parse().expect("addr"),
            pki.connections(2),
            Enrollment {
                deployment: leader.deployment().expect("its deployment"),
                authorities: vec![pki.target(1, format!("127.0.0.1:{leader_port}"))],
            },
        )
        .await
        .expect("open the member");
        Self {
            pki,
            leader,
            member,
            engine,
            leader_port,
            member_port,
            purged: last,
            dirs,
        }
    }

    /// Have the leader send the member its store.
    async fn admit(&self) {
        let addr = format!("http://127.0.0.1:{}", self.member_port);
        self.leader
            .add_node(2, addr, self.pki.identity(2))
            .await
            .expect("add the member");
    }

    /// Where the transfer and both nodes stand, for a failure to name.
    fn stands(&self) -> String {
        let footprint = self.engine.footprints().get("default").expect("a limit");
        format!(
            "transfers received: {}, waits for room: {}, sends failed: {:?}\n\
             member: charged {}, room for growth {}, {}\nleader: {}",
            RECEIVED.load(Ordering::SeqCst),
            ROOM_WAITS.load(Ordering::SeqCst),
            *FAILED.lock(),
            footprint.charged(),
            footprint.growth_room(),
            raft_stands(&self.member),
            raft_stands(&self.leader),
        )
    }

    async fn until(&self, what: &str, holds: impl Fn() -> bool) {
        until(what, holds, || self.stands()).await;
    }

    /// Whether the leader knows the member to hold what its log no longer
    /// does.
    fn confirmed(&self) -> bool {
        let members = self.leader.replication_status().unwrap_or_default();
        let matched = members.iter().find(|m| m.node_id == 2);
        matched.and_then(|m| m.matched_index) >= Some(self.purged)
    }

    /// The leader has the member's answer, and the member the leader's row.
    async fn caught_up(&self) {
        self.until("the leader knows the member caught up", || self.confirmed())
            .await;
        let held = self.engine.get(Partition::Node, ROW).expect("read");
        assert_eq!(held.as_deref(), Some(b"v".as_slice()));
    }

    async fn stop(self) {
        self.leader.shutdown().await.expect("stop the leader");
        self.member.shutdown().await.expect("stop the member");
    }
}

/// The member admitted `count` transfers, and none failed at the leader: one
/// that ended with its leader is not told of there.
fn transfers(count: u64) {
    assert_eq!(*FAILED.lock(), Vec::<String>::new(), "sends that failed");
    assert_eq!(RECEIVED.load(Ordering::SeqCst), count, "transfers");
}

/// A member that takes longer to rebuild a snapshot than a call to a peer may
/// last gets it once, and installs that one. Bug prevented: the transfer was
/// bounded as any other call, its leader gave up on a member still at work
/// and sent the store again, and a member slower than the bound never caught
/// up.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_slower_than_a_call_is_sent_its_snapshot_once() {
    let rig = Rig::new().await;
    let held = RECEIVE_GATE.hold();
    rig.admit().await;
    rig.until("the member rebuilds the store", || {
        RECEIVE_GATE.reached() == 1
    })
    .await;
    tokio::time::sleep(SLOW).await;
    assert!(!rig.confirmed(), "nothing is installed yet");
    drop(held);
    rig.caught_up().await;
    transfers(1);
    rig.until("the received store goes", || {
        received_stores(&rig.engine) == 0
    })
    .await;
    rig.stop().await;
}

/// So does a member that waits longer than a call may last for the room its
/// snapshot takes: the transfer that brought it is the one installed once
/// there is room.
#[tokio::test(flavor = "multi_thread")]
async fn a_wait_for_room_longer_than_a_call_ends_with_the_same_transfer() {
    let rig = Rig::new().await;
    let scratch = rig.dirs[1].path().join("scratch");
    let taken = take_all_room(&rig.engine, &scratch);
    // With no room at all it could not even record its vote, and would stop
    // before any snapshot is sent.
    taken.truncate_to(taken.bytes() - LEFT);
    rig.admit().await;
    rig.until("the member waits for room", || {
        ROOM_WAITS.load(Ordering::SeqCst) == 1
    })
    .await;
    tokio::time::sleep(SLOW).await;
    assert!(!rig.confirmed(), "nothing is installed yet");
    let footprint = rig.engine.footprints().get("default").expect("a limit");
    assert!(
        footprint.growth_room() < OVER_LIMIT_ALLOWANCE,
        "still short of what an install takes: {}",
        rig.stands()
    );
    give_room_back(&rig.engine, &scratch, taken);
    rig.caught_up().await;
    transfers(1);
    assert_eq!(ROOM_WAITS.load(Ordering::SeqCst), 1, "one wait");
    rig.stop().await;
}

/// A leader that goes while the member rebuilds its store ends the receive:
/// no tree is begun after, though the whole stream had arrived, and what was
/// written goes. The leader back, the next transfer brings the store whole.
/// Bug prevented: the receive went on to its last tree beside the next one.
#[tokio::test(flavor = "multi_thread")]
async fn a_receive_ends_with_its_leader_and_the_next_one_succeeds() {
    let rig = Rig::new().await;
    let held = RECEIVE_GATE.hold();
    rig.admit().await;
    rig.until("the member rebuilds the store", || {
        RECEIVE_GATE.reached() == 1
    })
    .await;
    assert_eq!(received_stores(&rig.engine), 1);

    rig.leader.shutdown().await.expect("stop the leader");
    rig.until("the member hears of it", || {
        OPEN.load(Ordering::SeqCst) == 0
    })
    .await;
    drop(held);
    rig.until("what was received goes", || {
        received_stores(&rig.engine) == 0
    })
    .await;
    assert_eq!(RECEIVE_GATE.reached(), 1, "trees begun");
    assert!(!rig.engine.is_bound(), "nothing was installed");

    let Rig {
        pki,
        leader,
        member,
        engine,
        leader_port,
        member_port,
        purged,
        dirs,
    } = rig;
    // Its store opens again once the stopped leader lets it go.
    drop(leader);
    let leader = lead(dirs[0].path(), &pki, leader_port).await;
    let rig = Rig {
        pki,
        leader,
        member,
        engine,
        leader_port,
        member_port,
        purged,
        dirs,
    };
    rig.caught_up().await;
    transfers(2);
    rig.stop().await;
}
