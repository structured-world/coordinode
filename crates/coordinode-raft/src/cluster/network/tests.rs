use coordinode_core::version::VersionPair;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_test_fixtures::{SilentPeer, TestPki};
use coordinode_wire::peer::PeerTimeouts;
use openraft::error::StreamingError;
use tokio::time::Instant;

use super::*;
use crate::member::MemberIdentity;
use crate::storage::{EngineWork, GroupPairs, SnapshotMeta, StoredMembership, Vote};

const PEER: u64 = 2;

const OURS: VersionPair = VersionPair {
    engine: 1,
    host_epoch: 0,
};

/// How long the dial to the silent peer lasts, and how soon what a call holds
/// must be let go once the call ends. Far apart, so a call that waits the
/// dial out cannot pass for one that is merely slow.
const DIAL: Duration = Duration::from_secs(20);
const PROMPTLY: Duration = Duration::from_secs(5);

/// How a call toward the silent peer comes to its end.
#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    /// The node shuts down.
    Shutdown,
    /// Replication to the peer ends on a node that goes on running.
    Cancelled,
    /// The caller drops the call.
    Dropped,
}

/// Whether the peer is asked for its version record before the call.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Before {
    Nothing,
    VersionExchange,
}

/// Member 1's network to member 2, which takes the connection and never
/// answers.
struct Rig {
    peer: SilentPeer,
    network: GrpcNetwork,
    closing: tokio::sync::watch::Sender<bool>,
    _applied: tokio::sync::watch::Sender<GroupPairs>,
}

impl Rig {
    async fn new(before: Before) -> Self {
        let pki = TestPki::new();
        let peer = SilentPeer::listen().await;
        let (closing, closed) = tokio::sync::watch::channel(false);
        let (applied, pairs) = tokio::sync::watch::channel(GroupPairs::from(Vec::new()));
        let (_, deployment) = tokio::sync::watch::channel(None);
        let connections = PeerConnections::new(pki.context(1)).with_timeouts(PeerTimeouts {
            connect: DIAL,
            ..PeerTimeouts::default()
        });
        let gate = VersionGate::new(
            1,
            crate::cluster::GroupId::FORMING,
            OURS,
            pairs,
            Arc::default(),
        );
        if before == Before::VersionExchange {
            // Last seen at another version, so asked again before a call.
            gate.observe(&Handshake {
                node_id: PEER,
                group_id: crate::cluster::GroupId::FORMING,
                pair: VersionPair {
                    engine: 2,
                    host_epoch: 0,
                },
                group_pair: None,
                leader: None,
            });
        }
        let mut factory = GrpcNetworkFactory {
            local_node_id: 1,
            closing: Closing::new(closed),
            gate: Arc::new(gate),
            deployment: DeploymentView::new(deployment, None),
            connections: Arc::new(connections),
            book: Arc::default(),
        };
        let node = MemberNode::new(peer.addr(), Some(MemberIdentity::from(&pki.identity(PEER))));
        let network = factory.new_client(PEER, &node).await;
        Self {
            peer,
            network,
            closing,
            _applied: applied,
        }
    }
}

/// Run `call` until the peer holds its dial, bring it to its `end`, and tell
/// what it answered, unless it was dropped, and how long after that `work`
/// was let go.
async fn ended<T>(
    peer: &SilentPeer,
    work: &EngineWork,
    call: impl Future<Output = T>,
    end: End,
    tell: impl FnOnce(),
) -> (Option<T>, Duration) {
    let mut call = Box::pin(call);
    tokio::select! {
        biased;
        _ = &mut call => unreachable!("a call the peer never answers ended by itself"),
        () = peer.dialed() => {}
    }
    let started = Instant::now();
    tell();
    let answer = match end {
        End::Dropped => {
            drop(call);
            None
        }
        End::Shutdown | End::Cancelled => Some(call.await),
    };
    work.idle().await;
    (answer, started.elapsed())
}

/// End an append stream toward the silent peer, and require the reader of the
/// log it holds, and so the engine, to be let go at once.
async fn append_lets_go(before: Before, end: End) {
    let mut rig = Rig::new(before).await;
    let work = EngineWork::default();
    let log_reader = work.start();
    let request = openraft::raft::AppendEntriesRequest {
        vote: Vote::new_committed(1, 1),
        prev_log_id: None,
        entries: Vec::new(),
        leader_commit: None,
    };
    let requests = futures_util::stream::once(std::future::ready(request))
        .chain(futures_util::stream::pending())
        .map(move |request| {
            let _reads = &log_reader;
            request
        });
    let closing = &rig.closing;
    let network = &mut rig.network;
    let call = async move {
        network
            .stream_append(requests, RPCOption::new(Duration::from_secs(1)))
            .await
            .map(drop)
    };
    let (answer, held) = ended(&rig.peer, &work, call, end, || {
        if end == End::Shutdown {
            closing.send_replace(true);
        }
    })
    .await;
    assert!(held < PROMPTLY, "the log reader was held for {held:?}");
    if let Some(answer) = answer {
        assert!(
            matches!(answer, Err(RPCError::Unreachable(_))),
            "{answer:?}"
        );
    }
}

/// End a snapshot toward the silent peer, and require the pinned store it
/// reads to be let go at once. The store is larger than what is read ahead of
/// the send, so its reader waits on the call.
async fn snapshot_lets_go(before: Before, end: End) {
    let mut rig = Rig::new(before).await;
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]))
    .expect("open");
    let value = vec![0xAB; 64 * 1024];
    for i in 0..128u32 {
        engine
            .put(Partition::Node, format!("node:1:{i}").as_bytes(), &value)
            .expect("put");
    }
    let transfer = engine.pin_store().expect("pin");
    let chunk = crate::snapshot::SNAPSHOT_CHUNK_SIZE as u64;
    assert!(transfer.len() > 3 * chunk, "{} bytes", transfer.len());

    let work = EngineWork::default();
    let snapshot = crate::storage::Snapshot {
        meta: SnapshotMeta {
            last_log_id: None,
            last_membership: StoredMembership::default(),
        },
        snapshot: crate::snapshot::SnapshotData::Pinned {
            transfer,
            _work: work.start(),
        },
    };
    let (cancel, cancelled) = tokio::sync::oneshot::channel::<()>();
    let cancelled = async move {
        if cancelled.await.is_err() {
            // Nobody cancels this one.
            std::future::pending::<()>().await;
        }
        openraft::error::ReplicationClosed::new("replication to the peer ended")
    };
    let closing = &rig.closing;
    let network = &mut rig.network;
    let call = network.full_snapshot(
        Vote::new_committed(1, 1),
        snapshot,
        cancelled,
        RPCOption::new(Duration::from_secs(1)),
    );
    let (answer, held) = ended(&rig.peer, &work, call, end, || match end {
        End::Shutdown => {
            closing.send_replace(true);
        }
        End::Cancelled => cancel.send(()).expect("the call listens"),
        End::Dropped => {}
    })
    .await;
    assert!(held < PROMPTLY, "the pinned store was held for {held:?}");
    match answer {
        Some(answer) if end == End::Cancelled => {
            assert!(
                matches!(answer, Err(StreamingError::Closed(_))),
                "{answer:?}"
            );
        }
        Some(answer) => {
            assert!(
                matches!(answer, Err(StreamingError::Unreachable(_))),
                "{answer:?}"
            );
        }
        None => {}
    }
}

/// A shutdown ends an append stream still waiting for its connection, and
/// the node's directory is free then, not once the dial times out.
#[tokio::test(flavor = "multi_thread")]
async fn a_shutdown_frees_the_log_reader_of_an_append_still_dialing() {
    append_lets_go(Before::Nothing, End::Shutdown).await;
}

/// The same while the peer is asked for its version record first.
#[tokio::test(flavor = "multi_thread")]
async fn a_shutdown_frees_the_log_reader_of_an_append_asking_for_a_version() {
    append_lets_go(Before::VersionExchange, End::Shutdown).await;
}

/// An append stream whose caller gives it up leaves nothing behind either.
#[tokio::test(flavor = "multi_thread")]
async fn a_dropped_append_still_dialing_frees_its_log_reader() {
    append_lets_go(Before::Nothing, End::Dropped).await;
}

/// A shutdown ends a snapshot still waiting for its connection.
#[tokio::test(flavor = "multi_thread")]
async fn a_shutdown_frees_the_pinned_store_of_a_snapshot_still_dialing() {
    snapshot_lets_go(Before::Nothing, End::Shutdown).await;
}

/// The same while the peer is asked for its version record first.
#[tokio::test(flavor = "multi_thread")]
async fn a_shutdown_frees_the_pinned_store_of_a_snapshot_asking_for_a_version() {
    snapshot_lets_go(Before::VersionExchange, End::Shutdown).await;
}

/// A leader that lost its place, or dropped the member, cancels the snapshot
/// and goes on running: the pins must not outlive the cancellation.
#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_snapshot_still_dialing_frees_its_pinned_store() {
    snapshot_lets_go(Before::Nothing, End::Cancelled).await;
}

/// The same while the peer is asked for its version record first.
#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_snapshot_asking_for_a_version_frees_its_pinned_store() {
    snapshot_lets_go(Before::VersionExchange, End::Cancelled).await;
}

/// Replication drops the call itself when a quiet period interrupts it.
#[tokio::test(flavor = "multi_thread")]
async fn a_dropped_snapshot_still_dialing_frees_its_pinned_store() {
    snapshot_lets_go(Before::Nothing, End::Dropped).await;
}

/// A transport that read part of the requests and stopped, as under flow
/// control on an open stream, keeps the stream but not its source once the
/// call ends; asked again, it finds the end. Until then it reads every
/// request in order.
#[tokio::test]
async fn a_source_is_taken_back_from_a_transport_that_stopped_reading() {
    let work = EngineWork::default();
    let reader = work.start();
    let source = futures_util::stream::iter(1..=3).map(move |request| {
        let _reads = &reader;
        request
    });
    let (lender, mut lent) = lend(source);
    assert_eq!(lent.next().await, Some(1));
    assert_eq!(lent.next().await, Some(2));
    assert!(!work.wait_idle(Duration::ZERO).await);

    drop(lender);
    assert!(work.wait_idle(Duration::ZERO).await);
    assert_eq!(lent.next().await, None);
}
