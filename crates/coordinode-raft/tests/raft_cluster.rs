#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Integration tests for 3-node Raft cluster.
//!
//! Tests the full cluster lifecycle: bootstrap, join, leader election,
//! propose through leader, data replication to followers.
//!
//! IMPORTANT: Every test has a hard timeout to prevent hanging.
//! If streaming AppendEntries is not working, tests fail fast
//! instead of spinning CPU indefinitely.

use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::proposal::{
    MetadataCommand, Mutation, PartitionId, ProposalError, ProposalIdGenerator, ProposalPipeline,
    RaftProposal, in_namespace,
};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_raft::cluster::{
    Enrollment, GroupId, LEADERSHIP_TRANSFER_TIMEOUT_MS, NodeOptions, PeerConnections, RaftNode,
    RaftNodeError,
};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::metadata::{field_frontier, load_field_dictionary};
use coordinode_storage::engine::partition::Partition;

/// A unit of the store's namespace: its marker, then the operations listed.
macro_rules! unit {
    ($($mutation:expr),* $(,)?) => {
        coordinode_storage::engine::scope::store_unit([$($mutation),*])
    };
}

/// The directory of the consensus log's tree under the endpoint `dir`.
fn raft_tree(dir: &std::path::Path) -> std::path::PathBuf {
    dir.join(coordinode_storage::engine::scope::store_tree(Partition::Raft).dir())
}
use coordinode_wire::peer::PeerIdentity;
use openraft::async_runtime::instant::Instant as _;
use openraft::async_runtime::watch::WatchReceiver as _;

/// Hard timeout for cluster tests.
const TEST_TIMEOUT: Duration = Duration::from_secs(30);

use coordinode_test_fixtures::{SilentPeer, TestPki, alloc_port, member_engine, member_engine_at};

/// The CA the members of a test's group prove their identities under.
static PKI: std::sync::LazyLock<TestPki> = std::sync::LazyLock::new(TestPki::new);

/// The connections of node `node_id`, under a fresh certificate of its
/// identity.
fn conn(node_id: u64) -> Arc<PeerConnections> {
    PKI.connections(node_id)
}

/// The node identity of node `node_id`.
fn ident(node_id: u64) -> PeerIdentity {
    PKI.identity(node_id)
}

/// The enrollment of a node joining the group `founder` formed, the
/// founder being reached at `addr`.
fn enroll(founder: &RaftNode, addr: impl Into<String>) -> Enrollment {
    Enrollment {
        deployment: founder
            .deployment()
            .expect("the founder knows its deployment"),
        authorities: vec![PKI.target(founder.node_id(), addr)],
    }
}

/// [`NodeOptions`] of node `node_id`, with its connections.
fn options(node_id: u64) -> NodeOptions {
    NodeOptions {
        connections: Some(conn(node_id)),
        ..NodeOptions::default()
    }
}

struct TestNode {
    node: RaftNode,
    engine: Arc<StorageEngine>,
    /// Where the node is reached.
    addr: String,
    _dir: tempfile::TempDir,
}

/// A node's store under `dir`, its files held to `hard_limit` bytes; `0`
/// for no limit.
fn node_storage(dir: &std::path::Path, hard_limit: u64) -> StorageConfig {
    StorageConfig::with_endpoints(vec![
        EndpointConfig::new("default", dir, Media::Hdd, Durability::Durable, Tier::Warm)
            .with_hard_limit_bytes(hard_limit),
    ])
}

/// Create the FIRST node (leader) — calls initialize().
async fn create_leader(node_id: u64, port: u16) -> TestNode {
    create_leader_limited(node_id, port, 0).await
}

/// [`create_leader`] with the node's files held to `hard_limit` bytes.
async fn create_leader_limited(node_id: u64, port: u16, hard_limit: u64) -> TestNode {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = node_storage(dir.path(), hard_limit);
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    let listen_addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().expect("addr");
    let advertise_addr = format!("http://127.0.0.1:{port}");

    let node = RaftNode::open_cluster(
        node_id,
        Arc::clone(&engine),
        listen_addr,
        advertise_addr.clone(),
        conn(node_id),
    )
    .await
    .expect("open leader node");

    TestNode {
        node,
        engine,
        addr: advertise_addr,
        _dir: dir,
    }
}

/// Create a JOINING node — does NOT call initialize(), waits for leader.
/// It is enrolled in the group `founder` formed.
async fn create_follower(node_id: u64, port: u16, founder: &TestNode) -> TestNode {
    create_follower_limited(node_id, port, founder, 0).await
}

/// [`create_follower`] with the node's files held to `hard_limit` bytes.
async fn create_follower_limited(
    node_id: u64,
    port: u16,
    founder: &TestNode,
    hard_limit: u64,
) -> TestNode {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = member_engine(&node_storage(dir.path(), hard_limit));
    let listen_addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().expect("addr");

    let node = RaftNode::open_joining(
        node_id,
        Arc::clone(&engine),
        listen_addr,
        conn(node_id),
        enroll(&founder.node, founder.addr.clone()),
    )
    .await
    .expect("open joining node");

    TestNode {
        node,
        engine,
        addr: format!("http://127.0.0.1:{port}"),
        _dir: dir,
    }
}

/// Bootstrap a 3-node cluster: node 1 becomes leader, adds nodes 2 and 3.
/// Verifies data replication from leader to followers.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_3_node_bootstrap() {
    // Enable tracing for debugging
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        // Node 1: leader (initializes cluster)
        // Nodes 2, 3: joining (wait for leader to add them)
        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let n3 = create_follower(3, p3, &n1).await;

        // Wait for node 1 to become leader
        tokio::time::sleep(Duration::from_millis(1000)).await;
        assert!(n1.node.is_leader().await, "node 1 should be leader");

        // Add nodes 2 and 3 as learners
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add node 3");

        // Promote to voters — this blocks until replication reaches quorum.
        // If streaming AppendEntries doesn't work, this will timeout.
        n1.node
            .change_membership(vec![1, 2, 3])
            .await
            .expect("change membership");

        // Wait for membership to propagate
        tokio::time::sleep(Duration::from_millis(1000)).await;

        // Propose a write through the leader
        let pipeline = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);

        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:cluster-test".to_vec(),
                value: b"replicated!".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100),
            start_ts: Timestamp::from_raw(99),
            bypass_rate_limiter: false,
        };

        pipeline
            .propose_and_wait(&proposal)
            .expect("propose on leader");

        // Verify data on leader
        let val1 = n1
            .engine
            .get(Partition::Node, b"node:1:cluster-test")
            .expect("read leader");
        assert_eq!(val1.as_deref(), Some(b"replicated!".as_slice()));

        // Wait for replication to followers
        await_replicated(&n2.engine, b"node:1:cluster-test", b"replicated!").await;
        await_replicated(&n3.engine, b"node:1:cluster-test", b"replicated!").await;

        // Verify data replicated to node 2
        let val2 = n2
            .engine
            .get(Partition::Node, b"node:1:cluster-test")
            .expect("read follower 2");
        assert_eq!(
            val2.as_deref(),
            Some(b"replicated!".as_slice()),
            "data should replicate to node 2"
        );

        // Verify data replicated to node 3
        let val3 = n3
            .engine
            .get(Partition::Node, b"node:1:cluster-test")
            .expect("read follower 3");
        assert_eq!(
            val3.as_deref(),
            Some(b"replicated!".as_slice()),
            "data should replicate to node 3"
        );

        // Shutdown all nodes
        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(
        result.is_ok(),
        "cluster_3_node_bootstrap TIMED OUT after {TEST_TIMEOUT:?} — \
         likely streaming AppendEntries not working, openraft can't replicate"
    );
}

/// A member added by a bare `host:port`, the form the operator guide gives
/// for `admin node join --addr`, receives the leader's writes. The leader
/// dialled the address as given, a URI without a scheme, so nothing ever
/// reached the member and its promotion waited forever.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_added_by_host_and_port_receives_the_log() {
    let result = tokio::time::timeout(Duration::from_secs(20), async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        await_leadership(&n1.node).await;

        n1.node
            .add_node(2, format!("127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.node
            .change_membership(vec![1, 2])
            .await
            .expect("membership");

        let proposal = RaftProposal {
            id: ProposalIdGenerator::with_base(1u64 << 48).next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:bare-addr".to_vec(),
                value: b"arrived".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100),
            start_ts: Timestamp::from_raw(99),
            bypass_rate_limiter: false,
        };
        n1.node
            .pipeline()
            .propose_and_wait(&proposal)
            .expect("propose on leader");
        assert!(
            await_replicated(&n2.engine, b"node:1:bare-addr", b"arrived").await,
            "the member never received the write"
        );

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
    })
    .await;
    assert!(
        result.is_ok(),
        "a member added by host:port never became a voter"
    );
}

/// Helper: bootstrap a 3-node cluster and return the nodes + ports.
/// Block until this node reports itself leader.
///
/// Sleeping a fixed interval and then asserting leadership is what makes this
/// suite flaky: on a loaded machine the election takes longer than any constant
/// short enough to keep the suite fast. What follows then fails for a reason
/// that has nothing to do with what the test is checking, and often not by
/// failing an assertion but by hanging until the test's own timeout, which
/// reads as a hung product rather than a slow election.
///
/// The bound is generous on purpose: a test that waits three seconds on a
/// loaded machine and none on an idle one costs nothing, while a test that
/// gives up at 800ms costs a false failure every time the machine is busy.
async fn await_leadership(node: &RaftNode) {
    for _ in 0..150 {
        if node.is_leader().await {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(
        node.is_leader().await,
        "node {} never became leader",
        node.node_id()
    );
}

/// Block until this node's applied state holds `expected` under `key`.
///
/// Replication is asynchronous, so a fixed sleep before reading a replicated
/// write is a bet on how long a machine takes. Losing that bet fails the test
/// for lag rather than for anything it checks, and winning it wastes the
/// remainder of the sleep on every run. Waiting for the value costs neither.
///
/// Returns whether it arrived, so the caller's own assertion still says what
/// it always said, against a state that has settled.
async fn await_replicated(engine: &StorageEngine, key: &[u8], expected: &[u8]) -> bool {
    for _ in 0..150 {
        if let Ok(Some(v)) = engine.get(Partition::Node, key)
            && v.as_ref() == expected
        {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

async fn bootstrap_3_node() -> (TestNode, TestNode, TestNode, u16, u16, u16) {
    bootstrap_3_node_limited(0).await
}

/// [`bootstrap_3_node`] with every node's files held to `hard_limit` bytes.
async fn bootstrap_3_node_limited(
    hard_limit: u64,
) -> (TestNode, TestNode, TestNode, u16, u16, u16) {
    let p1 = alloc_port();
    let p2 = alloc_port();
    let p3 = alloc_port();

    let n1 = create_leader_limited(1, p1, hard_limit).await;
    let n2 = create_follower_limited(2, p2, &n1, hard_limit).await;
    let n3 = create_follower_limited(3, p3, &n1, hard_limit).await;

    // Membership changes go through the leader, so there has to be one first.
    await_leadership(&n1.node).await;

    n1.node
        .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
        .await
        .expect("add 2");
    n1.node
        .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
        .await
        .expect("add 3");
    n1.node
        .change_membership(vec![1, 2, 3])
        .await
        .expect("membership");

    tokio::time::sleep(Duration::from_millis(800)).await;

    (n1, n2, n3, p1, p2, p3)
}

/// A group whose members are all past the room client writes may take
/// still commits its own work through a majority: the followers append an
/// entry the leader proposed as the store's own work (consumer progress,
/// collection) from their recovery reserve, as the leader admitted it.
/// A client write is refused. Before the own-work mark reached the
/// followers, they refused such an entry like a client write and it never
/// committed.
#[tokio::test(flavor = "multi_thread")]
async fn a_full_group_commits_its_own_work_through_a_majority() {
    const LIMIT: u64 = 256 << 20;
    // Room above what each member holds, all of it its recovery reserve.
    const ROOM: u64 = 8 << 20;
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node_limited(LIMIT).await;
        let pipeline = n1.node.pipeline();
        let ids = ProposalIdGenerator::with_base(7u64 << 48);
        let proposal = |key: &[u8], own_work: bool| RaftProposal {
            id: ids.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: key.to_vec(),
                value: b"v".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(0),
            start_ts: Timestamp::from_raw(0),
            bypass_rate_limiter: own_work,
        };
        pipeline
            .propose_and_wait(&proposal(b"node:1:before", false))
            .expect("a client write while there is room");
        for node in [&n2, &n3] {
            assert!(await_replicated(&node.engine, b"node:1:before", b"v").await);
        }

        // Every member: what it holds is past its client ceiling, inside
        // its limit.
        for node in [&n1, &n2, &n3] {
            let footprint = node.engine.footprints().get("default").expect("a limit");
            let held = footprint.committed();
            footprint.set_limit(held + ROOM, ROOM + (1 << 20));
            assert!(!footprint.has_room(coordinode_storage::engine::footprint::Admit::Client));
        }

        let refused = pipeline.propose_and_wait(&proposal(b"node:1:client", false));
        assert!(
            matches!(refused, Err(ProposalError::CapacityExhausted { .. })),
            "a client write is refused: {refused:?}"
        );
        let own = proposal(b"node:1:own", true);
        let committed = tokio::time::timeout(
            Duration::from_secs(10),
            tokio::task::spawn_blocking(move || pipeline.propose_and_wait(&own)),
        )
        .await
        .expect("the group's own work commits through a majority of full members")
        .expect("join");
        committed.expect("own work is admitted");
        for node in [&n2, &n3] {
            assert!(
                await_replicated(&node.engine, b"node:1:own", b"v").await,
                "a full follower holds the group's own work"
            );
        }

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;
    assert!(result.is_ok(), "test timed out");
}

/// The leader has room for a client write and its followers have no client
/// room left. The write is not acknowledged while no follower can take it:
/// the followers refuse it as unavailable and the leader sends it again.
/// Once a follower has room it takes the write, the write commits and is on
/// every member, and no member's files ever pass its limit.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_write_waits_for_follower_room_and_then_commits() {
    const LIMIT: u64 = 256 << 20;
    const ROOM: u64 = 16 << 20;
    const ENTRY: usize = 256 << 10;
    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node_limited(LIMIT).await;
        let pipeline = Arc::new(n1.node.pipeline());
        let ids = ProposalIdGenerator::with_base(11u64 << 48);
        let proposal = |key: &[u8], bytes: usize| RaftProposal {
            id: ids.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: key.to_vec(),
                value: vec![7u8; bytes],
            }],
            commit_ts: Timestamp::from_raw(0),
            start_ts: Timestamp::from_raw(0),
            bypass_rate_limiter: false,
        };
        pipeline
            .propose_and_wait(&proposal(b"node:1:before", 1))
            .expect("a client write while there is room");
        for node in [&n2, &n3] {
            assert!(await_replicated(&node.engine, b"node:1:before", &[7u8]).await);
        }
        // The followers have no client room: what they hold is past their
        // client ceiling. The leader keeps plenty.
        for node in [&n2, &n3] {
            let footprint = node.engine.footprints().get("default").expect("a limit");
            footprint.set_limit(footprint.committed() + ROOM, ROOM + (1 << 20));
        }

        let waiting = {
            let p = proposal(b"node:1:waits", ENTRY);
            let pipeline = Arc::clone(&pipeline);
            tokio::task::spawn_blocking(move || pipeline.propose_and_wait(&p))
        };
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(
            !waiting.is_finished(),
            "no follower can take the write, so it is not acknowledged"
        );
        for node in [&n2, &n3] {
            assert!(
                node.engine
                    .get(Partition::Node, b"node:1:waits")
                    .expect("get")
                    .is_none(),
                "a follower without client room took the write"
            );
        }

        // Room comes back on one follower: the write commits.
        let footprint = n2.engine.footprints().get("default").expect("a limit");
        footprint.set_limit(LIMIT, ROOM);
        tokio::time::timeout(Duration::from_secs(30), waiting)
            .await
            .expect("the write commits once a follower has room")
            .expect("join")
            .expect("committed");
        for node in [&n1, &n2, &n3] {
            assert!(await_replicated(&node.engine, b"node:1:waits", &[7u8; ENTRY]).await);
            let footprint = node.engine.footprints().get("default").expect("a limit");
            assert!(
                footprint.charged() <= footprint.enforced_limit(),
                "a member's files passed its limit"
            );
        }

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;
    assert!(result.is_ok(), "test timed out");
}

/// Tells of each write a member refused for lack of room, by the bytes it
/// asked for: the event the refusal itself is logged with. The test's output
/// keeps that event whole, its class and what it was judged on included.
struct Refusals(tokio::sync::mpsc::UnboundedSender<u64>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Refusals {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _context: tracing_subscriber::layer::Context<'_, S>,
    ) {
        #[derive(Default)]
        struct Refusal {
            write: bool,
            bytes: u64,
            told: String,
        }
        impl tracing::field::Visit for Refusal {
            fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
                if field.name() == "bytes" {
                    self.bytes = value;
                }
                self.record_debug(field, &value);
            }
            fn record_debug(
                &mut self,
                field: &tracing::field::Field,
                value: &dyn core::fmt::Debug,
            ) {
                if field.name() == "message" {
                    self.write = format!("{value:?}") == "footprint refused a write";
                } else {
                    self.told += &format!(" {}={value:?}", field.name());
                }
            }
        }
        let mut refusal = Refusal::default();
        event.record(&mut refusal);
        if refusal.write {
            eprintln!("refused:{}", refusal.told);
            // The test may be over.
            self.0.send(refusal.bytes).unwrap_or_default();
        }
    }
}

/// What a follower short of room did with an entry sent to it.
#[derive(Debug, PartialEq, Eq)]
enum Offered {
    /// Refused it before its consensus took it.
    Refused,
    /// Took it, inside its limit.
    Took,
}

/// Commit one entry of 128 KiB with a follower left `room` bytes, see what
/// the follower does with it, then give it room and see that same member
/// catch up and follow the next write. Until room comes back it runs on, and
/// having refused the entry its log does not move.
async fn a_follower_left(room: u64) -> Offered {
    use tracing_subscriber::layer::SubscriberExt as _;

    const LIMIT: u64 = 256 << 20;
    const ENTRY: usize = 128 << 10;
    let (tell, mut refusals) = tokio::sync::mpsc::unbounded_channel();
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(Refusals(tell)))
        .expect("each test runs in a process of its own");

    let (n1, n2, n3, _, _, _) = bootstrap_3_node_limited(LIMIT).await;
    let pipeline = Arc::new(n1.node.pipeline());
    let ids = ProposalIdGenerator::with_base(13u64 << 48);
    // The group's own work: a follower takes it from its reserve.
    let proposal = |key: &[u8], bytes: usize| RaftProposal {
        id: ids.next(),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: key.to_vec(),
            value: vec![7u8; bytes],
        }],
        commit_ts: Timestamp::from_raw(0),
        start_ts: Timestamp::from_raw(0),
        bypass_rate_limiter: true,
    };
    pipeline
        .propose_and_wait(&proposal(b"node:1:before", 1))
        .expect("a write while there is room");
    for node in [&n2, &n3] {
        assert!(await_replicated(&node.engine, b"node:1:before", &[7u8]).await);
    }

    let footprint = n2.engine.footprints().get("default").expect("a limit");
    // An entry never takes what is kept for the consensus's own records.
    let reserve = footprint.consensus_room() + room;
    let limit = footprint.committed() + reserve;
    footprint.set_limit(limit, reserve);
    let through = n2.node.raft().metrics().borrow_watched().last_log_index;
    pipeline
        .propose_and_wait(&proposal(b"node:1:large", ENTRY))
        .expect("the leader and the other follower are a majority");

    // The one entry of this size there is, met by the only member short of
    // room for it: it is refused, or it is in the log and applied, or the
    // member stopped on it.
    let stands = || n2.node.raft().metrics().borrow_watched().clone();
    let offered = {
        let stopped = async {
            n2.node
                .raft()
                .wait(None)
                .metrics(|m| m.running_state.is_err(), "the member stopped")
                .await
        };
        let refused = async {
            while let Some(bytes) = refusals.recv().await {
                if bytes >= ENTRY as u64 {
                    return;
                }
            }
        };
        tokio::select! {
            biased;
            _ = stopped => {
                let m = stands();
                panic!(
                    "the member stopped: {:?}; charged {} of {limit}, log {through:?} -> {:?}",
                    m.running_state,
                    footprint.charged(),
                    m.last_log_index,
                );
            }
            () = refused => Offered::Refused,
            taken = await_replicated(&n2.engine, b"node:1:large", &[7u8; ENTRY]) => {
                assert!(taken, "neither refused nor taken: {:?}", stands());
                Offered::Took
            }
        }
    };
    assert!(footprint.charged() <= limit, "past the limit");
    if offered == Offered::Refused {
        // The leader sends it again and is refused again: the refusal is not
        // the last thing the member did.
        while let Some(bytes) = refusals.recv().await {
            if bytes >= ENTRY as u64 {
                break;
            }
        }
        let m = stands();
        assert!(m.running_state.is_ok(), "{:?}", m.running_state);
        assert_eq!(m.last_log_index, through, "a refused entry is in the log");
        assert!(
            n2.engine
                .get(Partition::Node, b"node:1:large")
                .expect("get")
                .is_none(),
            "a refused entry was applied"
        );
    }

    footprint.set_limit(LIMIT, 16 << 20);
    assert!(
        await_replicated(&n2.engine, b"node:1:large", &[7u8; ENTRY]).await,
        "the entry reaches the member once it has room"
    );
    pipeline
        .propose_and_wait(&proposal(b"node:1:after", 1))
        .expect("the group goes on");
    assert!(await_replicated(&n2.engine, b"node:1:after", &[7u8]).await);
    assert!(stands().running_state.is_ok(), "the member runs on");

    n1.node.shutdown().await.expect("shutdown 1");
    n2.node.shutdown().await.expect("shutdown 2");
    n3.node.shutdown().await.expect("shutdown 3");
    offered
}

/// A follower whose room is less than an entry's own bytes refuses it, stays
/// in the group and takes the entry once room comes back.
/// Bug prevented: a member out of room for good, or one that takes an entry
/// it cannot hold.
#[tokio::test(flavor = "multi_thread")]
async fn a_follower_without_room_for_an_entry_takes_it_once_there_is() {
    let offered = tokio::time::timeout(Duration::from_secs(60), a_follower_left(32 << 10)).await;
    assert_eq!(offered.expect("test timed out"), Offered::Refused);
}

/// A follower with room for an entry and not for the space its log's file
/// may take ahead of it refuses the entry or takes it, and stays in the group
/// either way.
/// Bug prevented: the entry was let in, the log's writer was refused the room
/// ahead, and that stopped the log for good, and with it the member.
#[tokio::test(flavor = "multi_thread")]
async fn a_follower_with_room_for_an_entry_alone_stays_in_its_group() {
    let offered = tokio::time::timeout(Duration::from_secs(60), a_follower_left(160 << 10)).await;
    offered.expect("test timed out");
}

/// What the members of a group went through, for a failure to tell which of
/// them fell silent and what it was doing: every change of role, snapshot and
/// purge point, and every pause of a member, of the async runtime and of the
/// host's threads.
struct Witness {
    started: std::time::Instant,
    events: Arc<std::sync::Mutex<Vec<String>>>,
    /// Stopped with the witness.
    _tasks: tokio::task::JoinSet<()>,
}

/// A pause worth telling: longer than the interval between two heartbeats.
const PAUSE: Duration = Duration::from_millis(200);

impl Witness {
    fn of(nodes: [&TestNode; 3]) -> Self {
        const TICK: Duration = Duration::from_millis(20);

        let started = std::time::Instant::now();
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut tasks = tokio::task::JoinSet::new();
        for node in nodes {
            let id = node.node.node_id();
            let mut metrics = node.node.raft().metrics();
            let events = Arc::clone(&events);
            tasks.spawn(async move {
                let (mut heard, mut known) = (std::time::Instant::now(), String::new());
                loop {
                    let (stands, quorum) = {
                        let m = metrics.borrow_and_update();
                        let stands = format!(
                            "{:?} of term {}, leader {:?}, snapshot {:?}, purged {:?}",
                            m.state,
                            m.current_term,
                            m.current_leader,
                            m.snapshot.map(|id| id.index),
                            m.purged.map(|id| id.index),
                        );
                        (stands, m.last_quorum_acked.map(|at| at.elapsed()))
                    };
                    let pause = heard.elapsed();
                    heard = std::time::Instant::now();
                    if stands != known || pause >= PAUSE || quorum.is_some_and(|ago| ago >= PAUSE) {
                        note(
                            &events,
                            started,
                            format!(
                                "member {id}: {stands}; silent for {pause:?} before, \
                                 a quorum answered {quorum:?} ago"
                            ),
                        );
                        known = stands;
                    }
                    if metrics.changed().await.is_err() {
                        return;
                    }
                }
            });
        }
        tasks.spawn({
            let events = Arc::clone(&events);
            async move {
                loop {
                    let slept = std::time::Instant::now();
                    tokio::time::sleep(TICK).await;
                    if slept.elapsed() >= PAUSE {
                        let late = format!("the runtime woke a timer after {:?}", slept.elapsed());
                        note(&events, started, late);
                    }
                }
            }
        });
        // Ends once the witness is gone.
        let watched = Arc::downgrade(&events);
        std::thread::spawn(move || {
            while watched.strong_count() > 0 {
                let slept = std::time::Instant::now();
                std::thread::sleep(TICK);
                if slept.elapsed() >= PAUSE
                    && let Some(events) = watched.upgrade()
                {
                    let late = format!("the host woke a thread after {:?}", slept.elapsed());
                    note(&events, started, late);
                }
            }
        });
        Self {
            started,
            events,
            _tasks: tasks,
        }
    }

    fn note(&self, event: String) {
        note(&self.events, self.started, event);
    }

    fn told(&self) -> String {
        self.events.lock().expect("events").join("\n")
    }
}

/// Keep `event` with the time since `started`.
fn note(events: &std::sync::Mutex<Vec<String>>, started: std::time::Instant, event: String) {
    let at = started.elapsed().as_millis();
    events
        .lock()
        .expect("events")
        .push(format!("{at} ms: {event}"));
}

/// Where the raft of `node` stands now, by its own metrics.
fn raft_standing(node: &TestNode) -> String {
    let metrics = node.node.raft().metrics();
    let m = metrics.borrow_watched();
    let heard: Vec<_> = m
        .heartbeat
        .iter()
        .flatten()
        .map(|(id, at)| (*id, at.as_ref().map(|at| at.elapsed())))
        .collect();
    format!(
        "member {}: {:?}, vote {}, leader {:?}, log through {:?}, applied {:?}, heard its leader \
         {:?} ago, a quorum answered {:?} ago, each answered {heard:?} ago",
        m.id,
        m.state,
        m.vote,
        m.current_leader,
        m.last_log_index,
        m.last_applied.map(|id| id.index),
        m.last_leader_contact.map(|at| at.elapsed()),
        m.last_quorum_acked.map(|at| at.elapsed()),
    )
}

/// What became of the writes of one key once write `failed` was answered
/// with an error, each write the byte of its number: the last acknowledged
/// one must stay on every member, and the failed one may have committed too.
async fn fate_of_writes(nodes: [&TestNode; 3], failed: u64) -> String {
    let expected = [failed.checked_sub(1), Some(failed)].map(|n| n.map(|n| n as u8));
    let held = |node: &TestNode| -> Option<u8> {
        let value = node.engine.get(Partition::Node, b"node:1:again");
        value.expect("get").and_then(|value| value.first().copied())
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while std::time::Instant::now() < deadline
        && !nodes.iter().all(|node| held(node) == Some(failed as u8))
    {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    nodes
        .map(|node| {
            let held = held(node);
            let fate = match held {
                held if held == expected[1] => "holds the failed write",
                held if held == expected[0] => "holds the last acknowledged write",
                _ => "LACKS the last acknowledged write",
            };
            format!("member {} {fate} ({held:?})", node.node.node_id())
        })
        .join("\n")
}

/// A follower held to a limit smaller than the log the group writes, though
/// not than the data, keeps up with it: what its tables hold leaves its log,
/// and the room takes the next entries. Bug prevented: a full follower
/// flushed its tables and kept every log entry, so it refused what the group
/// had committed until its limit was raised.
#[tokio::test(flavor = "multi_thread")]
async fn a_full_follower_gives_back_the_log_its_tables_hold() {
    const LIMIT: u64 = 64 << 20;
    const ENTRY: usize = 256 << 10;
    // One key written over and over: the log grows by every entry, the
    // tables by the little each repeated byte compresses to.
    const WRITES: u64 = 2 * LIMIT / ENTRY as u64;
    let result = tokio::time::timeout(Duration::from_secs(180), async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node_limited(LIMIT).await;
        for node in [&n1, &n3] {
            let footprint = node.engine.footprints().get("default").expect("a limit");
            footprint.set_limit(16 * LIMIT, LIMIT);
        }
        let pipeline = Arc::new(n1.node.pipeline());
        let ids = ProposalIdGenerator::with_base(13u64 << 48);
        let witness = Witness::of([&n1, &n2, &n3]);
        let mut last = Vec::new();
        let mut last_index = None;
        let mut committed_bytes = 0u64;
        for i in 0..WRITES {
            last = vec![i as u8; ENTRY];
            let p = RaftProposal {
                id: ids.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:1:again".to_vec(),
                    value: last.clone(),
                }],
                commit_ts: Timestamp::from_raw(0),
                start_ts: Timestamp::from_raw(0),
                bypass_rate_limiter: false,
            };
            let pipeline = Arc::clone(&pipeline);
            let asked = std::time::Instant::now();
            let outcome = tokio::task::spawn_blocking(move || pipeline.propose_and_wait(&p))
                .await
                .expect("join");
            if asked.elapsed() >= PAUSE {
                witness.note(format!("write {i} answered after {:?}", asked.elapsed()));
            }
            let outcome = match outcome {
                Ok(outcome) => outcome,
                Err(e) => {
                    let nodes = [&n1, &n2, &n3];
                    let stood = nodes.map(raft_standing).join("\n");
                    let fate = fate_of_writes(nodes, i).await;
                    panic!(
                        "the other two members commit write {i}, and it failed with {e:?}\n\
                         {stood}\nlater:\n{}\n{fate}\nbefore and after:\n{}",
                        nodes.map(raft_standing).join("\n"),
                        witness.told(),
                    );
                }
            };
            last_index = outcome.applied_index;
            committed_bytes += ENTRY as u64;
        }
        assert!(
            committed_bytes > LIMIT,
            "the group committed more than the follower's limit: {committed_bytes}"
        );
        let last_index = last_index.expect("a replicated write has an index");

        let full = n2.engine.footprints().get("default").expect("a limit");
        // Read only: nothing here flushes or frees, so it tells the state the
        // follower stopped in.
        let stopped = || {
            let log: u64 = coordinode_raft::storage::raft_oplog_dirs(&n2.engine, 0)
                .expect("oplog dirs")
                .all
                .iter()
                .filter_map(|dir| std::fs::read_dir(dir).ok())
                .flatten()
                .filter_map(|file| file.ok()?.metadata().ok())
                .map(|file| file.len())
                .sum();
            let known = n2.node.raft().metrics().borrow_watched().local_committed;
            let covered = n2
                .engine
                .raft_coverage()
                .map(|coverage| coverage.resume_point().map(|(next, _)| next));
            format!(
                "the full follower stopped at {} of {last_index} (it knows committed: {known:?}): \
                 charged {} admitted {} of {LIMIT}, {log} bytes of log segments, the coverage its \
                 trees record ends below {covered:?}, {} snapshots built",
                n2.node.applied_index(),
                full.charged(),
                full.admitted(),
                n2.node.snapshot_builds(),
            )
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        loop {
            // Before the position: a follower that is there at once is held
            // to its limit too.
            let charged = full.charged();
            assert!(
                charged <= LIMIT,
                "the follower passed its limit: {charged} of {LIMIT}"
            );
            if n2.node.applied_index() >= last_index {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "{}", stopped());
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let held = n2
            .engine
            .get(Partition::Node, b"node:1:again")
            .expect("get");
        assert!(held.as_deref() == Some(last.as_slice()), "the last write");

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;
    assert!(result.is_ok(), "test timed out");
}

/// A member whose journal stops answering stops taking entries, as a member
/// whose disk stops does, and keeps answering heartbeats; the group commits
/// through the other members, and once the journal answers the member
/// catches up. Client write latency before and during the stall is printed.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_with_a_stopped_journal_keeps_answering_and_catches_up() {
    const LIMIT: u64 = 256 << 20;
    const WRITES: u64 = 100;
    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node_limited(LIMIT).await;
        let pipeline = Arc::new(n1.node.pipeline());
        let ids = Arc::new(ProposalIdGenerator::with_base(17u64 << 48));
        let write = |key: String| {
            let pipeline = Arc::clone(&pipeline);
            let ids = Arc::clone(&ids);
            async move {
                let p = RaftProposal {
                    id: ids.next(),
                    mutations: unit![Mutation::Put {
                        partition: PartitionId::Node,
                        key: key.into_bytes(),
                        value: vec![7u8; 4 << 10],
                    }],
                    commit_ts: Timestamp::from_raw(0),
                    start_ts: Timestamp::from_raw(0),
                    bypass_rate_limiter: false,
                };
                let started = std::time::Instant::now();
                tokio::time::timeout(
                    Duration::from_secs(10),
                    tokio::task::spawn_blocking(move || pipeline.propose_and_wait(&p)),
                )
                .await
                .expect("a write is answered")
                .expect("join")
                .expect("committed");
                started.elapsed()
            }
        };
        let percentiles = |mut times: Vec<Duration>| {
            times.sort();
            let at = |q: f64| times[((times.len() as f64 - 1.0) * q) as usize];
            (at(0.5), at(0.99))
        };

        // Steady writes with every member answering.
        let syncs_before = n3.engine.journal_syncs().expect("a durable journal");
        let mut steady = Vec::new();
        for n in 0..WRITES {
            steady.push(write(format!("node:1:steady:{n}")).await);
        }
        let syncs = n3.engine.journal_syncs().expect("a durable journal") - syncs_before;
        let (p50, p99) = percentiles(steady);
        eprintln!(
            "steady: {WRITES} writes, member journal syncs {syncs} ({:.2}/write), \
             write p50 {p50:?} p99 {p99:?}",
            syncs as f64 / WRITES as f64
        );

        let stall = n3.engine.hold_journal().expect("a durable journal");
        let acked = |n1: &RaftNode| {
            use openraft::async_runtime::watch::WatchReceiver;
            n1.raft()
                .metrics()
                .borrow_watched()
                .heartbeat
                .as_ref()
                .and_then(|beats| beats.get(&3).copied().flatten())
        };
        let acked_at_stall = acked(&n1.node);
        let mut stalled = Vec::new();
        for n in 0..WRITES {
            stalled.push(write(format!("node:1:stalled:{n}")).await);
        }
        let (p50, p99) = percentiles(stalled);
        eprintln!("member 3 journal stopped: write p50 {p50:?} p99 {p99:?}");
        await_condition(
            Duration::from_secs(5),
            "the stalled member keeps answering heartbeats",
            || acked(&n1.node) > acked_at_stall,
        )
        .await;

        drop(stall);
        let last = format!("node:1:stalled:{}", WRITES - 1).into_bytes();
        assert!(
            await_replicated(&n3.engine, &last, &[7u8; 4 << 10]).await,
            "the member catches up once its journal answers"
        );

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;
    assert!(result.is_ok(), "test timed out");
}

/// A member at its hard limit is sent a snapshot it has no room to install.
/// Its consensus keeps running and it serves the state it has; once room is
/// back the same process catches up, at the leader's position and with the
/// leader's rows, never past its limit. Bug prevented: openraft took the
/// snapshot, the install met the limit, and the member's state machine
/// stopped for good.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_without_room_for_a_snapshot_waits_and_catches_up() {
    const LIMIT: u64 = 64 << 20;
    // Less than the snapshot's rows.
    const LEFT: u64 = 512 << 10;
    const ROWS: u64 = 64;
    let row = |n: u64| -> Vec<u8> {
        let mut state = (n + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let words = (0..8 << 10).flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()
        });
        words.collect()
    };
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,coordinode_storage=info,openraft=info")
        .with_test_writer()
        .try_init();
    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node_limited(LIMIT).await;
        // Where a member stands, for a failure to name.
        let stands = |member: &TestNode| {
            let footprint = member.engine.footprints().get("default").expect("a limit");
            format!(
                "applied {}, charged {}, room for growth {}, {}",
                member.node.applied_index(),
                footprint.charged(),
                footprint.growth_room(),
                *member.node.raft().metrics().borrow_watched()
            )
        };
        let pipeline = Arc::new(n1.node.pipeline());
        let ids = ProposalIdGenerator::with_base(19u64 << 48);
        let write = |key: String, value: Vec<u8>| {
            let pipeline = Arc::clone(&pipeline);
            let proposal = RaftProposal {
                id: ids.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: key.into_bytes(),
                    value,
                }],
                commit_ts: Timestamp::from_raw(0),
                start_ts: Timestamp::from_raw(0),
                bypass_rate_limiter: false,
            };
            async move {
                tokio::task::spawn_blocking(move || pipeline.propose_and_wait(&proposal))
                    .await
                    .expect("join")
                    .expect("committed through the other members")
            }
        };
        write("node:1:before".to_owned(), b"v".to_vec()).await;
        assert!(await_replicated(&n2.engine, b"node:1:before", b"v").await);

        // The group goes on without member 2, which gets none of the rows as
        // entries: short of room alone, it still takes the committed ones.
        coordinode_raft::cluster::nemesis::isolate(2, &[1, 3]);
        let mut first_row = None;
        for n in 0..ROWS {
            let written = write(format!("node:1:row:{n}"), row(n)).await;
            first_row = first_row.or(written.applied_index);
        }
        let first_row = first_row.expect("a replicated write has an index");
        // No member keeps the log, so only a snapshot brings member 2 on,
        // whoever leads.
        let last = n1.node.applied_index();
        await_condition(Duration::from_secs(30), "member 3 applies the rows", || {
            n3.node.applied_index() >= last
        })
        .await;
        for holder in [&n1, &n3] {
            holder.node.checkpoint().await.expect("snapshot");
            let raft = holder.node.raft();
            raft.trigger().purge_log(last).await.expect("trigger purge");
            await_condition(Duration::from_secs(30), "the log is purged", || {
                let purged = raft.metrics().borrow_watched().purged;
                purged.is_some_and(|id| id.index >= last)
            })
            .await;
        }
        let reached = n2.node.raft().metrics().borrow_watched().last_log_index;
        assert!(
            reached.is_none_or(|index| index < first_row),
            "member 2 has entries through {reached:?}, the rows begin at {first_row}"
        );

        // It is back with less room than the snapshot needs.
        let scratch = n2._dir.path().join("scratch");
        let taken = n2.engine.footprints().file(&scratch).expect("a limit");
        let mut ask = LIMIT;
        while ask >= 4096 {
            if taken.grow_to(taken.bytes() + ask).is_err() {
                ask /= 2;
            }
        }
        taken.truncate_to(taken.bytes() - LEFT);
        eprintln!("member 2 left without room: {}", stands(&n2));
        coordinode_raft::cluster::nemesis::heal();
        // Member 2 has the whole snapshot and found no room for it: only it
        // is under a shortage in this process.
        let waits = &coordinode_raft::snapshot::ROOM_WAITS;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
        while waits.load(core::sync::atomic::Ordering::SeqCst) == 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "member 2 waits for room to install the snapshot it received\n\
                 member 2: {}\nleader: {}",
                stands(&n2),
                stands(&n1)
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let running = n2
            .node
            .raft()
            .metrics()
            .borrow_watched()
            .running_state
            .clone();
        assert!(running.is_ok(), "member 2 stopped: {running:?}");
        let held = |key: &[u8]| n2.engine.get(Partition::Node, key).expect("get");
        assert_eq!(held(b"node:1:before").as_deref(), Some(b"v".as_slice()));
        for n in 0..ROWS {
            let key = format!("node:1:row:{n}");
            assert!(
                held(key.as_bytes()).is_none(),
                "{key} is there, the snapshot is installed in part: {}",
                stands(&n2)
            );
        }
        assert!(n2.node.applied_index() < first_row, "{}", stands(&n2));

        n2.engine.footprints().removed(&scratch);
        drop(taken);
        let last = n1.node.applied_index();
        await_condition(
            Duration::from_secs(60),
            "member 2 reaches the leader's position",
            || n2.node.applied_index() >= last,
        )
        .await;
        for n in 0..ROWS {
            let key = format!("node:1:row:{n}");
            assert!(
                held(key.as_bytes()).as_deref() == Some(row(n).as_slice()),
                "{key} is not the leader's"
            );
        }
        let footprint = n2.engine.footprints().get("default").expect("a limit");
        assert!(footprint.charged() <= LIMIT, "{}", footprint.charged());
        // The same process takes the entries that follow.
        write("node:1:after".to_owned(), b"v".to_vec()).await;
        assert!(await_replicated(&n2.engine, b"node:1:after", b"v").await);

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;
    assert!(result.is_ok(), "test timed out");
}

/// Propose on follower returns NotLeader error (not panic, not hang).
#[tokio::test(flavor = "multi_thread")]
async fn cluster_propose_on_follower_returns_error() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,coordinode_storage=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, _n3, _, _, _) = bootstrap_3_node().await;

        // Propose on follower (node 2) — should fail with NotLeader or Raft error
        let pipeline = n2.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(2u64 << 48);

        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:follower-write".to_vec(),
                value: b"should-fail".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(200),
            start_ts: Timestamp::from_raw(199),
            bypass_rate_limiter: false,
        };

        let err = pipeline.propose_and_wait(&proposal);
        // A non-leader write must yield an error — never an Ok carrying a
        // fabricated committed index. The operationTime token can only be
        // minted by the leader that actually committed the entry.
        assert!(
            matches!(
                err,
                Err(ProposalError::NotLeader { .. }) | Err(ProposalError::Raft(_))
            ),
            "follower propose must fail with NotLeader/Raft and mint no committed \
             index, got {err:?}"
        );

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
    })
    .await;

    assert!(result.is_ok(), "TIMED OUT after {TEST_TIMEOUT:?}");
}

/// operationTime (cross-replica): the committed index returned by a leader write is
/// a faithful `afterClusterTime` token across the cluster. Successive writes
/// return strictly increasing indices, and every follower applies the same
/// write-set (deterministic replay) so a causal read fencing on the returned
/// index is satisfiable on any replica.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_committed_index_advances_and_replicates() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;

        let pipeline = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);

        let mut indices = Vec::new();
        for i in 1..=3u64 {
            let proposal = RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:1:xrepl-{i}").into_bytes(),
                    value: format!("v{i}").into_bytes(),
                }],
                commit_ts: Timestamp::from_raw(100 + i),
                start_ts: Timestamp::from_raw(99 + i),
                bypass_rate_limiter: false,
            };
            let outcome = pipeline
                .propose_and_wait(&proposal)
                .expect("propose on leader");
            let idx = outcome
                .applied_index
                .expect("leader write must carry a committed index");
            indices.push(idx);
        }

        // Strictly increasing committed indices — each write's operationTime
        // is its own, advancing monotonically (no overshoot, no reuse).
        assert!(
            indices.windows(2).all(|w| w[1] > w[0]),
            "committed indices must strictly increase: {indices:?}"
        );

        // Deterministic replay: every follower applies the identical write-set.
        // Reaching the leader's committed index on a follower is exactly what
        // makes a causal read with that afterClusterTime token satisfiable.
        // The last write is the one that settles last, so waiting for it on
        // every node makes the ones before it settled too.
        for engine in [&n1.engine, &n2.engine, &n3.engine] {
            await_replicated(engine, b"node:1:xrepl-3", b"v3").await;
        }
        for (label, engine) in [("n1", &n1.engine), ("n2", &n2.engine), ("n3", &n3.engine)] {
            for i in 1..=3u64 {
                let val = engine
                    .get(Partition::Node, format!("node:1:xrepl-{i}").as_bytes())
                    .expect("read");
                assert_eq!(
                    val.as_deref(),
                    Some(format!("v{i}").as_bytes()),
                    "{label}: missing replicated write i={i} (committed index {})",
                    indices[(i - 1) as usize],
                );
            }
        }

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(result.is_ok(), "TIMED OUT after {TEST_TIMEOUT:?}");
}

/// An order-sensitive merge chain means the same thing on every member.
///
/// Merge operands are not values: a follower does not receive the result, it
/// receives the operands and folds them itself. So the order they are applied
/// in is what the log carries, and a member that applied them in a different
/// order would hold a different posting list while reporting the same
/// committed index. The chain here adds a member, removes it and adds it
/// again in one proposal, so only the order distinguishes the right answer
/// from the wrong one, and a sum that commutes cannot hide a mistake.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_merge_chain_folds_identically_on_every_member() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;

        let pipeline = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(3u64 << 48);
        let key = b"adj:FOLLOWS:out:9".to_vec();

        let operand = |tag: u8, uid: u64| {
            let mut v = vec![tag];
            v.extend_from_slice(&uid.to_be_bytes());
            v
        };
        const ADD: u8 = 0x01;
        const REMOVE: u8 = 0x02;

        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![
                Mutation::Merge {
                    partition: PartitionId::Adj,
                    key: key.clone(),
                    operand: operand(ADD, 5),
                },
                Mutation::Merge {
                    partition: PartitionId::Adj,
                    key: key.clone(),
                    operand: operand(ADD, 6),
                },
                Mutation::Merge {
                    partition: PartitionId::Adj,
                    key: key.clone(),
                    operand: operand(REMOVE, 5),
                },
                Mutation::Merge {
                    partition: PartitionId::Adj,
                    key: key.clone(),
                    operand: operand(ADD, 5),
                },
            ],
            commit_ts: Timestamp::from_raw(500),
            start_ts: Timestamp::from_raw(499),
            bypass_rate_limiter: false,
        };

        pipeline
            .propose_and_wait(&proposal)
            .expect("propose the chain on the leader");

        // 6 was added once; 5 was added, removed and added again, so it is
        // present only if the operands were folded in the order the log has.
        let expected: Vec<u64> = vec![5, 6];
        for (label, node) in [("n1", &n1), ("n2", &n2), ("n3", &n3)] {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                // A member's engine binds to its namespace once the group's
                // catalog has reached it; until then it holds nothing yet.
                let bound = node.engine.try_bind().expect("read the catalog");
                let got = if bound {
                    node.engine
                        .get(Partition::Adj, &key)
                        .expect("read the posting list")
                        .map(|bytes| {
                            coordinode_core::graph::edge::PostingList::from_bytes(&bytes)
                                .expect("decode")
                                .as_slice()
                                .to_vec()
                        })
                } else {
                    None
                };
                if got.as_deref() == Some(expected.as_slice()) {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "{label}: merge chain folded to {got:?}, expected {expected:?}"
                );
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        }

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(result.is_ok(), "TIMED OUT after {TEST_TIMEOUT:?}");
}

/// Multiple proposals replicate correctly across cluster.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_multiple_proposals_replicate() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;

        let pipeline = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);

        // Write 10 proposals
        for i in 1..=10u64 {
            let proposal = RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:1:multi-{i}").into_bytes(),
                    value: format!("v{i}").into_bytes(),
                }],
                commit_ts: Timestamp::from_raw(100 + i),
                start_ts: Timestamp::from_raw(99 + i),
                bypass_rate_limiter: false,
            };
            pipeline.propose_and_wait(&proposal).expect("propose");
        }

        // Wait for replication
        // The tenth write settles last; once it is here the earlier nine are.
        for engine in [&n1.engine, &n2.engine, &n3.engine] {
            await_replicated(engine, b"node:1:multi-10", b"v10").await;
        }

        // Verify on all 3 nodes
        for (label, engine) in [("n1", &n1.engine), ("n2", &n2.engine), ("n3", &n3.engine)] {
            for i in 1..=10u64 {
                let val = engine
                    .get(Partition::Node, format!("node:1:multi-{i}").as_bytes())
                    .expect("read");
                assert_eq!(
                    val.as_deref(),
                    Some(format!("v{i}").as_bytes()),
                    "{label}: missing value for i={i}"
                );
            }
        }

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(result.is_ok(), "TIMED OUT — multi-proposal replicate");
}

/// Runtime voter↔learner transitions: demote a voter to a learner
/// (cluster keeps working at 2-voter quorum, the demoted node still receives
/// replication), then promote it back to a voter — all live, no restart.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_voter_learner_transitions() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);

        // All three are voters at bootstrap.
        let mut voters = n1.node.voter_ids();
        voters.sort_unstable();
        assert_eq!(voters, vec![1, 2, 3], "bootstrap should have 3 voters");

        // Demote node 3 → learner. It leaves the voter set but stays in the cluster.
        n1.node.demote_to_learner(3).await.expect("demote node 3");
        tokio::time::sleep(Duration::from_millis(500)).await;
        let mut voters = n1.node.voter_ids();
        voters.sort_unstable();
        assert_eq!(
            voters,
            vec![1, 2],
            "after demote, node 3 is no longer a voter"
        );

        // Cluster still commits at 2-voter quorum, and the demoted learner still
        // receives the replicated write.
        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:after-demote".to_vec(),
                value: b"committed".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(400),
            start_ts: Timestamp::from_raw(399),
            bypass_rate_limiter: false,
        };
        n1.node
            .pipeline()
            .propose_and_wait(&proposal)
            .expect("propose after demote");
        await_replicated(&n3.engine, b"node:1:after-demote", b"committed").await;
        assert_eq!(
            n3.engine
                .get(Partition::Node, b"node:1:after-demote")
                .expect("read learner")
                .as_deref(),
            Some(b"committed".as_slice()),
            "demoted learner must still receive replication"
        );

        // Demoting again is idempotent; demoting below 2 voters is rejected.
        n1.node
            .demote_to_learner(3)
            .await
            .expect("demote idempotent");
        assert!(
            n1.node.demote_to_learner(2).await.is_err(),
            "demoting to 1 voter must be rejected by the quorum gate"
        );

        // Promote node 3 back to voter.
        n1.node.promote_to_voter(3).await.expect("promote node 3");
        tokio::time::sleep(Duration::from_millis(500)).await;
        let mut voters = n1.node.voter_ids();
        voters.sort_unstable();
        assert_eq!(
            voters,
            vec![1, 2, 3],
            "after promote, node 3 is a voter again"
        );

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_voter_learner_transitions"
    );
}

/// A membership change is visible the moment the call that made it returns.
/// openraft answers a change before it publishes the new membership, so a
/// caller reading the members straight away could see the old ones, and the
/// next change, which starts from the members in view, would be computed from
/// a set that no longer holds. Back-to-back changes with no pause between them
/// show both.
#[tokio::test(flavor = "multi_thread")]
async fn a_membership_change_is_visible_when_its_call_returns() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;
        let voters = |node: &RaftNode| {
            let mut ids = node.voter_ids();
            ids.sort_unstable();
            ids
        };

        for round in 0..20 {
            n1.node.demote_to_learner(3).await.expect("demote node 3");
            assert_eq!(voters(&n1.node), vec![1, 2], "round {round}: after demote");
            n1.node.promote_to_voter(3).await.expect("promote node 3");
            assert_eq!(
                voters(&n1.node),
                vec![1, 2, 3],
                "round {round}: after promote"
            );
        }

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — a_membership_change_is_visible_when_its_call_returns"
    );
}

/// Remove a node from cluster — membership shrinks, cluster continues working.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_remove_node() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;

        // Remove node 3 from cluster
        n1.node.remove_node(3).await.expect("remove node 3");

        // Wait for membership to propagate
        tokio::time::sleep(Duration::from_millis(500)).await;

        // Cluster should still work with 2 nodes (quorum = 2)
        let pipeline = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);

        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:after-remove".to_vec(),
                value: b"still-works".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(300),
            start_ts: Timestamp::from_raw(299),
            bypass_rate_limiter: false,
        };
        pipeline
            .propose_and_wait(&proposal)
            .expect("propose after removal");

        // Verify on remaining nodes
        await_replicated(&n1.engine, b"node:1:after-remove", b"still-works").await;
        await_replicated(&n2.engine, b"node:1:after-remove", b"still-works").await;

        assert_eq!(
            n1.engine
                .get(Partition::Node, b"node:1:after-remove")
                .expect("r")
                .as_deref(),
            Some(b"still-works".as_slice())
        );

        assert_eq!(
            n2.engine
                .get(Partition::Node, b"node:1:after-remove")
                .expect("r")
                .as_deref(),
            Some(b"still-works".as_slice())
        );

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(result.is_ok(), "TIMED OUT — cluster_remove_node");
}

/// Leader failover: shutdown leader → new leader elected → propose works.
///
/// Also the non-flaky form of task (2) "majority writeConcern + leader crash":
/// a Raft-committed write (majority-acked through the pipeline) and the
/// committed index it minted as `operationTime` are NOT rolled back when the
/// leader crashes — the data survives on the surviving quorum, and the log
/// index space stays continuous across the leader change (the new leader's
/// next committed index strictly exceeds the pre-crash one). The precise
/// crash-in-the-commit-before-apply *window* is a race that needs fault
/// injection and is intentionally not timing-tested; what is deterministic —
/// and asserted here — is that a committed operationTime is durable across
/// failover.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_leader_failover() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;

        // Write initial data through leader (node 1)
        let pipeline1 = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:before-failover".to_vec(),
                value: b"pre-failover".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100),
            start_ts: Timestamp::from_raw(99),
            bypass_rate_limiter: false,
        };
        let pre_idx = pipeline1
            .propose_and_wait(&proposal)
            .expect("propose before failover")
            .applied_index
            .expect("majority-committed write must carry an operationTime index");
        tokio::time::sleep(Duration::from_millis(500)).await;

        // Kill leader
        n1.node.shutdown().await.expect("shutdown leader");
        drop(n1);

        // Wait for new election (election timeout 300-600ms + some margin)
        tokio::time::sleep(Duration::from_millis(2000)).await;

        // Find who became leader
        let n2_is_leader = n2.node.is_leader().await;
        let n3_is_leader = n3.node.is_leader().await;
        assert!(
            n2_is_leader || n3_is_leader,
            "one of node 2/3 should become leader after failover"
        );

        // Propose through new leader
        let new_leader = if n2_is_leader { &n2 } else { &n3 };
        let pipeline_new = new_leader.node.pipeline();
        let id_gen2 = ProposalIdGenerator::with_base(10u64 << 48);

        let proposal2 = RaftProposal {
            id: id_gen2.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:after-failover".to_vec(),
                value: b"post-failover".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(200),
            start_ts: Timestamp::from_raw(199),
            bypass_rate_limiter: false,
        };
        let post_idx = pipeline_new
            .propose_and_wait(&proposal2)
            .expect("propose on new leader after failover")
            .applied_index
            .expect("post-failover committed write must carry an operationTime index");

        // The log index space is continuous across the leader change: the new
        // leader's committed index strictly exceeds the pre-crash one — the
        // pre-crash operationTime was not rolled back and reused.
        assert!(
            post_idx > pre_idx,
            "committed index must advance across failover: pre={pre_idx}, post={post_idx}"
        );

        // Verify both old and new data on a follower
        // Both writes are checked below, so both are waited for: the one from
        // before the crash, which must have survived it, and the one from
        // after, which must have reached this follower under the new leader.
        let follower = if n2_is_leader { &n3 } else { &n2 };
        await_replicated(&follower.engine, b"node:1:before-failover", b"pre-failover").await;
        await_replicated(&follower.engine, b"node:1:after-failover", b"post-failover").await;

        let old = follower
            .engine
            .get(Partition::Node, b"node:1:before-failover")
            .expect("r");
        assert_eq!(
            old.as_deref(),
            Some(b"pre-failover".as_slice()),
            "pre-crash committed write (operationTime {pre_idx}) must survive failover, not roll back"
        );

        let new = follower
            .engine
            .get(Partition::Node, b"node:1:after-failover")
            .expect("r");
        assert_eq!(
            new.as_deref(),
            Some(b"post-failover".as_slice()),
            "new data should replicate after failover"
        );

        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(result.is_ok(), "TIMED OUT — cluster_leader_failover");
}

/// Cluster crash recovery: write → shutdown all → reopen → verify data + cluster works.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_crash_recovery() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(45), async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let dir1 = tempfile::tempdir().expect("d1");
        let dir2 = tempfile::tempdir().expect("d2");
        let dir3 = tempfile::tempdir().expect("d3");
        let path1 = dir1.path().to_path_buf();
        let path2 = dir2.path().to_path_buf();
        let path3 = dir3.path().to_path_buf();

        // Step 1: Bootstrap + write data
        {
            let e1 = Arc::new(
                StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                    "default",
                    &path1,
                    Media::Hdd,
                    Durability::Durable,
                    Tier::Warm,
                )]))
                .expect("open 1"),
            );
            let e2 = member_engine_at(&path2);
            let e3 = member_engine_at(&path3);

            let n1 = RaftNode::open_cluster(
                1,
                Arc::clone(&e1),
                format!("127.0.0.1:{p1}").parse().expect("a"),
                format!("http://127.0.0.1:{p1}"),
                conn(1),
            )
            .await
            .expect("n1");
            let n2 = RaftNode::open_joining(
                2,
                Arc::clone(&e2),
                format!("127.0.0.1:{p2}").parse().expect("a"),
                conn(2),
                enroll(&n1, format!("127.0.0.1:{p1}")),
            )
            .await
            .expect("n2");
            let n3 = RaftNode::open_joining(
                3,
                Arc::clone(&e3),
                format!("127.0.0.1:{p3}").parse().expect("a"),
                conn(3),
                enroll(&n1, format!("127.0.0.1:{p1}")),
            )
            .await
            .expect("n3");

            // A membership change is a write, so it needs a leader to accept it.
            // Calling it before one exists blocks until the test's own timeout,
            // which reads as a hang rather than as an election that took a moment.
            await_leadership(&n1).await;
            n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
                .await
                .expect("add 2");
            n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
                .await
                .expect("add 3");
            n1.change_membership(vec![1, 2, 3])
                .await
                .expect("membership");
            tokio::time::sleep(Duration::from_millis(800)).await;

            // Write data
            let pipeline = n1.pipeline();
            let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
            for i in 1..=3u64 {
                let p = RaftProposal {
                    id: id_gen.next(),
                    mutations: unit![Mutation::Put {
                        partition: PartitionId::Node,
                        key: format!("node:1:recovery-{i}").into_bytes(),
                        value: format!("val-{i}").into_bytes(),
                    }],
                    commit_ts: Timestamp::from_raw(100 + i),
                    start_ts: Timestamp::from_raw(99 + i),
                    bypass_rate_limiter: false,
                };
                pipeline.propose_and_wait(&p).expect("propose");
            }
            tokio::time::sleep(Duration::from_millis(500)).await;

            // Shutdown all
            n1.shutdown().await.expect("s1");
            n2.shutdown().await.expect("s2");
            n3.shutdown().await.expect("s3");
            drop(pipeline);
            drop((n1, n2, n3));
            // A shutdown waits out everything that holds the node's engine,
            // so the directory reopens as soon as it returns. The last node
            // down leads a group whose peers are gone, with its replication
            // tasks still in calls to them.
            for engine in [&e1, &e2, &e3] {
                assert_eq!(
                    Arc::strong_count(engine),
                    1,
                    "a stopped node still holds its engine: {:?}",
                    coordinode_raft::engine_hold::engine_holders(engine)
                );
            }
        }
        // All dropped, files flushed

        // Step 2: Reopen all nodes from same storage, verify data
        {
            let e1 = Arc::new(
                StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                    "default",
                    &path1,
                    Media::Hdd,
                    Durability::Durable,
                    Tier::Warm,
                )]))
                .expect("reopen 1"),
            );
            let e2 = Arc::new(
                StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                    "default",
                    &path2,
                    Media::Hdd,
                    Durability::Durable,
                    Tier::Warm,
                )]))
                .expect("reopen 2"),
            );
            let e3 = Arc::new(
                StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                    "default",
                    &path3,
                    Media::Hdd,
                    Durability::Durable,
                    Tier::Warm,
                )]))
                .expect("reopen 3"),
            );

            // Reopen with SAME ports so membership addresses match. Each node
            // proves its identity under a fresh certificate, as after renewal.
            let n1 = RaftNode::open_cluster(
                1,
                Arc::clone(&e1),
                format!("127.0.0.1:{p1}").parse().expect("a"),
                format!("http://127.0.0.1:{p1}"),
                conn(1),
            )
            .await
            .expect("reopen n1");
            let n2 = RaftNode::open_cluster(
                2,
                Arc::clone(&e2),
                format!("127.0.0.1:{p2}").parse().expect("a"),
                format!("http://127.0.0.1:{p2}"),
                conn(2),
            )
            .await
            .expect("reopen n2");
            let n3 = RaftNode::open_cluster(
                3,
                Arc::clone(&e3),
                format!("127.0.0.1:{p3}").parse().expect("a"),
                format!("http://127.0.0.1:{p3}"),
                conn(3),
            )
            .await
            .expect("reopen n3");

            // Wait for any member to win the election, bounded as
            // `await_leadership` is: a fixed sleep fails on a loaded machine.
            let mut any_leader = false;
            for _ in 0..150 {
                if n1.is_leader().await || n2.is_leader().await || n3.is_leader().await {
                    any_leader = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            assert!(any_leader, "cluster should elect a leader after restart");

            // Verify data survived on all nodes
            for (label, engine) in [("n1", &e1), ("n2", &e2), ("n3", &e3)] {
                for i in 1..=3u64 {
                    let val = engine
                        .get(Partition::Node, format!("node:1:recovery-{i}").as_bytes())
                        .expect("read");
                    assert_eq!(
                        val.as_deref(),
                        Some(format!("val-{i}").as_bytes()),
                        "{label}: data i={i} did not survive cluster restart"
                    );
                }
            }

            // Verify cluster is functional: propose through the leader. A
            // restarted group may hold a second election before it settles, so
            // the leader is looked up again whenever the one asked has stepped
            // down; the same proposal id makes a retry a replay, never a
            // second write.
            let id_gen = ProposalIdGenerator::with_base(99u64 << 48);
            let p = RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:1:post-recovery".to_vec(),
                    value: b"works!".to_vec(),
                }],
                commit_ts: Timestamp::from_raw(500),
                start_ts: Timestamp::from_raw(499),
                bypass_rate_limiter: false,
            };
            let mut outcome = None;
            for _ in 0..150 {
                let leader = if n1.is_leader().await {
                    &n1
                } else if n2.is_leader().await {
                    &n2
                } else if n3.is_leader().await {
                    &n3
                } else {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                };
                match leader.pipeline().propose_and_wait(&p) {
                    Err(ProposalError::NotLeader { .. }) => {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                    other => {
                        outcome = Some(other);
                        break;
                    }
                }
            }
            outcome
                .expect("a leader takes the proposal after cluster restart")
                .expect("propose after cluster restart");

            n1.shutdown().await.expect("s1");
            n2.shutdown().await.expect("s2");
            n3.shutdown().await.expect("s3");
        }
    })
    .await;

    assert!(result.is_ok(), "TIMED OUT — cluster_crash_recovery");
}

/// Trigger snapshot on leader: verify snapshot is built with real data
/// and that log purge works correctly afterward.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_snapshot_build_and_purge() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;

        // Write data through leader
        let pipeline = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);

        for i in 1..=5u64 {
            let proposal = RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:1:snap-test-{i}").into_bytes(),
                    value: format!("data-{i}").into_bytes(),
                }],
                commit_ts: Timestamp::from_raw(100 + i),
                start_ts: Timestamp::from_raw(99 + i),
                bypass_rate_limiter: false,
            };
            pipeline.propose_and_wait(&proposal).expect("propose");
        }

        // Wait for replication
        tokio::time::sleep(Duration::from_millis(1000)).await;

        n1.node.checkpoint().await.expect("snapshot");
        assert!(
            n1.node.snapshot_builds() > 0,
            "the checkpoint builds a snapshot"
        );

        // The data a follower would get: the store pinned and streamed.
        let snap = n1
            .node
            .raft()
            .get_snapshot()
            .await
            .expect("get_snapshot")
            .expect("a snapshot once entries applied");
        assert!(
            snap.meta.last_log_id.is_some(),
            "snapshot should have last_log_id"
        );
        let (mut transfer, work) = match snap.snapshot {
            coordinode_raft::snapshot::SnapshotData::Pinned { transfer, _work } => {
                Some((transfer, _work))
            }
            _ => None,
        }
        .expect("the snapshot to send is the pinned store");
        let mut snap_data = Vec::new();
        std::io::Read::read_to_end(&mut transfer, &mut snap_data).expect("read snapshot");
        assert_eq!(snap_data.len() as u64, transfer.len());
        // The pins hold the store's files, and a shutdown waits for them.
        drop(transfer);
        drop(work);
        assert!(
            snap_data.len() > 100,
            "snapshot data should contain actual KV data, got {} bytes",
            snap_data.len()
        );
        assert_eq!(&snap_data[..4], b"CNST", "the store transfer stream");

        // Trigger log purge up to a known index
        let applied = n1.node.applied_index();
        if applied > 2 {
            n1.node
                .raft()
                .trigger()
                .purge_log(applied - 1)
                .await
                .expect("trigger purge");

            tokio::time::sleep(Duration::from_millis(500)).await;
        }

        // Verify data is still accessible after snapshot + purge
        for i in 1..=5u64 {
            let val = n1
                .engine
                .get(Partition::Node, format!("node:1:snap-test-{i}").as_bytes())
                .expect("read after snapshot");
            assert_eq!(
                val.as_deref(),
                Some(format!("data-{i}").as_bytes()),
                "data-{i} should survive snapshot + purge"
            );
        }

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_snapshot_build_and_purge"
    );
}

/// Snapshot install on follower: build snapshot from leader data, manually
/// install on a fresh engine, verify all KV data transferred.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_snapshot_install_restores_data() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;

        // Write data across multiple partitions
        let pipeline = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);

        // Node data
        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![
                Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:0:100".to_vec(),
                    value: b"alice-data".to_vec(),
                },
                Mutation::Put {
                    partition: PartitionId::Adj,
                    key: b"adj:KNOWS:out:100".to_vec(),
                    value: b"\x01\xc8".to_vec(),
                },
                Mutation::Put {
                    partition: PartitionId::Schema,
                    key: b"schema:label:User".to_vec(),
                    value: b"{}".to_vec(),
                },
            ],
            commit_ts: Timestamp::from_raw(200),
            start_ts: Timestamp::from_raw(199),
            bypass_rate_limiter: false,
        };
        pipeline
            .propose_and_wait(&proposal)
            .expect("propose multi-partition");

        tokio::time::sleep(Duration::from_millis(1000)).await;

        // Build a snapshot from leader state
        let mut snap_data = std::io::Cursor::new(Vec::new());
        coordinode_raft::snapshot::write_full_snapshot(&n1.engine, None, &mut snap_data)
            .expect("build snapshot from leader");
        let snap_data = snap_data.into_inner();

        // Install snapshot into a completely fresh engine (simulating new node)
        let fresh_dir = tempfile::tempdir().expect("fresh dir");
        let fresh_config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            fresh_dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        let fresh_engine = Arc::new(StorageEngine::open(&fresh_config).expect("fresh engine"));

        coordinode_raft::snapshot::install_full_snapshot(&fresh_engine, &snap_data)
            .expect("install snapshot on fresh engine");

        // Verify data was transferred by checking partition entry counts.
        // Data is MVCC-versioned (keys include version suffix), so we
        // verify via prefix scan count, not exact key lookup.
        let node_count = fresh_engine
            .prefix_scan(Partition::Node, b"")
            .expect("scan node")
            .count();
        assert!(
            node_count > 0,
            "node partition should have entries from snapshot, got {node_count}"
        );

        let adj_count = fresh_engine
            .prefix_scan(Partition::Adj, b"")
            .expect("scan adj")
            .count();
        assert!(
            adj_count > 0,
            "adj partition should have entries from snapshot, got {adj_count}"
        );

        let schema_count = fresh_engine
            .prefix_scan(Partition::Schema, b"")
            .expect("scan schema")
            .count();
        assert!(
            schema_count > 0,
            "schema partition should have entries from snapshot, got {schema_count}"
        );

        // Also verify via plain key read
        let node_val = fresh_engine
            .get(Partition::Node, b"node:0:100")
            .expect("get node");
        assert!(
            node_val.is_some(),
            "node data should be readable from snapshot"
        );

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_snapshot_install_restores_data"
    );
}

/// Background snapshot trigger: with a size threshold any growth reaches and
/// a 1 s minimum interval, a snapshot is built WITHOUT explicit trigger()
/// call.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_background_snapshot_trigger() {
    use coordinode_raft::cluster::SnapshotTriggerConfig;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(20), async {
        let p1 = alloc_port();

        // Create leader with 1s snapshot trigger interval
        let dir = tempfile::tempdir().expect("tempdir");
        let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let listen_addr: std::net::SocketAddr = format!("127.0.0.1:{p1}").parse().expect("addr");

        let snap_config = SnapshotTriggerConfig {
            min_interval: Duration::from_secs(1),
            log_bytes: 0, // any growth is enough
            ..Default::default()
        };

        let n1 = RaftNode::open_cluster_with_options(
            1,
            Arc::clone(&engine),
            listen_addr,
            format!("http://127.0.0.1:{p1}"),
            NodeOptions {
                snapshots: snap_config,
                ..options(1)
            },
        )
        .await
        .expect("open leader with short trigger");

        tokio::time::sleep(Duration::from_millis(500)).await;

        // Write data (need some entries for openraft to build a non-empty snapshot)
        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        for i in 1..=3u64 {
            let proposal = RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:1:bg-trigger-{i}").into_bytes(),
                    value: format!("val-{i}").into_bytes(),
                }],
                commit_ts: Timestamp::from_raw(100 + i),
                start_ts: Timestamp::from_raw(99 + i),
                bypass_rate_limiter: false,
            };
            pipeline.propose_and_wait(&proposal).expect("propose");
        }

        // NO explicit trigger().snapshot() call — wait for background task
        // Background trigger interval = 1s, so after 3s it should have fired
        tokio::time::sleep(Duration::from_secs(4)).await;

        // Verify snapshot was built automatically
        assert!(
            n1.snapshot_builds() > 0,
            "background trigger should have built a snapshot within 4 seconds"
        );

        n1.shutdown().await.expect("shutdown");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_background_snapshot_trigger"
    );
}

/// A log that grows past the size threshold is snapshotted, with the entry
/// count out of reach and no minimum interval: a few large entries compact
/// the log as a count of small ones would.
#[tokio::test(flavor = "multi_thread")]
async fn a_log_grown_past_its_size_threshold_is_snapshotted() {
    use coordinode_raft::cluster::SnapshotTriggerConfig;

    let result = tokio::time::timeout(Duration::from_secs(30), async {
        let p1 = alloc_port();
        let dir = tempfile::tempdir().expect("tempdir");
        let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let n1 = RaftNode::open_cluster_with_options(
            1,
            Arc::clone(&engine),
            format!("127.0.0.1:{p1}").parse().expect("addr"),
            format!("http://127.0.0.1:{p1}"),
            NodeOptions {
                snapshots: SnapshotTriggerConfig {
                    logs_since_last: u64::MAX,
                    log_bytes: 64 * 1024,
                    min_interval: Duration::ZERO,
                },
                ..options(1)
            },
        )
        .await
        .expect("open leader");
        tokio::time::sleep(Duration::from_millis(500)).await;

        // A handful of entries, each far larger than the count would matter
        // for, together well past the size threshold.
        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        for i in 1..=8u64 {
            let proposal = RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:1:size-trigger-{i}").into_bytes(),
                    value: vec![b'x'; 32 * 1024],
                }],
                commit_ts: Timestamp::from_raw(100 + i),
                start_ts: Timestamp::from_raw(99 + i),
                bypass_rate_limiter: false,
            };
            pipeline.propose_and_wait(&proposal).expect("propose");
        }

        let mut snapshotted = false;
        for _ in 0..50 {
            if n1
                .raft()
                .get_snapshot()
                .await
                .expect("get_snapshot")
                .is_some()
            {
                snapshotted = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        assert!(snapshotted, "the size threshold never triggered a snapshot");
        n1.shutdown().await.expect("shutdown");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT — a_log_grown_past_its_size_threshold_is_snapshotted"
    );
}

/// The background trigger must NOT rebuild a snapshot when no entries
/// were applied since the last build: every build captures ALL partitions,
/// pausing applies while it flushes them.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_snapshot_trigger_skips_when_no_new_entries() {
    use coordinode_raft::cluster::SnapshotTriggerConfig;

    let result = tokio::time::timeout(Duration::from_secs(60), async {
        let p1 = alloc_port();
        let dir = tempfile::tempdir().expect("tempdir");
        let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let listen_addr: std::net::SocketAddr = format!("127.0.0.1:{p1}").parse().expect("addr");

        let snap_config = SnapshotTriggerConfig {
            min_interval: Duration::from_secs(1),
            log_bytes: 0, // the size criterion is always satisfied
            ..Default::default()
        };
        let n1 = RaftNode::open_cluster_with_options(
            1,
            Arc::clone(&engine),
            listen_addr,
            format!("http://127.0.0.1:{p1}"),
            NodeOptions {
                snapshots: snap_config,
                ..options(1)
            },
        )
        .await
        .expect("open leader");
        tokio::time::sleep(Duration::from_millis(500)).await;

        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(2u64 << 48);
        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:snap-skip".to_vec(),
                value: b"v".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100),
            start_ts: Timestamp::from_raw(99),
            bypass_rate_limiter: false,
        };
        pipeline.propose_and_wait(&proposal).expect("propose");

        // Let the trigger build a snapshot that covers this entry. A build the
        // trigger started before the entry applied covers less, and the
        // rebuild that follows is owed, not idle; counting builds alone would
        // take that owed rebuild for a spurious one. Polled rather than slept
        // on: under a loaded machine a build takes longer than any fixed pause.
        let builds_after_first = await_snapshot_covering(&n1, n1.applied_index()).await;

        // NO new entries: several more check intervals must not rebuild.
        tokio::time::sleep(Duration::from_secs(4)).await;
        let builds_after_idle = n1.snapshot_builds();
        assert_eq!(
            builds_after_idle,
            builds_after_first,
            "snapshot was rebuilt {} time(s) with no new applied entries",
            builds_after_idle - builds_after_first
        );

        // A new entry re-arms the trigger.
        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:snap-skip-2".to_vec(),
                value: b"v2".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(200),
            start_ts: Timestamp::from_raw(199),
            bypass_rate_limiter: false,
        };
        pipeline.propose_and_wait(&proposal).expect("propose 2");
        await_builds_above(&n1, builds_after_idle).await;

        n1.shutdown().await.expect("shutdown");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_snapshot_trigger_skips_when_no_new_entries"
    );
}

/// Wait until the node has built more than `builds` snapshots, returning the
/// new count; panics (through the caller's timeout) if it never does.
/// Block until the node's last snapshot covers `index`, then return how many
/// snapshots it has built.
async fn await_snapshot_covering(node: &RaftNode, index: u64) -> u64 {
    loop {
        let covered = node
            .raft()
            .metrics()
            .borrow_watched()
            .snapshot
            .map(|id| id.index);
        if covered.is_some_and(|c| c >= index) {
            return node.snapshot_builds();
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

async fn await_builds_above(node: &RaftNode, builds: u64) -> u64 {
    loop {
        let now = node.snapshot_builds();
        if now > builds {
            return now;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// gRPC snapshot transfer e2e: leader takes snapshot, purges logs, then
/// a new node joins. The leader can't send AppendEntries (logs purged),
/// so openraft sends snapshot via gRPC. Verify new node has the data.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_snapshot_grpc_transfer_to_new_node() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(45), async {
        let p1 = alloc_port();
        let p2 = alloc_port();

        // Leader with disabled background trigger (we control timing manually)
        let dir1 = tempfile::tempdir().expect("d1");
        let e1 = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir1.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open1"),
        );
        let snap_config = coordinode_raft::cluster::SnapshotTriggerConfig {
            min_interval: Duration::from_secs(3600), // no snapshot of its own
            log_bytes: u64::MAX,                     // disable size-based
            ..Default::default()
        };

        let n1 = RaftNode::open_cluster_with_options(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            NodeOptions {
                snapshots: snap_config,
                ..options(1)
            },
        )
        .await
        .expect("leader");

        await_leadership(&n1).await;

        // Write data
        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        for i in 1..=5u64 {
            let p = RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:1:xfer-{i}").into_bytes(),
                    value: format!("val-{i}").into_bytes(),
                }],
                commit_ts: Timestamp::from_raw(100 + i),
                start_ts: Timestamp::from_raw(99 + i),
                bypass_rate_limiter: false,
            };
            pipeline.propose_and_wait(&p).expect("propose");
        }
        tokio::time::sleep(Duration::from_millis(500)).await;

        // Take snapshot and purge all logs
        n1.checkpoint().await.expect("snapshot");

        let applied = n1.applied_index();
        if applied > 1 {
            n1.raft()
                .trigger()
                .purge_log(applied)
                .await
                .expect("trigger purge");
            tokio::time::sleep(Duration::from_millis(500)).await;
        }

        // Now add a NEW node that has never seen any data.
        // The leader's logs are purged, so it MUST send a snapshot via gRPC.
        let dir2 = tempfile::tempdir().expect("d2");
        let e2 = member_engine_at(dir2.path());

        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("joining node");

        // Add new node to cluster
        // A membership change is a write, so it needs a leader to accept it.
        // Calling it before one exists blocks until the test's own timeout,
        // which reads as a hang rather than as an election that took a moment.
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");

        // Wait for snapshot transfer + replication
        // This is the key moment: openraft detects node 2 needs entries
        // that are purged → triggers full_snapshot() → gRPC transfer
        tokio::time::sleep(Duration::from_secs(5)).await;

        // Verify data reached the new node via plain key reads
        let mut found = 0;
        for i in 1..=5u64 {
            let val = e2.get(Partition::Node, format!("node:1:xfer-{i}").as_bytes());
            if let Ok(Some(_)) = val {
                found += 1;
            }
        }

        // Snapshot should have transferred most data. We check >= 3 as a
        // reasonable threshold (MVCC visibility depends on snapshot timing).
        assert!(
            found >= 3,
            "new node should have received data via snapshot transfer, found {found}/5 entries"
        );

        tracing::info!(
            found,
            "gRPC snapshot transfer verified: {found}/5 entries on new node"
        );

        n1.shutdown().await.expect("shutdown 1");
        n2.shutdown().await.expect("shutdown 2");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_snapshot_grpc_transfer_to_new_node"
    );
}

/// Stands in for the index layer: captures a fixed inventory, seals it by
/// appending a marker, and records every inventory a transfer hands it.
struct InventoryRecorder {
    captured: &'static [u8],
    captures: std::sync::atomic::AtomicUsize,
    received: std::sync::Mutex<Vec<Option<Vec<u8>>>>,
}

impl InventoryRecorder {
    fn new(captured: &'static [u8]) -> Arc<Self> {
        Arc::new(Self {
            captured,
            captures: std::sync::atomic::AtomicUsize::new(0),
            received: std::sync::Mutex::new(Vec::new()),
        })
    }
}

impl coordinode_storage::engine::index_copies::IndexCopyQualifier for InventoryRecorder {
    fn capture(
        &self,
        _engine: &StorageEngine,
    ) -> coordinode_storage::error::StorageResult<Vec<u8>> {
        self.captures
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(self.captured.to_vec())
    }

    fn seal(
        &self,
        _engine: &StorageEngine,
        captured: &[u8],
    ) -> coordinode_storage::error::StorageResult<Vec<u8>> {
        Ok([captured, b"+sealed"].concat())
    }

    fn installed(
        &self,
        engine: &StorageEngine,
        inventory: Option<&[u8]>,
        _room: &coordinode_storage::engine::core::RecordRoom,
    ) -> coordinode_storage::error::StorageResult<()> {
        self.received
            .lock()
            .expect("recorder lock")
            .push(inventory.map(<[u8]>::to_vec));
        engine.delete(
            Partition::Schema,
            coordinode_storage::engine::index_copies::INDEX_TRANSFER_KEY,
        )
    }

    fn copy_proof(
        &self,
        _engine: &StorageEngine,
        _generation: u64,
    ) -> coordinode_storage::error::StorageResult<Option<(Vec<u8>, u64)>> {
        Ok(None)
    }
}

/// A snapshot carries the index inventory the leader takes and seals when
/// it pins its store to send it, to the new member's index layer; a snapshot
/// the new member sends in turn carries its own inventory, never the
/// leader's account of its copies.
#[tokio::test(flavor = "multi_thread")]
async fn a_snapshot_carries_the_sealed_index_inventory() {
    let result = tokio::time::timeout(Duration::from_secs(45), async {
        let (p1, p2) = (alloc_port(), alloc_port());
        let open = |dir: &std::path::Path| {
            Arc::new(
                StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                    "default",
                    dir,
                    Media::Hdd,
                    Durability::Durable,
                    Tier::Warm,
                )]))
                .expect("open"),
            )
        };
        let (dir1, dir2) = (
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
        );
        let (e1, e2) = (open(dir1.path()), member_engine_at(dir2.path()));
        let leader_layer = InventoryRecorder::new(b"leader inventory");
        let member_layer = InventoryRecorder::new(b"member inventory");
        e1.set_index_copy_qualifier(Arc::clone(&leader_layer) as _)
            .expect("register the leader's index layer");
        // The joiner holds no namespace until the snapshot brings one: its
        // index layer registers once it is there.

        let n1 = RaftNode::open_cluster_with_options(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            NodeOptions {
                snapshots: coordinode_raft::cluster::SnapshotTriggerConfig {
                    min_interval: Duration::from_secs(3600),
                    log_bytes: u64::MAX,
                    ..Default::default()
                },
                ..options(1)
            },
        )
        .await
        .expect("leader");
        await_leadership(&n1).await;
        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        for i in 1..=3u64 {
            pipeline
                .propose_and_wait(&RaftProposal {
                    id: id_gen.next(),
                    mutations: unit![Mutation::Put {
                        partition: PartitionId::Node,
                        key: format!("node:1:inv-{i}").into_bytes(),
                        value: b"v".to_vec(),
                    }],
                    commit_ts: Timestamp::from_raw(100 + i),
                    start_ts: Timestamp::from_raw(99 + i),
                    bypass_rate_limiter: false,
                })
                .expect("propose");
        }
        let applied = n1.applied_index();
        n1.checkpoint().await.expect("snapshot");
        n1.raft().trigger().purge_log(applied).await.expect("purge");

        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("joining node");
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        await_condition(
            Duration::from_secs(20),
            "the snapshot never reached node 2",
            // The record is begun empty before the trees are replaced and
            // takes the inventory once they are.
            || {
                e2.is_bound()
                    && e2
                        .index_transfer_inventory()
                        .is_ok_and(|kept| kept.is_some_and(|inventory| inventory.is_some()))
            },
        )
        .await;
        assert!(
            leader_layer
                .captures
                .load(std::sync::atomic::Ordering::Relaxed)
                >= 1,
            "the pin sent took the inventory"
        );
        // Installed before any index layer of the namespace was open there:
        // the inventory is kept with the transfer's record for it.
        assert_eq!(
            e2.index_transfer_inventory().expect("read"),
            Some(Some(b"leader inventory+sealed".to_vec())),
            "the inventory taken with the pin, sealed when sent"
        );
        e2.set_index_copy_qualifier(Arc::clone(&member_layer) as _)
            .expect("register the member's index layer");

        let before = member_layer
            .captures
            .load(std::sync::atomic::Ordering::Relaxed);
        let snapshot = n2
            .raft()
            .get_snapshot()
            .await
            .expect("get_snapshot")
            .expect("the installed store is a snapshot");
        drop(snapshot);
        assert!(
            member_layer
                .captures
                .load(std::sync::atomic::Ordering::Relaxed)
                > before,
            "the new member pins its store with its own inventory"
        );

        n1.shutdown().await.expect("shutdown 1");
        n2.shutdown().await.expect("shutdown 2");
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// Poll `cond` every 100ms for up to `within`; panic naming `what` if it never holds.
async fn await_condition(within: Duration, what: &str, cond: impl Fn() -> bool) {
    let deadline = tokio::time::Instant::now() + within;
    while !cond() {
        assert!(tokio::time::Instant::now() < deadline, "{what}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// A follower that catches up by installing a snapshot reports the snapshot's
/// entries as applied at once. On an idle cluster no later entry moves its
/// applied watermark, so a causal read on it for an index the snapshot covers
/// would otherwise wait for a write that never comes and time out. It then
/// holds the newest value of every namespace, one the sender had closed for
/// being idle included.
#[tokio::test(flavor = "multi_thread")]
async fn follower_caught_up_by_snapshot_serves_causal_reads_while_idle() {
    use openraft::async_runtime::watch::WatchReceiver;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(60), async {
        let (p1, p2, p3) = (alloc_port(), alloc_port(), alloc_port());
        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let dir3 = tempfile::tempdir().expect("d3");
        let open3 = || member_engine_at(dir3.path());
        let e3 = open3();
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1.node, n1.addr.clone()),
        )
        .await
        .expect("n3");

        await_leadership(&n1.node).await;
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add3");
        n1.node
            .change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        tokio::time::sleep(Duration::from_millis(800)).await;

        let pipeline = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let propose = |at: u64, mutations: Vec<Mutation>| {
            pipeline
                .propose_and_wait(&RaftProposal {
                    id: id_gen.next(),
                    mutations,
                    commit_ts: Timestamp::from_raw(at),
                    start_ts: Timestamp::from_raw(at - 1),
                    bypass_rate_limiter: false,
                })
                .expect("propose")
                .applied_index
                .expect("a replicated write has an index")
        };
        let put = |key: &[u8], value: &[u8]| Mutation::Put {
            partition: PartitionId::Node,
            key: key.to_vec(),
            value: value.to_vec(),
        };
        // One key with a value of its own in each of two namespaces, which
        // node 3 holds before it goes down.
        const KEY: &[u8] = b"node:1:both";
        propose(
            50,
            unit![Mutation::Command(MetadataCommand::CreateNamespace {
                name: "other".into(),
                token: coordinode_storage::engine::metadata::namespace_token(),
                storage: Default::default(),
            })],
        );
        let sender = n1.engine.deployment();
        let own = n1.engine.namespace();
        let other = sender.namespace_id("other").expect("other");
        assert_ne!(own, other);
        let both = |of_own: &[u8], of_other: &[u8]| {
            let mut mutations = in_namespace(own, [put(KEY, of_own)]);
            mutations.extend(in_namespace(other, [put(KEY, of_other)]));
            mutations
        };
        let held = |engine: &StorageEngine, id| {
            engine
                .deployment()
                .engine(id)
                .expect("bind")
                .get(Partition::Node, KEY)
                .expect("read")
                .map(|value| value.to_vec())
        };
        let before = propose(51, both(b"own-before", b"other-before"));
        await_condition(Duration::from_secs(10), "node 3 applies both", || {
            n3.applied_through() > before
        })
        .await;
        assert_eq!(held(&e3, own).as_deref(), Some(&b"own-before"[..]));
        assert_eq!(held(&e3, other).as_deref(), Some(&b"other-before"[..]));

        // Node 3 goes down while the other two keep committing.
        n3.shutdown().await.expect("shutdown n3");
        drop(n3);
        drop(e3);

        propose(100, both(b"own-after", b"other-after"));
        let mut last = 0;
        for i in 1..=5u64 {
            last = propose(
                100 + i,
                unit![put(format!("node:1:idle-{i}").as_bytes(), b"v")],
            );
        }
        assert!(last > before);

        // Snapshot and purge on the leader, so node 3 can catch up only from
        // the snapshot.
        n1.node.checkpoint().await.expect("snapshot");
        n1.node
            .raft()
            .trigger()
            .purge_log(last)
            .await
            .expect("trigger purge");
        // The trigger only asks: openraft purges later. A node 3 back before
        // then would be caught up from the log instead.
        await_condition(Duration::from_secs(10), "leader purges its log", || {
            n1.node
                .raft()
                .metrics()
                .borrow_watched()
                .purged
                .is_some_and(|id| id.index >= last)
        })
        .await;

        // The sender closes the second namespace for being idle, as its own
        // passes do. Two passes in a row: the first may find it reached since
        // the one before. It takes a snapshot for node 3 all along, and one
        // that opens the namespace again is right to: what counts is what
        // node 3 installs of a namespace closed after its last write.
        await_condition(Duration::from_secs(10), "the sender closes it", || {
            (0..2).any(|_| {
                sender.close_idle_namespaces().expect("pass");
                !sender.namespace_is_open(other)
            })
        })
        .await;

        // Restart node 3. The port was free during the downtime, so another
        // test may hold it for a moment; retry the bind.
        let e3 = open3();
        assert_eq!(held(&e3, own).as_deref(), Some(&b"own-before"[..]));
        assert_eq!(held(&e3, other).as_deref(), Some(&b"other-before"[..]));
        assert!(n1.node.is_leader().await, "the sender leads");
        let mut reopened = None;
        for _ in 0..20 {
            match RaftNode::open_cluster(
                3,
                Arc::clone(&e3),
                format!("127.0.0.1:{p3}").parse().expect("a"),
                format!("http://127.0.0.1:{p3}"),
                conn(3),
            )
            .await
            {
                Ok(n) => {
                    reopened = Some(n);
                    break;
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(500)).await,
            }
        }
        let n3 = reopened.expect("reopen n3");

        await_condition(
            Duration::from_secs(20),
            "node 3 installs the snapshot",
            || {
                n3.raft()
                    .metrics()
                    .borrow_watched()
                    .snapshot
                    .is_some_and(|id| id.index >= last)
            },
        )
        .await;

        let mut fence = n3.read_fence();
        let position = coordinode_core::txn::read_concern::HistoryPosition {
            history: fence
                .history()
                .expect("the installed state names its history"),
            index: last,
        };
        fence
            .await_causal(None, Some(position), None)
            .await
            .expect("the snapshot already holds the index");
        assert!(n3.applied_through() > last);
        // Read from node 3's own store, no write committed since.
        assert_eq!(
            e3.deployment().namespace_id("other").expect("other"),
            other,
            "the namespace keeps its id"
        );
        assert_eq!(held(&e3, own).as_deref(), Some(&b"own-after"[..]));
        assert_eq!(
            held(&e3, other).as_deref(),
            Some(&b"other-after"[..]),
            "the namespace closed on the sender did not arrive"
        );

        n1.node.shutdown().await.expect("s1");
        n2.node.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — follower_caught_up_by_snapshot_serves_causal_reads_while_idle"
    );
}

/// A leader shutting down hands its leadership to a voter that is still
/// there. The first voter in the membership may already be stopped: handing
/// leadership to it waits out the whole transfer timeout, and the group then
/// has to find its leader by election after all.
#[tokio::test(flavor = "multi_thread")]
async fn shutdown_hands_leadership_to_a_live_voter() {
    use openraft::async_runtime::watch::WatchReceiver;

    let result = tokio::time::timeout(Duration::from_secs(90), async {
        let (p1, p2, p3) = (alloc_port(), alloc_port(), alloc_port());
        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let n3 = create_follower(3, p3, &n1).await;

        await_leadership(&n1.node).await;
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add 3");
        n1.node
            .change_membership(vec![1, 2, 3])
            .await
            .expect("three voters");

        // Node 2, the first voter after the leader, stops, and the leader
        // goes on without hearing from it for longer than an election takes.
        n2.node.shutdown().await.expect("shutdown 2");
        let election = Duration::from_millis(n1.node.raft().config().election_timeout_max);
        tokio::time::sleep(election * 2).await;

        let started = tokio::time::Instant::now();
        n1.node.shutdown().await.expect("shutdown 1");
        let took = started.elapsed();
        assert!(
            took < Duration::from_secs(4),
            "the leader took {took:?} to stop: it handed leadership to a stopped voter"
        );
        await_condition(Duration::from_secs(5), "node 3 takes over", || {
            n3.node.raft().metrics().borrow_watched().current_leader == Some(3)
        })
        .await;

        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: shutdown_hands_leadership_to_a_live_voter"
    );
}

/// A peer that refuses every call is retried at the replication backoff, not
/// in a loop. The backoff sleeps inside the stream of requests, so a transport
/// that fails before taking the first request never sleeps it: the leader then
/// redials the peer about once a millisecond for as long as it is down, which
/// on a loaded host starves the members that are up.
#[tokio::test(flavor = "multi_thread")]
async fn a_peer_that_refuses_every_call_is_retried_at_the_backoff() {
    let result = tokio::time::timeout(Duration::from_secs(60), async {
        // Accepts each connection and drops it at once: every call fails.
        let refusing = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = refusing.local_addr().expect("local addr");
        let dialed = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let holder = {
            let dialed = Arc::clone(&dialed);
            tokio::spawn(async move {
                while let Ok((conn, _)) = refusing.accept().await {
                    dialed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(conn);
                }
            })
        };

        let n1 = create_leader(1, alloc_port()).await;
        await_leadership(&n1.node).await;
        n1.node
            .add_node(2, format!("http://{addr}"), ident(2))
            .await
            .expect("add learner");
        // Past the errors that switch the backoff on.
        tokio::time::sleep(Duration::from_millis(500)).await;
        let before = dialed.load(std::sync::atomic::Ordering::Relaxed);
        tokio::time::sleep(Duration::from_secs(2)).await;
        let calls = dialed.load(std::sync::atomic::Ordering::Relaxed) - before;
        // Replication at one try per 200 ms is ten; heartbeats every 50 ms
        // are forty more. A loop without the backoff dials thousands.
        assert!(
            calls < 200,
            "the leader dialed a refusing peer {calls} times in two seconds"
        );
        n1.node.shutdown().await.expect("shutdown");
        holder.abort();
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_peer_that_refuses_every_call_is_retried_at_the_backoff"
    );
}

/// A node shutting down while a call to a peer hangs must neither wait the
/// call out nor leave anything holding its engine. A peer that accepts the
/// connection and never answers keeps a replication task inside its call,
/// with a reader of the log, and so the engine, in hand; the directory must
/// still reopen as soon as the shutdown returns.
#[tokio::test(flavor = "multi_thread")]
async fn shutdown_does_not_wait_out_a_peer_that_never_answers() {
    let result = tokio::time::timeout(Duration::from_secs(60), async {
        let peer = SilentPeer::listen().await;

        // Far past the bound below, so a shutdown that waits the dial out
        // cannot pass for one that is merely slow.
        let port = alloc_port();
        let connections = PeerConnections::new(PKI.context(1)).with_timeouts(
            coordinode_wire::peer::PeerTimeouts {
                connect: Duration::from_secs(20),
                ..Default::default()
            },
        );
        let dir = tempfile::tempdir().expect("tempdir");
        let engine =
            Arc::new(StorageEngine::open(&node_storage(dir.path(), 0)).expect("open the store"));
        let node = RaftNode::open_cluster(
            1,
            Arc::clone(&engine),
            format!("127.0.0.1:{port}").parse().expect("addr"),
            format!("http://127.0.0.1:{port}"),
            Arc::new(connections),
        )
        .await
        .expect("open the leader");
        await_leadership(&node).await;
        // Not blocking: the learner never catches up. Its connection stalls
        // in the TLS handshake the peer never answers.
        node.raft()
            .add_learner(
                2,
                coordinode_raft::member::MemberNode::new(
                    format!("http://{}", peer.addr()),
                    Some(coordinode_raft::member::MemberIdentity::from(&ident(2))),
                ),
                false,
            )
            .await
            .expect("add learner");
        // The connection is dialed only for a call waiting to travel on it.
        peer.dialed().await;

        let started = tokio::time::Instant::now();
        node.shutdown().await.expect("shutdown");
        let took = started.elapsed();
        drop(node);

        assert_eq!(
            Arc::strong_count(&engine),
            1,
            "the stopped node's tasks still hold the engine: {:?}",
            coordinode_raft::engine_hold::engine_holders(&engine)
        );
        assert!(
            took < Duration::from_secs(5),
            "shutdown waited {took:?} on a peer that never answers"
        );
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: shutdown_does_not_wait_out_a_peer_that_never_answers"
    );
}

/// A node whose consensus has stopped cannot answer an append stream, and
/// the stream must end with an error rather than cleanly. A leader reading a
/// cleanly ended stream keeps waiting on the entries it sent: it neither
/// retries nor falls back to a snapshot, so a follower that restarts in the
/// same process is never caught up.
#[tokio::test(flavor = "multi_thread")]
async fn append_stream_to_stopped_node_ends_with_an_error() {
    use coordinode_raft::proto::replication::RaftPayload;
    use coordinode_raft::proto::replication::raft_service_client::RaftServiceClient;
    use coordinode_raft::proto::replication::raft_service_server::RaftServiceServer;
    use coordinode_raft::storage::TypeConfig;
    use futures_util::StreamExt;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().expect("tempdir");
        let engine = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open"),
        );
        let connections = conn(1);
        let (node, handler) = RaftNode::open_cluster_embedded(
            1,
            Arc::clone(&engine),
            "http://127.0.0.1:1".to_string(),
            Arc::clone(&connections),
        )
        .await
        .expect("open node");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let incoming = coordinode_wire::peer::incoming(
            listener,
            Some(connections.context()),
            coordinode_wire::peer::Accept {
                clients: None,
                handshake_timeout: connections.timeouts().handshake,
                keepalive: connections.timeouts().keepalive,
            },
        )
        .expect("listener");
        let server = tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(RaftServiceServer::new(handler))
                .serve_with_incoming(incoming),
        );

        // The group's only voter speaking for itself, at its own version
        // and deployment: a call admission refuses would be refused before
        // the stream opens, which is not what this test is about.
        let record = node.version().local_handshake();
        let deployment = node.deployment().expect("a deployment");
        node.shutdown().await.expect("shutdown");

        let channel = conn(1)
            .channel(&PKI.target(1, addr.to_string()))
            .expect("channel");
        let mut client = RaftServiceClient::new(channel);
        let request = openraft::raft::AppendEntriesRequest::<TypeConfig> {
            vote: openraft::type_config::alias::VoteOf::<TypeConfig>::new(1, 1),
            prev_log_id: None,
            entries: Vec::new(),
            leader_commit: None,
        };
        let payload = RaftPayload {
            data: rmp_serde::to_vec(&request).expect("encode"),
            group: GroupId::FORMING.raw(),
        };
        let mut request = tonic::Request::new(futures_util::stream::iter([payload]));
        coordinode_raft::cluster::version::write_handshake(request.metadata_mut(), &record);
        request.metadata_mut().insert_bin(
            coordinode_raft::cluster::DEPLOYMENT_METADATA_KEY,
            tonic::metadata::MetadataValue::from_bytes(
                &coordinode_raft::cluster::layout_and_deployment(deployment),
            ),
        );
        let mut replies = client
            .stream_append(request)
            .await
            .expect("the stream opens")
            .into_inner();

        let first = replies.next().await;
        assert!(
            matches!(&first, Some(Err(status)) if status.code() == tonic::Code::Unavailable),
            "a stopped node must fail the stream, got {first:?}"
        );

        server.abort();
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: append_stream_to_stopped_node_ends_with_an_error"
    );
}

/// Multi-chunk gRPC snapshot transfer.
/// Same pattern as cluster_snapshot_grpc_transfer_to_new_node but with
/// large payload (>4MB) to verify chunked transfer protocol works
/// end-to-end through real gRPC.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_snapshot_multi_chunk_transfer() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(60), async {
        let p1 = alloc_port();
        let p2 = alloc_port();

        let dir1 = tempfile::tempdir().expect("d1");
        let e1 = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir1.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open1"),
        );
        let snap_config = coordinode_raft::cluster::SnapshotTriggerConfig {
            min_interval: Duration::from_secs(3600),
            log_bytes: u64::MAX,
            ..Default::default()
        };

        let n1 = RaftNode::open_cluster_with_options(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            NodeOptions {
                snapshots: snap_config,
                ..options(1)
            },
        )
        .await
        .expect("leader");

        await_leadership(&n1).await;

        // Write enough data to produce >4MB snapshot (multiple chunks).
        // Each value is 4KB, 1200 entries ≈ 4.8MB of node data.
        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let value_4kb = vec![0xABu8; 4096];

        for batch_start in (0..1200u64).step_by(50) {
            let mutations = coordinode_storage::engine::scope::store_unit(
                (batch_start..batch_start + 50).map(|i| Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:1:big-{i:05}").into_bytes(),
                    value: value_4kb.clone(),
                }),
            );
            let p = RaftProposal {
                id: id_gen.next(),
                mutations,
                commit_ts: Timestamp::from_raw(1000 + batch_start),
                start_ts: Timestamp::from_raw(999 + batch_start),
                bypass_rate_limiter: false,
            };
            pipeline.propose_and_wait(&p).expect("propose batch");
        }

        tokio::time::sleep(Duration::from_millis(500)).await;

        // Verify snapshot is large enough to produce multiple chunks
        let data_bytes = coordinode_raft::snapshot::write_full_snapshot(
            &e1,
            None,
            &mut tempfile::tempfile().expect("scratch file"),
        )
        .expect("build snapshot");
        let chunk_count =
            data_bytes.div_ceil(coordinode_raft::snapshot::SNAPSHOT_CHUNK_SIZE as u64);
        assert!(
            chunk_count > 1,
            "snapshot should produce multiple chunks, got {chunk_count} \
             (data size: {data_bytes} bytes, chunk size: {})",
            coordinode_raft::snapshot::SNAPSHOT_CHUNK_SIZE,
        );
        tracing::info!(data_bytes, chunk_count, "verified snapshot is multi-chunk");

        // Take a snapshot and purge logs to force gRPC snapshot transfer
        n1.checkpoint().await.expect("snapshot");

        let applied = n1.applied_index();
        if applied > 1 {
            n1.raft()
                .trigger()
                .purge_log(applied)
                .await
                .expect("trigger purge");
            tokio::time::sleep(Duration::from_millis(500)).await;
        }

        // Add new node — must receive snapshot via chunked gRPC transfer
        let dir2 = tempfile::tempdir().expect("d2");
        let e2 = member_engine_at(dir2.path());

        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("joining node");

        // A membership change is a write, so it needs a leader to accept it.
        // Calling it before one exists blocks until the test's own timeout,
        // which reads as a hang rather than as an election that took a moment.
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");

        // Wait until the new node has installed the snapshot (applied up to
        // the index it covers), up to a bound a slow host still meets.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        while n2.applied_index() < applied && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        let found = (0..1200u64)
            .filter(|i| {
                let key = format!("node:1:big-{i:05}");
                matches!(e2.get(Partition::Node, key.as_bytes()), Ok(Some(_)))
            })
            .count();
        assert!(
            found == 1200,
            "new node should hold every entry after installing the \
             multi-chunk snapshot (applied {} of {applied}), found {found}/1200",
            n2.applied_index()
        );

        tracing::info!(
            found,
            "multi-chunk gRPC snapshot transfer verified: {found}/1200 entries"
        );

        n1.shutdown().await.expect("shutdown 1");
        n2.shutdown().await.expect("shutdown 2");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_snapshot_multi_chunk_transfer"
    );
}

/// Follower restart reconnection.
/// Leader has cached gRPC connection to follower → follower shuts down →
/// follower restarts on same port → leader reconnects automatically →
/// new data replicates to restarted follower.
///
/// This specifically tests tonic connect_lazy() reconnection behavior.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_follower_restart_reconnection() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(45), async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let dir1 = tempfile::tempdir().expect("d1");
        let dir3 = tempfile::tempdir().expect("d3");
        let path3 = dir3.path().to_path_buf();

        let e1 = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir1.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open1"),
        );
        let e2_dir = tempfile::tempdir().expect("d2");
        let e2 = member_engine_at(e2_dir.path());
        let e3 = member_engine_at(&path3);

        // Bootstrap 3-node cluster
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");

        // A membership change is a write, so it needs a leader to accept it.
        // Calling it before one exists blocks until the test's own timeout,
        // which reads as a hang rather than as an election that took a moment.
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        tokio::time::sleep(Duration::from_millis(800)).await;

        // Write initial data — verify replication works
        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let p_before = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:before-restart".to_vec(),
                value: b"pre".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100),
            start_ts: Timestamp::from_raw(99),
            bypass_rate_limiter: false,
        };
        pipeline
            .propose_and_wait(&p_before)
            .expect("propose before");
        tokio::time::sleep(Duration::from_millis(500)).await;

        let val = e3
            .get(Partition::Node, b"node:1:before-restart")
            .expect("read");
        assert_eq!(
            val.as_deref(),
            Some(b"pre".as_slice()),
            "data should replicate before restart"
        );

        // ── Shutdown node 3 ──────────────────────────────────────────
        // This kills the gRPC server and drops the Raft instance.
        // Leader's cached connection to node 3 becomes stale.
        n3.shutdown().await.expect("shutdown n3");
        drop(n3);
        drop(e3);

        // Wait for leader to notice node 3 is gone (heartbeat failures)
        tokio::time::sleep(Duration::from_secs(2)).await;

        // ── Restart node 3 on SAME port ──────────────────────────────
        // Leader must reconnect to this new instance via connect_lazy().
        let e3_new = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                &path3,
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("reopen3"),
        );
        // The port was released for the whole downtime window, so a
        // concurrently running test can have grabbed it via its own
        // alloc_port(); the eager bind then fails the reopen. Retry until
        // the thief lets go — the peers keep dialing this same address, so
        // moving to a fresh port would defeat the reconnection scenario.
        let n3_new = {
            let mut last_err = None;
            let mut reopened = None;
            for _ in 0..20 {
                match RaftNode::open_cluster(
                    3,
                    Arc::clone(&e3_new),
                    format!("127.0.0.1:{p3}").parse().expect("a"),
                    format!("http://127.0.0.1:{p3}"),
                    conn(3),
                )
                .await
                {
                    Ok(n) => {
                        reopened = Some(n);
                        break;
                    }
                    Err(e) => {
                        last_err = Some(e);
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                }
            }
            assert!(reopened.is_some(), "reopen n3 after retries: {last_err:?}");
            reopened.expect("asserted above")
        };

        // Wait for reconnection + log replay
        tokio::time::sleep(Duration::from_secs(3)).await;

        // ── Find current leader (may have changed after restart) ─────
        // Node 3 restart may trigger re-election (higher term).
        // We need to propose through whoever is leader now.
        let n1_is_leader = n1.is_leader().await;
        let n2_is_leader = n2.is_leader().await;
        let n3_is_leader = n3_new.is_leader().await;
        assert!(
            n1_is_leader || n2_is_leader || n3_is_leader,
            "cluster should have a leader after follower restart"
        );

        let current_leader = if n1_is_leader {
            &n1
        } else if n2_is_leader {
            &n2
        } else {
            &n3_new
        };
        let leader_pipeline = current_leader.pipeline();

        // ── Write new data AFTER restart ─────────────────────────────
        let id_gen2 = ProposalIdGenerator::with_base(10u64 << 48);
        let p_after = RaftProposal {
            id: id_gen2.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:1:after-restart".to_vec(),
                value: b"post".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(200),
            start_ts: Timestamp::from_raw(199),
            bypass_rate_limiter: false,
        };
        leader_pipeline
            .propose_and_wait(&p_after)
            .expect("propose after restart");

        // Wait for replication to all nodes
        tokio::time::sleep(Duration::from_secs(2)).await;

        // ── Verify: restarted node 3 received new data ──────────────
        // This proves gRPC reconnection works: whoever is leader had
        // to reconnect to the restarted node 3 via connect_lazy().
        let val_after = e3_new
            .get(Partition::Node, b"node:1:after-restart")
            .expect("read after restart");
        assert_eq!(
            val_after.as_deref(),
            Some(b"post".as_slice()),
            "data written AFTER follower restart should replicate — \
             proves gRPC reconnection via connect_lazy()"
        );

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3_new.shutdown().await.expect("s3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_follower_restart_reconnection"
    );
}

/// The slot files of the second copy of a member's records at `dir`.
fn copy_slots(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    coordinode_storage::engine::promise::copy_files(&lsm_tree::fs::StdFs, dir)
        .expect("list the second copy")
        .into_iter()
        .map(|(_, path)| path)
        .collect()
}

/// Lose every slot of the second copy of a member's records at `dir`.
fn lose_the_copy(dir: &std::path::Path) {
    for slot in copy_slots(dir) {
        std::fs::remove_file(slot).expect("lose a slot of the second copy");
    }
}

fn open_engine_at(path: &std::path::Path) -> Arc<StorageEngine> {
    Arc::new(
        StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            path,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]))
        .expect("open engine"),
    )
}

/// Open member `node_id` of a formed group on `port` again, retrying while a
/// concurrently running test still holds the port it released.
async fn reopen_member(node_id: u64, engine: &Arc<StorageEngine>, port: u16) -> RaftNode {
    let open = || {
        RaftNode::open_cluster(
            node_id,
            Arc::clone(engine),
            format!("127.0.0.1:{port}").parse().expect("addr"),
            format!("http://127.0.0.1:{port}"),
            conn(node_id),
        )
    };
    for _ in 0..19 {
        if let Ok(node) = open().await {
            return node;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    open().await.expect("reopen the member")
}

/// A member whose disk lost log entries the group had committed is still a
/// member: it reopens with its log ending before the loss and takes no part
/// in an election until a leader has sent the entries again, since a vote
/// cast on the shorter log could elect a leader without them. With the former
/// leader down, the two other members therefore elect no one; once it is back
/// the damaged member catches up, votes again and holds every write.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_that_lost_committed_entries_votes_again_only_once_caught_up() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let (p1, p2, p3) = (alloc_port(), alloc_port(), alloc_port());
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
        ];
        let e1 = open_engine_at(dirs[0].path());
        let e2 = member_engine_at(dirs[1].path());
        let e3 = member_engine_at(dirs[2].path());

        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add 3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");

        let key = |i: u64| format!("node:1:lost-{i}").into_bytes();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let pipeline = n1.pipeline();
        for i in 1..=20u64 {
            pipeline
                .propose_and_wait(&RaftProposal {
                    id: id_gen.next(),
                    mutations: unit![Mutation::Put {
                        partition: PartitionId::Node,
                        key: key(i),
                        value: b"v".to_vec(),
                    }],
                    commit_ts: Timestamp::from_raw(100 + i),
                    start_ts: Timestamp::from_raw(99 + i),
                    bypass_rate_limiter: false,
                })
                .expect("propose");
        }
        drop(pipeline);
        assert!(
            await_replicated(&e3, &key(20), b"v").await,
            "n3 has every write"
        );

        // The whole group stops, so the next leader is elected after the loss.
        for node in [n3, n2, n1] {
            node.shutdown().await.expect("stop");
        }
        for engine in [e1, e2, e3] {
            assert_eq!(
                Arc::strong_count(&engine),
                1,
                "a stopped node still holds its engine: {:?}",
                coordinode_raft::engine_hold::engine_holders(&engine)
            );
        }

        // Member 3's disk loses the last third of its newest log segment:
        // entries the group committed.
        let log_dir = dirs[2].path().join("oplog").join("0");
        let newest = std::fs::read_dir(&log_dir)
            .expect("list the log")
            .map(|e| e.expect("entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "bin"))
            .max()
            .expect("a segment");
        let len = std::fs::metadata(&newest).expect("stat").len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&newest)
            .expect("open segment")
            .set_len(len - len / 3)
            .expect("lose the tail");

        // Members 2 and 3 come back without the former leader.
        let e2 = open_engine_at(dirs[1].path());
        let n2 = reopen_member(2, &e2, p2).await;
        assert!(!n2.catching_up(), "member 2 lost nothing");
        let e3 = open_engine_at(dirs[2].path());
        let n3 = reopen_member(3, &e3, p3).await;
        assert!(
            n3.catching_up(),
            "a member that lost committed entries reopens catching up"
        );

        // Several election timeouts (generous ones on a loaded CI host):
        // member 2 cannot win without member 3's vote, which it withholds.
        tokio::time::sleep(Duration::from_secs(10)).await;
        assert!(
            !n2.is_leader().await && !n3.is_leader().await,
            "no leader is elected on the vote of a member missing committed entries"
        );

        let e1 = open_engine_at(dirs[0].path());
        let n1 = reopen_member(1, &e1, p1).await;
        let mut caught_up = false;
        for _ in 0..300 {
            if !n3.catching_up() {
                caught_up = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(caught_up, "member 3 catches up once a leader serves it");
        for i in 1..=20u64 {
            assert_eq!(
                e3.get(Partition::Node, &key(i)).expect("read").as_deref(),
                Some(b"v".as_slice()),
                "member 3 holds write {i} again"
            );
        }

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_member_that_lost_committed_entries_votes_again_only_once_caught_up"
    );
}

/// A follower that lost the tail of its log comes back while the leader stays
/// up, behind a purge of the entries it misses. It takes the leader's snapshot
/// and then every later write from the same leader, with no election: a
/// stream left on the follower's old position would keep it from getting
/// anything newer until the leadership changed. The lost tail lies below the
/// state the follower applied, so it reopens at that state and the leader
/// serves it as a follower behind the purge. Writes keep arriving throughout,
/// so the leader's stream to the follower is busy while it catches up.
#[tokio::test(flavor = "multi_thread")]
async fn a_follower_behind_a_purge_takes_every_write_from_the_same_leader() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let (p1, p2, p3) = (alloc_port(), alloc_port(), alloc_port());
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
        ];
        let e1 = open_engine_at(dirs[0].path());
        let e2 = member_engine_at(dirs[1].path());
        let e3 = member_engine_at(dirs[2].path());

        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add 3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");

        let key = |i: u64| format!("node:1:revert-{i}").into_bytes();
        let put = move |id, i: u64| RaftProposal {
            id,
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: key(i),
                value: b"v".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100 + i),
            start_ts: Timestamp::from_raw(99 + i),
            bypass_rate_limiter: false,
        };
        let id_gen = Arc::new(ProposalIdGenerator::with_base(1u64 << 48));
        let pipeline = n1.pipeline();
        for i in 1..=20u64 {
            pipeline
                .propose_and_wait(&put(id_gen.next(), i))
                .expect("propose");
        }
        assert!(
            await_replicated(&e3, &key(20), b"v").await,
            "n3 has every write"
        );
        let term = n1.current_term();

        // Member 3 alone stops; the leader goes on.
        n3.shutdown().await.expect("stop 3");
        drop(n3);
        assert_eq!(
            Arc::strong_count(&e3),
            1,
            "the stopped member still holds its engine: {:?}",
            coordinode_raft::engine_hold::engine_holders(&e3)
        );
        drop(e3);

        // Its disk loses the last third of its newest log segment: entries
        // the group committed and the leader counted as matched on it.
        let log_dir = dirs[2].path().join("oplog").join("0");
        let newest = std::fs::read_dir(&log_dir)
            .expect("list the log")
            .map(|e| e.expect("entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "bin"))
            .max()
            .expect("a segment");
        let len = std::fs::metadata(&newest).expect("stat").len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&newest)
            .expect("open segment")
            .set_len(len - len / 3)
            .expect("lose the tail");

        // The leader moves on and purges everything member 3 still lacks.
        for i in 21..=40u64 {
            pipeline
                .propose_and_wait(&put(id_gen.next(), i))
                .expect("propose while 3 is down");
        }
        n1.checkpoint().await.expect("snapshot");
        let applied = n1.applied_index();
        n1.raft().trigger().purge_log(applied).await.expect("purge");
        tokio::time::sleep(Duration::from_millis(500)).await;

        // Writes keep coming while member 3 reopens and catches up.
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let writer = {
            let stop = Arc::clone(&stop);
            let id_gen = Arc::clone(&id_gen);
            let pipeline = n1.pipeline();
            tokio::task::spawn_blocking(move || {
                let mut i = 1_000u64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    pipeline
                        .propose_and_wait(&put(id_gen.next(), i))
                        .expect("propose during the catch-up");
                    i += 1;
                }
                i
            })
        };
        let e3 = open_engine_at(dirs[2].path());
        let n3 = reopen_member(3, &e3, p3).await;
        assert!(
            n3.catching_up(),
            "a member that lost committed entries reopens catching up"
        );
        let mut caught_up = false;
        for _ in 0..300 {
            if !n3.catching_up() {
                caught_up = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(caught_up, "member 3 catches up from the same leader");
        tokio::time::sleep(Duration::from_millis(500)).await;
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let written = writer.await.expect("the writer ends");

        // The next write after the catch-up reaches member 3, and so does
        // every write made while it caught up.
        pipeline
            .propose_and_wait(&put(id_gen.next(), 9_999))
            .expect("the next write commits");
        assert!(
            await_replicated(&e3, &key(9_999), b"v").await,
            "member 3 applies the next write under the same leader"
        );
        for i in (1..=40u64).chain(1_000..written) {
            assert_eq!(
                e3.get(Partition::Node, &key(i)).expect("read").as_deref(),
                Some(b"v".as_slice()),
                "member 3 holds write {i}"
            );
        }
        assert!(n1.is_leader().await, "member 1 still leads");
        assert_eq!(n1.current_term(), term, "no election took place");

        drop(pipeline);
        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_follower_behind_a_purge_takes_every_write_from_the_same_leader"
    );
}

/// A member whose Raft tree was lost comes back with the vote it had given,
/// read from the second copy, never the consensus engine's initial one: its
/// promise does not move back. With every copy of its vote gone it does not
/// start at all, with a typed refusal, and its directory is left as it was:
/// no campaign, no vote and no append from a member that may have forgotten
/// a promise.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_that_lost_its_raft_tree_keeps_its_promise() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let (p1, p2, p3) = (alloc_port(), alloc_port(), alloc_port());
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
        ];
        let e1 = open_engine_at(dirs[0].path());
        let e2 = member_engine_at(dirs[1].path());
        let e3 = member_engine_at(dirs[2].path());
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add 3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        // Member 3 follows the leader's term: the vote it holds names it. It
        // has applied entries too, so it has a position to restore: a vote
        // arrives before the entries it then applies.
        let given = n3
            .raft()
            .wait(Some(Duration::from_secs(5)))
            .metrics(
                |m| m.vote.leader_id().term > 0 && m.last_applied.is_some(),
                "member 3 takes the leader's vote and applies entries",
            )
            .await
            .map(|m| m.vote)
            .expect("member 3 took the leader's vote and applied entries");

        for node in [n3, n2, n1] {
            node.shutdown().await.expect("stop");
        }
        drop((e1, e2, e3));

        // Member 3's Raft tree is lost, and with it every record its local
        // journal no longer holds: the state after a fold and purge.
        let lose_tree = || {
            std::fs::remove_dir_all(raft_tree(dirs[2].path())).expect("lose the tree");
            std::fs::remove_dir_all(dirs[2].path().join("local-journal"))
                .expect("lose the local journal");
        };
        lose_tree();
        let e3 = open_engine_at(dirs[2].path());
        let n3 = reopen_member(3, &e3, p3).await;
        // The metrics start at the default vote and report the loaded one
        // once the engine runs. A campaign the member starts alone moves
        // past the restored vote, never back: from the default it would name
        // term 1 for itself, which is not at least the leader's term-1 vote.
        // The loaded vote and the applied position reach the metrics in
        // separate reports, so both are awaited.
        let (restored, last) = n3
            .raft()
            .wait(Some(Duration::from_secs(5)))
            .metrics(
                |m| m.vote.leader_id().term > 0 && m.last_applied.is_some(),
                "member 3 reports its restored vote and its applied entries",
            )
            .await
            .map(|m| (m.vote, m.last_applied.expect("awaited")))
            .expect("member 3 restored its vote and applied entries");
        assert!(
            restored >= given,
            "the vote went back from {given} to {restored}"
        );
        // A delayed vote request ordered below the restored promise (same
        // term, a candidate that ranks lower; leader ids order by term, then
        // node), with a log at least as long, is not granted: a member reset
        // to the engine's initial vote would grant it. It is sent as a
        // leadership transfer authorized by the vote the member restored, so
        // a lease cannot be why it is refused.
        let mut ahead = last;
        ahead.index += 1_000;
        let mut delayed = openraft::raft::VoteRequest::new(
            coordinode_raft::storage::Vote::new(given.leader_id().term, 0),
            Some(ahead),
        );
        delayed.leadership_transfer_from = Some(restored);
        let answer = n3.raft().vote(delayed).await.expect("an answer");
        assert!(
            !answer.vote_granted,
            "a vote below the promised {given} was granted: {answer}"
        );
        n3.shutdown().await.expect("stop 3");
        drop(n3);
        for _ in 0..100 {
            if Arc::strong_count(&e3) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(
            Arc::strong_count(&e3),
            1,
            "a stopped node still holds its engine: {:?}",
            coordinode_raft::engine_hold::engine_holders(&e3)
        );
        drop(e3);

        // Both copies lost: the member does not start.
        lose_tree();
        lose_the_copy(dirs[2].path());
        let e3 = open_engine_at(dirs[2].path());
        let refused = RaftNode::open_cluster(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            format!("http://127.0.0.1:{p3}"),
            conn(3),
        )
        .await;
        assert!(
            matches!(refused, Err(RaftNodeError::PromiseUnqualified(_))),
            "a member without its promise must not start: {:?}",
            refused.err()
        );
        assert!(
            copy_slots(dirs[2].path()).is_empty(),
            "the refusal wrote no promise of its own"
        );
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_member_that_lost_its_raft_tree_keeps_its_promise"
    );
}

/// A member that cannot prove its vote is replaced through the group's
/// membership: a new member under a new identity, in its own directory,
/// joins, catches up and takes the old one's vote in one change, and the old
/// identity is retired. A replacement cut short after its first step resumes
/// from where it stands, a repeated call changes nothing, and the old
/// member's directory is left exactly as it was.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_without_its_promise_is_replaced_under_a_new_identity() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(180), async {
        let (p1, p2, p3, p4) = (alloc_port(), alloc_port(), alloc_port(), alloc_port());
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
            tempfile::tempdir().expect("d4"),
        ];
        let e1 = open_engine_at(dirs[0].path());
        let e2 = member_engine_at(dirs[1].path());
        let e3 = member_engine_at(dirs[2].path());
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add 3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        let key = b"node:1:before-the-loss".to_vec();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let pipeline = n1.pipeline();
        pipeline
            .propose_and_wait(&RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: key.clone(),
                    value: b"v".to_vec(),
                }],
                commit_ts: Timestamp::from_raw(100),
                start_ts: Timestamp::from_raw(99),
                bypass_rate_limiter: false,
            })
            .expect("propose");
        drop(pipeline);
        assert!(await_replicated(&e3, &key, b"v").await, "n3 has the write");

        // Member 3 stops and loses every copy of its vote.
        n3.shutdown().await.expect("stop 3");
        drop(n3);
        for _ in 0..100 {
            if Arc::strong_count(&e3) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        drop(e3);
        std::fs::remove_dir_all(raft_tree(dirs[2].path())).expect("lose the tree");
        std::fs::remove_dir_all(dirs[2].path().join("local-journal")).expect("lose the journal");
        lose_the_copy(dirs[2].path());
        let listing = |dir: &std::path::Path| {
            let mut all = Vec::new();
            let mut stack = vec![dir.to_path_buf()];
            while let Some(at) = stack.pop() {
                for entry in std::fs::read_dir(&at).expect("list") {
                    let path = entry.expect("entry").path();
                    if path.is_dir() {
                        stack.push(path);
                    } else {
                        let bytes = std::fs::read(&path).expect("read");
                        all.push((path, bytes));
                    }
                }
            }
            all.sort();
            all
        };
        let e3 = open_engine_at(dirs[2].path());
        let refused = RaftNode::open_cluster(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            format!("http://127.0.0.1:{p3}"),
            conn(3),
        )
        .await;
        assert!(
            matches!(refused, Err(RaftNodeError::PromiseUnqualified(_))),
            "{:?}",
            refused.err()
        );
        drop(e3);
        let damaged = listing(dirs[2].path());

        // Its replacement: a new node, a new identity, its own directory.
        let e4 = member_engine_at(dirs[3].path());
        let n4 = RaftNode::open_joining(
            4,
            Arc::clone(&e4),
            format!("127.0.0.1:{p4}").parse().expect("a"),
            conn(4),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n4");
        // A replacement cut short after its first step.
        n1.add_node(4, format!("http://127.0.0.1:{p4}"), ident(4))
            .await
            .expect("first step");
        let (progress, _) = tokio::sync::broadcast::channel(64);
        let membership = || -> (Vec<u64>, Vec<u64>) {
            let rx = n1.raft().metrics();
            let metrics = rx.borrow_watched();
            let config = metrics.membership_config.membership();
            (
                config.nodes().map(|(id, _)| *id).collect(),
                config.voter_ids().collect(),
            )
        };
        // Resuming under an identity member 4 was not added with is refused,
        // and nothing moves.
        let before = membership();
        let other = n1
            .replace_member(
                3,
                4,
                format!("http://127.0.0.1:{p4}"),
                ident(5),
                progress.clone(),
            )
            .await;
        assert!(
            matches!(other, Err(RaftNodeError::Identity(_))),
            "a resume under another identity: {other:?}"
        );
        assert_eq!(membership(), before, "the refused resume changed nothing");
        n1.replace_member(
            3,
            4,
            format!("http://127.0.0.1:{p4}"),
            ident(4),
            progress.clone(),
        )
        .await
        .expect("the replacement resumes");
        n1.replace_member(
            3,
            4,
            format!("http://127.0.0.1:{p4}"),
            ident(4),
            progress.clone(),
        )
        .await
        .expect("a repeated replacement changes nothing");
        let (nodes, voters) = membership();
        assert_eq!(voters, vec![1, 2, 4], "member 4 votes where 3 did");
        assert_eq!(nodes, vec![1, 2, 4], "member 3 left the group");
        // A completed replacement repeated under another identity is refused
        // as well: it is not the replacement that was made.
        let other = n1
            .replace_member(3, 4, format!("http://127.0.0.1:{p4}"), ident(5), progress)
            .await;
        assert!(
            matches!(other, Err(RaftNodeError::Identity(_))),
            "a repeat under another identity: {other:?}"
        );
        assert_eq!(
            membership(),
            (vec![1, 2, 4], vec![1, 2, 4]),
            "the refused repeat changed nothing"
        );
        assert!(
            await_replicated(&e4, &key, b"v").await,
            "member 4 holds the history"
        );
        let back = n1
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await;
        assert!(
            matches!(back, Err(RaftNodeError::Identity(_))),
            "the old identity is retired: {back:?}"
        );
        assert!(
            listing(dirs[2].path()) == damaged,
            "the replacement left the old member's directory as it was"
        );

        n4.shutdown().await.expect("s4");
        n2.shutdown().await.expect("s2");
        n1.shutdown().await.expect("s1");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_member_without_its_promise_is_replaced_under_a_new_identity"
    );
}

/// A replacement cut short while its new member catches up is resumed by
/// another leader: the first leader's call fails at the join timeout with
/// the new member down and behind, leaving it a learner and the voters
/// unchanged; once it is back, the member that leads next completes the
/// same replacement, a repeat changes nothing, and the new member holds
/// every write, including those made while it was down.
#[tokio::test(flavor = "multi_thread")]
async fn a_replacement_cut_short_in_its_catch_up_is_resumed_by_the_next_leader() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(180), async {
        let (p1, p2, p3, p4) = (alloc_port(), alloc_port(), alloc_port(), alloc_port());
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
            tempfile::tempdir().expect("d4"),
        ];
        let e1 = open_engine_at(dirs[0].path());
        let e2 = member_engine_at(dirs[1].path());
        let e3 = member_engine_at(dirs[2].path());
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add 3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let write = |node: &RaftNode, i: u64| {
            node.pipeline()
                .propose_and_wait(&RaftProposal {
                    id: id_gen.next(),
                    mutations: unit![Mutation::Put {
                        partition: PartitionId::Node,
                        key: format!("node:1:replace-{i}").into_bytes(),
                        value: b"v".to_vec(),
                    }],
                    commit_ts: Timestamp::from_raw(100 + 2 * i),
                    start_ts: Timestamp::from_raw(99 + 2 * i),
                    bypass_rate_limiter: false,
                })
                .expect("propose");
        };
        write(&n1, 0);

        // Member 3 stops and loses every copy of its vote.
        n3.shutdown().await.expect("stop 3");
        drop(n3);
        for _ in 0..100 {
            if Arc::strong_count(&e3) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        drop(e3);
        std::fs::remove_dir_all(raft_tree(dirs[2].path())).expect("lose the tree");
        std::fs::remove_dir_all(dirs[2].path().join("local-journal")).expect("lose the journal");
        lose_the_copy(dirs[2].path());

        // Member 4 joins as a learner, then goes down and falls behind.
        let e4 = member_engine_at(dirs[3].path());
        let n4 = RaftNode::open_joining(
            4,
            Arc::clone(&e4),
            format!("127.0.0.1:{p4}").parse().expect("a"),
            conn(4),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n4");
        n1.add_node(4, format!("http://127.0.0.1:{p4}"), ident(4))
            .await
            .expect("first step");
        n4.shutdown().await.expect("stop 4");
        drop(n4);
        for i in 1..=40 {
            write(&n1, i);
        }
        let membership = |node: &RaftNode| -> (Vec<u64>, Vec<u64>) {
            let rx = node.raft().metrics();
            let metrics = rx.borrow_watched();
            let config = metrics.membership_config.membership();
            (
                config.nodes().map(|(id, _)| *id).collect(),
                config.voter_ids().collect(),
            )
        };

        // The first leader's call is cut short in the catch-up.
        n1.set_join_readiness_lag(5);
        n1.set_join_timeout(Duration::from_secs(2));
        let (progress, _) = tokio::sync::broadcast::channel(64);
        let cut = n1
            .replace_member(
                3,
                4,
                format!("http://127.0.0.1:{p4}"),
                ident(4),
                progress.clone(),
            )
            .await;
        assert!(
            matches!(cut, Err(RaftNodeError::Membership(_))),
            "a member that cannot catch up is not promoted: {cut:?}"
        );
        assert_eq!(
            membership(&n1),
            (vec![1, 2, 3, 4], vec![1, 2, 3]),
            "the cut-short call left member 4 a learner and the voters as they were"
        );

        // Another member leads; member 4 is back.
        n1.transfer_leadership_to(2).await.expect("transfer to n2");
        await_leadership(&n2).await;
        let n4 = reopen_member(4, &e4, p4).await;
        n2.replace_member(
            3,
            4,
            format!("http://127.0.0.1:{p4}"),
            ident(4),
            progress.clone(),
        )
        .await
        .expect("the next leader resumes the replacement");
        n2.replace_member(3, 4, format!("http://127.0.0.1:{p4}"), ident(4), progress)
            .await
            .expect("a repeat changes nothing");
        assert_eq!(
            membership(&n2),
            (vec![1, 2, 4], vec![1, 2, 4]),
            "member 4 votes where 3 did, and 3 left"
        );
        for i in 0..=40u64 {
            let key = format!("node:1:replace-{i}").into_bytes();
            assert!(
                await_replicated(&e4, &key, b"v").await,
                "member 4 holds write {i}"
            );
        }
        let back = n2
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await;
        assert!(
            matches!(back, Err(RaftNodeError::Identity(_))),
            "the old identity is retired: {back:?}"
        );

        n4.shutdown().await.expect("s4");
        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_replacement_cut_short_in_its_catch_up_is_resumed_by_the_next_leader"
    );
}

/// A replacement cut short inside its membership change, after the joint
/// configuration of the old and the new voters committed and before the
/// change to the new voters alone, is completed by the next leader: the
/// group stands in the joint configuration a leader lost between the two
/// steps leaves, the member that leads next calls the same replacement, and
/// the joint configuration ends with member 4 voting where 3 did and 3 out
/// of the group, its identity retired. A repeat changes nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_replacement_cut_short_in_its_joint_configuration_is_completed_by_the_next_leader() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(180), async {
        let (p1, p2, p3, p4) = (alloc_port(), alloc_port(), alloc_port(), alloc_port());
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
            tempfile::tempdir().expect("d4"),
        ];
        let e1 = open_engine_at(dirs[0].path());
        let e2 = member_engine_at(dirs[1].path());
        let e3 = member_engine_at(dirs[2].path());
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add 3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        let key = b"node:1:before-the-joint".to_vec();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        n1.pipeline()
            .propose_and_wait(&RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: key.clone(),
                    value: b"v".to_vec(),
                }],
                commit_ts: Timestamp::from_raw(100),
                start_ts: Timestamp::from_raw(99),
                bypass_rate_limiter: false,
            })
            .expect("propose");

        // Member 3 stops and loses every copy of its vote.
        n3.shutdown().await.expect("stop 3");
        drop(n3);
        for _ in 0..100 {
            if Arc::strong_count(&e3) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        drop(e3);
        std::fs::remove_dir_all(raft_tree(dirs[2].path())).expect("lose the tree");
        std::fs::remove_dir_all(dirs[2].path().join("local-journal")).expect("lose the journal");
        lose_the_copy(dirs[2].path());

        // Member 4 joins as a learner and catches up.
        let e4 = member_engine_at(dirs[3].path());
        let n4 = RaftNode::open_joining(
            4,
            Arc::clone(&e4),
            format!("127.0.0.1:{p4}").parse().expect("a"),
            conn(4),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n4");
        n1.add_node(4, format!("http://127.0.0.1:{p4}"), ident(4))
            .await
            .expect("first step");
        assert!(
            await_replicated(&e4, &key, b"v").await,
            "member 4 caught up"
        );

        // The replacement's change stops after its joint configuration: the
        // state a leader lost between the two steps leaves behind.
        let joint = {
            let rx = n1.raft().metrics();
            let metrics = rx.borrow_watched();
            let config = metrics.membership_config.membership();
            let nodes: std::collections::BTreeMap<_, _> = config
                .nodes()
                .map(|(id, node)| (*id, node.clone()))
                .collect();
            openraft::Membership::new(
                vec![
                    std::collections::BTreeSet::from([1, 2, 3]),
                    std::collections::BTreeSet::from([1, 2, 4]),
                ],
                nodes,
            )
            .expect("the joint configuration")
        };
        n1.raft()
            .append_membership(joint, openraft::EntryPayload::Blank, std::iter::empty())
            .await
            .expect("the joint configuration commits");
        let membership = |node: &RaftNode| -> (Vec<Vec<u64>>, Vec<u64>) {
            let rx = node.raft().metrics();
            let metrics = rx.borrow_watched();
            let config = metrics.membership_config.membership();
            (
                config
                    .get_joint_config()
                    .iter()
                    .map(|voters| voters.iter().copied().collect())
                    .collect(),
                config.nodes().map(|(id, _)| *id).collect(),
            )
        };
        assert_eq!(
            membership(&n1),
            (vec![vec![1, 2, 3], vec![1, 2, 4]], vec![1, 2, 3, 4]),
            "the group stands in the joint configuration"
        );

        // Another member leads and resumes the same replacement.
        n1.transfer_leadership_to(2).await.expect("transfer to n2");
        await_leadership(&n2).await;
        let (progress, _) = tokio::sync::broadcast::channel(64);
        n2.replace_member(
            3,
            4,
            format!("http://127.0.0.1:{p4}"),
            ident(4),
            progress.clone(),
        )
        .await
        .expect("the next leader completes the replacement");
        n2.replace_member(3, 4, format!("http://127.0.0.1:{p4}"), ident(4), progress)
            .await
            .expect("a repeat changes nothing");
        assert_eq!(
            membership(&n2),
            (vec![vec![1, 2, 4]], vec![1, 2, 4]),
            "member 4 votes where 3 did, and 3 left"
        );
        let back = n2
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await;
        assert!(
            matches!(back, Err(RaftNodeError::Identity(_))),
            "the old identity is retired: {back:?}"
        );
        assert!(
            await_replicated(&e4, &key, b"v").await,
            "member 4 holds the history"
        );

        n4.shutdown().await.expect("s4");
        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_replacement_cut_short_in_its_joint_configuration_is_completed_by_the_next_leader"
    );
}

/// A replacement left waiting for its new member to catch up does not
/// complete with another member under the same node id: while leader 1
/// waits for 4 under identity A, leader 2 removes 4 and adds 4 under
/// identity B, which catches up; when 1 leads again, the old call refuses
/// rather than promote 4/B as the 4/A it was asked for, and the voters stay
/// as they were.
#[tokio::test(flavor = "multi_thread")]
async fn a_replacement_waiting_out_a_leader_change_does_not_promote_another_member() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(180), async {
        let (p1, p2, p3, p4, p4b) = (
            alloc_port(),
            alloc_port(),
            alloc_port(),
            alloc_port(),
            alloc_port(),
        );
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
            tempfile::tempdir().expect("d4"),
            tempfile::tempdir().expect("d4b"),
        ];
        let e1 = open_engine_at(dirs[0].path());
        let e2 = member_engine_at(dirs[1].path());
        let e3 = member_engine_at(dirs[2].path());
        let n1 = Arc::new(
            RaftNode::open_cluster(
                1,
                Arc::clone(&e1),
                format!("127.0.0.1:{p1}").parse().expect("a"),
                format!("http://127.0.0.1:{p1}"),
                conn(1),
            )
            .await
            .expect("n1"),
        );
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add 3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");

        // 4 joins under identity A, then stops and falls behind.
        let e4 = member_engine_at(dirs[3].path());
        let n4a = RaftNode::open_joining(
            4,
            Arc::clone(&e4),
            format!("127.0.0.1:{p4}").parse().expect("a"),
            conn(4),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n4 under A");
        n1.add_node(4, format!("http://127.0.0.1:{p4}"), ident(4))
            .await
            .expect("add 4 under A");
        n4a.shutdown().await.expect("stop 4/A");
        drop(n4a);
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        for i in 0..40u64 {
            n1.pipeline()
                .propose_and_wait(&RaftProposal {
                    id: id_gen.next(),
                    mutations: unit![Mutation::Put {
                        partition: PartitionId::Node,
                        key: format!("node:1:fence-{i}").into_bytes(),
                        value: b"v".to_vec(),
                    }],
                    commit_ts: Timestamp::from_raw(100 + 2 * i),
                    start_ts: Timestamp::from_raw(99 + 2 * i),
                    bypass_rate_limiter: false,
                })
                .expect("propose");
        }

        // Leader 1 starts replacing 3 by 4/A and waits for 4 to catch up.
        n1.set_join_readiness_lag(5);
        n1.set_join_timeout(Duration::from_secs(90));
        let (progress, mut reports) = tokio::sync::broadcast::channel(64);
        let replacing = {
            let n1 = Arc::clone(&n1);
            tokio::spawn(async move {
                n1.replace_member(3, 4, format!("http://127.0.0.1:{p4}"), ident(4), progress)
                    .await
            })
        };
        await_waiting_for_catch_up(&mut reports, 4, 5).await;

        // Leader 2 takes 4/A out and adds 4 under identity B, which catches up.
        n1.transfer_leadership_to(2).await.expect("transfer to n2");
        await_leadership(&n2).await;
        n2.remove_node(4).await.expect("remove 4/A");
        let uri_b = format!("{}-b", PKI.spiffe_id(4));
        n2.add_node(
            4,
            format!("http://127.0.0.1:{p4b}"),
            TestPki::identity_of(&uri_b),
        )
        .await
        .expect("add 4 under B");
        let e4b = member_engine_at(dirs[4].path());
        let n4b = RaftNode::open_joining(
            4,
            Arc::clone(&e4b),
            format!("127.0.0.1:{p4b}").parse().expect("a"),
            PKI.connections_of(&uri_b),
            enroll(&n2, format!("127.0.0.1:{p2}")),
        )
        .await
        .expect("n4 under B");
        assert!(
            await_replicated(&e4b, b"node:1:fence-39", b"v").await,
            "4/B caught up"
        );

        // 1 leads again; the old call must not promote 4/B.
        n2.transfer_leadership_to(1)
            .await
            .expect("transfer back to n1");
        let outcome = replacing.await.expect("the replacement task");
        assert!(
            matches!(outcome, Err(RaftNodeError::Identity(_))),
            "the old replacement refuses 4 under another identity: {outcome:?}"
        );
        let voters: Vec<u64> = {
            let rx = n1.raft().metrics();
            let metrics = rx.borrow_watched();
            metrics.membership_config.membership().voter_ids().collect()
        };
        assert_eq!(voters, vec![1, 2, 3], "the voters stay as they were");

        n4b.shutdown().await.expect("s4b");
        n3.shutdown().await.expect("s3");
        n2.shutdown().await.expect("s2");
        n1.shutdown().await.expect("s1");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_replacement_waiting_out_a_leader_change_does_not_promote_another_member"
    );
}

/// Wait until a replacement reports `node` as a learner lagging more than
/// `readiness_lag` entries: it has passed its first look at the membership
/// and waits for `node` to catch up.
async fn await_waiting_for_catch_up(
    reports: &mut tokio::sync::broadcast::Receiver<coordinode_raft::cluster::JoinProgressEvent>,
    node: u64,
    readiness_lag: u64,
) {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let report = reports.recv().await.expect("the replacement reports");
            if report.node_id == node
                && report.phase == coordinode_raft::cluster::JoinPhase::Learner
                && report.lag_entries > readiness_lag
            {
                return;
            }
        }
    })
    .await
    .expect("the replacement waits for its new member to catch up");
}

/// A replacement left waiting for its new member to catch up does not
/// remove another member under the old node id: while leader 1 waits for
/// 4 under identity A to replace 3 under identity C, leader 2 removes 3/C
/// and adds and promotes 3 under identity D; when 4/A has caught up and 1
/// leads again, the old call refuses rather than remove 3/D as the 3/C it
/// was asked to replace, and 3/D keeps voting.
#[tokio::test(flavor = "multi_thread")]
async fn a_replacement_waiting_out_a_leader_change_does_not_remove_another_member() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(180), async {
        let (p1, p2, p3, p3d, p4) = (
            alloc_port(),
            alloc_port(),
            alloc_port(),
            alloc_port(),
            alloc_port(),
        );
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
            tempfile::tempdir().expect("d3d"),
            tempfile::tempdir().expect("d4"),
        ];
        let e1 = open_engine_at(dirs[0].path());
        let e2 = member_engine_at(dirs[1].path());
        let e3 = member_engine_at(dirs[2].path());
        let n1 = Arc::new(
            RaftNode::open_cluster(
                1,
                Arc::clone(&e1),
                format!("127.0.0.1:{p1}").parse().expect("a"),
                format!("http://127.0.0.1:{p1}"),
                conn(1),
            )
            .await
            .expect("n1"),
        );
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3c = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3 under C");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add 3 under C");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");

        // 4 joins under identity A, then stops and falls behind.
        let e4 = member_engine_at(dirs[4].path());
        let n4a = RaftNode::open_joining(
            4,
            Arc::clone(&e4),
            format!("127.0.0.1:{p4}").parse().expect("a"),
            conn(4),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n4 under A");
        n1.add_node(4, format!("http://127.0.0.1:{p4}"), ident(4))
            .await
            .expect("add 4 under A");
        n4a.shutdown().await.expect("stop 4/A");
        drop(n4a);
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let write = |node: &RaftNode, i: u64| {
            node.pipeline()
                .propose_and_wait(&RaftProposal {
                    id: id_gen.next(),
                    mutations: unit![Mutation::Put {
                        partition: PartitionId::Node,
                        key: format!("node:1:old-side-{i}").into_bytes(),
                        value: b"v".to_vec(),
                    }],
                    commit_ts: Timestamp::from_raw(100 + 2 * i),
                    start_ts: Timestamp::from_raw(99 + 2 * i),
                    bypass_rate_limiter: false,
                })
                .expect("propose");
        };
        for i in 0..40u64 {
            write(&n1, i);
        }

        // Leader 1 starts replacing 3/C by 4/A and waits for 4 to catch up.
        n1.set_join_readiness_lag(5);
        n1.set_join_timeout(Duration::from_secs(90));
        let (progress, mut reports) = tokio::sync::broadcast::channel(64);
        let replacing = {
            let n1 = Arc::clone(&n1);
            tokio::spawn(async move {
                n1.replace_member(3, 4, format!("http://127.0.0.1:{p4}"), ident(4), progress)
                    .await
            })
        };
        await_waiting_for_catch_up(&mut reports, 4, 5).await;

        // Leader 2 replaces 3/C by 3 under identity D, which votes.
        n1.transfer_leadership_to(2).await.expect("transfer to n2");
        await_leadership(&n2).await;
        n2.remove_node(3).await.expect("remove 3/C");
        n3c.shutdown().await.expect("stop 3/C");
        drop(n3c);
        let uri_d = format!("{}-d", PKI.spiffe_id(3));
        n2.add_node(
            3,
            format!("http://127.0.0.1:{p3d}"),
            TestPki::identity_of(&uri_d),
        )
        .await
        .expect("add 3 under D");
        let e3d = member_engine_at(dirs[3].path());
        let n3d = RaftNode::open_joining(
            3,
            Arc::clone(&e3d),
            format!("127.0.0.1:{p3d}").parse().expect("a"),
            PKI.connections_of(&uri_d),
            enroll(&n2, format!("127.0.0.1:{p2}")),
        )
        .await
        .expect("n3 under D");
        assert!(
            await_replicated(&e3d, b"node:1:old-side-39", b"v").await,
            "3/D caught up"
        );
        n2.promote_to_voter(3).await.expect("promote 3/D");

        // 4/A is back and catches up; 1 leads again.
        let n4a = reopen_member(4, &e4, p4).await;
        assert!(
            await_replicated(&e4, b"node:1:old-side-39", b"v").await,
            "4/A caught up"
        );
        n2.transfer_leadership_to(1)
            .await
            .expect("transfer back to n1");
        let outcome = replacing.await.expect("the replacement task");
        assert!(
            matches!(outcome, Err(RaftNodeError::Identity(_))),
            "the old replacement refuses 3 under another identity: {outcome:?}"
        );
        let (voters, three) = {
            let rx = n1.raft().metrics();
            let metrics = rx.borrow_watched();
            let config = metrics.membership_config.membership();
            (
                config.voter_ids().collect::<Vec<u64>>(),
                config.get_node(&3).and_then(|node| node.identity.clone()),
            )
        };
        assert_eq!(voters, vec![1, 2, 3], "3/D keeps voting");
        assert_eq!(
            three.map(|id| id.to_string()),
            Some(TestPki::identity_of(&uri_d))
                .map(|id| coordinode_raft::member::MemberIdentity::from(&id).to_string()),
            "3 is still 3/D"
        );

        n4a.shutdown().await.expect("s4");
        n3d.shutdown().await.expect("s3d");
        n2.shutdown().await.expect("s2");
        n1.shutdown().await.expect("s1");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_replacement_waiting_out_a_leader_change_does_not_remove_another_member"
    );
}

/// Four live members, 1 leading, left in the committed joint configuration
/// {1,2,3}+{1,2,4}: a change from {1,2,3} to {1,2,4} that stopped after its
/// joint step, as a lost leader or a call cut short leaves it.
struct LeftInJoint {
    n1: RaftNode,
    others: Vec<RaftNode>,
    ports: [u16; 4],
    _dirs: [tempfile::TempDir; 4],
}

impl LeftInJoint {
    async fn open() -> Self {
        let ports = [alloc_port(), alloc_port(), alloc_port(), alloc_port()];
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
            tempfile::tempdir().expect("d4"),
        ];
        // Member 1 forms the group; the others join it.
        let engines: Vec<_> = dirs
            .iter()
            .enumerate()
            .map(|(at, d)| {
                if at == 0 {
                    open_engine_at(d.path())
                } else {
                    member_engine_at(d.path())
                }
            })
            .collect();
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&engines[0]),
            format!("127.0.0.1:{}", ports[0]).parse().expect("a"),
            format!("http://127.0.0.1:{}", ports[0]),
            conn(1),
        )
        .await
        .expect("n1");
        let mut others = Vec::new();
        for id in [2u64, 3, 4] {
            let at = usize::try_from(id - 1).expect("index");
            others.push(
                RaftNode::open_joining(
                    id,
                    Arc::clone(&engines[at]),
                    format!("127.0.0.1:{}", ports[at]).parse().expect("a"),
                    conn(id),
                    enroll(&n1, format!("127.0.0.1:{}", ports[0])),
                )
                .await
                .expect("joining member"),
            );
        }
        await_leadership(&n1).await;
        for id in [2u64, 3, 4] {
            let at = usize::try_from(id - 1).expect("index");
            n1.add_node(id, format!("http://127.0.0.1:{}", ports[at]), ident(id))
                .await
                .expect("add");
        }
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");

        let joint = {
            let rx = n1.raft().metrics();
            let metrics = rx.borrow_watched();
            let nodes: std::collections::BTreeMap<_, _> = metrics
                .membership_config
                .membership()
                .nodes()
                .map(|(id, node)| (*id, node.clone()))
                .collect();
            openraft::Membership::new(
                vec![
                    std::collections::BTreeSet::from([1, 2, 3]),
                    std::collections::BTreeSet::from([1, 2, 4]),
                ],
                nodes,
            )
            .expect("the joint configuration")
        };
        n1.raft()
            .append_membership(joint, openraft::EntryPayload::Blank, std::iter::empty())
            .await
            .expect("the joint configuration commits");
        let left = Self {
            n1,
            others,
            ports,
            _dirs: dirs,
        };
        assert_eq!(
            left.membership(),
            (vec![vec![1, 2, 3], vec![1, 2, 4]], vec![1, 2, 3, 4]),
            "left in the joint configuration"
        );
        left
    }

    /// The voter configurations and every member, as the leader sees them.
    fn membership(&self) -> (Vec<Vec<u64>>, Vec<u64>) {
        let rx = self.n1.raft().metrics();
        let metrics = rx.borrow_watched();
        let config = metrics.membership_config.membership();
        (
            config
                .get_joint_config()
                .iter()
                .map(|voters| voters.iter().copied().collect())
                .collect(),
            config.nodes().map(|(id, _)| *id).collect(),
        )
    }

    /// Whether member 3's identity is refused on its way back, as a retired
    /// one is: re-adding a removed member under it fails.
    async fn three_is_retired(&self) -> bool {
        let back = self
            .n1
            .add_node(3, format!("http://127.0.0.1:{}", self.ports[2]), ident(3))
            .await;
        matches!(back, Err(RaftNodeError::Identity(_)))
    }

    async fn shutdown(self) {
        for node in self.others.into_iter().rev() {
            node.shutdown().await.expect("stop");
        }
        self.n1.shutdown().await.expect("s1");
    }
}

/// Promoting and demoting from a joint configuration left behind take the
/// group to their own target and drop no member: demoting 4, which votes in
/// the configuration being reached, makes it a learner (it does not pass for
/// one already), the 3 the joint configuration was leaving stays as a
/// learner, and promoting 3 makes it vote again.
#[tokio::test(flavor = "multi_thread")]
async fn promoting_and_demoting_from_a_joint_configuration_left_behind_keep_every_member() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(180), async {
        let left = LeftInJoint::open().await;
        left.n1.demote_to_learner(4).await.expect("demote 4");
        assert_eq!(
            left.membership(),
            (vec![vec![1, 2]], vec![1, 2, 3, 4]),
            "1 and 2 vote, 3 and 4 stay as learners"
        );
        left.n1.promote_to_voter(3).await.expect("promote 3");
        assert_eq!(
            left.membership(),
            (vec![vec![1, 2, 3]], vec![1, 2, 3, 4]),
            "3 votes again"
        );
        left.shutdown().await;
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: promoting_and_demoting_from_a_joint_configuration_left_behind_keep_every_member"
    );
}

/// The change a joint configuration was left from, made again, takes the
/// group to its target and removes what it drops: changing the voters to
/// {1,2,4} ends with 3 out of the group and its identity retired, as the
/// first, cut-short call would have.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_repeated_from_its_joint_configuration_removes_what_it_drops() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(180), async {
        let left = LeftInJoint::open().await;
        left.n1
            .change_membership(vec![1, 2, 4])
            .await
            .expect("the change made again");
        assert_eq!(
            left.membership(),
            (vec![vec![1, 2, 4]], vec![1, 2, 4]),
            "3 left the group"
        );
        assert!(left.three_is_retired().await, "3's identity is retired");
        left.shutdown().await;
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_change_repeated_from_its_joint_configuration_removes_what_it_drops"
    );
}

/// Decommissioning the member a joint configuration left behind was
/// dropping removes it: it still votes in the configuration being left, so
/// it passes the voter gate, and it leaves the group with its identity
/// retired.
#[tokio::test(flavor = "multi_thread")]
async fn decommissioning_the_member_a_joint_configuration_drops_removes_it() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(180), async {
        let left = LeftInJoint::open().await;
        left.n1
            .decommission_node(3, false, false)
            .await
            .expect("decommission 3");
        assert_eq!(
            left.membership(),
            (vec![vec![1, 2, 4]], vec![1, 2, 4]),
            "3 left the group"
        );
        assert!(left.three_is_retired().await, "3's identity is retired");
        left.shutdown().await;
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: decommissioning_the_member_a_joint_configuration_drops_removes_it"
    );
}

/// Two members of three lose every copy of their votes at once: neither
/// starts, each with the typed refusal and its directory as it was, and the
/// one left cannot replace them, since a membership change needs the quorum
/// that is gone. The group is unavailable, not continued on forgotten votes.
#[tokio::test(flavor = "multi_thread")]
async fn a_group_that_lost_a_quorum_of_promises_stays_unavailable() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(180), async {
        let ports = [alloc_port(), alloc_port(), alloc_port(), alloc_port()];
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
            tempfile::tempdir().expect("d4"),
        ];
        // Member 1 forms the group; 2 and 3 join it.
        let engines = vec![
            open_engine_at(dirs[0].path()),
            member_engine_at(dirs[1].path()),
            member_engine_at(dirs[2].path()),
        ];
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&engines[0]),
            format!("127.0.0.1:{}", ports[0]).parse().expect("a"),
            format!("http://127.0.0.1:{}", ports[0]),
            conn(1),
        )
        .await
        .expect("n1");
        let mut followers = Vec::new();
        for id in [2u64, 3] {
            let at = usize::try_from(id - 1).expect("index");
            followers.push(
                RaftNode::open_joining(
                    id,
                    Arc::clone(&engines[at]),
                    format!("127.0.0.1:{}", ports[at]).parse().expect("a"),
                    conn(id),
                    enroll(&n1, format!("127.0.0.1:{}", ports[0])),
                )
                .await
                .expect("follower"),
            );
        }
        await_leadership(&n1).await;
        for id in [2u64, 3] {
            let at = usize::try_from(id - 1).expect("index");
            n1.add_node(id, format!("http://127.0.0.1:{}", ports[at]), ident(id))
                .await
                .expect("add");
        }
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");

        for node in followers {
            node.shutdown().await.expect("stop");
        }
        let mut engines = engines.into_iter();
        let (Some(e1), Some(e2), Some(e3)) = (engines.next(), engines.next(), engines.next())
        else {
            unreachable!("three engines were opened");
        };
        for engine in [&e2, &e3] {
            for _ in 0..100 {
                if Arc::strong_count(engine) == 1 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
        drop((e2, e3));
        for at in [1usize, 2] {
            let dir = dirs[at].path();
            std::fs::remove_dir_all(raft_tree(dir)).expect("lose the tree");
            std::fs::remove_dir_all(dir.join("local-journal")).expect("lose the journal");
            lose_the_copy(dir);
        }
        for (at, id) in [(1usize, 2u64), (2, 3)] {
            let engine = open_engine_at(dirs[at].path());
            let refused = RaftNode::open_cluster(
                id,
                Arc::clone(&engine),
                format!("127.0.0.1:{}", ports[at]).parse().expect("a"),
                format!("http://127.0.0.1:{}", ports[at]),
                conn(id),
            )
            .await;
            assert!(
                matches!(refused, Err(RaftNodeError::PromiseUnqualified(_))),
                "member {id}: {:?}",
                refused.err()
            );
        }

        // Member 1 alone has no quorum to change the membership with.
        let e4 = member_engine_at(dirs[3].path());
        let n4 = RaftNode::open_joining(
            4,
            Arc::clone(&e4),
            format!("127.0.0.1:{}", ports[3]).parse().expect("a"),
            conn(4),
            enroll(&n1, format!("127.0.0.1:{}", ports[0])),
        )
        .await
        .expect("n4");
        let (progress, _) = tokio::sync::broadcast::channel(16);
        let attempt = tokio::time::timeout(
            Duration::from_secs(10),
            n1.replace_member(
                3,
                4,
                format!("http://127.0.0.1:{}", ports[3]),
                ident(4),
                progress,
            ),
        )
        .await;
        assert!(
            !matches!(attempt, Ok(Ok(()))),
            "a replacement without a quorum must not succeed"
        );
        let voters: Vec<u64> = n1
            .raft()
            .metrics()
            .borrow_watched()
            .membership_config
            .membership()
            .voter_ids()
            .collect();
        assert_eq!(voters, vec![1, 2, 3], "the voters did not change");
        n4.shutdown().await.expect("s4");
        n1.shutdown().await.expect("s1");
        drop(e1);
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_group_that_lost_a_quorum_of_promises_stays_unavailable"
    );
}

/// Graceful leader transfer — leader transfers to specific peer,
/// new leader serves writes, old leader becomes follower.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_graceful_leader_transfer() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let dir1 = tempfile::tempdir().expect("d1");
        let dir2 = tempfile::tempdir().expect("d2");
        let dir3 = tempfile::tempdir().expect("d3");

        let e1 = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir1.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open1"),
        );
        let e2 = member_engine_at(dir2.path());
        let e3 = member_engine_at(dir3.path());

        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        tokio::time::sleep(Duration::from_millis(800)).await;

        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");

        // A membership change is a write, so it needs a leader to accept it.
        // Calling it before one exists blocks until the test's own timeout,
        // which reads as a hang rather than as an election that took a moment.
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add n3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert!(n1.is_leader().await, "n1 should be leader initially");

        // Write data through leader n1
        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let p = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:0:before-transfer".to_vec(),
                value: b"pre-transfer".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100),
            start_ts: Timestamp::from_raw(99),
            bypass_rate_limiter: false,
        };
        pipeline
            .propose_and_wait(&p)
            .expect("propose before transfer");
        tokio::time::sleep(Duration::from_secs(1)).await;

        // ── Transfer leadership from n1 to n2 ──
        n1.transfer_leadership_to(2).await.expect("transfer to n2");

        // n1 should no longer be leader
        assert!(
            !n1.is_leader().await,
            "n1 should NOT be leader after transfer"
        );

        // The transfer returns only once the target leads and has committed
        // in its term, so it serves linearizable reads at once.
        assert!(
            n2.is_leader().await,
            "n2 must lead as soon as the transfer returns"
        );
        let new_leader = &n2;

        // ── Write through new leader ──
        let new_pipeline = new_leader.pipeline();
        let id_gen2 = ProposalIdGenerator::with_base(2u64 << 48);
        let p2_prop = RaftProposal {
            id: id_gen2.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:0:after-transfer".to_vec(),
                value: b"post-transfer".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(200),
            start_ts: Timestamp::from_raw(199),
            bypass_rate_limiter: false,
        };
        new_pipeline
            .propose_and_wait(&p2_prop)
            .expect("propose through new leader");
        tokio::time::sleep(Duration::from_secs(1)).await;

        // ── Verify: both writes replicated to all nodes ──
        let pre = e1
            .get(Partition::Node, b"node:0:before-transfer")
            .expect("read pre on n1");
        assert_eq!(pre.as_deref(), Some(b"pre-transfer".as_slice()));

        let post = e1
            .get(Partition::Node, b"node:0:after-transfer")
            .expect("read post on n1");
        assert_eq!(post.as_deref(), Some(b"post-transfer".as_slice()));

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_graceful_leader_transfer"
    );
}

/// A transfer to a member that is down cannot complete, and says so: the
/// caller gets an error instead of a success that leaves it forwarding work
/// to a node that never took over. While the leader hands over it sends no
/// heartbeats and, past an election timeout, stands again itself, so a live
/// member is elected; the transfer then ends with who leads instead, not
/// after the whole transfer timeout. A member
/// shutting down right after its peer did hands over to that peer and must
/// not sit out the timeout for it.
#[tokio::test(flavor = "multi_thread")]
async fn a_transfer_to_a_stopped_member_ends_when_another_leads() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let [p1, p2, p3] = coordinode_test_fixtures::alloc_ports();
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
        ];
        // Member 1 forms the group; 2 and 3 join it.
        let engines: Vec<Arc<StorageEngine>> = vec![
            open_engine_at(dirs[0].path()),
            member_engine_at(dirs[1].path()),
            member_engine_at(dirs[2].path()),
        ];

        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&engines[0]),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&engines[1]),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&engines[2]),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add n3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");

        n3.shutdown().await.expect("stop n3");
        let started = std::time::Instant::now();
        let outcome = n1.transfer_leadership_to(3).await;
        let took = started.elapsed();
        // Either live member may win: the follower that stopped hearing
        // heartbeats, or the leader that stands again once the transfer
        // outlives an election timeout. The answer names the one that leads.
        let leader = match &outcome {
            Err(RaftNodeError::TransferSuperseded { target: 3, leader }) => Some(*leader),
            _ => None,
        };
        assert!(
            matches!(leader, Some(1 | 2)),
            "a transfer to a stopped member must end with the member that \
             took over, got {outcome:?}"
        );
        let winner = if leader == Some(1) { &n1 } else { &n2 };
        assert!(
            winner.is_leader().await,
            "the transfer must name the member that leads, named {leader:?}"
        );
        assert!(
            took < Duration::from_millis(LEADERSHIP_TRANSFER_TIMEOUT_MS),
            "the transfer must end once another member leads, took {took:?}"
        );

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_transfer_to_a_stopped_member_ends_when_another_leads"
    );
}

/// A leader that can no longer reach a quorum still leads by its own account,
/// and a transfer it is asked for must be tried and reported, not skipped as
/// if it did not lead: whether the group confirms the lease is not the
/// question, and asking it waits on peers that may be gone.
#[tokio::test(flavor = "multi_thread")]
async fn a_transfer_by_a_leader_without_its_quorum_reports_the_timeout() {
    let result = tokio::time::timeout(Duration::from_secs(60), async {
        let (p1, p2, p3) = (alloc_port(), alloc_port(), alloc_port());
        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let n3 = create_follower(3, p3, &n1).await;

        await_leadership(&n1.node).await;
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add 3");
        n1.node
            .change_membership(vec![1, 2, 3])
            .await
            .expect("three voters");

        n2.node.shutdown().await.expect("stop 2");
        n3.node.shutdown().await.expect("stop 3");
        // Past any lease the leader held from its last quorum.
        let election = Duration::from_millis(n1.node.raft().config().election_timeout_max);
        tokio::time::sleep(election * 2).await;

        let outcome = n1.node.transfer_leadership_to(3).await;
        assert!(
            matches!(
                outcome,
                Err(RaftNodeError::TransferTimeout { target: 3, .. })
            ),
            "a transfer the leader could not make must be reported, got {outcome:?}"
        );

        n1.node.shutdown().await.expect("stop 1");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_transfer_by_a_leader_without_its_quorum_reports_the_timeout"
    );
}

/// Graceful shutdown transfers leadership automatically.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_graceful_shutdown_transfers_leadership() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let dir1 = tempfile::tempdir().expect("d1");
        let dir2 = tempfile::tempdir().expect("d2");
        let dir3 = tempfile::tempdir().expect("d3");

        let e1 = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir1.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open1"),
        );
        let e2 = member_engine_at(dir2.path());
        let e3 = member_engine_at(dir3.path());

        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        tokio::time::sleep(Duration::from_millis(800)).await;

        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");

        // A membership change is a write, so it needs a leader to accept it.
        // Calling it before one exists blocks until the test's own timeout,
        // which reads as a hang rather than as an election that took a moment.
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add n3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        await_leadership(&n1).await;

        // ── Graceful shutdown of leader (should auto-transfer) ──
        n1.shutdown().await.expect("graceful shutdown n1");

        // One of the remaining nodes must take over. Waiting for that rather
        // than for a fixed two seconds is the difference between testing the
        // handover and testing how fast the machine is today.
        let mut has_leader = false;
        for _ in 0..150 {
            if n2.is_leader().await || n3.is_leader().await {
                has_leader = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(
            has_leader,
            "cluster should elect a new leader after graceful shutdown"
        );

        // The new leader hands over next to the member still running, not to
        // the one that just stopped: both acknowledged it within an election
        // timeout and hold the same log, and the fresher acknowledgement is
        // the live one. Before, equals went to the lowest id, the stopped
        // member, and the next shutdown waited out its transfer timeout.
        let (leader, other) = if n2.is_leader().await {
            (&n2, 3)
        } else {
            (&n3, 2)
        };
        // Asked well inside an election timeout of the stopped member's last
        // acknowledgement, while it still counts as live: within half the
        // shortest one. The stopped member may have acknowledged the new
        // term's first entry before the running one did, and then holds the
        // longer log until the running one acknowledges it, a heartbeat
        // later on a loaded host.
        // The running member first holds the leader's whole log: until it
        // does, the stopped one may hold the longer log and is rightly the
        // better target, and on a loaded host the catch-up can take longer
        // than the window. Once the logs are equal the fresher acknowledgement
        // decides; a stopped member gone stale meanwhile is no target either.
        leader
            .raft()
            .wait(Some(Duration::from_secs(30)))
            .metrics(
                |m| {
                    let last = m.last_log_index;
                    m.replication.as_ref().is_some_and(|r| {
                        r.get(&other)
                            .is_some_and(|matched| matched.map(|id| id.index) >= last)
                    })
                },
                "the running member holds the leader's log",
            )
            .await
            .expect("the running member catches up");
        let window = Duration::from_millis(leader.raft().config().election_timeout_min) / 2;
        let asked = std::time::Instant::now();
        let mut target = leader.find_transfer_target();
        while target != Some(other) && asked.elapsed() < window {
            tokio::time::sleep(Duration::from_millis(10)).await;
            target = leader.find_transfer_target();
        }
        assert_eq!(
            target,
            Some(other),
            "the next handover goes to the running member"
        );

        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_graceful_shutdown_transfers_leadership"
    );
}

/// A stopping leader hands leadership only to a voter that acknowledged one
/// of its last two heartbeats. A member that stopped a moment ago, still
/// inside an election timeout of its last acknowledgement, is passed over for
/// a running one; with no running voter left the leader picks no target and
/// stops at once, instead of waiting out a transfer to a member that is gone.
#[tokio::test(flavor = "multi_thread")]
async fn a_stopping_leader_hands_over_only_to_a_voter_it_heard_from_lately() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (p1, p2, p3) = (alloc_port(), alloc_port(), alloc_port());
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
        ];
        let e1 = open_engine_at(dirs[0].path());
        let e2 = member_engine_at(dirs[1].path());
        let e3 = member_engine_at(dirs[2].path());
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add n3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        await_leadership(&n1).await;

        // Three heartbeats after a member stops, its last acknowledgement is
        // older than two of them; under the test harness's timing it is still
        // well inside an election timeout.
        let heartbeat = Duration::from_millis(n1.raft().config().heartbeat_interval);
        let stale = heartbeat * 3;

        // Member 2 stops; member 3 keeps acknowledging.
        n2.shutdown().await.expect("stop 2");
        tokio::time::sleep(stale).await;
        assert_eq!(
            n1.shutdown_transfer_target_now(),
            Some(3),
            "the running member is the target, not the one that just stopped"
        );

        // Member 3 stops too: no voter acknowledged the last two heartbeats.
        n3.shutdown().await.expect("stop 3");
        tokio::time::sleep(stale).await;
        assert_eq!(
            n1.shutdown_transfer_target_now(),
            None,
            "a leader whose voters all went silent hands over to none of them"
        );

        n1.shutdown().await.expect("stop 1");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — a_stopping_leader_hands_over_only_to_a_voter_it_heard_from_lately"
    );
}

/// Snapshot-based replica bootstrap — new node joins a cluster with
/// purged logs, receives snapshot, then catches up via log replay for
/// writes that happened AFTER the snapshot. Verifies both snapshot data
/// and post-snapshot log replay are present on the bootstrapped node.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_snapshot_bootstrap_then_log_replay() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(45), async {
        let p1 = alloc_port();
        let p2 = alloc_port();

        let dir1 = tempfile::tempdir().expect("d1");
        let e1 = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir1.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open1"),
        );

        let snap_config = coordinode_raft::cluster::SnapshotTriggerConfig {
            min_interval: Duration::from_secs(3600),
            log_bytes: u64::MAX,
            ..Default::default()
        };
        let n1 = RaftNode::open_cluster_with_options(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            NodeOptions {
                snapshots: snap_config,
                ..options(1)
            },
        )
        .await
        .expect("leader");
        await_leadership(&n1).await;

        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);

        // ── Step 1: Write pre-snapshot data ──
        for i in 1..=5u64 {
            let p = RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:0:pre-{i}").into_bytes(),
                    value: format!("pre-val-{i}").into_bytes(),
                }],
                commit_ts: Timestamp::from_raw(100 + i),
                start_ts: Timestamp::from_raw(99 + i),
                bypass_rate_limiter: false,
            };
            pipeline.propose_and_wait(&p).expect("propose pre");
        }
        tokio::time::sleep(Duration::from_millis(500)).await;

        // ── Take snapshot + purge logs ──
        n1.checkpoint().await.expect("snapshot");

        // Purge the log the snapshot covers, so the joining node can only
        // receive the pre-snapshot writes through the snapshot.
        let applied = n1.applied_index();
        assert!(applied > 5, "the five writes are applied ({applied})");
        n1.raft().trigger().purge_log(applied).await.expect("purge");
        tokio::time::sleep(Duration::from_millis(500)).await;

        // ── Step 2: Write post-snapshot data (still in leader's log) ──
        for i in 1..=5u64 {
            let p = RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:0:post-{i}").into_bytes(),
                    value: format!("post-val-{i}").into_bytes(),
                }],
                commit_ts: Timestamp::from_raw(200 + i),
                start_ts: Timestamp::from_raw(199 + i),
                bypass_rate_limiter: false,
            };
            pipeline.propose_and_wait(&p).expect("propose post");
        }
        tokio::time::sleep(Duration::from_millis(500)).await;

        // ── New node joins (zero data) ──
        // Must receive: snapshot (pre-data) + log replay (post-data)
        let dir2 = tempfile::tempdir().expect("d2");
        let e2 = member_engine_at(dir2.path());
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("joining");

        // A membership change is a write, so it needs a leader to accept it.
        // Calling it before one exists blocks until the test's own timeout,
        // which reads as a hang rather than as an election that took a moment.
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");
        // ── Verify: new node has ALL pre-snapshot AND post-snapshot data ──
        // Every write was committed, so a catch-up that holds fewer than all
        // of them has lost data.
        let found = |prefix: &str| {
            (1..=5u64)
                .filter(|i| {
                    matches!(
                        e2.get(Partition::Node, format!("node:0:{prefix}-{i}").as_bytes()),
                        Ok(Some(_))
                    )
                })
                .count()
        };
        // Pre-snapshot data comes via StreamSnapshot.
        await_condition(
            Duration::from_secs(30),
            "new node should hold every pre-snapshot write via StreamSnapshot",
            || found("pre") == 5,
        )
        .await;
        // Post-snapshot data comes via log replay / AppendEntries.
        await_condition(
            Duration::from_secs(30),
            "new node should hold every post-snapshot write via log replay",
            || found("post") == 5,
        )
        .await;

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_snapshot_bootstrap_then_log_replay"
    );
}

/// Replication status and staleness tracking — leader reports
/// per-node matched index, lag, and heartbeat state.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_replication_status_tracking() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let dir1 = tempfile::tempdir().expect("d1");
        let dir2 = tempfile::tempdir().expect("d2");
        let dir3 = tempfile::tempdir().expect("d3");

        let e1 = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir1.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open1"),
        );
        let e2 = member_engine_at(dir2.path());
        let e3 = member_engine_at(dir3.path());

        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        tokio::time::sleep(Duration::from_millis(800)).await;

        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");

        // A membership change is a write, so it needs a leader to accept it.
        // Calling it before one exists blocks until the test's own timeout,
        // which reads as a hang rather than as an election that took a moment.
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add n3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        await_leadership(&n1).await;

        // Write some data to create replication activity
        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        for i in 1..=10u64 {
            let p = RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:0:status-{i}").into_bytes(),
                    value: format!("val-{i}").into_bytes(),
                }],
                commit_ts: Timestamp::from_raw(100 + i),
                start_ts: Timestamp::from_raw(99 + i),
                bypass_rate_limiter: false,
            };
            pipeline.propose_and_wait(&p).expect("propose");
        }
        tokio::time::sleep(Duration::from_secs(2)).await;

        // ── Test 1: Leader reports replication status ──
        let status = n1
            .replication_status()
            .expect("leader should report replication status");

        assert!(
            status.len() >= 3,
            "should have status for all 3 nodes, got {}",
            status.len()
        );

        // Find leader status
        let leader_status = status
            .iter()
            .find(|s| s.node_id == 1)
            .expect("leader in status");
        assert_eq!(
            leader_status.role,
            coordinode_raft::cluster::NodeRole::Leader
        );
        assert_eq!(leader_status.lag_entries, 0, "leader has zero lag");

        // Find follower statuses
        for node_id in [2, 3] {
            let fs = status
                .iter()
                .find(|s| s.node_id == node_id)
                .expect("node should be in status");
            assert_eq!(fs.role, coordinode_raft::cluster::NodeRole::Follower);
            // After 2s replication, followers should be caught up (lag < 5)
            assert!(
                fs.lag_entries < 5,
                "node {} lag {} should be < 5 after replication",
                node_id,
                fs.lag_entries
            );
            assert!(
                fs.matched_index.is_some_and(|m| m > 0),
                "follower should have matched some entries"
            );
        }

        // ── Test 2: Followers don't report replication status ──
        assert!(
            n2.replication_status().is_none(),
            "follower should not report replication status"
        );

        // ── Test 3: Staleness check on follower ──
        let leader_last = leader_status
            .matched_index
            .expect("the leader holds its own log");
        assert!(
            n2.is_within_staleness(leader_last, 100),
            "follower with lag < 5 should be within staleness of 100"
        );

        // With very tight staleness (0 entries), follower may be stale
        // (depends on timing — leader may have committed entries not yet replicated)
        // Don't assert exact value, just verify the method works
        let _ = n2.is_within_staleness(leader_last, 0);

        tracing::info!("replication status tracking verified");

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_replication_status_tracking"
    );
}

/// Read concern levels — linearizable requires leader confirmation,
/// majority uses commit_index, local reads immediately.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_read_concern_levels() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let dir1 = tempfile::tempdir().expect("d1");
        let dir2 = tempfile::tempdir().expect("d2");
        let dir3 = tempfile::tempdir().expect("d3");

        let e1 = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir1.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open1"),
        );
        let e2 = member_engine_at(dir2.path());
        let e3 = member_engine_at(dir3.path());

        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");

        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");

        // A membership change is a write, so it needs a leader to accept it.
        // Calling it before one exists blocks until the test's own timeout,
        // which reads as a hang rather than as an election that took a moment.
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add n3");
        // Returns once the new membership is committed.
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");

        // Write data
        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let p = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:0:rc-test".to_vec(),
                value: b"read-concern-data".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100),
            start_ts: Timestamp::from_raw(99),
            bypass_rate_limiter: false,
        };
        let outcome = pipeline.propose_and_wait(&p).expect("propose");
        // The follower's local read needs this write applied there.
        let written = outcome.applied_index.expect("replicated proposal");
        n2.raft()
            .wait(Some(Duration::from_secs(20)))
            .applied_index_at_least(Some(written), "member 2 applies the write")
            .await
            .expect("member 2 applies the write");

        // ── Test 1: Linearizable read on leader succeeds ──
        let lin_result = n1.ensure_linearizable_read().await;
        assert!(
            lin_result.is_ok(),
            "linearizable read on leader should succeed"
        );
        let applied = lin_result.expect("linearizable");
        assert!(
            applied > 0,
            "applied index should be > 0 after linearizable check"
        );

        // ── Test 2: Linearizable read on follower fails ──
        let lin_follower = n2.ensure_linearizable_read().await;
        assert!(
            lin_follower.is_err(),
            "linearizable read on follower should fail (not leader)"
        );

        // ── Test 3: Commit index (majority) accessible on leader ──
        let commit = n1.commit_index();
        assert!(commit > 0, "commit_index should be > 0 after writes");

        // ── Test 4: Applied index (local) on follower ──
        let follower_applied = n2.applied_index();
        assert!(
            follower_applied > 0,
            "follower should have applied entries for local reads"
        );

        // ── Test 5: Staleness check integrates with read concern ──
        // Follower with small lag should be eligible for majority reads
        assert!(
            n2.is_within_staleness(commit, 10),
            "follower should be within staleness bounds for majority reads"
        );

        tracing::info!(
            applied,
            commit,
            follower_applied,
            "read concern levels verified"
        );

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;

    assert!(result.is_ok(), "TIMED OUT — cluster_read_concern_levels");
}

/// A write concern decides when the caller is answered, never whether the write
/// is replicated: a majority write and a w:0 commit both reach the followers.
/// A w:0 commit used to be applied to the leader's engine alone, a record no
/// other member ever saw.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_write_concern_w0_vs_majority() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let dir1 = tempfile::tempdir().expect("d1");
        let dir2 = tempfile::tempdir().expect("d2");
        let dir3 = tempfile::tempdir().expect("d3");

        let e1 = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir1.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open1"),
        );
        let e2 = member_engine_at(dir2.path());
        let e3 = member_engine_at(dir3.path());

        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        tokio::time::sleep(Duration::from_millis(800)).await;

        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");

        // A membership change is a write, so it needs a leader to accept it.
        // Calling it before one exists blocks until the test's own timeout,
        // which reads as a hang rather than as an election that took a moment.
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add n3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        tokio::time::sleep(Duration::from_secs(2)).await;

        // ── Write with w:majority (via Raft proposal) → replicated ──
        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let p_majority = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:0:majority-write".to_vec(),
                value: b"replicated".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100),
            start_ts: Timestamp::from_raw(99),
            bypass_rate_limiter: false,
        };
        pipeline
            .propose_and_wait(&p_majority)
            .expect("majority write");
        tokio::time::sleep(Duration::from_secs(2)).await;

        // Follower should see majority write
        let majority_on_follower = e2
            .get(Partition::Node, b"node:0:majority-write")
            .expect("read majority on follower");
        assert!(
            majority_on_follower.is_some(),
            "majority write should replicate to follower"
        );

        // ── A w:0 commit on the leader goes through the log like any other ──
        {
            use coordinode_core::txn::write_concern::WriteConcern;
            use coordinode_storage::engine::transaction::{CommitContext, Transaction};

            let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
            let snap = e1.snapshot();
            let mut txn =
                Transaction::new(&e1, Some(&oracle), Timestamp::from_raw(snap), Some(snap));
            txn.put(Partition::Node, b"node:0:w0-write", b"replicated-too")
                .expect("buffer w0 write");
            let wc = WriteConcern::w0();
            let ctx = CommitContext {
                write_concern: &wc,
                pipeline: Some(&pipeline),
                id_gen: Some(&id_gen),
            };
            txn.commit(&ctx).expect("w0 commit on the leader");
        }

        assert!(
            await_replicated(&e2, b"node:0:w0-write", b"replicated-too").await,
            "a w:0 commit never reached the follower: it was written to the leader alone"
        );
        assert!(
            await_replicated(&e3, b"node:0:w0-write", b"replicated-too").await,
            "a w:0 commit never reached the second follower"
        );

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_write_concern_w0_vs_majority"
    );
}

/// `w:N` counts members, the leader first, and is honoured as asked on a
/// three-member group.
///
/// `w:1` returns once the leader's own log holds the entry (synced, or only
/// written under `j:memory`) and reports no applied index (the write is not
/// yet committed); `w:2` is a majority here and reports the index; `w:3`
/// waits for every member's log; `w:4` is refused up front because the group
/// has three members. Every write, waited for or not, reaches both followers'
/// state.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_write_concern_acks_counts_members() {
    use coordinode_core::txn::write_concern::WriteConcern;

    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let dir1 = tempfile::tempdir().expect("d1");
        let dir2 = tempfile::tempdir().expect("d2");
        let dir3 = tempfile::tempdir().expect("d3");

        let open = |dir: &std::path::Path| {
            Arc::new(
                StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                    "default",
                    dir,
                    Media::Hdd,
                    Durability::Durable,
                    Tier::Warm,
                )]))
                .expect("open engine"),
            )
        };
        let e1 = open(dir1.path());
        let e2 = member_engine_at(dir2.path());
        let e3 = member_engine_at(dir3.path());

        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        tokio::time::sleep(Duration::from_millis(800)).await;
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");

        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add n3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        tokio::time::sleep(Duration::from_secs(2)).await;

        let pipeline = n1.pipeline();
        let id_gen = ProposalIdGenerator::with_base(2u64 << 48);
        let proposal = |key: &[u8], value: &[u8], ts: u64| RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: key.to_vec(),
                value: value.to_vec(),
            }],
            commit_ts: Timestamp::from_raw(ts),
            start_ts: Timestamp::from_raw(ts - 1),
            bypass_rate_limiter: false,
        };

        // w:4 on a three-member group is refused before anything is written.
        let too_many = proposal(b"node:0:w4", b"never", 200);
        let refused = pipeline.propose_with_concern(&too_many, &WriteConcern::acks(4));
        assert!(
            matches!(&refused, Err(ProposalError::InvalidWriteConcern(msg)) if msg.contains("w:4")),
            "w:4 must be refused as an invalid write concern naming it, got {refused:?}"
        );
        assert!(
            e1.get(Partition::Node, b"node:0:w4")
                .expect("read w4 on leader")
                .is_none(),
            "a refused write concern must not write anything"
        );

        // w:1: answered from the leader's own log, not yet committed. The
        // followers are cut off for the write, so no majority can hold it by
        // the time the answer is read: on a fast local group they otherwise
        // may, and a write a majority holds reports its index, rightly.
        let leader_only = proposal(b"node:0:w1", b"leader", 201);
        coordinode_raft::cluster::nemesis::block(&[(1, 2), (1, 3)]);
        let outcome = pipeline.propose_with_concern(&leader_only, &WriteConcern::w1());
        coordinode_raft::cluster::nemesis::heal();
        let outcome = outcome.expect("w:1 write");
        assert!(
            outcome.applied_index.is_none(),
            "w:1 is answered before a majority holds the entry, so it must not \
             report an applied index: {outcome:?}"
        );

        // w:1, j:memory: answered at the leader's write, the same way.
        let volatile = proposal(b"node:0:w1-memory", b"volatile", 205);
        coordinode_raft::cluster::nemesis::block(&[(1, 2), (1, 3)]);
        let outcome = pipeline.propose_with_concern(&volatile, &WriteConcern::memory());
        coordinode_raft::cluster::nemesis::heal();
        let outcome = outcome.expect("w:1 j:memory write");
        assert!(
            outcome.applied_index.is_none(),
            "w:1 j:memory is answered before a majority holds the entry: {outcome:?}"
        );

        // w:2 is a majority of three: committed, index reported.
        let two = proposal(b"node:0:w2", b"two", 202);
        let outcome = pipeline
            .propose_with_concern(&two, &WriteConcern::acks(2))
            .expect("w:2 write");
        assert!(
            outcome.applied_index.is_some(),
            "w:2 on three members is a majority and must report the applied index"
        );

        // w:3 waits for every member's log, with a timeout that is not hit.
        // "Holds" means the entry is in the member's log; applying it to the
        // member's state follows the commit and is not what w:N waits for.
        let all = proposal(b"node:0:w3", b"three", 203);
        let outcome = pipeline
            .propose_with_concern(
                &all,
                &WriteConcern {
                    timeout_ms: 10_000,
                    ..WriteConcern::acks(3)
                },
            )
            .expect("w:3 write");
        assert!(
            outcome.applied_index.is_some(),
            "w:3 holds a majority and must report the applied index"
        );

        // Whatever was waited for, every write reaches both followers.
        for (key, value) in [
            (&b"node:0:w1"[..], &b"leader"[..]),
            (b"node:0:w1-memory", b"volatile"),
            (b"node:0:w2", b"two"),
            (b"node:0:w3", b"three"),
        ] {
            assert!(
                await_replicated(&e2, key, value).await,
                "{} never reached n2",
                String::from_utf8_lossy(key)
            );
            assert!(
                await_replicated(&e3, key, value).await,
                "{} never reached n3",
                String::from_utf8_lossy(key)
            );
        }

        // With one member down, w:3 cannot be satisfied: the call times out,
        // but a timeout is not a rollback. The entry still commits on the
        // remaining majority and reaches the surviving follower.
        n3.shutdown().await.expect("s3");
        let short_one = proposal(b"node:0:w3-timeout", b"still-commits", 204);
        let timed_out = pipeline.propose_with_concern(
            &short_one,
            &WriteConcern {
                timeout_ms: 2_000,
                ..WriteConcern::acks(3)
            },
        );
        assert!(
            matches!(timed_out, Err(ProposalError::WriteConcernTimeout { .. })),
            "w:3 with a member down must time out, got {timed_out:?}"
        );
        assert!(
            await_replicated(&e2, b"node:0:w3-timeout", b"still-commits").await,
            "a timed-out w:3 write must still commit on the remaining majority"
        );

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: cluster_write_concern_acks_counts_members"
    );
}

/// A write waiting for a third member to hold it gives its place in the
/// pipeline's proposal limit back once Raft is done with it: with room for
/// one proposal and the third member cut off, a majority write after it is
/// admitted and committed while the first still waits, which is answered
/// once the third member is back. Bug prevented: one write waiting for an
/// extra acknowledgement kept the only permit and stopped every later write.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_waiting_for_more_acks_leaves_the_proposal_limit_free() {
    use coordinode_core::txn::write_concern::WriteConcern;

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (p1, p2, p3) = (alloc_port(), alloc_port(), alloc_port());
        let (dir1, dir2, dir3) = (
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
            tempfile::tempdir().expect("d3"),
        );
        let e1 = Arc::new(
            StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir1.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]))
            .expect("open engine"),
        );
        let e2 = member_engine_at(dir2.path());
        let e3 = member_engine_at(dir3.path());
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        tokio::time::sleep(Duration::from_millis(800)).await;
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let n3 = RaftNode::open_joining(
            3,
            Arc::clone(&e3),
            format!("127.0.0.1:{p3}").parse().expect("a"),
            conn(3),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n3");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");
        n1.add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add n3");
        n1.change_membership(vec![1, 2, 3])
            .await
            .expect("membership");
        tokio::time::sleep(Duration::from_secs(2)).await;

        let pipeline = Arc::new(n1.pipeline().with_rate_limit(1));
        let id_gen = Arc::new(ProposalIdGenerator::with_base(3u64 << 48));
        let proposal = {
            let id_gen = Arc::clone(&id_gen);
            move |key: &[u8], ts: u64| RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: key.to_vec(),
                    value: b"v".to_vec(),
                }],
                commit_ts: Timestamp::from_raw(ts),
                start_ts: Timestamp::from_raw(ts - 1),
                bypass_rate_limiter: false,
            }
        };

        coordinode_raft::cluster::nemesis::isolate(3, &[1, 2]);
        let all = proposal(b"node:0:all-three", 300);
        let waiting = {
            let pipeline = Arc::clone(&pipeline);
            tokio::task::spawn_blocking(move || {
                pipeline.propose_with_concern(&all, &WriteConcern::acks(3))
            })
        };
        assert!(
            await_replicated(&e1, b"node:0:all-three", b"v").await,
            "the w:3 write applies on the leader"
        );
        assert!(
            !waiting.is_finished(),
            "w:3 still waits for the third member"
        );

        let majority = proposal(b"node:0:majority", 301);
        let admitted = {
            let pipeline = Arc::clone(&pipeline);
            tokio::task::spawn_blocking(move || {
                pipeline.propose_with_concern(&majority, &WriteConcern::majority())
            })
        };
        let committed = tokio::time::timeout(Duration::from_secs(5), admitted).await;
        assert!(
            !waiting.is_finished(),
            "w:3 still waits while the majority write runs"
        );
        coordinode_raft::cluster::nemesis::heal();
        let committed = committed.expect("the majority write is not held by the w:3 permit");
        committed
            .expect("the majority task")
            .expect("the majority write commits");
        waiting
            .await
            .expect("the w:3 task")
            .expect("w:3 is answered once the third member holds it");

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;
    coordinode_raft::cluster::nemesis::heal();
    assert!(result.is_ok(), "TIMED OUT");
}

// ── monitor_and_promote join lifecycle ─────────────────────────────────────────

/// Regression test for the join protocol.
///
/// Verifies that `monitor_and_promote` drives a Learner node to Voter status
/// and emits the expected phase progression: Learner → ReadyCheck → Promoting → Complete.
///
/// Test topology: 2-node cluster (leader + joining node).
/// On an empty cluster the Learner catches up immediately (0 entries lag),
/// so the promotion path is exercised without artificial delays.
#[tokio::test(flavor = "multi_thread")]
async fn cluster_join_monitor_and_promote() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();

        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;

        // Wait for leader election
        await_leadership(&n1.node).await;

        // Step 1: add node 2 as Learner
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add_node");

        // Step 2: run monitor_and_promote with a broadcast channel.
        // Collect all emitted events.
        let (tx, mut rx) = tokio::sync::broadcast::channel(64);

        let promote_handle = {
            let arc = std::sync::Arc::new(n1.node);
            let arc2 = std::sync::Arc::clone(&arc);
            let tx_clone = tx.clone();
            let handle = tokio::spawn(async move { arc2.monitor_and_promote(2, tx_clone).await });
            // Keep the original Arc alive for shutdown
            (arc, handle)
        };

        // Collect events until Complete or Failed (channel drops when task finishes)
        let mut phases_seen = Vec::new();
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    phases_seen.push(ev.phase);
                    if ev.phase == coordinode_raft::cluster::JoinPhase::Complete
                        || ev.phase == coordinode_raft::cluster::JoinPhase::Failed
                    {
                        break;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
            }
        }

        let result = promote_handle.1.await.expect("task panicked");
        assert!(result.is_ok(), "monitor_and_promote failed: {result:?}");

        // Must have seen Complete phase
        assert!(
            phases_seen.contains(&coordinode_raft::cluster::JoinPhase::Complete),
            "expected Complete phase in progression, got: {phases_seen:?}"
        );

        // Must NOT have seen Failed
        assert!(
            !phases_seen.contains(&coordinode_raft::cluster::JoinPhase::Failed),
            "unexpected Failed phase in progression: {phases_seen:?}"
        );

        // Node 2 must now be a voter in the membership
        let status = promote_handle.0.replication_status();
        assert!(status.is_some(), "leader must report replication status");
        let statuses = status.unwrap();
        let node2 = statuses.iter().find(|s| s.node_id == 2);
        assert!(node2.is_some(), "node 2 must appear in replication status");
        let node2 = node2.unwrap();
        assert_eq!(
            node2.role,
            coordinode_raft::cluster::NodeRole::Follower,
            "node 2 must be Follower (voter) after promotion, got: {:?}",
            node2.role
        );

        tracing::info!("monitor_and_promote join lifecycle verified");

        promote_handle.0.shutdown().await.expect("leader shutdown");
        n2.node.shutdown().await.expect("n2 shutdown");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — cluster_join_monitor_and_promote"
    );
}

/// A learner that has not acknowledged a single entry is not caught up, however
/// short the leader's log is: it is never promoted. Counting its match as
/// index 0 made a member nothing had reached look a few entries behind, below
/// the readiness threshold, and the promotion then waited on it forever.
#[tokio::test(flavor = "multi_thread")]
async fn a_learner_that_never_answered_is_not_promoted() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let n1 = create_leader(1, alloc_port()).await;
        await_leadership(&n1.node).await;
        // Nothing listens on this port: the learner never answers.
        n1.node
            .add_node(2, format!("http://127.0.0.1:{}", alloc_port()), ident(2))
            .await
            .expect("add_node");

        let node = Arc::new(n1.node);
        let (tx, mut rx) = tokio::sync::broadcast::channel(64);
        let monitor = {
            let node = Arc::clone(&node);
            tokio::spawn(async move { node.monitor_and_promote(2, tx).await })
        };

        let mut phases = Vec::new();
        let watch = tokio::time::sleep(Duration::from_secs(3));
        tokio::pin!(watch);
        loop {
            tokio::select! {
                () = &mut watch => break,
                ev = rx.recv() => match ev {
                    Ok(ev) => phases.push(ev.phase),
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                },
            }
        }
        monitor.abort();

        use coordinode_raft::cluster::JoinPhase;
        assert!(
            !phases
                .iter()
                .any(|p| matches!(p, JoinPhase::ReadyCheck | JoinPhase::Promoting)),
            "an unreached learner was taken for caught up: {phases:?}"
        );
        let learner = node
            .replication_status()
            .expect("leader status")
            .into_iter()
            .find(|s| s.node_id == 2)
            .expect("learner listed");
        assert_eq!(learner.role, coordinode_raft::cluster::NodeRole::Learner);
        node.shutdown().await.expect("shutdown");
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// A join that cannot catch its learner up fails once the node's join timeout
/// passes, and says so, instead of waiting the built-in half hour.
#[tokio::test(flavor = "multi_thread")]
async fn a_join_that_cannot_catch_up_fails_at_the_configured_timeout() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let n1 = create_leader(1, alloc_port()).await;
        await_leadership(&n1.node).await;
        assert_eq!(n1.node.join_timeout(), Duration::from_secs(30 * 60));
        assert_eq!(n1.node.join_readiness_lag(), 1_000);
        n1.node.set_join_timeout(Duration::from_secs(1));
        n1.node.set_join_readiness_lag(5);
        assert_eq!(n1.node.join_readiness_lag(), 5);

        n1.node
            .add_node(2, format!("http://127.0.0.1:{}", alloc_port()), ident(2))
            .await
            .expect("add_node");
        let (tx, mut rx) = tokio::sync::broadcast::channel(64);
        let started = std::time::Instant::now();
        let outcome = n1.node.monitor_and_promote(2, tx).await;
        assert!(
            outcome.is_err(),
            "an unreachable learner cannot be promoted"
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the join ran past its timeout: {:?}",
            started.elapsed()
        );
        let mut failed = false;
        while let Ok(ev) = rx.try_recv() {
            failed |= ev.phase == coordinode_raft::cluster::JoinPhase::Failed;
        }
        assert!(failed, "the join must report that it failed");
        n1.node.shutdown().await.expect("shutdown");
    })
    .await;
    assert!(result.is_ok(), "TIMED OUT");
}

/// The last voter of a group shuts down after its peer is gone. Whether it
/// leads is read from its own state: confirming leadership needs a quorum
/// once the lease has run out, and there is none left, so a shutdown that
/// asked for confirmation would wait forever.
#[tokio::test(flavor = "multi_thread")]
async fn the_last_voter_shuts_down_after_its_peer_is_gone() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        await_leadership(&n1.node).await;
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .change_membership(vec![1, 2])
            .await
            .expect("membership");
        tokio::time::sleep(Duration::from_millis(500)).await;

        // Node 1 hands leadership to node 2 and leaves.
        n1.node.shutdown().await.expect("n1 shutdown");
        // Past any leadership lease node 2 holds.
        tokio::time::sleep(Duration::from_secs(5)).await;
        n2.node.shutdown().await.expect("n2 shutdown");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: the last voter never finished shutting down"
    );
}

// ── Node Decommission Protocol ────────────────────────────────────────────────

/// Quorum gate: decommissioning a node in a 2-node cluster must fail.
///
/// With 2 voters, removing one leaves 1 voter which cannot form a majority.
/// The quorum gate must reject this with a clear error.
#[tokio::test(flavor = "multi_thread")]
async fn decommission_quorum_gate_blocks_2_node_cluster() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();

        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;

        await_leadership(&n1.node).await;

        // Add node 2 as voter.
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .change_membership(vec![1, 2])
            .await
            .expect("change membership to 2 nodes");

        tokio::time::sleep(Duration::from_millis(500)).await;

        // Attempt to decommission node 2 — must fail (would leave 1 voter).
        let err = n1.node.decommission_node(2, false, false).await;
        assert!(
            err.is_err(),
            "decommission on 2-node cluster must fail (quorum gate)"
        );
        let msg = err.unwrap_err().to_string();
        assert!(
            msg.contains("voter") || msg.contains("quorum"),
            "error must mention voter/quorum, got: {msg}"
        );

        tracing::info!("quorum gate blocks 2-node decommission — verified");

        n1.node.shutdown().await.expect("n1 shutdown");
        n2.node.shutdown().await.expect("n2 shutdown");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — decommission_quorum_gate_blocks_2_node_cluster"
    );
}

/// Decommissioning a follower from a 3-node cluster must succeed.
///
/// The quorum gate passes (3 - 1 = 2 voters remaining), then
/// change_membership removes node 3 from voter set.
/// After decommission, the cluster continues with nodes 1 + 2.
#[tokio::test(flavor = "multi_thread")]
async fn decommission_follower_succeeds_in_3_node_cluster() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let n3 = create_follower(3, p3, &n1).await;

        await_leadership(&n1.node).await;

        // Build 3-node cluster.
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add node 3");
        n1.node
            .change_membership(vec![1, 2, 3])
            .await
            .expect("change membership to 3 nodes");

        tokio::time::sleep(Duration::from_millis(500)).await;

        // The leader never removes itself, without a handover: refused, and
        // it stays a member.
        let refused = n1
            .node
            .decommission_node(1, false, false)
            .await
            .expect_err("the leader has not handed over");
        assert!(
            refused.to_string().contains("does not remove itself"),
            "{refused}"
        );
        assert!(n1.node.member_identity(1).is_some(), "n1 is still a member");

        // Decommission node 3 (follower) — must succeed.
        let result = n1
            .node
            .decommission_node(3, false, false)
            .await
            .expect("decommission node 3");

        assert_eq!(result.node_id, 3);
        assert!(!result.operator_cleanup_required);
        assert!(
            result.message.contains("gracefully decommissioned"),
            "unexpected message: {}",
            result.message
        );

        // Cluster must still be operational (n1 is leader, n2 is voter).
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(n1.node.is_leader().await, "n1 must still be leader");

        tracing::info!("follower decommission in 3-node cluster — verified");

        n1.node.shutdown().await.expect("n1 shutdown");
        n2.node.shutdown().await.expect("n2 shutdown");
        // n3 is decommissioned — shutdown may return an error (no longer in membership).
        let _ = n3.node.shutdown().await;
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — decommission_follower_succeeds_in_3_node_cluster"
    );
}

/// A member forwards its own decommission once it handed over leadership;
/// the request is decided in the membership the removal is computed from,
/// by the identity the number is bound to there. A request from another
/// identity than the member now holding the number (one that held it before
/// a replacement under the same number, say) removes nothing; the member's
/// own request removes it.
#[tokio::test(flavor = "multi_thread")]
async fn a_forwarded_self_decommission_removes_only_the_member_holding_the_number() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();
        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let n3 = create_follower(3, p3, &n1).await;
        await_leadership(&n1.node).await;
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add node 3");
        n1.node
            .change_membership(vec![1, 2, 3])
            .await
            .expect("change membership to 3 nodes");

        let err = n1
            .node
            .decommission_forwarded_self(3, &ident(4), false)
            .await
            .expect_err("node 3 is not bound to the caller");
        assert!(
            matches!(err, coordinode_raft::cluster::RaftNodeError::Identity(_)),
            "{err:?}"
        );
        assert!(
            n1.node.member_identity(3).is_some(),
            "node 3 is still a member"
        );

        let removed = n1
            .node
            .decommission_forwarded_self(3, &ident(3), false)
            .await
            .expect("the member's own request");
        assert_eq!(removed.node_id, 3);
        assert!(n1.node.member_identity(3).is_none(), "node 3 left");

        n1.node.shutdown().await.expect("n1 shutdown");
        n2.node.shutdown().await.expect("n2 shutdown");
        let _ = n3.node.shutdown().await;
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_forwarded_self_decommission_removes_only_the_member_holding_the_number"
    );
}

/// A decommission issued the moment the status shows the new voter succeeds.
///
/// Status reports the membership in effect, which is visible before it is
/// committed, and a membership change is refused while another one is still
/// in flight. An operator acts on the status, so a decommission right after a
/// promotion has to wait for that promotion to settle rather than fail.
#[tokio::test(flavor = "multi_thread")]
async fn decommission_right_after_a_promotion_waits_for_it() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let n3 = create_follower(3, p3, &n1).await;
        await_leadership(&n1.node).await;

        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add node 3");

        let is_voter = |id: u64| {
            n1.node.replication_status().is_some_and(|all| {
                all.iter().any(|s| {
                    s.node_id == id && s.role == coordinode_raft::cluster::NodeRole::Follower
                })
            })
        };
        let (promoted, decommissioned) =
            tokio::join!(n1.node.change_membership(vec![1, 2, 3]), async {
                while !is_voter(3) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
                n1.node.decommission_node(3, false, false).await
            });
        promoted.expect("promotion to three voters");
        let decommissioned = decommissioned.expect("decommission right after the promotion");
        assert_eq!(decommissioned.node_id, 3);

        n1.node.shutdown().await.expect("n1 shutdown");
        n2.node.shutdown().await.expect("n2 shutdown");
        let _ = n3.node.shutdown().await;
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — decommission_right_after_a_promotion_waits_for_it"
    );
}

/// The last member of a group shuts down after the others are gone.
///
/// Shutdown asks whether this node leads, to hand leadership over first. Asked
/// through a linearizable check, the question needs a quorum to answer, and
/// with the other members already stopped there is none: the last member
/// waited on it indefinitely and never stopped.
#[tokio::test(flavor = "multi_thread")]
async fn the_last_member_shuts_down_after_the_others_are_gone() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let n3 = create_follower(3, p3, &n1).await;
        await_leadership(&n1.node).await;
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add node 3");
        n1.node
            .change_membership(vec![1, 2, 3])
            .await
            .expect("three voters");

        // The survivor is the leader when the others go, which is how a group
        // stopped one member at a time ends up: each member hands leadership
        // on as it leaves.
        n1.node
            .transfer_leadership_to(3)
            .await
            .expect("hand leadership to 3");
        assert!(n3.node.is_leader().await, "3 leads before the others stop");
        n1.node.shutdown().await.expect("n1 shutdown");
        n2.node.shutdown().await.expect("n2 shutdown");
        // Past its lease, so whether it still leads can only be answered by a
        // quorum it no longer has.
        tokio::time::sleep(Duration::from_secs(2)).await;

        let started = std::time::Instant::now();
        let stopped = tokio::time::timeout(Duration::from_secs(10), n3.node.shutdown()).await;
        assert!(
            stopped.is_ok(),
            "the last member did not stop within 10s of being asked"
        );
        assert!(started.elapsed() < Duration::from_secs(10));
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — the_last_member_shuts_down_after_the_others_are_gone"
    );
}

/// A membership change behind one that cannot commit is refused once its wait
/// runs out, naming the change in progress, rather than waiting for as long as
/// the group has no quorum. The leader then stops when asked, the first change
/// given up by its caller before that.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_behind_one_that_cannot_commit_is_refused_after_its_wait() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=debug")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let n3 = create_follower(3, p3, &n1).await;
        await_leadership(&n1.node).await;
        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add node 3");
        n1.node
            .change_membership(vec![1, 2, 3])
            .await
            .expect("three voters");

        // The other two voters go away: nothing can commit any more.
        n2.node.shutdown().await.expect("n2 shutdown");
        n3.node.shutdown().await.expect("n3 shutdown");
        n1.node
            .set_membership_settle_timeout(Duration::from_secs(1));
        assert_eq!(n1.node.membership_settle_timeout(), Duration::from_secs(1));

        // The first change is given up here, once the second is refused, as
        // by a caller whose time ran out: nothing holds its turn after that.
        let (refused, first_ended) = {
            let mut first = std::pin::pin!(n1.node.change_membership(vec![1, 2]));
            // How the first change ended, if it did: it may fail once the
            // node steps down.
            let mut first_ended = None;
            let mut second = std::pin::pin!(async {
                let started = std::time::Instant::now();
                let outcome = n1.node.decommission_node(3, false, false).await;
                (outcome, started.elapsed())
            });
            // Polled first, the first change has its turn, or has ended,
            // before the second asks for one.
            loop {
                tokio::select! {
                    biased;
                    ended = &mut first, if first_ended.is_none() => first_ended = Some(ended),
                    refused = &mut second => break (refused, first_ended),
                }
            }
        };
        // Two refusals are right here, and which one comes is a race the test
        // does not control: while the node still leads, the change waits for
        // the one in progress and is refused when its wait runs out; once the
        // node has stepped down for want of a quorum, there is no leader to
        // take the change at all. Either way it is refused, and never later
        // than its wait.
        let (outcome, waited) = refused;
        let err = outcome
            .expect_err("a change behind an uncommittable one is refused")
            .to_string();
        let waited_out = err.contains("previous membership change is still in progress");
        let no_leader = err.contains("no leader is known") && err.contains("Nothing was changed");
        assert!(
            waited_out || no_leader,
            "the refusal names the change in progress or the missing leader, got: {err}"
        );
        if waited_out {
            assert!(
                waited >= Duration::from_millis(900),
                "a change refused for the one in progress waited first: {waited:?}"
            );
        }
        assert!(
            waited < Duration::from_secs(4),
            "refused within its wait, never left hanging: {waited:?}"
        );

        assert!(
            !matches!(first_ended, Some(Ok(()))),
            "a change committed without a quorum"
        );

        // Logged before the wait: a stop that never ends is seen to have
        // begun.
        let given_up = first_ended.is_none();
        tracing::info!(given_up, "asking n1 to stop");
        let asked = std::time::Instant::now();
        n1.node.shutdown().await.expect("n1 shutdown");
        tracing::info!(stopped_in = ?asked.elapsed(), "n1 stopped");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — a_change_behind_one_that_cannot_commit_is_refused_after_its_wait"
    );
}

/// Decommissioning a non-voter node must fail with a clear error.
///
/// The node must be in the current voter set.
/// Node 99 was never added — must fail.
#[tokio::test(flavor = "multi_thread")]
async fn decommission_non_voter_fails() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let n3 = create_follower(3, p3, &n1).await;

        await_leadership(&n1.node).await;

        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add node 3");
        n1.node
            .change_membership(vec![1, 2, 3])
            .await
            .expect("change membership to 3 nodes");

        tokio::time::sleep(Duration::from_millis(500)).await;

        // Decommission node 99 — must fail (not in voter set).
        let err = n1.node.decommission_node(99, false, false).await;
        assert!(err.is_err(), "decommission of non-voter must fail");
        let msg = err.unwrap_err().to_string();
        assert!(
            msg.contains("not in the current voter set"),
            "error must mention voter set, got: {msg}"
        );

        tracing::info!("non-voter decommission rejected — verified");

        n1.node.shutdown().await.expect("n1 shutdown");
        n2.node.shutdown().await.expect("n2 shutdown");
        n3.node.shutdown().await.expect("n3 shutdown");
    })
    .await;

    assert!(result.is_ok(), "TIMED OUT — decommission_non_voter_fails");
}

/// Force decommission skips quorum gate and voter check.
///
/// Even in a 2-node cluster, force=true removes the node unconditionally.
/// Used for emergency removal of an unreachable node.
///
/// Uses 2 nodes — cheaper than full 3-node bootstrap.
#[tokio::test(flavor = "multi_thread")]
async fn decommission_force_skips_quorum_gate() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();

        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;

        await_leadership(&n1.node).await;

        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .change_membership(vec![1, 2])
            .await
            .expect("change membership to 2 nodes");

        tokio::time::sleep(Duration::from_millis(500)).await;

        // Force decommission node 2 — bypasses quorum gate.
        let result = n1
            .node
            .decommission_node(2, false, true) // force=true
            .await
            .expect("force decommission node 2");

        assert_eq!(result.node_id, 2);
        assert!(
            result.message.contains("forcibly removed") || result.message.contains("emergency"),
            "unexpected message: {}",
            result.message
        );

        tracing::info!("force decommission skips quorum gate — verified");

        n1.node.shutdown().await.expect("n1 shutdown");
        let _ = n2.node.shutdown().await; // may fail — decommissioned
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — decommission_force_skips_quorum_gate"
    );
}

/// Decommission with pruning=true signals operator_cleanup_required in the result.
///
/// CE does not automatically wipe the data directory of a decommissioned node —
/// that is a destructive operation that requires operator confirmation.  Instead,
/// the DecommissionResult carries `operator_cleanup_required = true` so that
/// the CLI and any orchestration layer can surface the advisory to the operator.
///
/// ORDERING: This test MUST remain LAST in the decommission section.
/// It bootstraps a full 3-node cluster — the most expensive setup in this suite.
/// All edge-case tests above use cheaper 2-node clusters or single-node fast paths
/// and must finish before the GC pressure of this test is introduced.
#[tokio::test(flavor = "multi_thread")]
async fn decommission_pruning_flag_sets_operator_cleanup_required() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let p3 = alloc_port();

        let n1 = create_leader(1, p1).await;
        let n2 = create_follower(2, p2, &n1).await;
        let n3 = create_follower(3, p3, &n1).await;

        await_leadership(&n1.node).await;

        n1.node
            .add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add node 2");
        n1.node
            .add_node(3, format!("http://127.0.0.1:{p3}"), ident(3))
            .await
            .expect("add node 3");
        n1.node
            .change_membership(vec![1, 2, 3])
            .await
            .expect("change membership to 3 nodes");

        tokio::time::sleep(Duration::from_millis(500)).await;

        // pruning=true → operator_cleanup_required must be true in result.
        // force=false — quorum gate allows removal (3 nodes → 2 voters remain).
        let result = n1
            .node
            .decommission_node(3, true, false) // pruning=true, force=false
            .await
            .expect("decommission node 3 with pruning");

        assert_eq!(
            result.node_id, 3,
            "result must reference decommissioned node"
        );
        assert!(
            result.operator_cleanup_required,
            "pruning=true must set operator_cleanup_required"
        );

        tracing::info!(
            "pruning flag sets operator_cleanup_required — verified (node_id={}, cleanup={})",
            result.node_id,
            result.operator_cleanup_required
        );

        n1.node.shutdown().await.expect("n1 shutdown");
        n2.node.shutdown().await.expect("n2 shutdown");
        let _ = n3.node.shutdown().await; // may fail — decommissioned
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT — decommission_pruning_flag_sets_operator_cleanup_required"
    );
}

/// A partition rebuilt from a local checkpoint and the Raft log holds what
/// it held before, each entry once: the checkpoint's rows, and the entries
/// its tree lacks replayed from the log. The merge operands make a doubled
/// or lost entry visible in the value.
#[tokio::test(flavor = "multi_thread")]
async fn a_partition_rebuilt_from_a_checkpoint_holds_each_entry_once() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let p1 = alloc_port();
        let n1 = create_leader(1, p1).await;
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(n1.node.is_leader().await, "node 1 should be leader");

        let pipeline = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let edge = |uid: u64, ts: u64| RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Merge {
                partition: PartitionId::Adj,
                key: b"adj:R:out:1".to_vec(),
                operand: coordinode_storage::engine::merge::encode_add(uid),
            }],
            commit_ts: Timestamp::from_raw(ts),
            start_ts: Timestamp::from_raw(ts - 1),
            bypass_rate_limiter: false,
        };

        pipeline.propose_and_wait(&edge(7, 100)).expect("pre");
        let ckpt_root = tempfile::tempdir().expect("ckpt tempdir");
        let ckpt = ckpt_root.path().join("c1");
        // Blocking: it waits for the state machine's applies to pause.
        tokio::task::block_in_place(|| n1.engine.create_checkpoint(&ckpt)).expect("checkpoint");
        pipeline.propose_and_wait(&edge(8, 200)).expect("post");
        tokio::time::sleep(Duration::from_millis(300)).await;

        let before = n1.engine.get(Partition::Adj, b"adj:R:out:1").expect("get");
        tokio::task::block_in_place(|| {
            n1.node
                .rebuild_tree_from_checkpoint(&ckpt, n1.engine.tree_id(Partition::Adj))
                .expect("rebuild")
        });
        assert_eq!(
            n1.engine.get(Partition::Adj, b"adj:R:out:1").expect("get"),
            before,
            "both edges, each once"
        );
        let coverage = n1.engine.raft_coverage().expect("coverage");
        let applied = n1.node.applied_index();
        assert!(
            coverage.holds(n1.engine.tree_id(Partition::Adj), applied, 0),
            "the rebuilt tree records every applied entry"
        );

        n1.node.shutdown().await.expect("shutdown");
    })
    .await;

    assert!(result.is_ok(), "rebuild test TIMED OUT");
}

/// A node whose listen port is already taken must fail at open, not come up
/// "successfully" with a gRPC server that never bound: a deaf node passes
/// every local check while the rest of the cluster cannot reach it, and the
/// only trace is an error log from a detached task.
#[tokio::test(flavor = "multi_thread")]
async fn open_cluster_rejects_busy_port() {
    let port = alloc_port();
    let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().expect("addr");
    let _occupier = std::net::TcpListener::bind(addr).expect("occupy the port");

    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));

    let result =
        RaftNode::open_cluster(1, engine, addr, format!("http://127.0.0.1:{port}"), conn(1)).await;
    assert!(
        result.is_err(),
        "open_cluster on a busy port must fail eagerly instead of starting a deaf node"
    );
}

/// A field registration proposal: get-or-create ids for `names`.
fn register_fields(id_gen: &ProposalIdGenerator, names: &[&str], ts: u64) -> RaftProposal {
    RaftProposal {
        id: id_gen.next(),
        mutations: unit![Mutation::Command(MetadataCommand::RegisterFields {
            names: names.iter().map(|n| (*n).to_owned()).collect(),
        })],
        commit_ts: Timestamp::from_raw(ts),
        start_ts: Timestamp::from_raw(ts - 1),
        bypass_rate_limiter: false,
    }
}

/// Every binding a member holds, by name, after checking its records agree.
fn dictionary_of(engine: &StorageEngine, names: &[&str]) -> Vec<(String, Option<u32>)> {
    let dict = load_field_dictionary(engine).expect("the member's dictionary is consistent");
    names
        .iter()
        .map(|n| ((*n).to_owned(), dict.lookup(n)))
        .collect()
}

/// Block until `engine` binds every one of `names`. A joining member's
/// engine holds no namespace until its group's catalog arrives: nothing is
/// bound before.
async fn await_bound(engine: &StorageEngine, names: &[&str], what: &str) {
    await_condition(Duration::from_secs(20), what, || {
        engine.is_bound()
            && dictionary_of(engine, names)
                .iter()
                .all(|(_, id)| id.is_some())
    })
    .await;
}

/// Field ids are decided by the ordered apply, so proposers racing on
/// overlapping names through one leader, and a new leader after the old one
/// dies, all end with one binding per name, dense ids, and the same bindings
/// on every member. A binding decided under the old leader keeps its id under
/// the new one; a name the new leader registers takes the next id above the
/// frontier the old leader left, never one already bound.
#[tokio::test(flavor = "multi_thread")]
async fn field_bindings_agree_on_every_member_across_a_leader_change() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(60), async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;
        await_leadership(&n1.node).await;

        // Eight proposers with overlapping batches: every name is asked for
        // by more than one of them, so an id decided at the proposer instead
        // of at apply would bind one name twice.
        let batches: [&[&str]; 8] = [
            &["name", "age", "email"],
            &["age", "city"],
            &["email", "name", "zip"],
            &["city", "phone"],
            &["zip", "age"],
            &["phone", "name", "country"],
            &["country", "city"],
            &["email", "zip", "phone"],
        ];
        let first: Vec<&str> = vec!["name", "age", "email", "city", "zip", "phone", "country"];
        let pipelines: Vec<_> = (0..batches.len()).map(|_| n1.node.pipeline()).collect();
        tokio::task::block_in_place(|| {
            std::thread::scope(|s| {
                for (i, (batch, pipeline)) in batches.iter().zip(&pipelines).enumerate() {
                    s.spawn(move || {
                        let id_gen = ProposalIdGenerator::with_base(((i as u64) + 1) << 48);
                        pipeline
                            .propose_and_wait(&register_fields(&id_gen, batch, 100 + i as u64))
                            .expect("a registration commits");
                    });
                }
            });
        });

        for (engine, who) in [(&n1.engine, "n1"), (&n2.engine, "n2"), (&n3.engine, "n3")] {
            await_bound(engine, &first, &format!("{who} binds every raced name")).await;
        }
        let on_leader = dictionary_of(&n1.engine, &first);
        let mut ids: Vec<u32> = on_leader.iter().map(|(_, id)| id.expect("bound")).collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            (1..=first.len() as u32).collect::<Vec<_>>(),
            "one id per name, dense from 1: {on_leader:?}"
        );
        assert_eq!(dictionary_of(&n2.engine, &first), on_leader, "n2 agrees");
        assert_eq!(dictionary_of(&n3.engine, &first), on_leader, "n3 agrees");

        // Kill the leader; the survivors elect one of themselves.
        n1.node.shutdown().await.expect("shutdown leader");
        drop(n1);
        let mut new_leader = None;
        for _ in 0..150 {
            if n2.node.is_leader().await {
                new_leader = Some((&n2, &n3));
                break;
            }
            if n3.node.is_leader().await {
                new_leader = Some((&n3, &n2));
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let (leader, follower) = new_leader.expect("a survivor becomes leader");

        // "city" is already bound; "street" and "region" are new.
        let id_gen = ProposalIdGenerator::with_base(20u64 << 48);
        leader
            .node
            .pipeline()
            .propose_and_wait(&register_fields(
                &id_gen,
                &["city", "street", "region"],
                300,
            ))
            .expect("the new leader registers");

        let all: Vec<&str> = first.iter().copied().chain(["street", "region"]).collect();
        await_bound(&follower.engine, &all, "the follower binds the new names").await;
        let after = dictionary_of(&leader.engine, &all);
        for (name, id) in &on_leader {
            assert_eq!(
                after.iter().find(|(n, _)| n == name).map(|(_, i)| *i),
                Some(*id),
                "{name} keeps the id the old leader decided"
            );
        }
        let lookup = |n: &str| after.iter().find(|(k, _)| k == n).and_then(|(_, i)| *i);
        let frontier = first.len() as u32;
        assert_eq!(
            lookup("street"),
            Some(frontier + 1),
            "next id above the frontier"
        );
        assert_eq!(lookup("region"), Some(frontier + 2), "in batch order");
        assert_eq!(
            dictionary_of(&follower.engine, &all),
            after,
            "survivors agree"
        );
        assert_eq!(
            field_frontier(&follower.engine).expect("frontier"),
            frontier + 2
        );

        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: field_bindings_agree_on_every_member_across_a_leader_change"
    );
}

/// A conditional registry write: `put` lands only if every `expect` holds.
fn conditional_write(
    id_gen: &ProposalIdGenerator,
    expect: &[(&[u8], Option<&[u8]>)],
    put: &[(&[u8], &[u8])],
    ts: u64,
) -> RaftProposal {
    RaftProposal {
        id: id_gen.next(),
        // The deployment's registry: no namespace.
        mutations: vec![Mutation::Command(
            MetadataCommand::ConditionalRegistryWrite {
                expect: expect
                    .iter()
                    .map(|(k, v)| (k.to_vec(), v.map(<[u8]>::to_vec)))
                    .collect(),
                put: put.iter().map(|(k, v)| (k.to_vec(), v.to_vec())).collect(),
            },
        )],
        commit_ts: Timestamp::from_raw(ts),
        start_ts: Timestamp::from_raw(ts - 1),
        bypass_rate_limiter: false,
    }
}

/// A Node write of `key` = `m`, to mark a point in the log.
fn marker(id_gen: &ProposalIdGenerator, key: &[u8], ts: u64) -> RaftProposal {
    RaftProposal {
        id: id_gen.next(),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: key.to_vec(),
            value: b"m".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(ts),
        start_ts: Timestamp::from_raw(ts - 1),
        bypass_rate_limiter: false,
    }
}

/// The registry record `key` holds on `engine`.
fn registry_record(engine: &StorageEngine, key: &[u8]) -> Option<Vec<u8>> {
    engine
        .get(Partition::Registry, key)
        .expect("read the registry")
        .map(|v| v.to_vec())
}

/// Reopen the stopped node `node_id` over its store in `dir`.
async fn reopen_store_and_member(
    node_id: u64,
    port: u16,
    dir: &tempfile::TempDir,
) -> (RaftNode, Arc<StorageEngine>) {
    // The stopped node's last tasks may still hold its store a moment.
    let mut opened = StorageEngine::open(&node_storage(dir.path(), 0));
    for _ in 0..50 {
        if opened.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        opened = StorageEngine::open(&node_storage(dir.path(), 0));
    }
    let engine = Arc::new(opened.expect("the stopped member's store reopens"));
    (reopen_member(node_id, &engine, port).await, engine)
}

/// A conditional registry write is decided by the ordered apply, so every
/// member reaches the same outcome however it gets the entry: applied live,
/// applied after catching up from the log while it was down, applied again
/// after a restart, or decided under a new leader after the old one died.
/// A write whose condition failed changes nothing on any member, and stays
/// refused when a member that missed it decides it later: its decision is
/// reproduced from the replicated records, never measured again.
#[tokio::test(flavor = "multi_thread")]
async fn conditional_registry_writes_decide_alike_across_restart_and_leader_loss() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();
    const KEY: &[u8] = b"consumer:conditional";
    const OTHER: &[u8] = b"consumer:untouched";

    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let (n1, n2, n3, p1, p2, p3) = bootstrap_3_node().await;
        await_leadership(&n1.node).await;

        // Member 3 is down while the first writes commit, once it has caught
        // up with the group it joined.
        let id_gen = ProposalIdGenerator::with_base(31u64 << 48);
        n1.node
            .pipeline()
            .propose_and_wait(&RaftProposal {
                id: id_gen.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:1:joined".to_vec(),
                    value: b"v".to_vec(),
                }],
                commit_ts: Timestamp::from_raw(50),
                start_ts: Timestamp::from_raw(49),
                bypass_rate_limiter: false,
            })
            .expect("a write commits");
        assert!(await_replicated(&n3.engine, b"node:1:joined", b"v").await);
        let dir3 = n3._dir;
        n3.node.shutdown().await.expect("shutdown 3");
        drop(n3.node);
        drop(n3.engine);

        let leader = n1.node.pipeline();
        leader
            .propose_and_wait(&conditional_write(
                &id_gen,
                &[(KEY, None)],
                &[(KEY, b"v1"), (OTHER, b"kept")],
                100,
            ))
            .expect("the first write commits");
        // Its condition no longer holds: it commits and is refused.
        leader
            .propose_and_wait(&conditional_write(
                &id_gen,
                &[(KEY, None)],
                &[(KEY, b"v2"), (OTHER, b"lost")],
                110,
            ))
            .expect("the refused write commits as an entry");
        // A write behind the refused one: a member holding it has applied
        // the refused write too, so what it shows is the decided outcome,
        // not a state from before the decision.
        const AFTER_REFUSED: &[u8] = b"node:1:after-refused";
        leader
            .propose_and_wait(&marker(&id_gen, AFTER_REFUSED, 120))
            .expect("the marker commits");
        for (engine, who) in [(&n1.engine, "n1"), (&n2.engine, "n2")] {
            assert!(
                await_replicated(engine, AFTER_REFUSED, b"m").await,
                "{who} applies past the refused write"
            );
            assert_eq!(registry_record(engine, KEY).as_deref(), Some(&b"v1"[..]));
            assert_eq!(
                registry_record(engine, OTHER).as_deref(),
                Some(&b"kept"[..]),
                "{who} applied a refused write"
            );
        }

        // Member 3 comes back and decides both from the log.
        let (node3, e3) = reopen_store_and_member(3, p3, &dir3).await;
        assert!(
            await_replicated(&e3, AFTER_REFUSED, b"m").await,
            "the restarted member applies past the refused write"
        );
        assert_eq!(registry_record(&e3, KEY).as_deref(), Some(&b"v1"[..]));
        assert_eq!(
            registry_record(&e3, OTHER).as_deref(),
            Some(&b"kept"[..]),
            "the restarted member applied the refused write"
        );

        // The leader dies; a survivor takes over.
        drop(leader);
        n1.node.shutdown().await.expect("shutdown leader");
        let dir1 = n1._dir;
        drop(n1.node);
        drop(n1.engine);
        let mut new_leader = None;
        for _ in 0..150 {
            if n2.node.is_leader().await {
                new_leader = Some(n2.node.pipeline());
                break;
            }
            if node3.is_leader().await {
                new_leader = Some(node3.pipeline());
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let pipeline = new_leader.expect("a survivor becomes leader");
        pipeline
            .propose_and_wait(&conditional_write(
                &id_gen,
                &[(KEY, Some(b"v1"))],
                &[(KEY, b"v3")],
                200,
            ))
            .expect("the new leader's write commits");
        pipeline
            .propose_and_wait(&conditional_write(
                &id_gen,
                &[(KEY, Some(b"v1"))],
                &[(KEY, b"v4")],
                210,
            ))
            .expect("the refused write commits as an entry");
        const AFTER_SECOND: &[u8] = b"node:1:after-second-refused";
        pipeline
            .propose_and_wait(&marker(&id_gen, AFTER_SECOND, 220))
            .expect("the marker commits");
        for (engine, who) in [(&n2.engine, "n2"), (&e3, "n3")] {
            assert!(
                await_replicated(engine, AFTER_SECOND, b"m").await,
                "{who} applies past the second refused write"
            );
        }

        // The old leader rejoins and decides what it missed; a survivor
        // restarts and decides its log again.
        drop(pipeline);
        let (node1, e1) = reopen_store_and_member(1, p1, &dir1).await;
        assert!(
            await_replicated(&e1, AFTER_SECOND, b"m").await,
            "the old leader applies what it missed"
        );
        let dir2 = n2._dir;
        n2.node.shutdown().await.expect("shutdown 2");
        drop(n2.node);
        drop(n2.engine);
        let (node2, e2) = reopen_store_and_member(2, p2, &dir2).await;
        assert!(
            await_replicated(&e2, AFTER_SECOND, b"m").await,
            "a restarted survivor holds its log"
        );
        for (engine, who) in [(&e1, "n1"), (&e2, "n2"), (&e3, "n3")] {
            assert_eq!(
                registry_record(engine, KEY).as_deref(),
                Some(&b"v3"[..]),
                "{who} disagrees"
            );
            assert_eq!(
                registry_record(engine, OTHER).as_deref(),
                Some(&b"kept"[..]),
                "{who} applied a refused write"
            );
        }

        node1.shutdown().await.expect("shutdown 1");
        node2.shutdown().await.expect("shutdown 2");
        node3.shutdown().await.expect("shutdown 3");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: conditional_registry_writes_decide_alike_across_restart_and_leader_loss"
    );
}

/// A member that joins after the log was purged takes the dictionary from the
/// snapshot and the rest from the log, and once it leads, the names it
/// registers continue above the frontier it received: a snapshot that lost a
/// binding would hand an id already in use to a new name.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_bootstrapped_from_a_snapshot_continues_the_dictionary() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(60), async {
        let p1 = alloc_port();
        let p2 = alloc_port();
        let open = |dir: &tempfile::TempDir| {
            Arc::new(
                StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
                    "default",
                    dir.path(),
                    Media::Hdd,
                    Durability::Durable,
                    Tier::Warm,
                )]))
                .expect("open"),
            )
        };
        let dir1 = tempfile::tempdir().expect("d1");
        let e1 = open(&dir1);
        let n1 = RaftNode::open_cluster_with_options(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            NodeOptions {
                snapshots: coordinode_raft::cluster::SnapshotTriggerConfig {
                    min_interval: Duration::from_secs(3600),
                    log_bytes: u64::MAX,
                    ..Default::default()
                },
                ..options(1)
            },
        )
        .await
        .expect("leader");
        await_leadership(&n1).await;
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let pipeline = n1.pipeline();

        // In the snapshot only.
        pipeline
            .propose_and_wait(&register_fields(&id_gen, &["a", "b", "c"], 100))
            .expect("register before the snapshot");
        n1.checkpoint().await.expect("snapshot");
        let applied = n1.applied_index();
        n1.raft().trigger().purge_log(applied).await.expect("purge");
        tokio::time::sleep(Duration::from_millis(500)).await;
        // In the log only.
        pipeline
            .propose_and_wait(&register_fields(&id_gen, &["b", "d"], 200))
            .expect("register after the snapshot");

        let dir2 = tempfile::tempdir().expect("d2");
        let e2 = member_engine_at(dir2.path());
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("joining");
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add n2");

        let names = ["a", "b", "c", "d"];
        await_bound(
            &e2,
            &names,
            "the joined member binds snapshot and log names",
        )
        .await;
        let expected = dictionary_of(&e1, &names);
        assert_eq!(
            expected.iter().map(|(_, id)| *id).collect::<Vec<_>>(),
            vec![Some(1), Some(2), Some(3), Some(4)],
            "the leader's bindings"
        );
        assert_eq!(
            dictionary_of(&e2, &names),
            expected,
            "the joined member agrees"
        );

        // The joined member leads and registers.
        n1.change_membership(vec![1, 2]).await.expect("membership");
        n1.transfer_leadership_to(2).await.expect("transfer to n2");
        await_leadership(&n2).await;
        let id_gen2 = ProposalIdGenerator::with_base(2u64 << 48);
        n2.pipeline()
            .propose_and_wait(&register_fields(&id_gen2, &["a", "e"], 300))
            .expect("the joined member registers");

        let all = ["a", "b", "c", "d", "e"];
        await_bound(&e1, &all, "the old leader binds the new name").await;
        let after = dictionary_of(&e2, &all);
        assert_eq!(
            after.last().and_then(|(_, id)| *id),
            Some(5),
            "the new name takes the id above the received frontier"
        );
        assert_eq!(
            &after[..4],
            expected.as_slice(),
            "earlier bindings unchanged"
        );
        assert_eq!(dictionary_of(&e1, &all), after, "both members agree");

        n2.shutdown().await.expect("s2");
        n1.shutdown().await.expect("s1");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: a_member_bootstrapped_from_a_snapshot_continues_the_dictionary"
    );
}

/// The count a constraint keeps is replicated with the edges that changed
/// it: every member holds the same counts and the same coverage, so a
/// member that takes over leadership decides a bound from the state the old
/// leader left rather than from nothing.
#[tokio::test(flavor = "multi_thread")]
async fn kept_cardinality_counts_are_the_same_on_every_member() {
    use coordinode_core::graph::cardinality::{
        CardinalityBound, CardinalityDescriptor, CardinalityMeasure, Direction,
        encode_cardinality_profile_key,
    };
    use coordinode_core::graph::edge::{
        encode_adj_key_forward, encode_adj_key_reverse, temporal_edgeprop_pair_prefix,
    };
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::schema::definition::{
        EdgeTypeSchema, PropertyDef, PropertyType, encode_edge_type_current_revision_key,
        encode_edge_type_schema_key,
    };
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};

    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=off")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (n1, n2, n3, _, _, _) = bootstrap_3_node().await;
        let pipeline = n1.node.pipeline();
        let id_gen = ProposalIdGenerator::with_base(9u64 << 48);
        let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
        let wc = WriteConcern::majority();
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: Some(&pipeline),
            id_gen: Some(&id_gen),
        };
        let begin = || {
            let snap = n1.engine.snapshot();
            Transaction::new(
                &n1.engine,
                Some(&oracle),
                Timestamp::from_raw(snap),
                Some(snap),
            )
        };

        // The definition, discriminated by `context`, counted outgoing by
        // instances and by neighbours; published through the log.
        let instances = CardinalityDescriptor {
            edge_type: "OWNS".into(),
            direction: Direction::Outgoing,
            measure: CardinalityMeasure::EdgeInstances,
            bound: CardinalityBound::AtLeastOne,
            schema_generation: 1,
        };
        let neighbours = CardinalityDescriptor {
            measure: CardinalityMeasure::DistinctNeighbours,
            ..instances.clone()
        };
        let mut schema = EdgeTypeSchema::new("OWNS");
        schema.add_property(PropertyDef::new("context", PropertyType::String).not_null());
        schema.resolve_identity(Some("context")).expect("identity");
        schema
            .declare_cardinality(instances.clone())
            .expect("declare");
        schema
            .declare_cardinality(neighbours.clone())
            .expect("declare");
        let mut definition = begin();
        definition
            .put(
                Partition::Schema,
                &encode_edge_type_schema_key("OWNS", 1),
                &schema.to_msgpack().expect("encode"),
            )
            .expect("body");
        definition
            .put(
                Partition::Schema,
                &encode_edge_type_current_revision_key("OWNS"),
                &1u64.to_be_bytes(),
            )
            .expect("pointer");
        definition
            .put(
                Partition::Schema,
                &encode_cardinality_profile_key("OWNS"),
                &schema
                    .cardinality_profile()
                    .expect("profile")
                    .to_msgpack()
                    .expect("encode"),
            )
            .expect("profile");
        definition.commit(&ctx).expect("define");
        for d in [&instances, &neighbours] {
            let mut cover = begin();
            coordinode_storage::engine::cardinality::rebuild(&mut cover, d).expect("rebuild");
            cover.commit(&ctx).expect("cover");
        }

        // Two instances to one neighbour and one to another.
        let mut edges = begin();
        for (target, context) in [(2u64, "a"), (2, "b"), (3, "a")] {
            edges.merge_adj_add(&encode_adj_key_forward("OWNS", NodeId::from_raw(1)), target);
            edges.merge_adj_add(&encode_adj_key_reverse("OWNS", NodeId::from_raw(target)), 1);
            let mut key = temporal_edgeprop_pair_prefix(
                "OWNS",
                NodeId::from_raw(1),
                NodeId::from_raw(target),
            );
            key.extend_from_slice(context.as_bytes());
            edges
                .put(Partition::EdgeProp, &key, b"facets")
                .expect("instance");
        }
        edges.commit(&ctx).expect("edges");

        let read = |engine: &StorageEngine, d: &CardinalityDescriptor| -> Option<i64> {
            // A member's engine binds to its namespace once the group's
            // catalog has reached it; until then it holds nothing yet.
            if !engine.try_bind().expect("read the catalog") {
                return None;
            }
            engine
                .get(Partition::Counter, &d.counter_key(NodeId::from_raw(1)))
                .expect("read count")
                .map(|bytes| {
                    coordinode_storage::engine::merge::decode_counter(&bytes).expect("decode")
                })
        };
        for (label, node) in [("n1", &n1), ("n2", &n2), ("n3", &n3)] {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                let got = (
                    read(&node.engine, &instances),
                    read(&node.engine, &neighbours),
                );
                let covered = node.engine.try_bind().expect("read the catalog")
                    && node
                        .engine
                        .get(Partition::Schema, &instances.coverage_key())
                        .expect("read coverage")
                        .is_some()
                    && node
                        .engine
                        .get(Partition::Schema, &neighbours.coverage_key())
                        .expect("read coverage")
                        .is_some();
                if got == (Some(3), Some(2)) && covered {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "{label}: counts {got:?}, covered {covered}; expected (3, 2) and covered"
                );
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }

        n1.node.shutdown().await.expect("shutdown 1");
        n2.node.shutdown().await.expect("shutdown 2");
        n3.node.shutdown().await.expect("shutdown 3");
    })
    .await;

    assert!(
        result.is_ok(),
        "TIMED OUT: kept_cardinality_counts_are_the_same_on_every_member"
    );
}

// ── Closed bound ────────────────────────────────────────────────────

/// A store opened with a clock of its own, which the leader stamps each
/// entry's closed bound from: a joining member's (`joins`), whose namespace
/// arrives with its group's catalog, or one that starts or keeps its own.
fn clocked_engine(
    dir: &std::path::Path,
    joins: bool,
) -> (
    Arc<StorageEngine>,
    Arc<coordinode_core::txn::timestamp::TimestampOracle>,
) {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let deployment = coordinode_storage::engine::core::Deployment::open_with_oracle(
        &config,
        Arc::clone(&oracle),
    )
    .expect("open");
    let engine = if joins {
        deployment.member_engine()
    } else {
        deployment.single_store().expect("the store's namespace")
    };
    (Arc::new(engine), oracle)
}

/// Propose one node write through `node`'s pipeline at a timestamp taken
/// from `engine`'s clock, held as not yet logged until it is handed over and
/// sealed into its proposal, as a commit's admission is; the timestamp.
fn propose_held(
    node: &RaftNode,
    engine: &StorageEngine,
    oracle: &coordinode_core::txn::timestamp::TimestampOracle,
    key: &[u8],
) -> u64 {
    try_propose_held(node, engine, oracle, key).expect("propose")
}

/// [`propose_held`], with the proposal's error handed back.
fn try_propose_held(
    node: &RaftNode,
    engine: &StorageEngine,
    oracle: &coordinode_core::txn::timestamp::TimestampOracle,
    key: &[u8],
) -> Result<u64, ProposalError> {
    try_propose_held_at(node, engine, oracle, key).map(|(_, ts)| ts)
}

/// [`propose_held`], answering the write's log position beside its timestamp.
fn propose_held_at(
    node: &RaftNode,
    engine: &StorageEngine,
    oracle: &coordinode_core::txn::timestamp::TimestampOracle,
    key: &[u8],
) -> (u64, u64) {
    try_propose_held_at(node, engine, oracle, key).expect("propose")
}

/// [`try_propose_held`], answering the write's log position too.
fn try_propose_held_at(
    node: &RaftNode,
    engine: &StorageEngine,
    oracle: &coordinode_core::txn::timestamp::TimestampOracle,
    key: &[u8],
) -> Result<(u64, u64), ProposalError> {
    let (ts, held) = engine.pending_commits().obligate(|| oracle.next().as_raw());
    // A fresh base per write: ids from a new generator repeat, and the log
    // takes a repeated id for a retry it already applied.
    let id =
        ProposalIdGenerator::with_base(coordinode_core::txn::proposal::fresh_proposal_id_base())
            .next();
    held.seal(id);
    let written = node.pipeline().propose_and_wait(&RaftProposal {
        id,
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: key.to_vec(),
            value: b"v".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(ts),
        start_ts: Timestamp::from_raw(ts),
        bypass_rate_limiter: false,
    });
    drop(held);
    written.map(|outcome| (outcome.applied_index.expect("a replicated write"), ts))
}

/// Write `key` through the member that leads, again on another when the lead
/// moved before the write was confirmed: a loaded host can elect another
/// leader between the group's start and its first write. The leader's index
/// and the write's timestamp.
async fn propose_through_leader(members: &[Clocked], key: &[u8]) -> (usize, u64) {
    for _ in 0..20 {
        let at = await_ready_leader(members).await;
        let m = &members[at];
        match try_propose_held(&m.node, &m.engine, &m.oracle, key) {
            Ok(ts) => return (at, ts),
            Err(
                ProposalError::LeadershipLost { .. }
                | ProposalError::NotLeader { .. }
                | ProposalError::LeaderNotReady { .. }
                | ProposalError::ShuttingDown,
            ) => tokio::time::sleep(Duration::from_millis(50)).await,
            Err(e) => unreachable!("the write failed for another reason: {e}"),
        }
    }
    unreachable!("no leader confirmed the write")
}

/// A member whose store carries its own clock.
struct Clocked {
    id: u64,
    node: RaftNode,
    engine: Arc<StorageEngine>,
    oracle: Arc<coordinode_core::txn::timestamp::TimestampOracle>,
    port: u16,
}

/// Open member `id` over `dir` on `port`: the first member of a new group
/// initialises it, a restarted member resumes, any other one waits to be
/// added, enrolled as `joining` says. A port freed by a stopped member may
/// be taken by another test for a moment, so the bind is retried.
async fn open_clocked(
    id: u64,
    dir: &std::path::Path,
    port: u16,
    joining: Option<Enrollment>,
) -> Clocked {
    let (engine, oracle) = clocked_engine(dir, joining.is_some());
    let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().expect("addr");
    let mut opened = None;
    let mut last = None;
    for _ in 0..20 {
        let attempt = match &joining {
            Some(enrollment) => {
                RaftNode::open_joining(id, Arc::clone(&engine), addr, conn(id), enrollment.clone())
                    .await
            }
            None => {
                RaftNode::open_cluster(
                    id,
                    Arc::clone(&engine),
                    addr,
                    format!("http://127.0.0.1:{port}"),
                    conn(id),
                )
                .await
            }
        };
        match attempt {
            Ok(node) => {
                opened = Some(node);
                break;
            }
            Err(e) => {
                last = Some(e);
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }
    }
    let node = opened.unwrap_or_else(|| unreachable!("open member {id}: {last:?}"));
    Clocked {
        id,
        node,
        engine,
        oracle,
        port,
    }
}

/// A group of one member per directory, the first leading.
async fn clocked_group(dirs: &[tempfile::TempDir]) -> Vec<Clocked> {
    let mut members: Vec<Clocked> = Vec::new();
    for (i, dir) in dirs.iter().enumerate() {
        let id = i as u64 + 1;
        let joining = members
            .first()
            .map(|founder| enroll(&founder.node, format!("127.0.0.1:{}", founder.port)));
        members.push(open_clocked(id, dir.path(), alloc_port(), joining).await);
    }
    await_leadership(&members[0].node).await;
    for m in &members[1..] {
        members[0]
            .node
            .add_node(m.id, format!("http://127.0.0.1:{}", m.port), ident(m.id))
            .await
            .expect("add member");
    }
    members[0]
        .node
        .change_membership(members.iter().map(|m| m.id).collect::<Vec<_>>())
        .await
        .expect("membership");
    // The change commits on a quorum, and a learner counts as caught up while
    // its lag is under openraft's threshold, so a member can be in the group
    // before it has accepted anything from the leader: a joining member
    // refuses the leader until it has learnt the membership from the member
    // it enrolled with. A test starting now would see that member at term 0.
    let term = members[0].node.current_term();
    let size = members.len();
    await_condition(
        Duration::from_secs(30),
        "every member follows the founder's term with the whole membership",
        || {
            members
                .iter()
                .all(|m| m.node.current_term() == term && m.node.voter_ids().len() == size)
        },
    )
    .await;
    members
}

/// The index of the member that leads and may stamp entries.
async fn await_ready_leader(members: &[Clocked]) -> usize {
    for _ in 0..150 {
        for (i, m) in members.iter().enumerate() {
            if m.node.is_leader().await {
                return i;
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    unreachable!("no member became leader")
}

/// Wait until every member's closed bound passes `ts`.
async fn await_closed_past(members: &[Clocked], ts: u64, what: &str) {
    await_condition(Duration::from_secs(15), what, || {
        members.iter().all(|m| m.engine.closure_frontier() > ts)
    })
    .await;
}

/// A write's key, timestamp and outcome.
type Written = (Vec<u8>, u64, Result<(), ProposalError>);

/// Hand `count` writes to `leader`'s log from tasks of their own, each with
/// a timestamp held as not yet logged until its proposal returns and sealed
/// into that proposal, as a commit's admission is. The handles yield each
/// write's key, timestamp and outcome.
fn spawn_writes(
    leader: &Clocked,
    prefix: &str,
    count: usize,
) -> Vec<tokio::task::JoinHandle<Written>> {
    let pipeline = Arc::new(leader.node.pipeline());
    // A fresh base per call: a second call on one leader would repeat the
    // first one's ids, and the log takes a repeated id for a retry it already
    // applied.
    let ids = Arc::new(ProposalIdGenerator::with_base(
        coordinode_core::txn::proposal::fresh_proposal_id_base(),
    ));
    (0..count)
        .map(|i| {
            let (ts, held) = leader
                .engine
                .pending_commits()
                .obligate(|| leader.oracle.next().as_raw());
            let key = format!("node:{prefix}-{i}").into_bytes();
            let pipeline = Arc::clone(&pipeline);
            let id = ids.next();
            held.seal(id);
            tokio::task::spawn_blocking(move || {
                let outcome = pipeline
                    .propose_and_wait(&RaftProposal {
                        id,
                        mutations: unit![Mutation::Put {
                            partition: PartitionId::Node,
                            key: key.clone(),
                            value: b"v".to_vec(),
                        }],
                        commit_ts: Timestamp::from_raw(ts),
                        start_ts: Timestamp::from_raw(ts),
                        bypass_rate_limiter: false,
                    })
                    .map(|_| ());
                drop(held);
                (key, ts, outcome)
            })
        })
        .collect()
}

/// A write refused as below the bound or before the leader was ready was
/// never written; anything else may have been.
fn is_refusal(outcome: &Result<(), ProposalError>) -> bool {
    matches!(
        outcome,
        Err(ProposalError::BelowClosedBound { .. } | ProposalError::LeaderNotReady { .. })
    )
}

/// The writes of a burst every member holds, once each member's bound is
/// past all of them: the same set everywhere.
fn agreed_writes(members: &[Clocked], keys: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let held = |m: &Clocked| {
        keys.iter()
            .filter(|k| m.engine.get(Partition::Node, k).expect("read").is_some())
            .cloned()
            .collect::<Vec<_>>()
    };
    let first = held(&members[0]);
    for m in &members[1..] {
        assert_eq!(held(m), first, "member {} holds other writes", m.id);
    }
    first
}

/// A leader that stops with writes handed to its log and not yet applied
/// everywhere: the next leader stamps nothing until it applied its own
/// term's first entry, so no member's bound moves back or passes a write it
/// then applies, every member ends with the same writes, a write whose
/// commit was confirmed is among them, and a write refused as never written
/// is not.
#[tokio::test(flavor = "multi_thread")]
async fn a_leader_change_keeps_the_bound_over_an_unapplied_prefix() {
    let result = tokio::time::timeout(Duration::from_secs(90), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let mut members = clocked_group(&dirs).await;
        let first = propose_held(
            &members[0].node,
            &members[0].engine,
            &members[0].oracle,
            b"node:settled",
        );
        await_closed_past(&members, first, "every member closes past the first write").await;

        // A burst in flight when the leader stops: some of it committed,
        // some only in its log, some never handed over.
        let burst = spawn_writes(&members[0], "burst", 16);
        tokio::time::sleep(Duration::from_millis(5)).await;
        let old = members.remove(0);
        old.node.shutdown().await.expect("stop the leader");
        let mut outcomes = Vec::new();
        for write in burst {
            outcomes.push(write.await.expect("write task"));
        }
        drop(old);
        let before: Vec<u64> = members
            .iter()
            .map(|m| m.engine.closure_frontier())
            .collect();

        let leader = await_ready_leader(&members).await;
        let after = propose_held(
            &members[leader].node,
            &members[leader].engine,
            &members[leader].oracle,
            b"node:after",
        );
        let top = outcomes.iter().map(|(_, ts, _)| *ts).max().unwrap_or(0);
        await_closed_past(
            &members,
            after.max(top),
            "the survivors close past the burst",
        )
        .await;
        for (m, was) in members.iter().zip(&before) {
            assert!(
                m.engine.closure_frontier() >= *was,
                "member {} moved its bound back",
                m.id
            );
        }

        let keys: Vec<_> = outcomes.iter().map(|(k, _, _)| k.clone()).collect();
        let held = agreed_writes(&members, &keys);
        for (key, ts, outcome) in &outcomes {
            if outcome.is_ok() {
                assert!(held.contains(key), "a confirmed write at {ts} is gone");
            }
            if is_refusal(outcome) {
                assert!(!held.contains(key), "a refused write at {ts} landed");
            }
        }
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_leader_change_keeps_the_bound_over_an_unapplied_prefix"
    );
}

/// A write whose answer is lost (its leader stops with the write in its log
/// and no quorum to commit it) is not a refusal: the group restarted either
/// commits it or drops it, every member agrees which, and every bound
/// passes its timestamp either way.
#[tokio::test(flavor = "multi_thread")]
async fn a_write_whose_answer_is_lost_is_settled_the_same_everywhere() {
    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let mut members = clocked_group(&dirs).await;
        let (at, first) = propose_through_leader(&members, b"node:settled").await;
        await_closed_past(&members, first, "every member closes past the first write").await;

        // The leader loses its quorum, takes a write into its log alone,
        // and stops before anyone answers. The partition comes first so the
        // write lands while the leader still leads: stopping the followers
        // first takes long enough for its lease to lapse.
        let ports: Vec<u16> = members.iter().map(|m| m.port).collect();
        let others: Vec<u64> = members
            .iter()
            .map(|m| m.id)
            .filter(|id| *id != members[at].id)
            .collect();
        coordinode_raft::cluster::nemesis::isolate(members[at].id, &others);
        let appended = members[at]
            .node
            .raft()
            .metrics()
            .borrow_watched()
            .last_log_index;
        let lost = spawn_writes(&members[at], "lost", 1);
        await_condition(Duration::from_secs(5), "the write reaches the log", || {
            members[at]
                .node
                .raft()
                .metrics()
                .borrow_watched()
                .last_log_index
                > appended
        })
        .await;
        let leader = members.remove(at);
        leader.node.shutdown().await.expect("stop the leader");
        let (key, ts, outcome) = lost
            .into_iter()
            .next()
            .expect("one write")
            .await
            .expect("task");
        drop(leader);
        assert!(
            outcome.is_err() && !is_refusal(&outcome),
            "a write in the log with no answer is neither confirmed nor refused: {outcome:?}"
        );
        for m in members.drain(..) {
            m.node.shutdown().await.expect("stop a follower");
        }
        coordinode_raft::cluster::nemesis::heal();

        let mut members = Vec::new();
        for (i, dir) in dirs.iter().enumerate() {
            members.push(open_clocked(i as u64 + 1, dir.path(), ports[i], None).await);
        }
        let leader = await_ready_leader(&members).await;
        let after = propose_held(
            &members[leader].node,
            &members[leader].engine,
            &members[leader].oracle,
            b"node:after",
        );
        await_closed_past(
            &members,
            after.max(ts),
            "the restarted group closes past the write",
        )
        .await;
        agreed_writes(&members, &[key]);
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_write_whose_answer_is_lost_is_settled_the_same_everywhere"
    );
}

/// A member caught up by a snapshot holds the bound of the entries the
/// snapshot covers, on an idle group where no later entry carries one, and
/// keeps it across its restart, its clock resuming above it.
#[tokio::test(flavor = "multi_thread")]
async fn a_snapshot_carries_the_closed_bound_across_install_and_restart() {
    let result = tokio::time::timeout(Duration::from_secs(90), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let mut members = clocked_group(&dirs).await;
        tokio::time::sleep(Duration::from_millis(800)).await;

        let lagging = members.pop().expect("third member");
        let port = lagging.port;
        lagging.node.shutdown().await.expect("stop member 3");
        drop(lagging);

        let mut last = 0;
        // Each write's position in the log, and its commit: the prefix
        // through the position needs exactly that commit.
        let mut written = Vec::new();
        for i in 0..5 {
            let (index, ts) = propose_held_at(
                &members[0].node,
                &members[0].engine,
                &members[0].oracle,
                format!("node:snap-{i}").as_bytes(),
            );
            last = ts;
            written.push((index, ts));
        }
        await_closed_past(&members, last, "the two members close past the writes").await;
        assert_prefix_ceilings(&members[0].node, &members[0].engine, &written, "leader").await;
        let applied = members[0].node.applied_index();
        members[0].node.checkpoint().await.expect("snapshot");
        members[0]
            .node
            .raft()
            .trigger()
            .purge_log(applied)
            .await
            .expect("trigger purge");
        await_condition(Duration::from_secs(10), "leader purges its log", || {
            members[0]
                .node
                .raft()
                .metrics()
                .borrow_watched()
                .purged
                .is_some_and(|id| id.index >= applied)
        })
        .await;

        let back = open_clocked(3, dirs[2].path(), port, None).await;
        await_condition(
            Duration::from_secs(20),
            "member 3 installs the snapshot",
            || {
                back.node
                    .raft()
                    .metrics()
                    .borrow_watched()
                    .snapshot
                    .is_some_and(|id| id.index >= applied)
            },
        )
        .await;
        assert!(
            back.engine.closure_frontier() > last,
            "the installed bound {} is not past the snapshot's last write {last}",
            back.engine.closure_frontier()
        );
        assert_prefix_ceilings(&back.node, &back.engine, &written, "installed").await;
        let installed = back.engine.closure_frontier();
        // The group is idle: the installed trees serve that bound itself, no
        // later one is on its way.
        assert_eq!(
            back.engine.settled_view(),
            Some(installed),
            "a read has the snapshot's view to stand on"
        );
        back.node.shutdown().await.expect("stop member 3");
        drop(back);
        let back = open_clocked(3, dirs[2].path(), port, None).await;
        assert!(
            back.engine.closure_frontier() >= installed,
            "reopened at {} below the installed {installed}",
            back.engine.closure_frontier()
        );
        assert_prefix_ceilings(&back.node, &back.engine, &written, "reopened").await;
        assert_eq!(
            back.engine.settled_view(),
            Some(back.engine.closure_frontier()),
            "and after a restart"
        );
        assert!(
            back.oracle.next().as_raw() >= installed,
            "the clock resumes at or above the bound"
        );
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_snapshot_carries_the_closed_bound_across_install_and_restart"
    );
}

/// Every written position's prefix needs exactly its own commit on `node`,
/// read from the store and through the read fence a causal read meets: the
/// snapshot carried the breakpoints, not only the closed bound.
async fn assert_prefix_ceilings(
    node: &RaftNode,
    engine: &StorageEngine,
    written: &[(u64, u64)],
    when: &str,
) {
    let mut fence = node.read_fence();
    let history = fence.history().expect("a member knows its history");
    for &(index, ts) in written {
        assert_eq!(
            engine.commit_ceiling_through(index).expect("ceiling"),
            ts,
            "{when}: position {index}"
        );
        let bound = fence
            .await_causal(
                None,
                Some(coordinode_core::txn::read_concern::HistoryPosition { history, index }),
                None,
            )
            .await
            .expect("the position is applied here");
        assert_eq!(bound, Some(ts), "{when}: the fence's bound at {index}");
    }
}

/// An idle group still tells its members the last commit landed: the entry
/// carrying a commit stops its bound below that commit, and with nothing
/// written after it the leader appends a closing entry, so a follower's
/// closed bound passes the commit with no further write.
#[tokio::test(flavor = "multi_thread")]
async fn an_idle_group_closes_past_its_last_commit() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (p1, p2) = (alloc_port(), alloc_port());
        let (d1, d2) = (
            tempfile::tempdir().expect("tempdir"),
            tempfile::tempdir().expect("tempdir"),
        );
        let (e1, o1) = clocked_engine(d1.path(), false);
        let (e2, _o2) = clocked_engine(d2.path(), true);
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("addr"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("leader");
        let _n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("addr"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("follower");
        await_leadership(&n1).await;
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add 2");
        n1.change_membership(vec![1, 2]).await.expect("membership");

        let ts = propose_held(&n1, &e1, &o1, b"node:closed");
        let mut passed = false;
        for _ in 0..100 {
            if e2.closure_frontier() > ts {
                passed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            passed,
            "the follower's closed bound {} never passed the last commit {ts}",
            e2.closure_frontier()
        );
        assert!(e2.complete_cut().is_some_and(|cut| cut >= ts));

        // Closed, the group goes quiet: recording the committed index makes
        // no further closing entry due. When it did, closing entries bred
        // one another, about 55 a second on an idle group.
        let last_index = || {
            use openraft::async_runtime::watch::WatchReceiver as _;
            n1.raft().metrics().borrow_watched().last_log_index
        };
        tokio::time::sleep(Duration::from_millis(500)).await;
        let settled = last_index();
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(
            last_index(),
            settled,
            "an idle group kept appending entries"
        );
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: an_idle_group_closes_past_its_last_commit"
    );
}

/// A write the leader appended already, its caller not yet answered (its
/// timestamp still held), does not hold the bound of a later write's entry:
/// that entry follows it in every log that holds it. A follower whose bound
/// passes the later write therefore applied the earlier one, and reads it.
#[tokio::test(flavor = "multi_thread")]
async fn a_follower_past_a_later_entrys_bound_reads_an_earlier_unanswered_write() {
    let result = tokio::time::timeout(Duration::from_secs(90), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let members = clocked_group(&dirs).await;
        let leader = await_ready_leader(&members).await;
        let first = propose_held(
            &members[leader].node,
            &members[leader].engine,
            &members[leader].oracle,
            b"node:settled",
        );
        await_closed_past(&members, first, "every member closes past the first write").await;

        // Applied on the leader, its hold kept: the caller is not answered.
        let pipeline = Arc::new(members[leader].node.pipeline());
        let ids = ProposalIdGenerator::with_base(members[leader].id << 48);
        let write = |key: &'static [u8]| {
            let (ts, held) = members[leader]
                .engine
                .pending_commits()
                .obligate(|| members[leader].oracle.next().as_raw());
            let proposal = RaftProposal {
                id: ids.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: key.to_vec(),
                    value: b"v".to_vec(),
                }],
                commit_ts: Timestamp::from_raw(ts),
                start_ts: Timestamp::from_raw(ts),
                bypass_rate_limiter: false,
            };
            held.seal(proposal.id);
            let pipeline = Arc::clone(&pipeline);
            (
                ts,
                held,
                tokio::task::spawn_blocking(move || pipeline.propose_and_wait(&proposal)),
            )
        };
        let (_, earlier_held, earlier) = write(b"node:earlier-unanswered");
        earlier.await.expect("task").expect("commit");
        let (ts, held, later) = write(b"node:later");
        later.await.expect("task").expect("commit");

        await_closed_past(
            &members,
            ts,
            "every member closes past the later write while the earlier one is held",
        )
        .await;
        for m in &members {
            assert!(
                m.engine
                    .get(Partition::Node, b"node:earlier-unanswered")
                    .expect("read")
                    .is_some(),
                "member {} passed the bound without the earlier write",
                m.id
            );
        }
        drop(held);
        drop(earlier_held);
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_follower_past_a_later_entrys_bound_reads_an_earlier_unanswered_write"
    );
}

/// A timestamp taken below a closed bound already in the log is refused
/// before anything is proposed: an entry before it promised that no commit
/// below the bound follows.
#[tokio::test(flavor = "multi_thread")]
async fn a_timestamp_below_the_closed_bound_is_refused() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().expect("tempdir");
        let (engine, oracle) = clocked_engine(dir.path(), false);
        let node = RaftNode::open_with_oracle(1, Arc::clone(&engine), Some(Arc::clone(&oracle)))
            .await
            .expect("open");
        await_leadership(&node).await;
        let ts = propose_held(&node, &engine, &oracle, b"node:first");
        for _ in 0..100 {
            if engine.closure_frontier() > ts {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let closed = engine.closure_frontier();
        assert!(closed > ts, "the bound passed the commit");

        // An idle group keeps closing, so the bound the refusal names may
        // already lie above the one read here, never below it.
        let refused = node.pipeline().propose_and_wait(&RaftProposal {
            id: ProposalIdGenerator::new().next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:late".to_vec(),
                value: b"v".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(ts),
            start_ts: Timestamp::from_raw(ts),
            bypass_rate_limiter: false,
        });
        assert!(
            matches!(refused, Err(ProposalError::BelowClosedBound { commit_ts, closed_below })
                if commit_ts == ts && closed_below >= closed),
            "{refused:?}"
        );
        assert!(
            engine
                .get(Partition::Node, b"node:late")
                .expect("read")
                .is_none(),
            "nothing of the refused proposal landed"
        );
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_timestamp_below_the_closed_bound_is_refused"
    );
}

/// The closed bound a node applied survives its restart: it is read back
/// from the store, so the node claims no less and allocates nothing below
/// it.
#[tokio::test(flavor = "multi_thread")]
async fn the_closed_bound_survives_a_restart() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let dir = tempfile::tempdir().expect("tempdir");
        let closed = {
            let (engine, oracle) = clocked_engine(dir.path(), false);
            let node =
                RaftNode::open_with_oracle(1, Arc::clone(&engine), Some(Arc::clone(&oracle)))
                    .await
                    .expect("open");
            await_leadership(&node).await;
            let ts = propose_held(&node, &engine, &oracle, b"node:kept");
            for _ in 0..100 {
                if engine.closure_frontier() > ts {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            let closed = engine.closure_frontier();
            assert!(closed > ts);
            node.shutdown().await.expect("shutdown");
            drop(node);
            drop(engine);
            closed
        };

        let (engine, oracle) = clocked_engine(dir.path(), false);
        let _node = RaftNode::open_with_oracle(1, Arc::clone(&engine), Some(Arc::clone(&oracle)))
            .await
            .expect("reopen");
        assert!(
            engine.closure_frontier() >= closed,
            "reopened at {} below {closed}",
            engine.closure_frontier()
        );
        assert!(
            oracle.next().as_raw() >= closed,
            "the clock resumes at or above the bound"
        );
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: the_closed_bound_survives_a_restart"
    );
}

/// A read bounded by a log position a follower applied and closed before it
/// restarted needs the commits of that prefix only. With the leader holding
/// a lower timestamp open and a later commit applied above it, the restarted
/// follower meets the read at once with a view it can already serve, and
/// waits on neither of them: the prefix's ceiling survives the restart
/// exactly, not as the highest commit applied or the clock.
#[tokio::test(flavor = "multi_thread")]
async fn a_closed_position_read_after_a_restart_waits_on_no_later_commit() {
    use coordinode_core::txn::read_concern::HistoryPosition;

    let result = tokio::time::timeout(Duration::from_secs(90), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let mut members = clocked_group(&dirs).await;
        let (leader, early) = propose_through_leader(&members, b"node:early").await;
        await_closed_past(&members, early, "every member closes past the early write").await;
        let follower = (leader + 1) % members.len();
        let index = members[follower].node.read_fence().applied_index();

        // The leader holds a timestamp it has not handed over, so no bound
        // passes it; a later write applies above it on every member.
        let (open, held) = members[leader]
            .engine
            .pending_commits()
            .obligate(|| members[leader].oracle.next().as_raw());
        let later = propose_held(
            &members[leader].node,
            &members[leader].engine,
            &members[leader].oracle,
            b"node:later",
        );
        assert!(later > open && open > early);
        let through = members[leader].node.read_fence().applied_index();
        await_condition(
            Duration::from_secs(10),
            "the follower applies the later write",
            || members[follower].node.read_fence().applied_index() >= through,
        )
        .await;

        let gone = members.swap_remove(follower);
        let (id, port) = (gone.id, gone.port);
        let dir = dirs[usize::try_from(id - 1).expect("small id")].path();
        gone.node.shutdown().await.expect("stop the follower");
        drop(gone);
        let back = open_clocked(id, dir, port, None).await;
        await_condition(
            Duration::from_secs(20),
            "the follower applies its log again",
            || back.node.read_fence().applied_index() >= index,
        )
        .await;

        let mut fence = back.node.read_fence();
        let history = fence.history().expect("history");
        let bound = fence
            .await_causal(None, Some(HistoryPosition { history, index }), None)
            .await
            .expect("an applied position is met");
        let complete = back.engine.complete_cut();
        assert!(
            bound.is_some_and(|b| b >= early),
            "the bound {bound:?} leaves out the prefix's commit {early}"
        );
        assert!(
            bound.is_some_and(|b| complete.is_some_and(|c| c >= b)),
            "the bound {bound:?} asks for more than the complete cut {complete:?}: \
             the read would wait on {open} or {later}"
        );
        drop(held);
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_closed_position_read_after_a_restart_waits_on_no_later_commit"
    );
}

/// A member cut off from its leader does not raise its term while it cannot
/// win, and on its return the leader keeps leading in the same term: each of
/// its candidacies first asks the others in a pre-vote they refuse, since
/// they still hear their leader. Without the pre-vote it comes back with an
/// inflated term and deposes a healthy leader.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_cut_off_from_its_leader_does_not_depose_it_on_return() {
    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let members = clocked_group(&dirs).await;
        let leader = await_ready_leader(&members).await;
        let cut = (leader + 1) % members.len();
        let term = members[leader].node.current_term();
        // A leader is elected by a majority, so the third member may not have
        // heard of it yet. Cut off only a member that follows this leader in
        // its term; one cut off earlier stays in the term before and proves
        // nothing about raising it.
        let leader_id = members[leader].id;
        await_condition(
            Duration::from_secs(15),
            "the member to cut off follows the leader",
            || {
                members[cut].node.current_leader() == Some(leader_id)
                    && members[cut].node.current_term() == term
            },
        )
        .await;
        let others: Vec<u64> = members
            .iter()
            .filter(|m| m.id != members[cut].id)
            .map(|m| m.id)
            .collect();

        // Several election timeouts (the harness's generous window included)
        // with the group kept active, so the cut member's timer runs.
        coordinode_raft::cluster::nemesis::isolate(members[cut].id, &others);
        let until = std::time::Instant::now() + Duration::from_secs(10);
        let mut n = 0u32;
        while std::time::Instant::now() < until {
            let key = format!("node:during:{n}");
            propose_held(
                &members[leader].node,
                &members[leader].engine,
                &members[leader].oracle,
                key.as_bytes(),
            );
            n += 1;
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        assert_eq!(
            members[cut].node.current_term(),
            term,
            "a member that cannot win does not raise its term"
        );

        coordinode_raft::cluster::nemesis::heal();
        for i in 0..15 {
            let key = format!("node:after:{i}");
            propose_held(
                &members[leader].node,
                &members[leader].engine,
                &members[leader].oracle,
                key.as_bytes(),
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        assert!(
            members[leader].node.is_leader().await,
            "the leader keeps leading"
        );
        assert_eq!(
            members[leader].node.current_term(),
            term,
            "no election took place"
        );
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_member_cut_off_from_its_leader_does_not_depose_it_on_return"
    );
}

/// A replication stream a leader opened in one term and that was held up
/// across two elections can deliver that term's vote and an entry the group
/// has since overwritten together with a commit made in a later term. A
/// member that missed both elections stores the entry but does not apply it:
/// the commit comes from a leader it has not followed, so the entry may still
/// be replaced, and it is once the member hears the current leader. The hold
/// up happens inside the consensus library and cannot be timed from outside,
/// so the member is handed the request such a stream builds.
#[tokio::test(flavor = "multi_thread")]
async fn a_stale_stream_with_a_later_commit_does_not_apply_an_overwritten_entry() {
    use coordinode_raft::storage::{Entry, LogId, Request};
    use openraft::raft::AppendEntriesRequest;

    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let members = clocked_group(&dirs).await;
        let (leader, ts) = propose_through_leader(&members, b"node:prefix").await;
        // Every member applied the write and the entry closing it, so the
        // leader has nothing left to append in its term.
        await_closed_past(&members, ts, "every member closes past the prefix").await;
        let old_term = members[leader].node.current_term();
        let leader_id = members[leader].id;
        let behind = (leader + 1) % members.len();
        let other = (leader + 2) % members.len();
        let leader_last = members[leader]
            .node
            .raft()
            .metrics()
            .borrow_watched()
            .last_log_index;
        await_condition(
            Duration::from_secs(15),
            "the member to cut off holds the leader's log in its term",
            || {
                let metrics = members[behind].node.raft().metrics();
                let m = metrics.borrow_watched();
                m.last_log_index == leader_last
                    && m.vote.leader_id().term == old_term
                    && members[behind].node.current_leader() == Some(leader_id)
            },
        )
        .await;
        coordinode_raft::cluster::nemesis::isolate(
            members[behind].id,
            &[members[leader].id, members[other].id],
        );
        let (vote, prefix_end) = {
            let metrics = members[behind].node.raft().metrics();
            let m = metrics.borrow_watched();
            (m.vote, m.last_log_index.expect("the member holds a log"))
        };
        let prefix_end = members[behind]
            .node
            .raft()
            .with_raft_state(move |st| st.log_ids.get(prefix_end))
            .await
            .expect("raft state")
            .expect("the member's last log id");

        // Two elections the cut-off member does not hear of: the lead moves
        // away and comes back, as for a leader whose stream was held up.
        members[leader]
            .node
            .transfer_leadership_to(members[other].id)
            .await
            .expect("first transfer");
        members[other]
            .node
            .transfer_leadership_to(leader_id)
            .await
            .expect("second transfer");
        let (now, _) = propose_through_leader(&members, b"node:canonical").await;
        let new_term = members[now].node.current_term();
        assert!(
            new_term >= old_term + 2,
            "two elections ran: term {old_term} then {new_term}"
        );
        let later_commit = members[now]
            .node
            .raft()
            .metrics()
            .borrow_watched()
            .last_applied
            .expect("the leader applied its write");
        assert_eq!(later_commit.leader_id.term, new_term);
        // The entry after the member's log was written in a later term: the
        // stale entry at that index is one the group overwrote.
        let replaced_at = prefix_end.index + 1;
        let canonical = members[now]
            .node
            .raft()
            .with_raft_state(move |st| st.log_ids.get(replaced_at))
            .await
            .expect("raft state")
            .expect("the leader holds the index");
        assert!(
            canonical.leader_id.term > old_term,
            "the group's entry at {replaced_at} is from term {}, not past {old_term}",
            canonical.leader_id.term
        );

        // The held-up stream: the old term's vote and entry, the later commit.
        let stale = Entry {
            log_id: LogId {
                leader_id: prefix_end.leader_id,
                index: replaced_at,
            },
            payload: openraft::impls::EntryPayload::Normal(Request::single(RaftProposal {
                id: ProposalIdGenerator::with_base(9 << 48).next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:overwritten".to_vec(),
                    value: b"v".to_vec(),
                }],
                commit_ts: Timestamp::from_raw(ts + 1),
                start_ts: Timestamp::from_raw(ts + 1),
                bypass_rate_limiter: false,
            })),
        };
        let answer = members[behind]
            .node
            .raft()
            .append_entries(AppendEntriesRequest {
                vote,
                prev_log_id: Some(prefix_end),
                entries: vec![stale],
                leader_commit: Some(later_commit),
            })
            .await
            .expect("an answer");
        let stale_id = LogId {
            leader_id: prefix_end.leader_id,
            index: replaced_at,
        };
        assert_eq!(answer, Ok(Some(stale_id)), "the whole request is taken");
        members[behind]
            .node
            .raft()
            .wait(Some(Duration::from_secs(5)))
            .log_index(Some(replaced_at), "the member stores the stale entry")
            .await
            .expect("stored");
        let applied = members[behind]
            .node
            .raft()
            .wait(Some(Duration::from_secs(2)))
            .applied_index_at_least(Some(replaced_at), "the stale entry stays unapplied")
            .await;
        assert!(
            applied.is_err(),
            "the member applied the overwritten entry at {replaced_at}"
        );
        assert_eq!(
            members[behind]
                .engine
                .get(Partition::Node, b"node:overwritten")
                .expect("read"),
            None
        );

        // Back with the group, the member replaces the entry and applies the
        // group's log: every member holds the same writes.
        coordinode_raft::cluster::nemesis::heal();
        members[behind]
            .node
            .raft()
            .wait(Some(Duration::from_secs(30)))
            .applied_index_at_least(
                Some(later_commit.index),
                "the member applies the group's log",
            )
            .await
            .expect("caught up");
        for m in &members {
            assert!(
                m.engine
                    .get(Partition::Node, b"node:canonical")
                    .expect("read")
                    .is_some(),
                "member {} lacks the group's write",
                m.id
            );
            assert_eq!(
                m.engine
                    .get(Partition::Node, b"node:overwritten")
                    .expect("read"),
                None,
                "member {} holds the overwritten entry",
                m.id
            );
        }
    })
    .await;
    coordinode_raft::cluster::nemesis::heal();
    assert!(
        result.is_ok(),
        "TIMED OUT: a_stale_stream_with_a_later_commit_does_not_apply_an_overwritten_entry"
    );
}

/// A disk whose log syncs stall for longer than any election timeout, under
/// a burst of writes, does not cost the group its leader: heartbeats and
/// votes need no sync, so every member keeps the term while the writes wait
/// on the disk, and the writes commit once it answers.
#[cfg(feature = "test-faults")]
#[tokio::test(flavor = "multi_thread")]
async fn a_stalled_log_sync_keeps_the_leader() {
    use coordinode_storage::oplog::segment::SYNC_STALL_MS;
    use std::sync::atomic::Ordering;
    // Past the longest election timeout either timing profile runs with.
    const STALL_MS: u64 = 4_000;
    // A failure shows why a member left the term: an openraft core that
    // stopped logs the error that ended it.
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=warn,coordinode_raft=warn")
        .with_test_writer()
        .try_init();

    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let members = clocked_group(&dirs).await;
        let (leader, _) = propose_through_leader(&members, b"node:before").await;
        let term = members[leader].node.current_term();

        SYNC_STALL_MS.store(STALL_MS, Ordering::Relaxed);
        let burst = spawn_writes(&members[leader], "stalled", 16);
        // Watch the group through two stalls.
        let until = std::time::Instant::now() + Duration::from_millis(2 * STALL_MS + 500);
        let mut changed = None;
        while std::time::Instant::now() < until && changed.is_none() {
            changed = members
                .iter()
                .find(|m| m.node.current_term() != term)
                .map(|m| (m.id, m.node.current_term()));
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        // Each member's whole state when the term moved: whether its core
        // runs (and the error that stopped it), its vote, role and log.
        let states: Vec<String> = members
            .iter()
            .map(|m| {
                use openraft::async_runtime::watch::WatchReceiver;
                let metrics = m.node.raft().metrics().borrow_watched().clone();
                format!(
                    "member {}: running {:?}, state {:?}, term {}, vote {}, last log {:?}, \
                     applied {:?}, leader {:?}, membership {}",
                    m.id,
                    metrics.running_state,
                    metrics.state,
                    metrics.current_term,
                    metrics.vote,
                    metrics.last_log_index,
                    metrics.last_applied,
                    metrics.current_leader,
                    metrics.membership_config.membership()
                )
            })
            .collect();
        SYNC_STALL_MS.store(0, Ordering::Relaxed);
        assert_eq!(
            changed, None,
            "an election ran while the log syncs stalled (term {term}); {states:#?}"
        );
        assert!(
            members[leader].node.is_leader().await,
            "the leader keeps leading"
        );
        for write in burst {
            let (key, ts, outcome) = write.await.expect("write task");
            assert!(
                outcome.is_ok(),
                "the write of {} at {ts} failed: {outcome:?}",
                String::from_utf8_lossy(&key)
            );
        }
    })
    .await;
    // A timeout leaves the stall set: later tests of the process must not see it.
    SYNC_STALL_MS.store(0, Ordering::Relaxed);
    assert!(
        result.is_ok(),
        "TIMED OUT: a_stalled_log_sync_keeps_the_leader"
    );
}

/// A follower that has not applied a write is not ready for a read bounded
/// by it, however far its clock has moved past the write: a later clock is
/// no proof the commits under it are applied. Without a wait it is refused at
/// once; once it applies the write, the same bound is met, and met again at
/// the same timestamp on the next read.
#[tokio::test(flavor = "multi_thread")]
async fn a_follower_behind_a_write_is_not_ready_whatever_its_clock() {
    use coordinode_raft::read_fence::ReadFenceError;

    let result = tokio::time::timeout(Duration::from_secs(90), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let members = clocked_group(&dirs).await;
        let (leader, _) = propose_through_leader(&members, b"node:before").await;
        let behind = &members[(leader + 1) % members.len()];

        // Hold the follower's applies: it keeps receiving the log, the other
        // two members still commit, and nothing more applies on it.
        let fence = behind.engine.raft_fence().expect("a Raft member");
        let (held_tx, held_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            fence.with_applies_paused(&mut |_, _| {
                held_tx.send(()).expect("report held");
                release_rx.recv().expect("released");
                Ok(())
            })
        });
        tokio::task::spawn_blocking(move || held_rx.recv())
            .await
            .expect("join")
            .expect("applies held");

        let (_, written) = propose_through_leader(&members, b"node:after").await;
        // Its clock is past the write, by gossip or by its own wall time.
        behind
            .oracle
            .advance_to(Timestamp::from_raw(written + 1_000_000));
        let mut reads = behind.node.read_fence();
        let refused = reads
            .await_causal(Some(written), None, None)
            .await
            .expect_err("the write is not applied here");
        assert!(
            matches!(refused, ReadFenceError::NotReady { waited: false, .. }),
            "refused at once as not ready: {refused:?}"
        );
        let refused = reads
            .await_causal(Some(written), None, Some(Duration::from_millis(300)))
            .await
            .expect_err("still held after the wait");
        assert!(
            matches!(refused, ReadFenceError::NotReady { waited: true, .. }),
            "refused after the wait: {refused:?}"
        );

        release_tx.send(()).expect("release");
        tokio::task::spawn_blocking(move || holder.join())
            .await
            .expect("join")
            .expect("holder")
            .expect("paused work");
        reads
            .await_causal(Some(written), None, Some(Duration::from_secs(15)))
            .await
            .expect("met once the follower applies the write");
        // Continuing at the same timestamp: the bound stays met.
        reads
            .await_causal(Some(written), None, None)
            .await
            .expect("the same bound is met again without a wait");
        let through = reads.complete_through().expect("a complete cut");
        assert!(through >= written, "{through} < {written}");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_follower_behind_a_write_is_not_ready_whatever_its_clock"
    );
}

/// A causal bound outlives the member that issued it: after the leader that
/// committed a write is lost, every survivor meets a read bounded by the
/// write's time and by its log position, which counts entries of the same
/// history under the new leader; a write after the failover gives a later
/// bound the survivors meet too.
#[tokio::test(flavor = "multi_thread")]
async fn a_causal_bound_is_met_after_its_leader_is_lost() {
    use coordinode_core::txn::read_concern::HistoryPosition;

    let result = tokio::time::timeout(Duration::from_secs(90), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let mut members = clocked_group(&dirs).await;
        let (leader, written) = propose_through_leader(&members, b"node:before-loss").await;
        let issued = members[leader].node.read_fence();
        let position = HistoryPosition {
            history: issued.history().expect("the leader knows its history"),
            // At or past the write's own entry.
            index: issued.applied_index(),
        };

        let lost = members.remove(leader);
        lost.node.shutdown().await.expect("stop the leader");
        drop(lost);

        let next = await_ready_leader(&members).await;
        for m in &members {
            let mut reads = m.node.read_fence();
            assert_eq!(
                reads.history(),
                Some(position.history),
                "the same history under the new leader"
            );
            reads
                .await_causal(Some(written), Some(position), Some(Duration::from_secs(15)))
                .await
                .expect("a survivor meets the lost leader's bound");
        }

        let after = propose_held(
            &members[next].node,
            &members[next].engine,
            &members[next].oracle,
            b"node:after-loss",
        );
        assert!(
            after > written,
            "the new leader stamps later: {after} <= {written}"
        );
        for m in &members {
            m.node
                .read_fence()
                .await_causal(Some(after), None, Some(Duration::from_secs(15)))
                .await
                .expect("a survivor meets the new leader's bound");
        }
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_causal_bound_is_met_after_its_leader_is_lost"
    );
}

/// Holds the first read of a log segment that arrives while it is armed,
/// and lets every other read through: a disk that answers one read late.
#[derive(Default)]
struct OneHeldRead {
    /// Armed, a read held now, reads held so far.
    state: parking_lot::Mutex<(bool, bool, usize)>,
    changed: parking_lot::Condvar,
}

impl OneHeldRead {
    fn arm(&self) {
        self.state.lock().0 = true;
    }

    fn release(&self) {
        let mut state = self.state.lock();
        state.0 = false;
        state.1 = false;
        self.changed.notify_all();
    }

    fn pass(&self) {
        let mut state = self.state.lock();
        if state.0 && !state.1 {
            state.1 = true;
            state.2 += 1;
            self.changed.notify_all();
            while state.1 {
                self.changed.wait(&mut state);
            }
        }
    }

    /// Wait until a read is held, for at most `within`.
    fn wait_held(&self, within: Duration) -> bool {
        let mut state = self.state.lock();
        let deadline = std::time::Instant::now() + within;
        while state.2 == 0 {
            if self.changed.wait_until(&mut state, deadline).timed_out() {
                break;
            }
        }
        state.2 > 0
    }
}

/// The standard file system, with reads of a log segment opened for reading
/// only passing `gate`.
struct HeldSegmentReads {
    gate: Arc<OneHeldRead>,
}

impl lsm_tree::fs::Fs for HeldSegmentReads {
    fn open(
        &self,
        path: &std::path::Path,
        opts: &lsm_tree::fs::FsOpenOptions,
    ) -> lsm_tree::io::Result<Box<dyn lsm_tree::fs::FsFile>> {
        let file = lsm_tree::fs::StdFs.open(path, opts)?;
        let segment = path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().starts_with("oplog-"));
        if segment && opts.read && !opts.write {
            return Ok(Box::new(HeldSegment {
                inner: file,
                gate: Arc::clone(&self.gate),
            }));
        }
        Ok(file)
    }

    fn create_dir_all(&self, path: &std::path::Path) -> lsm_tree::io::Result<()> {
        lsm_tree::fs::StdFs.create_dir_all(path)
    }

    fn read_dir(
        &self,
        path: &std::path::Path,
    ) -> lsm_tree::io::Result<Vec<lsm_tree::fs::FsDirEntry>> {
        lsm_tree::fs::StdFs.read_dir(path)
    }

    fn remove_file(&self, path: &std::path::Path) -> lsm_tree::io::Result<()> {
        lsm_tree::fs::StdFs.remove_file(path)
    }

    fn remove_dir_all(&self, path: &std::path::Path) -> lsm_tree::io::Result<()> {
        lsm_tree::fs::StdFs.remove_dir_all(path)
    }

    fn rename(&self, from: &std::path::Path, to: &std::path::Path) -> lsm_tree::io::Result<()> {
        lsm_tree::fs::StdFs.rename(from, to)
    }

    fn metadata(&self, path: &std::path::Path) -> lsm_tree::io::Result<lsm_tree::fs::FsMetadata> {
        lsm_tree::fs::StdFs.metadata(path)
    }

    fn sync_directory(&self, path: &std::path::Path) -> lsm_tree::io::Result<()> {
        lsm_tree::fs::StdFs.sync_directory(path)
    }

    fn exists(&self, path: &std::path::Path) -> lsm_tree::io::Result<bool> {
        lsm_tree::fs::StdFs.exists(path)
    }
}

/// A segment whose reads pass the gate.
struct HeldSegment {
    inner: Box<dyn lsm_tree::fs::FsFile>,
    gate: Arc<OneHeldRead>,
}

impl std::io::Read for HeldSegment {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.gate.pass();
        self.inner.read(buf)
    }
}

impl std::io::Write for HeldSegment {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl std::io::Seek for HeldSegment {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl lsm_tree::fs::FsFile for HeldSegment {
    fn sync_all(&self) -> lsm_tree::io::Result<()> {
        self.inner.sync_all()
    }

    fn sync_data(&self) -> lsm_tree::io::Result<()> {
        self.inner.sync_data()
    }

    fn metadata(&self) -> lsm_tree::io::Result<lsm_tree::fs::FsMetadata> {
        self.inner.metadata()
    }

    fn set_len(&self, size: u64) -> lsm_tree::io::Result<()> {
        self.inner.set_len(size)
    }

    fn read_at(&self, buf: &mut [u8], offset: u64) -> lsm_tree::io::Result<usize> {
        self.gate.pass();
        self.inner.read_at(buf, offset)
    }

    fn lock_exclusive(&self) -> lsm_tree::io::Result<()> {
        self.inner.lock_exclusive()
    }
}

/// The log segments in `dir`, by name.
fn log_segments(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut segments: Vec<_> = std::fs::read_dir(dir.join("oplog").join("0"))
        .expect("list the log")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    segments.sort();
    segments
}

/// A replication stream closed while its read of the log is still waiting
/// on the disk, with a purge of what it reads asked for meanwhile, does not
/// stop the leader: the leader reads its log for a new learner, the learner
/// is removed while that read is held, a snapshot and a purge are asked
/// for, and the read then returns. Whether the purge ran under the read or
/// waited for it, it goes through afterwards, and the leader's consensus
/// core keeps running, keeps its term and commits the next write.
#[tokio::test(flavor = "multi_thread")]
async fn a_stream_closed_inside_a_log_read_with_a_purge_asked_does_not_stop_the_leader() {
    use openraft::async_runtime::watch::WatchReceiver;
    let _ = tracing_subscriber::fmt()
        .with_env_filter("openraft=warn,coordinode_raft=warn")
        .with_test_writer()
        .try_init();
    let gate = Arc::new(OneHeldRead::default());

    let held = Arc::clone(&gate);
    let result = tokio::time::timeout(Duration::from_secs(120), async move {
        let gate = held;
        let (p1, p2) = (alloc_port(), alloc_port());
        let dirs = [
            tempfile::tempdir().expect("d1"),
            tempfile::tempdir().expect("d2"),
        ];
        // Small segments: the entries written below seal several, which a
        // purge removes whole.
        let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dirs[0].path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )])
        .with_fs(Arc::new(HeldSegmentReads {
            gate: Arc::clone(&gate),
        }));
        config.oplog_segment_max_entries = 4;
        let e1 = Arc::new(StorageEngine::open(&config).expect("open engine"));
        let n1 = RaftNode::open_cluster(
            1,
            Arc::clone(&e1),
            format!("127.0.0.1:{p1}").parse().expect("a"),
            format!("http://127.0.0.1:{p1}"),
            conn(1),
        )
        .await
        .expect("n1");
        await_leadership(&n1).await;

        let key = |i: u64| format!("node:1:held-{i}").into_bytes();
        let put = move |id, i: u64| RaftProposal {
            id,
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: key(i),
                value: b"v".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100 + i),
            start_ts: Timestamp::from_raw(99 + i),
            bypass_rate_limiter: false,
        };
        let id_gen = ProposalIdGenerator::with_base(1u64 << 48);
        let pipeline = n1.pipeline();
        for i in 1..=24u64 {
            pipeline
                .propose_and_wait(&put(id_gen.next(), i))
                .expect("propose");
        }
        // Reopened, the leader holds none of its log in memory: what it
        // sends a learner it reads from the segments.
        drop(pipeline);
        n1.shutdown().await.expect("stop the leader");
        drop(n1);
        drop(e1);
        let e1 = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        let n1 = reopen_member(1, &e1, p1).await;
        await_leadership(&n1).await;
        let pipeline = n1.pipeline();
        let e2 = member_engine_at(dirs[1].path());
        let n2 = RaftNode::open_joining(
            2,
            Arc::clone(&e2),
            format!("127.0.0.1:{p2}").parse().expect("a"),
            conn(2),
            enroll(&n1, format!("127.0.0.1:{p1}")),
        )
        .await
        .expect("n2");
        let term = n1.current_term();
        let before = log_segments(dirs[0].path());
        assert!(before.len() > 2, "several sealed segments: {before:?}");
        // Where the log is purged through before the purge is asked for;
        // nothing is purged yet when there is no such index.
        let purged_index = |n: &RaftNode| {
            n.raft()
                .metrics()
                .borrow_watched()
                .purged
                .map(|log| log.index)
        };
        let purged_before = purged_index(&n1);

        // The leader reads its log for the new learner, and the read waits.
        gate.arm();
        n1.add_node(2, format!("http://127.0.0.1:{p2}"), ident(2))
            .await
            .expect("add the learner");
        let read_held = gate.wait_held(Duration::from_secs(20));

        // The learner goes: its stream is closed inside the read.
        let removed = tokio::time::timeout(Duration::from_secs(20), n1.remove_node(2)).await;

        // A purge is asked for while the read is held. It may run under the
        // read or wait for the closed stream to stop reading: neither is
        // waited for here.
        n1.checkpoint().await.expect("snapshot");
        let asked = n1.applied_index();
        n1.raft().trigger().purge_log(asked).await.expect("purge");
        tokio::time::sleep(Duration::from_millis(500)).await;

        // The disk answers: the read returns into a closed stream.
        gate.release();

        // The purge then goes through: the log's purge point moves.
        let purged = async {
            for _ in 0..100 {
                let applied = n1.applied_index();
                n1.raft().trigger().purge_log(applied).await.expect("purge");
                tokio::time::sleep(Duration::from_millis(200)).await;
                if purged_index(&n1) > purged_before {
                    return true;
                }
            }
            false
        }
        .await;
        let running = n1.raft().metrics().borrow_watched().running_state.clone();
        let next = pipeline.propose_and_wait(&put(id_gen.next(), 9_999));

        assert!(read_held, "the leader read its segments for the learner");
        assert!(
            matches!(removed, Ok(Ok(()))),
            "removing the learner waited on its held read: {removed:?}"
        );
        assert!(purged, "the purge went through once the read returned");
        assert!(
            running.is_ok(),
            "the leader's consensus core stopped: {running:?}"
        );
        assert!(next.is_ok(), "the next write did not commit: {next:?}");
        assert!(n1.is_leader().await, "member 1 still leads");
        assert_eq!(n1.current_term(), term, "no election took place");

        drop(pipeline);
        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
    })
    .await;
    // A timeout leaves a read held: let it go so its thread ends.
    gate.release();
    assert!(
        result.is_ok(),
        "TIMED OUT: a_stream_closed_inside_a_log_read_with_a_purge_asked_does_not_stop_the_leader"
    );
}

// ── Commits answered before they apply ──────────────────────────────

/// One attempt at `snapshot` that reads `key`, which must hold `reads` there,
/// and commits `value` under it as the proposal following `id_base`, answered
/// as `concern` says.
fn commit_from(
    member: &Clocked,
    snapshot: u64,
    key: &[u8],
    (reads, value): (&[u8], &[u8]),
    concern: coordinode_core::txn::write_concern::WriteConcern,
    id_base: u64,
) -> Result<(), coordinode_storage::engine::transaction::CommitError> {
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};
    let pipeline = member.node.pipeline();
    let ids = ProposalIdGenerator::with_base(id_base);
    let mut txn = Transaction::new(
        &member.engine,
        Some(&member.oracle),
        Timestamp::from_raw(snapshot),
        Some(snapshot),
    );
    assert_eq!(
        txn.get(Partition::Node, key).expect("read").as_deref(),
        Some(reads),
        "the version the attempt builds on"
    );
    txn.put(Partition::Node, key, value).expect("stage");
    txn.commit(&CommitContext {
        write_concern: &concern,
        pipeline: Some(&pipeline),
        id_gen: Some(&ids),
    })
    .map(|_| ())
}

/// Two attempts read one version of a key and write it. The first is
/// answered while its entry is in the leader's log and not applied: early by
/// its concern (`w:1`, `j:memory`, `w:0`), or with an unknown outcome by its
/// own timeout. The second must not replace it with a value computed from
/// the version both read: it is refused as a conflict, and every member ends
/// with the first one's value. Once that one applied, a new attempt that read
/// it commits.
/// Bug prevented: the first attempt's keys were released with its answer, so
/// the second validated against a state without that write and overwrote it.
#[tokio::test(flavor = "multi_thread")]
async fn a_commit_answered_before_it_applies_keeps_its_keys_until_it_does() {
    use coordinode_core::txn::proposal::fresh_proposal_id_base;
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_raft::storage::LogReach;
    use coordinode_storage::engine::transaction::CommitError;

    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let members = clocked_group(&dirs).await;
        let mut broken = Vec::new();
        for (name, concern) in [
            ("w1", WriteConcern::w1()),
            ("memory", WriteConcern::memory()),
            ("w0", WriteConcern::w0()),
            ("timeout", WriteConcern::majority_with_timeout(200)),
        ] {
            let key = format!("node:0:answered-early-{name}").into_bytes();
            let (at, seeded) = propose_through_leader(&members, &key).await;
            await_closed_past(&members, seeded, "every member holds the seed").await;
            let leader = &members[at];
            let snapshot = leader.engine.snapshot();
            // A snapshot holds what is stamped below it.
            assert!(snapshot > seeded, "{name}: both attempts read the seed");

            // The next entry stops the applies, so one appended after it is
            // in the log and not in the trees.
            let (reached, release) = leader.node.pause_apply_at(leader.node.applied_index() + 1);
            let blocker = spawn_writes(leader, &format!("0:blocker-{name}"), 1);
            reached.await.expect("the applies stopped");

            // An answer that does not say the entry is in the log (`w:0`, a
            // timeout) is followed by waiting for this very proposal there.
            // The others wait for it themselves, and a proposal has one
            // waiter.
            let first_base = fresh_proposal_id_base();
            let first_id = ProposalIdGenerator::with_base(first_base).next();
            let appended = matches!(name, "w0" | "timeout").then(|| {
                leader
                    .node
                    .append_notifier()
                    .subscribe(first_id, LogReach::Durable)
            });
            let first = commit_from(
                leader,
                snapshot,
                &key,
                (b"v", b"first"),
                concern,
                first_base,
            );
            if name == "timeout" {
                assert!(
                    matches!(first, Err(CommitError::OutcomeUnknown(_))),
                    "{name}: the first attempt's outcome is unknown: {first:?}"
                );
            } else {
                first.expect("the first attempt is answered early");
            }
            if let Some(appended) = appended {
                tokio::time::timeout(Duration::from_secs(5), appended)
                    .await
                    .expect("the first write reaches the log")
                    .expect("its append is reported");
            }
            assert_eq!(
                leader
                    .engine
                    .get(Partition::Node, &key)
                    .expect("read")
                    .as_deref(),
                Some(b"v".as_slice()),
                "{name}: the first write has not applied"
            );

            let second = commit_from(
                leader,
                snapshot,
                &key,
                (b"v", b"second"),
                WriteConcern::w1(),
                fresh_proposal_id_base(),
            );

            drop(release);
            for write in blocker {
                write.await.expect("join").2.expect("the blocker commits");
            }
            let settled = propose_held(
                &leader.node,
                &leader.engine,
                &leader.oracle,
                format!("node:0:settled-{name}").as_bytes(),
            );
            await_closed_past(&members, settled, "every member applies all of it").await;
            // Every pair is played before anything is judged, so one failing
            // concern does not hide the others.
            if !matches!(second, Err(CommitError::Conflict(_))) {
                broken.push(format!(
                    "{name}: the second attempt was not refused: {second:?}"
                ));
            }
            for m in &members {
                let held = m.engine.get(Partition::Node, &key).expect("read");
                if held.as_deref() != Some(b"first".as_slice()) {
                    broken.push(format!("{name}: member {} holds {held:?}", m.id));
                }
            }

            // Applied, it holds nothing: an attempt that read it goes through.
            // Only a pair that went as it should leaves `first` to read.
            await_condition(Duration::from_secs(5), "nothing stays in flight", || {
                leader.engine.pending_commits().in_flight() == 0
            })
            .await;
            if broken.is_empty() {
                commit_from(
                    leader,
                    leader.engine.snapshot(),
                    &key,
                    (b"first", b"third"),
                    WriteConcern::majority(),
                    fresh_proposal_id_base(),
                )
                .expect("an attempt from the state holding the first write");
            }
        }
        assert!(broken.is_empty(), "{}", broken.join("\n"));
        for m in members {
            m.node.shutdown().await.expect("shutdown");
        }
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_commit_answered_before_it_applies_keeps_its_keys_until_it_does"
    );
}

/// A write answered by its leader alone is lost when that leader is cut off
/// and another one takes over. The old leader holds the write's key while the
/// entry could still commit, and lets it go once its log gives way to the new
/// leader's: no registration outlives the entry it stands for.
#[tokio::test(flavor = "multi_thread")]
async fn a_lost_leader_lets_go_of_the_keys_of_an_entry_its_log_gave_up() {
    use coordinode_core::txn::write_concern::WriteConcern;

    let started = std::time::Instant::now();
    let stage = std::cell::Cell::new("");
    let enter = |name| {
        eprintln!("{:?}: {name}", started.elapsed());
        stage.set(name);
    };
    enter("the group forms");
    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let mut members = clocked_group(&dirs).await;
        let key = b"node:0:given-up".to_vec();
        enter("the seed reaches every member");
        let (at, seeded) = propose_through_leader(&members, &key).await;
        await_closed_past(&members, seeded, "every member holds the seed").await;
        let old = members.remove(at);
        let snapshot = old.engine.snapshot();
        assert!(snapshot > seeded, "the attempt reads the seed");

        enter("the leader cut off answers a write");
        let others: Vec<u64> = members.iter().map(|m| m.id).collect();
        coordinode_raft::cluster::nemesis::isolate(old.id, &others);
        commit_from(
            &old,
            snapshot,
            &key,
            (b"v", b"lost"),
            WriteConcern::w1(),
            coordinode_core::txn::proposal::fresh_proposal_id_base(),
        )
        .expect("answered by the leader's own log");
        assert_eq!(
            old.engine.pending_commits().in_flight(),
            1,
            "the entry could still commit, so its key stays held"
        );

        enter("the others elect a leader");
        let leader = await_ready_leader(&members).await;
        enter("the new leader writes");
        let after = propose_held(
            &members[leader].node,
            &members[leader].engine,
            &members[leader].oracle,
            b"node:0:after",
        );
        enter("the old leader follows the new one");
        coordinode_raft::cluster::nemesis::heal();
        members.push(old);
        await_closed_past(&members, after, "every member follows the new leader").await;
        enter("the old leader lets the key go");
        let old = members.last().expect("the old leader");
        await_condition(
            Duration::from_secs(10),
            "the old leader holds nothing of the entry it gave up",
            || old.engine.pending_commits().in_flight() == 0,
        )
        .await;
        for m in &members {
            assert_eq!(
                m.engine
                    .get(Partition::Node, &key)
                    .expect("read")
                    .as_deref(),
                Some(b"v".as_slice()),
                "member {} holds the lost write",
                m.id
            );
        }
        for (m, name) in members.into_iter().zip([
            "the first member stops",
            "the second member stops",
            "the old leader stops",
        ]) {
            enter(name);
            m.node.shutdown().await.expect("shutdown");
        }
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_lost_leader_lets_go_of_the_keys_of_an_entry_its_log_gave_up, while {}",
        stage.get()
    );
}

/// Wait until `member` leads and its state holds everything earlier leaders
/// committed: an attempt opened from here on is decided in its term.
async fn await_leading_state(member: &Clocked) {
    await_leadership(&member.node).await;
    await_condition(
        Duration::from_secs(10),
        "the leader applies its term's first entry",
        || member.engine.pending_commits().applied_term() == member.node.current_term(),
    )
    .await;
}

/// Hand the lead to `target` until it leads. A transfer that outlives an
/// election timeout may end with another member elected, and that one hands
/// the lead on; any other failure of a transfer fails the test.
async fn hand_the_lead_to(members: &[Clocked], target: &Clocked) {
    loop {
        // A deposed leader may still name itself: the latest term decides.
        let leader = members
            .iter()
            .filter(|m| m.node.current_leader() == Some(m.id))
            .max_by_key(|m| m.node.current_term());
        match leader {
            Some(leader) if leader.id == target.id => return,
            Some(leader) => match leader.node.transfer_leadership_to(target.id).await {
                Err(RaftNodeError::TransferSuperseded { leader, .. }) => {
                    eprintln!("member {leader} was elected instead of {}", target.id);
                }
                handed => handed.expect("hand the lead over"),
            },
            // Between two leaderships.
            None => tokio::time::sleep(Duration::from_millis(100)).await,
        }
    }
}

/// A member takes the lead while its applies are stopped, so it leads and is
/// not ready. An attempt it opened before that is refused at once: it can
/// only be refused once the leader is ready, and the wait for that (seconds)
/// is not the command's to spend. Nothing of it reaches the log.
/// Bug prevented: a commit waited for the leader outside its own deadline and
/// cancellation.
#[tokio::test(flavor = "multi_thread")]
async fn an_attempt_from_before_the_election_does_not_wait_for_the_new_leader() {
    use coordinode_core::txn::proposal::fresh_proposal_id_base;
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_storage::engine::transaction::{CommitContext, CommitError, Transaction};

    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let members = clocked_group(&dirs).await;
        let key = b"node:0:before-the-election".to_vec();
        let (at, seeded) = propose_through_leader(&members, &key).await;
        await_closed_past(&members, seeded, "every member holds the seed").await;
        let next = &members[(at + 1) % members.len()];
        let view = next.engine.snapshot();
        let mut attempt = Transaction::new(
            &next.engine,
            Some(&next.oracle),
            Timestamp::from_raw(view),
            Some(view),
        );
        attempt.put(Partition::Node, &key, b"stale").expect("stage");

        // Stopped at an entry of the present leader, so none of the next
        // term's applies there. The write commits on the other two.
        let (reached, release) = next.node.pause_apply_at(next.node.applied_index() + 1);
        propose_through_leader(&members, b"node:0:stops-the-applies").await;
        reached.await.expect("the applies stopped");
        members[at]
            .node
            .transfer_leadership_to(next.id)
            .await
            .expect("hand the lead over");
        // By its own account: `is_leader` waits for the applies stopped here.
        await_condition(
            Duration::from_secs(10),
            "the member leads with its applies stopped",
            || next.node.current_leader() == Some(next.id),
        )
        .await;
        assert_ne!(
            next.engine.pending_commits().applied_term(),
            next.node.current_term(),
            "nothing of its own term applied yet"
        );

        let pipeline = next.node.pipeline();
        let ids = ProposalIdGenerator::with_base(fresh_proposal_id_base());
        let committing = std::time::Instant::now();
        let stale = attempt.commit(&CommitContext {
            write_concern: &WriteConcern::majority(),
            pipeline: Some(&pipeline),
            id_gen: Some(&ids),
        });
        let took = committing.elapsed();
        drop(release);
        assert!(
            matches!(stale, Err(CommitError::LeadershipChanged { term }) if term == next.node.current_term()),
            "refused for the term it was not decided in: {:?}",
            stale.map(|_| ())
        );
        assert!(
            took < coordinode_raft::closure::LEADER_READY_WAIT / 2,
            "it waited for the leader: {took:?}"
        );
        drop(attempt);

        await_leading_state(next).await;
        commit_from(
            next,
            next.engine.snapshot(),
            &key,
            (b"v", b"after"),
            WriteConcern::majority(),
            fresh_proposal_id_base(),
        )
        .expect("an attempt of the new term reads the seed and commits");
        for m in members {
            m.node.shutdown().await.expect("shutdown");
        }
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: an_attempt_from_before_the_election_does_not_wait_for_the_new_leader"
    );
}

/// Where a write goes is answered at once by a member that is ready to lead
/// and by one that follows. A member that leads with its applies stopped
/// answers itself once an entry of its leadership applied, and nobody when it
/// stops before that.
/// Bug prevented: a write waited for an apply that never came on a member
/// that had stopped.
#[tokio::test(flavor = "multi_thread")]
async fn a_new_leader_is_named_once_ready_and_not_once_stopped() {
    let result = tokio::time::timeout(Duration::from_secs(120), async {
        for stops in [false, true] {
            let dirs: Vec<_> = (0..3)
                .map(|_| tempfile::tempdir().expect("tempdir"))
                .collect();
            let members = clocked_group(&dirs).await;
            let (at, seeded) = propose_through_leader(&members, b"node:0:seed").await;
            await_closed_past(&members, seeded, "every member holds the seed").await;
            let first = &members[at];
            let next = &members[(at + 1) % members.len()];
            assert_eq!(first.node.ready_leader().await, Some(first.id));
            assert_eq!(next.node.ready_leader().await, Some(first.id));

            let (reached, release) = next.node.pause_apply_at(next.node.applied_index() + 1);
            propose_through_leader(&members, b"node:0:stops-the-applies").await;
            reached.await.expect("the applies stopped");
            first
                .node
                .transfer_leadership_to(next.id)
                .await
                .expect("hand the lead over");
            await_condition(
                Duration::from_secs(10),
                "the member leads with its applies stopped",
                || next.node.current_leader() == Some(next.id),
            )
            .await;
            assert_eq!(first.node.ready_leader().await, Some(next.id));

            let mut ready = std::pin::pin!(next.node.ready_leader());
            let early = tokio::time::timeout(Duration::from_millis(500), ready.as_mut()).await;
            assert!(early.is_err(), "not ready yet: {early:?}");
            if stops {
                let (stopped, leader) = tokio::join!(next.node.raft().shutdown(), ready);
                stopped.expect("stop the consensus");
                assert_eq!(leader, None, "a stopped member waits for nothing");
                drop(release);
            } else {
                drop(release);
                assert_eq!(ready.await, Some(next.id));
            }
            for m in &members {
                if !stops || m.id != next.id {
                    m.node.shutdown().await.expect("shutdown");
                }
            }
        }
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_new_leader_is_named_once_ready_and_not_once_stopped"
    );
}

/// An attempt reads a key on one member; another member leads, writes that
/// key and hands the lead over to the first one, where the attempt commits.
/// The first member's clock runs ahead, so the write in between carries a
/// timestamp below the attempt's view. The attempt is refused as a conflict
/// and the write stands; an attempt from a new view commits.
/// Bug prevented: the check for a later write compares timestamps with the
/// view, so it did not find that write and the attempt replaced it.
#[tokio::test(flavor = "multi_thread")]
async fn a_view_older_than_the_leadership_does_not_replace_what_was_written_between() {
    use coordinode_core::txn::proposal::fresh_proposal_id_base;
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_storage::engine::transaction::{CommitContext, CommitError, Transaction};

    let result = tokio::time::timeout(Duration::from_secs(120), async {
        let dirs: Vec<_> = (0..3)
            .map(|_| tempfile::tempdir().expect("tempdir"))
            .collect();
        let members = clocked_group(&dirs).await;
        let key = b"node:0:between-leaderships".to_vec();
        let (at, seeded) = propose_through_leader(&members, &key).await;
        await_closed_past(&members, seeded, "every member holds the seed").await;
        let first = &members[at];
        let between = &members[(at + 1) % members.len()];
        hand_the_lead_to(&members, between).await;
        await_leading_state(between).await;

        // Set ahead once the member no longer leads: a leader's timestamps
        // reach the others with its entries and would move their clocks.
        first.oracle.advance_to(Timestamp::from_raw(
            first.oracle.current().as_raw() + 5_000_000,
        ));
        let view = first.engine.snapshot();
        let mut attempt = Transaction::new(
            &first.engine,
            Some(&first.oracle),
            Timestamp::from_raw(view),
            Some(view),
        );
        assert_eq!(
            attempt.get(Partition::Node, &key).expect("read").as_deref(),
            Some(b"v".as_slice())
        );
        attempt.put(Partition::Node, &key, b"stale").expect("stage");

        commit_from(
            between,
            between.engine.snapshot(),
            &key,
            (b"v", b"between"),
            WriteConcern::majority(),
            fresh_proposal_id_base(),
        )
        .expect("the write in between commits");
        assert!(
            between.oracle.current().as_raw() < view,
            "it is stamped below the attempt's view"
        );
        await_condition(
            Duration::from_secs(10),
            "the first member applies the write in between",
            || {
                first
                    .engine
                    .get(Partition::Node, &key)
                    .expect("read")
                    .as_deref()
                    == Some(b"between".as_slice())
            },
        )
        .await;
        hand_the_lead_to(&members, first).await;
        await_leading_state(first).await;

        let pipeline = first.node.pipeline();
        let ids = ProposalIdGenerator::with_base(fresh_proposal_id_base());
        let stale = attempt.commit(&CommitContext {
            write_concern: &WriteConcern::majority(),
            pipeline: Some(&pipeline),
            id_gen: Some(&ids),
        });
        assert!(
            matches!(stale, Err(CommitError::LeadershipChanged { .. })),
            "the attempt from the earlier view is refused: {:?}",
            stale.map(|_| ())
        );
        drop(attempt);
        commit_from(
            first,
            first.engine.snapshot(),
            &key,
            (b"between", b"after"),
            WriteConcern::majority(),
            fresh_proposal_id_base(),
        )
        .expect("an attempt from a new view commits");
        for m in members {
            m.node.shutdown().await.expect("shutdown");
        }
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_view_older_than_the_leadership_does_not_replace_what_was_written_between"
    );
}
