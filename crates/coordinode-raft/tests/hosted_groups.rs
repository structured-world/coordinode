#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One server hosts replicas of several consensus groups behind one port.
//!
//! Every consensus message names its group and the server dispatches it to
//! its replica of that group, so groups whose members share servers
//! replicate independently, and a message for a group the server does not
//! host, or one whose parts name different groups, is refused by name.

/// A unit of the store's namespace: its marker, then the operations listed.
macro_rules! unit {
    ($($mutation:expr),* $(,)?) => {
        coordinode_storage::engine::scope::store_unit([$($mutation),*])
    };
}

use std::sync::Arc;
use std::time::{Duration, Instant};

use coordinode_core::txn::proposal::{
    Mutation, PartitionId, ProposalIdGenerator, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_raft::cluster::grpc_server::{GROUP_NOT_HOSTED, HostError};
use coordinode_raft::cluster::version::write_handshake;
use coordinode_raft::cluster::{
    DeploymentId, Enrollment, GroupId, NodeOptions, PeerConnections, RaftGrpcHandler, RaftNode,
};
use coordinode_raft::proto::replication::RaftPayload;
use coordinode_raft::proto::replication::raft_service_client::RaftServiceClient;
use coordinode_raft::proto::replication::raft_service_server::RaftServiceServer;
use coordinode_raft::storage::TypeConfig;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_test_fixtures::{TestPki, alloc_port, member_engine};
use futures_util::StreamExt;
use lsm_tree::fs::{CountingFs, StdFs};
use tonic_types::StatusExt;

const TEST_TIMEOUT: Duration = Duration::from_secs(60);

/// One server's replica of one group.
struct Replica {
    node: RaftNode,
    engine: Arc<StorageEngine>,
    _dir: tempfile::TempDir,
}

/// A replica's store: one that starts its own namespace for a member the
/// group forms around (`joins` false), a joining member's otherwise, whose
/// namespace arrives with its group's catalog.
fn engine(joins: bool) -> (Arc<StorageEngine>, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let disk = Arc::new(CountingFs::new(Arc::new(StdFs)));
    STAGES.disks.lock().push(Arc::clone(&disk));
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
    .with_fs(disk);
    let engine = if joins {
        member_engine(&config)
    } else {
        Arc::new(StorageEngine::open(&config).expect("open"))
    };
    stage("open a store");
    (engine, dir)
}

/// What the stages of the running test cost, each test being a process of its
/// own.
struct Stages {
    /// When the test began, and when its last stage ended.
    began: Instant,
    last: parking_lot::Mutex<Instant>,
    /// The file system of each store, in the order they were opened: it
    /// counts the syncs of the trees, not those of the files written past it
    /// (the log, the format marker).
    disks: parking_lot::Mutex<Vec<Arc<CountingFs>>>,
}

static STAGES: std::sync::LazyLock<Stages> = std::sync::LazyLock::new(|| {
    // What the members do within a stage tells its own time.
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=debug,coordinode_storage=debug,openraft=off")
        .with_test_writer()
        .try_init();
    let now = Instant::now();
    Stages {
        began: now,
        last: parking_lot::Mutex::new(now),
        disks: parking_lot::Mutex::default(),
    }
});

/// Tell that the test is through with `done`: how long it took, and the syncs
/// of each store's trees until now. Told as it ends, so a test cut short
/// tells how far it got.
fn stage(done: &str) {
    let now = Instant::now();
    let took = now - std::mem::replace(&mut *STAGES.last.lock(), now);
    let disks = STAGES.disks.lock();
    let syncs: Vec<u64> = disks.iter().map(|d| d.stats().snapshot().syncs()).collect();
    eprintln!(
        "stage: {done}: {took:?}, {:?} in all; syncs of the trees by store: {syncs:?}",
        now - STAGES.began
    );
}

/// The CA the servers of a test prove their identities under; server `n`
/// is node `n` of every group it hosts.
static PKI: std::sync::LazyLock<TestPki> = std::sync::LazyLock::new(TestPki::new);

/// How a server's replica of a group is opened.
enum Role {
    /// The group forms around it, in the deployment given or a new one.
    Forms(Option<DeploymentId>),
    /// It joins, enrolled so.
    Joins(Enrollment),
}

/// The enrollment of a replica joining a group of `deployment` that server
/// `founder` formed on `port`.
fn enroll(deployment: DeploymentId, founder: u64, port: u16) -> Enrollment {
    Enrollment {
        deployment,
        authorities: vec![PKI.target(founder, format!("127.0.0.1:{port}"))],
    }
}

fn options(group: GroupId, connections: &Arc<PeerConnections>, role: &Role) -> NodeOptions {
    let (enrollment, deployment) = match role {
        Role::Forms(deployment) => (None, *deployment),
        Role::Joins(enrollment) => (Some(enrollment.clone()), None),
    };
    NodeOptions {
        group,
        connections: Some(Arc::clone(connections)),
        enrollment,
        deployment,
        ..NodeOptions::default()
    }
}

/// Server `node_id`'s replica of `group`, opened as `role`. The server's
/// groups share `connections`.
async fn replica(
    node_id: u64,
    group: GroupId,
    port: u16,
    role: Role,
    connections: &Arc<PeerConnections>,
) -> (Replica, RaftGrpcHandler) {
    let (engine, dir) = engine(matches!(role, Role::Joins(_)));
    let (node, handler) = match &role {
        Role::Forms(_) => RaftNode::open_cluster_embedded_with_options(
            node_id,
            Arc::clone(&engine),
            format!("http://127.0.0.1:{port}"),
            options(group, connections, &role),
        )
        .await
        .expect("open the forming member"),
        Role::Joins(_) => RaftNode::open_joining_embedded_with_options(
            node_id,
            Arc::clone(&engine),
            options(group, connections, &role),
        )
        .await
        .expect("open a joining member"),
    };
    stage("open its member of the group");
    (
        Replica {
            node,
            engine,
            _dir: dir,
        },
        handler,
    )
}

/// Serve `handler`, and every group it hosts, on `port`, admitting nodes of
/// `connections`' trust only.
fn serve(
    handler: RaftGrpcHandler,
    port: u16,
    connections: &Arc<PeerConnections>,
) -> tokio::task::JoinHandle<()> {
    serve_counting(handler, port, connections, Arc::default())
}

/// [`serve`], recording in `peers` the address of every connection a call
/// arrived on.
fn serve_counting(
    handler: RaftGrpcHandler,
    port: u16,
    connections: &Arc<PeerConnections>,
    peers: Arc<parking_lot::Mutex<std::collections::BTreeSet<std::net::SocketAddr>>>,
) -> tokio::task::JoinHandle<()> {
    let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().expect("addr");
    let context = Arc::clone(connections.context());
    let handshake_timeout = connections.timeouts().handshake;
    let keepalive = connections.timeouts().keepalive;
    tokio::spawn(async move {
        let listener = tokio::net::TcpListener::bind(addr).await.expect("bind");
        let incoming = coordinode_wire::peer::incoming(
            listener,
            Some(&context),
            coordinode_wire::peer::Accept {
                clients: None,
                handshake_timeout,
                keepalive,
            },
        )
        .expect("listener");
        let record = move |request: tonic::Request<()>| {
            if let Some(remote) = request
                .extensions()
                .get::<coordinode_wire::peer::PeerConnectInfo>()
                .and_then(|info| info.remote)
            {
                peers.lock().insert(remote);
            }
            Ok(request)
        };
        tonic::transport::Server::builder()
            .add_service(handler.handshake_service())
            .add_service(RaftServiceServer::with_interceptor(handler, record))
            .serve_with_incoming(incoming)
            .await
            .expect("serve");
    })
}

async fn await_leadership(node: &RaftNode) {
    for _ in 0..150 {
        if node.is_leader().await {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("node {} never became leader", node.node_id());
}

async fn await_value(engine: &StorageEngine, key: &[u8], expected: &[u8]) -> bool {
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

fn put(key: &[u8], value: &[u8]) -> RaftProposal {
    RaftProposal {
        id: ProposalIdGenerator::with_base(1u64 << 48).next(),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: key.to_vec(),
            value: value.to_vec(),
        }],
        commit_ts: Timestamp::from_raw(100),
        start_ts: Timestamp::from_raw(99),
        bypass_rate_limiter: false,
    }
}

/// Make `forming` lead its group with the other two servers as voters.
async fn form_group(forming: &RaftNode, others: [(u64, u16); 2]) {
    await_leadership(forming).await;
    for (id, port) in others {
        forming
            .add_node(id, format!("http://127.0.0.1:{port}"), PKI.identity(id))
            .await
            .expect("add a member");
    }
    let mut voters = vec![forming.node_id()];
    voters.extend(others.iter().map(|(id, _)| *id));
    forming
        .change_membership(voters)
        .await
        .expect("make the members voters");
}

/// Two groups whose members sit on the same three servers, one port each,
/// replicate independently: each group elects its own leader on a
/// different server, every write reaches the three replicas of its own
/// group, and none of the other's. Before messages named their group, a
/// server could serve one group only, and a second group's messages would
/// have gone to the first group's replica.
#[tokio::test(flavor = "multi_thread")]
async fn two_groups_on_the_same_three_servers_replicate_independently() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let a = GroupId::FORMING;
        let b = GroupId(1);
        let ports = [alloc_port(), alloc_port(), alloc_port()];

        // Group a forms on server 1, group b on server 2, both in the
        // deployment group a identifies.
        let mut a_replicas: Vec<Replica> = Vec::new();
        let mut b_replicas = Vec::new();
        let mut servers = Vec::new();
        for (i, port) in ports.iter().copied().enumerate() {
            let id = i as u64 + 1;
            let connections = PKI.connections(id);
            let a_role = match a_replicas.first() {
                None => Role::Forms(None),
                Some(founder) => Role::Joins(enroll(
                    founder.node.deployment().expect("a deployment"),
                    1,
                    ports[0],
                )),
            };
            let (ra, ha) = replica(id, a, port, a_role, &connections).await;
            let deployment = ra.node.deployment().expect("a deployment");
            let b_role = if id == 2 {
                Role::Forms(Some(deployment))
            } else {
                Role::Joins(enroll(deployment, 2, ports[1]))
            };
            let (rb, hb) = replica(id, b, port, b_role, &connections).await;
            ha.host(&hb).expect("host both groups on one server");
            assert_eq!(ha.hosted().groups(), vec![a, b]);
            servers.push(serve(ha, port, &connections));
            a_replicas.push(ra);
            b_replicas.push(rb);
        }

        form_group(&a_replicas[0].node, [(2, ports[1]), (3, ports[2])]).await;
        form_group(&b_replicas[1].node, [(1, ports[0]), (3, ports[2])]).await;

        a_replicas[0]
            .node
            .pipeline()
            .propose_and_wait(&put(b"node:1:in-a", b"a"))
            .expect("write to group a");
        b_replicas[1]
            .node
            .pipeline()
            .propose_and_wait(&put(b"node:1:in-b", b"b"))
            .expect("write to group b");

        for r in &a_replicas {
            assert!(
                await_value(&r.engine, b"node:1:in-a", b"a").await,
                "group a's write missing on its member {}",
                r.node.node_id()
            );
        }
        for r in &b_replicas {
            assert!(
                await_value(&r.engine, b"node:1:in-b", b"b").await,
                "group b's write missing on its member {}",
                r.node.node_id()
            );
        }
        for r in &a_replicas {
            assert_eq!(
                r.engine.get(Partition::Node, b"node:1:in-b").expect("read"),
                None,
                "group b's write reached a replica of group a"
            );
        }
        for r in &b_replicas {
            assert_eq!(
                r.engine.get(Partition::Node, b"node:1:in-a").expect("read"),
                None,
                "group a's write reached a replica of group b"
            );
        }

        assert!(a_replicas[0].node.is_leader().await);
        assert!(b_replicas[1].node.is_leader().await);

        for r in a_replicas.iter().chain(b_replicas.iter()) {
            r.node.shutdown().await.expect("shutdown");
        }
        for s in servers {
            s.abort();
        }
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: two_groups_on_the_same_three_servers_replicate_independently"
    );
}

/// Two groups led from the same server reach each follower server over one
/// connection: every group, and every client openraft makes for a peer,
/// shares the server's connection to that peer. Before, each group, and each
/// replication restart within one, opened a connection of its own.
#[tokio::test(flavor = "multi_thread")]
async fn groups_led_from_one_server_share_its_connection_to_each_peer() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let a = GroupId::FORMING;
        let b = GroupId(1);
        let ports = [alloc_port(), alloc_port(), alloc_port()];

        let mut replicas: Vec<(Replica, Replica)> = Vec::new();
        let mut servers = Vec::new();
        let mut accepted = Vec::new();
        let mut pools = Vec::new();
        for (i, port) in ports.iter().copied().enumerate() {
            let id = i as u64 + 1;
            let connections = PKI.connections(id);
            // Both groups form on server 1, so it leads both.
            let (a_role, b_role) = match replicas.first() {
                None => (Role::Forms(None), None),
                Some((founder, _)) => {
                    let deployment = founder.node.deployment().expect("a deployment");
                    (
                        Role::Joins(enroll(deployment, 1, ports[0])),
                        Some(Role::Joins(enroll(deployment, 1, ports[0]))),
                    )
                }
            };
            let (ra, ha) = replica(id, a, port, a_role, &connections).await;
            let b_role =
                b_role.unwrap_or_else(|| Role::Forms(Some(ra.node.deployment().expect("ours"))));
            let (rb, hb) = replica(id, b, port, b_role, &connections).await;
            ha.host(&hb).expect("host both groups on one server");
            let count = Arc::default();
            servers.push(serve_counting(ha, port, &connections, Arc::clone(&count)));
            accepted.push(count);
            pools.push(connections);
            replicas.push((ra, rb));
        }

        let peers = [(2, ports[1]), (3, ports[2])];
        form_group(&replicas[0].0.node, peers).await;
        form_group(&replicas[0].1.node, peers).await;
        for (group, leader) in [(a, &replicas[0].0), (b, &replicas[0].1)] {
            let key = format!("node:1:{}", group.raw());
            leader
                .node
                .pipeline()
                .propose_and_wait(&put(key.as_bytes(), b"v"))
                .expect("write");
        }
        for (ra, rb) in &replicas {
            assert!(await_value(&ra.engine, b"node:1:0", b"v").await);
            assert!(await_value(&rb.engine, b"node:1:1", b"v").await);
        }

        // Server 1 dialled each peer once for both groups.
        assert_eq!(pools[0].len(), 2, "one connection per peer of server 1");
        assert!(replicas[0].0.node.is_leader().await);
        assert!(replicas[0].1.node.is_leader().await);
        for (server, peers) in accepted.iter().enumerate().skip(1) {
            let peers: &parking_lot::Mutex<std::collections::BTreeSet<std::net::SocketAddr>> =
                peers;
            assert_eq!(
                peers.lock().len(),
                1,
                "server {} was called over more than the one connection from its leader",
                server + 1
            );
        }

        for (ra, rb) in &replicas {
            ra.node.shutdown().await.expect("shutdown");
            rb.node.shutdown().await.expect("shutdown");
        }
        for s in servers {
            s.abort();
        }
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: groups_led_from_one_server_share_its_connection_to_each_peer"
    );
}

fn vote_request() -> Vec<u8> {
    let request = openraft::raft::VoteRequest::<TypeConfig>::new(
        openraft::type_config::alias::VoteOf::<TypeConfig>::new(1, 9),
        None,
    );
    rmp_serde::to_vec(&request).expect("encode")
}

/// One server hosting the forming group only, and its member.
async fn one_group_server() -> (Replica, u16, tokio::task::JoinHandle<()>) {
    let port = alloc_port();
    let connections = PKI.connections(1);
    let (r, handler) = replica(1, GroupId::FORMING, port, Role::Forms(None), &connections).await;
    let server = serve(handler, port, &connections);
    await_leadership(&r.node).await;
    stage("lead the group");
    (r, port, server)
}

/// Wait until `follower` has applied its leader's entry `target`, by
/// `deadline` at the latest. One that has not tells where it stopped: at the
/// leader, on the way, or in the install.
async fn applied_through(leader: &Replica, follower: &mut Replica, target: u64, deadline: Instant) {
    let left = deadline.saturating_duration_since(Instant::now());
    let Err(applied) = follower.node.wait_for_applied(target, left).await else {
        return;
    };
    let received: Vec<_> =
        match std::fs::read_dir(coordinode_raft::snapshot::snapshot_dir(&follower.engine)) {
            Ok(entries) => entries.map(|e| e.map(|e| e.file_name())).collect(),
            Err(e) => vec![Err(e)],
        };
    use openraft::async_runtime::watch::WatchReceiver as _;
    let metrics = |of: &Replica| of.node.raft().metrics().borrow_watched().to_string();
    panic!(
        "the follower applied {applied} of {target} in {left:?}\n\
         at the leader: {:?}\n\
         stores received and not installed: {received:?}\n\
         the follower's catalog arrived: {}\n\
         the leader: {}\n\
         the follower: {}",
        leader.node.replication_status(),
        follower.engine.is_bound(),
        metrics(leader),
        metrics(follower),
    );
}

/// A client of the server on `port` proving the identity of its only
/// member, so admission lets its calls through to what each test checks.
fn client(port: u16) -> RaftServiceClient<tonic::transport::Channel> {
    client_of(1, port)
}

/// Node 1's client of node `server` on `port`.
fn client_of(server: u64, port: u16) -> RaftServiceClient<tonic::transport::Channel> {
    let channel = PKI
        .connections(1)
        .channel(&PKI.target(server, format!("127.0.0.1:{port}")))
        .expect("channel");
    RaftServiceClient::new(channel)
}

/// The answer to an append its receiver took, as it is on the wire. Any other
/// answer does not decode, and the error names it.
#[derive(Debug, PartialEq, serde::Deserialize)]
enum Taken {
    /// The last log id of the request, none for a heartbeat without one.
    Accepted(Option<openraft::type_config::alias::LogIdOf<TypeConfig>>),
}

/// Name the deployment of `node` in a call, as its members do.
fn stamp<T>(request: &mut tonic::Request<T>, node: &RaftNode) {
    let deployment = node.deployment().expect("a deployment");
    request.metadata_mut().insert_bin(
        coordinode_raft::cluster::DEPLOYMENT_METADATA_KEY,
        tonic::metadata::MetadataValue::from_bytes(
            &coordinode_raft::cluster::layout_and_deployment(deployment),
        ),
    );
}

/// A request for a group the server hosts no replica of is refused with
/// NOT_FOUND carrying `ErrorInfo` (reason, domain, the group), so the
/// sender can tell a missing replica from a failed one.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_for_a_group_not_hosted_is_refused_by_name() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (r, port, server) = one_group_server().await;

        let status = client(port)
            .vote(RaftPayload {
                data: vote_request(),
                group: 7,
            })
            .await
            .expect_err("a vote for a group not hosted is refused");
        assert_eq!(status.code(), tonic::Code::NotFound, "{status:?}");
        let info = status
            .get_details_error_info()
            .expect("the refusal carries ErrorInfo");
        assert_eq!(info.reason, GROUP_NOT_HOSTED);
        assert_eq!(info.domain, coordinode_core::ERROR_DOMAIN);
        assert_eq!(info.metadata.get("group").map(String::as_str), Some("7"));

        r.node.shutdown().await.expect("shutdown");
        server.abort();
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_request_for_a_group_not_hosted_is_refused_by_name"
    );
}

/// A request whose message names the hosted group but whose version record
/// speaks for another is refused before its payload is read: the two
/// parts of one call must name the same group.
#[tokio::test(flavor = "multi_thread")]
async fn a_record_of_another_group_than_its_message_is_refused() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (r, port, server) = one_group_server().await;

        let mut record = r.node.version().local_handshake();
        record.group_id = GroupId(5);
        let mut request = tonic::Request::new(RaftPayload {
            data: vote_request(),
            group: GroupId::FORMING.raw(),
        });
        write_handshake(request.metadata_mut(), &record);
        stamp(&mut request, &r.node);

        let status = client(port)
            .vote(request)
            .await
            .expect_err("a call whose record names another group is refused");
        assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status:?}");
        assert!(status.message().contains("group 5"), "{status:?}");

        r.node.shutdown().await.expect("shutdown");
        server.abort();
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_record_of_another_group_than_its_message_is_refused"
    );
}

/// An append stream is routed by its version record; a message in it that
/// names another group ends the stream with INVALID_ARGUMENT instead of
/// reaching the replica the stream was routed to.
#[tokio::test(flavor = "multi_thread")]
async fn a_stream_message_of_another_group_ends_the_stream() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (r, port, server) = one_group_server().await;

        let record = r.node.version().local_handshake();
        let append = openraft::raft::AppendEntriesRequest::<TypeConfig> {
            vote: openraft::type_config::alias::VoteOf::<TypeConfig>::new(1, 1),
            prev_log_id: None,
            entries: Vec::new(),
            leader_commit: None,
        };
        let mut request = tonic::Request::new(futures_util::stream::iter([RaftPayload {
            data: rmp_serde::to_vec(&append).expect("encode"),
            group: 3,
        }]));
        write_handshake(request.metadata_mut(), &record);
        stamp(&mut request, &r.node);

        let mut replies = client(port)
            .stream_append(request)
            .await
            .expect("the stream opens: it is routed by its record")
            .into_inner();
        let mut last = None;
        while let Some(reply) = replies.next().await {
            last = Some(reply);
            if matches!(last, Some(Err(_))) {
                break;
            }
        }
        assert!(
            matches!(&last, Some(Err(status)) if status.code() == tonic::Code::InvalidArgument),
            "a message of another group must end the stream, got {last:?}"
        );
        stage("the stream");

        r.node.shutdown().await.expect("shutdown");
        stage("shut the node down");
        server.abort();
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_stream_message_of_another_group_ends_the_stream"
    );
}

/// A request in an append stream that does not decode ends the stream with
/// INVALID_ARGUMENT before it reaches the consensus: it is refused, never
/// skipped while the stream goes on as if the leader had not sent it. The
/// heartbeat before it is still answered.
///
/// The stream goes to a follower under the vote its leader leads by: a
/// heartbeat the consensus refuses ends the stream itself, and whatever
/// follows it need not be read.
#[tokio::test(flavor = "multi_thread")]
async fn an_undecodable_stream_message_ends_the_stream() {
    // Before the test's own end, so a follower that is behind says why.
    let deadline = Instant::now() + TEST_TIMEOUT - Duration::from_secs(5);
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let (leader, leader_port, leader_server) = one_group_server().await;
        let port = alloc_port();
        let connections = PKI.connections(2);
        let deployment = leader.node.deployment().expect("a deployment");
        let (mut follower, handler) = replica(
            2,
            GroupId::FORMING,
            port,
            Role::Joins(enroll(deployment, 1, leader_port)),
            &connections,
        )
        .await;
        let follower_server = serve(handler, port, &connections);
        leader
            .node
            .add_node(2, format!("http://127.0.0.1:{port}"), PKI.identity(2))
            .await
            .expect("add the follower");
        stage("add the follower");
        // Committed by the leader alone, the only voter: the follower takes
        // it on its own time.
        let target = leader
            .node
            .pipeline()
            .propose_and_wait(&put(b"node:1:0", b"v"))
            .expect("write")
            .applied_index
            .expect("a replicated write has an index");
        stage("write");
        applied_through(&leader, &mut follower, target, deadline).await;
        stage("the follower takes its leader's entries");
        let held = follower.engine.get(Partition::Node, b"node:1:0");
        let held = held.expect("read what the follower applied");
        assert_eq!(held.as_deref(), Some(b"v".as_slice()));

        let record = leader.node.version().local_handshake();
        let heartbeat = openraft::raft::AppendEntriesRequest::<TypeConfig> {
            vote: openraft::type_config::alias::VoteOf::<TypeConfig>::new_committed(
                leader.node.current_term(),
                leader.node.node_id(),
            ),
            prev_log_id: None,
            entries: Vec::new(),
            leader_commit: None,
        };
        let group = GroupId::FORMING.raw();
        let mut request = tonic::Request::new(futures_util::stream::iter([
            RaftPayload {
                data: rmp_serde::to_vec(&heartbeat).expect("encode"),
                group,
            },
            RaftPayload {
                data: vec![0xc1, 0xff, 0x00],
                group,
            },
        ]));
        write_handshake(request.metadata_mut(), &record);
        stamp(&mut request, &leader.node);

        let mut replies = client_of(2, port)
            .stream_append(request)
            .await
            .expect("the stream opens")
            .into_inner();
        let answer = replies
            .next()
            .await
            .expect("the heartbeat is answered")
            .expect("the heartbeat is not refused");
        assert_eq!(answer.group, group);
        assert_eq!(
            rmp_serde::from_slice::<Taken>(&answer.data).expect("the follower takes the heartbeat"),
            Taken::Accepted(None)
        );
        let refusal = replies
            .next()
            .await
            .expect("the undecodable request is answered")
            .expect_err("an undecodable request is refused");
        assert_eq!(refusal.code(), tonic::Code::InvalidArgument, "{refusal:?}");
        assert!(
            refusal.message().starts_with("decode an append request: "),
            "{refusal:?}"
        );
        assert!(
            replies.next().await.is_none(),
            "the refusal ends the stream"
        );
        stage("the stream");

        leader.node.shutdown().await.expect("shutdown");
        stage("shut the leader down");
        follower.node.shutdown().await.expect("shutdown");
        stage("shut the follower down");
        leader_server.abort();
        follower_server.abort();
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: an_undecodable_stream_message_ends_the_stream"
    );
}

/// A server cannot host two replicas of one group: adding one for a group
/// already hosted is refused and leaves the hosted set as it was.
#[tokio::test(flavor = "multi_thread")]
async fn a_second_replica_of_a_hosted_group_is_refused() {
    let result = tokio::time::timeout(TEST_TIMEOUT, async {
        let port = alloc_port();
        let connections = PKI.connections(1);
        let (first, handler) =
            replica(1, GroupId::FORMING, port, Role::Forms(None), &connections).await;
        let (second, other) = replica(
            1,
            GroupId::FORMING,
            alloc_port(),
            Role::Forms(None),
            &connections,
        )
        .await;

        assert_eq!(
            handler.host(&other),
            Err(HostError::AlreadyHosted(GroupId::FORMING))
        );
        assert_eq!(handler.hosted().groups(), vec![GroupId::FORMING]);

        first.node.shutdown().await.expect("shutdown");
        second.node.shutdown().await.expect("shutdown");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT: a_second_replica_of_a_hosted_group_is_refused"
    );
}
