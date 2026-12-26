//! Write throughput of one replicated group of three, measured the way the
//! same load is measured against MongoDB: one group of three members behind
//! the node clients talk to, clients over the network, writes acknowledged by
//! a majority with the journal.
//!
//! Each node serves its Raft and Cypher gRPC on one port, as a deployed node
//! does; the clients connect to the leader. Modes:
//!   insert  one node with an indexed `email` per statement
//!   txn     three such nodes in one statement (one transaction)
//!   mix     after each client creates its own nodes, one statement at a
//!           time chosen evenly among insert, update, delete and read, each
//!           finding its node by the indexed `email`
//! Printed: statements per second, latency distribution, and the bytes the
//! leader's Raft log grew by per statement.
//!
//! A fourth mode, `answers`, compares what a caller gets from the concerns
//! answered before a majority holds the write: `w:0` and `w:1` journaled, and
//! `w:1` in memory, the price of the answer without the sync. Each runs the
//! same number of operations with one client and with sixteen, two ways:
//!   event    one node created over gRPC with that concern: what a client of
//!            the service sees
//!   counter  one increment of a shared counter that reads nothing, committed
//!            on the leader through the pipeline its database uses: a cost
//!            inside the member, not a client's
//! Clients are connected before they start, and start together. Printed per
//! run: the latency to the answer, answers per second from the first client's
//! start to the last one's end, refusals, how many commits were in flight once
//! the clients were joined, how long after the last client's end the leader
//! took to apply them, and applied operations per second over both. Then,
//! outside the time measured, how many answered operations each member lacks
//! once it applied a write a majority acknowledged after them. The order the
//! concerns run in turns every round.
//! Last, apart from those figures, each concern is answered once with every
//! log sync held back until the measured record is synced. Printed is what
//! that proves of the order of the two, and no more: an answer sooner than
//! the time the sync was held back came before it, for `w:0` with the
//! leader's own report of the sync still to come; of a later answer nothing
//! is said.
//!
//! Run: cargo bench -p coordinode-server --bench replicated_writes -- \
//!        [insert|txn|mix] [threads] [seconds] [resolved|derived] [full|fsync|open_datasync]
//!      cargo bench -p coordinode-server --bench replicated_writes -- \
//!        answers [operations with one client] [rounds]

#![allow(clippy::expect_used, clippy::print_stdout, clippy::unwrap_used)]

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use coordinode_core::graph::types::Value;
use coordinode_core::txn::proposal::{
    ProposalIdGenerator, ProposalPipeline, fresh_proposal_id_base,
};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::{Journal, WriteAck, WriteConcern};
use coordinode_embed::Database;
use coordinode_raft::cluster::RaftNode;
use coordinode_raft::proto::replication::raft_service_server::RaftServiceServer;
use coordinode_raft::storage::LogReach;
use coordinode_server::proto::common::{PropertyValue, property_value};
use coordinode_server::proto::{query, replication};
use coordinode_server::services::cypher::CypherServiceImpl;
use coordinode_storage::engine::config::{
    Durability, EndpointConfig, Media, StorageConfig, SyncMethod, Tier,
};
use coordinode_storage::engine::core::{Deployment, StorageEngine};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::pending::ViewScope;
use coordinode_storage::engine::transaction::{
    CommitContext, CommitError, CommitOutcome, Transaction,
};
use coordinode_test_fixtures::client::named;
use coordinode_test_fixtures::{TestPki, alloc_port, serve_member_listener, serve_peers_until};
use parking_lot::RwLock;

/// The CA the nodes are issued their identities by.
static PKI: std::sync::LazyLock<TestPki> = std::sync::LazyLock::new(TestPki::new);

struct Node {
    db: Arc<RwLock<Database>>,
    raft: Arc<RaftNode>,
    engine: Arc<StorageEngine>,
    oracle: Arc<TimestampOracle>,
    /// The one pipeline of this member's database.
    pipeline: Arc<dyn ProposalPipeline>,
    dir: tempfile::TempDir,
}

/// Open node `node_id` on `port`: founding a group, or joining the one of
/// the founder given with its port, which adds it as a learner; a joiner
/// serves its peers until its namespace has arrived, and its database from
/// then on.
async fn open_node(
    node_id: u64,
    port: u16,
    founder: Option<(&Node, u16)>,
    sync: SyncMethod,
) -> Node {
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::new());
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.oplog_sync_method = sync;
    let deployment = Deployment::open_with_oracle(&config, oracle.clone()).expect("open");
    // A founder starts the store's namespace; a joiner receives its group's.
    let engine = Arc::new(match founder {
        None => deployment.single_store().expect("the store's namespace"),
        Some(_) => deployment.member_engine(),
    });
    let connections = PKI.connections(node_id);
    let (raft, raft_handler) = match founder {
        None => RaftNode::open_cluster_embedded(
            node_id,
            Arc::clone(&engine),
            format!("127.0.0.1:{port}"),
            connections,
        )
        .await
        .expect("leader"),
        Some((founder, founder_port)) => {
            let enrollment = founder
                .raft
                .enrollment(format!("127.0.0.1:{founder_port}"))
                .expect("the founder's deployment");
            RaftNode::open_joining_embedded(node_id, Arc::clone(&engine), connections, enrollment)
                .await
                .expect("joining")
        }
    };
    let raft = Arc::new(raft);
    let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().expect("addr");
    let context = Arc::clone(raft.connections().expect("peers").context());
    let listener = match founder {
        None => tokio::net::TcpListener::bind(addr).await.expect("bind"),
        Some((founder, _)) => {
            serve_peers_until(
                addr,
                &context,
                tonic::service::Routes::new(RaftServiceServer::new(raft_handler.clone())),
                async {
                    // A membership change needs a leader to take it.
                    while !founder.raft.is_leader().await {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                    founder
                        .raft
                        .add_node(node_id, format!("127.0.0.1:{port}"), PKI.identity(node_id))
                        .await
                        .expect("add the joiner");
                    let mut applied = raft.subscribe_applied();
                    while !engine.try_bind().expect("the joiner's catalog") {
                        applied.changed().await.expect("the joiner's consensus");
                    }
                },
            )
            .await
            .0
        }
    };
    // The node's own pipeline, as a deployed member's database has it: one
    // that does not see the leader's append serves `w:1` as a majority.
    let pipeline: Arc<dyn ProposalPipeline> = Arc::new(raft.pipeline());
    let db = Arc::new(RwLock::new(
        Database::from_engine(
            dir.path(),
            Arc::clone(&engine),
            Arc::clone(&oracle),
            Arc::clone(&pipeline),
        )
        .expect("database"),
    ));
    let cypher = CypherServiceImpl::new(Arc::clone(&db)).with_raft_node(Arc::clone(&raft));
    serve_member_listener(
        listener,
        &context,
        tonic::service::Routes::new(RaftServiceServer::new(raft_handler)).add_service(
            query::cypher_service_server::CypherServiceServer::new(cypher),
        ),
    );
    Node {
        db,
        raft,
        engine,
        oracle,
        pipeline,
        dir,
    }
}

/// A group of three voters, its leader first, and the port that serves it.
async fn open_group(sync: SyncMethod) -> ([Node; 3], u16) {
    let ports = [alloc_port(), alloc_port(), alloc_port()];
    let n1 = open_node(1, ports[0], None, sync).await;
    let n2 = open_node(2, ports[1], Some((&n1, ports[0])), sync).await;
    let n3 = open_node(3, ports[2], Some((&n1, ports[0])), sync).await;
    n1.raft
        .change_membership(vec![1, 2, 3])
        .await
        .expect("membership");
    ([n1, n2, n3], ports[0])
}

/// Bytes of the Raft log segments under `data_dir`.
fn log_bytes(data_dir: &Path) -> u64 {
    fn walk(dir: &Path) -> u64 {
        std::fs::read_dir(dir).map_or(0, |entries| {
            entries
                .filter_map(Result::ok)
                .map(|e| {
                    let path = e.path();
                    if path.is_dir() {
                        walk(&path)
                    } else {
                        e.metadata().map_or(0, |m| m.len())
                    }
                })
                .sum()
        })
    }
    walk(&data_dir.join("oplog"))
}

fn text(s: String) -> PropertyValue {
    PropertyValue {
        value: Some(property_value::Value::StringValue(s)),
    }
}

fn float(f: f64) -> PropertyValue {
    PropertyValue {
        value: Some(property_value::Value::FloatValue(f)),
    }
}

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    if sorted.is_empty() {
        return Duration::ZERO;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// One client: statements against the leader until `deadline`.
async fn client(port: u16, txn: bool, worker: u64, deadline: Instant) -> (Vec<Duration>, usize) {
    let mut client = query::cypher_service_client::CypherServiceClient::connect(format!(
        "http://127.0.0.1:{port}"
    ))
    .await
    .expect("connect");
    let rows = if txn { 3 } else { 1 };
    let query = if txn {
        "CREATE (:User {email: $e0, r: $r0}), (:User {email: $e1, r: $r1}), \
         (:User {email: $e2, r: $r2})"
    } else {
        "CREATE (:User {email: $e0, r: $r0})"
    };
    let (mut samples, mut errors, mut n) = (Vec::new(), 0usize, 0u64);
    while Instant::now() < deadline {
        let mut parameters = HashMap::new();
        for i in 0..rows {
            let key = (worker << 40) | n;
            n += 1;
            parameters.insert(format!("e{i}"), text(format!("user-{key}@example.com")));
            parameters.insert(format!("r{i}"), float((key % 1000) as f64 / 1000.0));
        }
        let t = Instant::now();
        let result = client
            .execute_cypher(named(query::ExecuteCypherRequest {
                query: query.to_string(),
                parameters,
                ..Default::default()
            }))
            .await;
        match result {
            Ok(_) => samples.push(t.elapsed()),
            Err(e) => {
                errors += 1;
                if errors <= 3 {
                    println!("worker {worker}: {e}");
                }
            }
        }
    }
    (samples, errors)
}

/// Nodes each mix client creates before its measured window opens.
const PRELOAD: u64 = 200;

/// The kinds of statement the mix runs, in an even share.
const KINDS: [&str; 4] = ["insert", "update", "delete", "read"];

/// One mix client: its own nodes first, then `seconds` of statements of the
/// kinds in [`KINDS`], each over a node it holds. Latencies by kind.
async fn mix_client(port: u16, worker: u64, seconds: u64) -> ([Vec<Duration>; 4], usize) {
    let mut client = query::cypher_service_client::CypherServiceClient::connect(format!(
        "http://127.0.0.1:{port}"
    ))
    .await
    .expect("connect");
    let mut n = 0u64;
    // xorshift: the share of each kind only needs to be even, not secret.
    let mut state = worker | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut live: Vec<String> = Vec::new();
    let new_email = |n: &mut u64| {
        let key = (worker << 40) | *n;
        *n += 1;
        format!("user-{key}@example.com")
    };
    let call = async |client: &mut query::cypher_service_client::CypherServiceClient<
        tonic::transport::Channel,
    >,
                      query: &str,
                      email: String,
                      r: f64| {
        let mut parameters = HashMap::new();
        parameters.insert("e".to_string(), text(email));
        parameters.insert("r".to_string(), float(r));
        client
            .execute_cypher(named(query::ExecuteCypherRequest {
                query: query.to_string(),
                parameters,
                ..Default::default()
            }))
            .await
    };
    const CREATE: &str = "CREATE (:User {email: $e, r: $r})";
    for _ in 0..PRELOAD {
        let email = new_email(&mut n);
        call(&mut client, CREATE, email.clone(), 0.5)
            .await
            .expect("preload");
        live.push(email);
    }

    let deadline = Instant::now() + Duration::from_secs(seconds);
    let mut samples: [Vec<Duration>; 4] = Default::default();
    let mut errors = 0usize;
    while Instant::now() < deadline {
        let kind = if live.is_empty() {
            0
        } else {
            (next() % 4) as usize
        };
        let r = (next() % 1000) as f64 / 1000.0;
        let (query, email) = match kind {
            0 => (CREATE, new_email(&mut n)),
            1 => (
                "MATCH (u:User {email: $e}) SET u.r = $r",
                live[(next() as usize) % live.len()].clone(),
            ),
            2 => {
                let i = (next() as usize) % live.len();
                (
                    "MATCH (u:User {email: $e}) DETACH DELETE u",
                    live.swap_remove(i),
                )
            }
            _ => (
                "MATCH (u:User {email: $e}) RETURN u.r",
                live[(next() as usize) % live.len()].clone(),
            ),
        };
        let t = Instant::now();
        match call(&mut client, query, email.clone(), r).await {
            Ok(_) => {
                samples[kind].push(t.elapsed());
                if kind == 0 {
                    live.push(email);
                }
            }
            Err(e) => {
                errors += 1;
                if errors <= 3 {
                    println!("worker {worker}: {e}");
                }
            }
        }
    }
    (samples, errors)
}

/// The mix with `threads` clients for `seconds`, one line per kind and a
/// total.
async fn run_mix(port: u16, (round, threads, seconds): (u64, u64, u64), label: &str) {
    let tasks: Vec<_> = (0..threads)
        .map(|w| tokio::spawn(mix_client(port, (round << 8) | w, seconds)))
        .collect();
    let mut by_kind: [Vec<Duration>; 4] = Default::default();
    let mut errors = 0;
    for t in tasks {
        let (s, e) = t.await.expect("client");
        for (all, mine) in by_kind.iter_mut().zip(s) {
            all.extend(mine);
        }
        errors += e;
    }
    let mut total = 0;
    for (kind, samples) in KINDS.iter().zip(by_kind.iter_mut()) {
        samples.sort_unstable();
        total += samples.len();
        println!(
            "{label} {kind:<7} ops={:>6} tps={:>6.0}  p50={:>8.2?} p99={:>8.2?} p999={:>8.2?}",
            samples.len(),
            samples.len() as f64 / seconds as f64,
            percentile(samples, 0.50),
            percentile(samples, 0.99),
            percentile(samples, 0.999),
        );
    }
    println!(
        "{label} total   ops={total:>6} errors={errors} tps={:>6.0}",
        total as f64 / seconds as f64
    );
}

/// Run `round` (distinct per run, so no two runs write the same key).
async fn run(
    leader: &Node,
    port: u16,
    txn: bool,
    (round, threads, seconds): (u64, u64, u64),
    label: &str,
) {
    let before = log_bytes(leader.dir.path());
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let started = Instant::now();
    let tasks: Vec<_> = (0..threads)
        .map(|w| tokio::spawn(client(port, txn, (round << 8) | w, deadline)))
        .collect();
    let mut samples = Vec::new();
    let mut errors = 0;
    for t in tasks {
        let (s, e) = t.await.expect("client");
        samples.extend(s);
        errors += e;
    }
    let wall = started.elapsed();
    let grown = log_bytes(leader.dir.path()) - before;
    samples.sort_unstable();
    let ops = samples.len();
    let total: Duration = samples.iter().sum();
    println!(
        "{label:<22} ops={ops:>6} errors={errors} tps={:>6.0} rows/s={:>6.0}  mean={:>8.2?} p50={:>8.2?} p99={:>8.2?} p999={:>8.2?} max={:>8.2?}  log bytes/op={:>6.1}",
        ops as f64 / wall.as_secs_f64(),
        ops as f64 * if txn { 3.0 } else { 1.0 } / wall.as_secs_f64(),
        total.checked_div(ops.max(1) as u32).unwrap_or_default(),
        percentile(&samples, 0.50),
        percentile(&samples, 0.99),
        percentile(&samples, 0.999),
        samples.last().copied().unwrap_or_default(),
        grown as f64 / ops.max(1) as f64,
    );
}

/// The concerns `answers` compares.
fn compared() -> [(&'static str, WriteConcern); 3] {
    [
        ("w:0 journal", WriteConcern::w0()),
        ("w:1 journal", WriteConcern::w1()),
        ("w:1 memory", WriteConcern::memory()),
    ]
}

/// What one operation of `answers` is, and how it reaches the leader.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Operation {
    /// A node created over gRPC.
    Event,
    /// A counter increment committed on the member.
    Counter,
}

/// What the clients of one run were answered.
struct Answers {
    latencies: Vec<Duration>,
    conflicts: usize,
    errors: usize,
    /// When the first client began its operations.
    began: Instant,
    /// When the last client ended them.
    ended: Instant,
}

impl Answers {
    /// Of a client beginning its operations now.
    fn beginning() -> Self {
        let now = Instant::now();
        Self {
            latencies: Vec::new(),
            conflicts: 0,
            errors: 0,
            began: now,
            ended: now,
        }
    }

    /// The client ended its operations now.
    fn ending(mut self) -> Self {
        self.ended = Instant::now();
        self
    }

    fn refused(&mut self, conflict: bool, why: &dyn std::fmt::Display) {
        if conflict {
            self.conflicts += 1;
        } else {
            self.errors += 1;
        }
        if self.conflicts + self.errors == 1 {
            println!("first refusal: {why}");
        }
    }

    fn add(&mut self, other: Self) {
        self.latencies.extend(other.latencies);
        self.conflicts += other.conflicts;
        self.errors += other.errors;
        self.began = self.began.min(other.began);
        self.ended = self.ended.max(other.ended);
    }
}

/// `concern` as a request states it.
fn on_the_wire(concern: WriteConcern) -> replication::WriteConcern {
    use replication::write_concern::W;
    replication::WriteConcern {
        w: Some(match concern.w {
            WriteAck::Acks(acks) => W::Acks(acks),
            // The declaring write of a run waits for a majority.
            WriteAck::Majority => W::Mode(replication::WriteConcernMode::Majority as i32),
        }),
        journal: match concern.journal {
            Journal::Memory => replication::Journal::Memory,
            Journal::Cache => replication::Journal::Cache,
            Journal::Journal => replication::Journal::Journal,
        } as i32,
        timeout_ms: 0,
    }
}

/// `operations` events labelled for run `id`, created one at a time over one
/// connection, made before `start`.
async fn event_client(
    port: u16,
    concern: WriteConcern,
    id: u64,
    operations: u64,
    start: Arc<tokio::sync::Barrier>,
) -> Answers {
    let mut client = query::cypher_service_client::CypherServiceClient::connect(format!(
        "http://127.0.0.1:{port}"
    ))
    .await
    .expect("connect");
    let query = format!("CREATE (:Event{id} {{kind: $kind}})");
    start.wait().await;
    let mut answers = Answers::beginning();
    for _ in 0..operations {
        let request = named(query::ExecuteCypherRequest {
            query: query.clone(),
            parameters: HashMap::from([("kind".to_string(), text("click".to_string()))]),
            write_concern: Some(on_the_wire(concern)),
            ..Default::default()
        });
        let t = Instant::now();
        match client.execute_cypher(request).await {
            Ok(_) => answers.latencies.push(t.elapsed()),
            Err(status) => answers.refused(status.code() == tonic::Code::Aborted, &status),
        }
    }
    answers.ending()
}

/// The counter run `id` increments.
fn counter_key(id: u64) -> Vec<u8> {
    format!("bench:answers:{id}").into_bytes()
}

/// What the counter clients of one run share: the member's store and clock,
/// and its database's own pipeline.
struct CounterMember {
    engine: Arc<StorageEngine>,
    oracle: Arc<TimestampOracle>,
    pipeline: Arc<dyn ProposalPipeline>,
    ids: ProposalIdGenerator,
}

impl CounterMember {
    /// `node`, its proposals numbered from the one following `id_base`.
    fn of(node: &Node, id_base: u64) -> Self {
        Self {
            engine: Arc::clone(&node.engine),
            oracle: Arc::clone(&node.oracle),
            pipeline: Arc::clone(&node.pipeline),
            ids: ProposalIdGenerator::with_base(id_base),
        }
    }

    /// Add one to the counter `key` in a transaction that reads nothing,
    /// from its opening to its commit's answer.
    fn increment(&self, key: &[u8], concern: WriteConcern) -> Result<CommitOutcome, CommitError> {
        let snapshot = self.engine.snapshot();
        let mut txn = Transaction::new(
            &self.engine,
            Some(&self.oracle),
            Timestamp::from_raw(snapshot),
            Some(snapshot),
        );
        txn.push_counter_delta(key, 1);
        txn.commit(&CommitContext {
            write_concern: &concern,
            pipeline: Some(&*self.pipeline),
            id_gen: Some(&self.ids),
        })
    }
}

/// `operations` increments of the counter of run `id`, one transaction each.
fn counter_client(
    member: &CounterMember,
    concern: WriteConcern,
    id: u64,
    operations: u64,
) -> Answers {
    let key = counter_key(id);
    let mut answers = Answers::beginning();
    for _ in 0..operations {
        let t = Instant::now();
        match member.increment(&key, concern) {
            Ok(_) => answers.latencies.push(t.elapsed()),
            Err(e) => {
                let conflict = matches!(
                    e,
                    CommitError::Conflict(_)
                        | CommitError::RefusedByLog(_)
                        | CommitError::LeadershipChanged { .. }
                );
                answers.refused(conflict, &e);
            }
        }
    }
    answers.ending()
}

/// `clients` clients doing `operations` between them, answered as `concern`
/// says: they start all at once, each ready.
async fn drive(
    leader: &Node,
    port: u16,
    operation: Operation,
    concern: WriteConcern,
    id: u64,
    (clients, operations): (u64, u64),
) -> Answers {
    let each = operations / clients;
    let start = Arc::new(tokio::sync::Barrier::new(clients as usize));
    let tasks: Vec<_> = match operation {
        Operation::Event => (0..clients)
            .map(|_| tokio::spawn(event_client(port, concern, id, each, Arc::clone(&start))))
            .collect(),
        Operation::Counter => {
            let member = Arc::new(CounterMember::of(leader, fresh_proposal_id_base()));
            let runtime = tokio::runtime::Handle::current();
            (0..clients)
                .map(|_| {
                    let (member, start) = (Arc::clone(&member), Arc::clone(&start));
                    let runtime = runtime.clone();
                    tokio::task::spawn_blocking(move || {
                        runtime.block_on(start.wait());
                        counter_client(&member, concern, id, each)
                    })
                })
                .collect()
        }
    };
    let mut all: Option<Answers> = None;
    for task in tasks {
        let answers = task.await.expect("client");
        match &mut all {
            Some(all) => all.add(answers),
            None => all = Some(answers),
        }
    }
    all.expect("a run has a client")
}

/// How long anything here is waited for before the run is given up.
const PATIENCE: Duration = Duration::from_secs(60);

/// Wait until every commit the leader has admitted so far applied there or
/// was given up: one answered early stays registered until then.
async fn drained(leader: &Node) {
    let admitted = leader.oracle.current().as_raw();
    let complete = leader
        .engine
        .pending_commits()
        .complete_at(admitted, ViewScope::Deployment);
    tokio::time::timeout(PATIENCE, complete)
        .await
        .expect("commits still in flight");
}

/// Wait until every member applied a write made now and acknowledged by a
/// majority, and with it every entry before that write in the log.
async fn caught_up(group: &[&Node; 3]) {
    let control = CounterMember::of(group[0], fresh_proposal_id_base());
    let target = tokio::task::block_in_place(|| {
        control.increment(b"bench:answers:control", WriteConcern::majority())
    })
    .expect("the control write")
    .applied_index
    .expect("a majority-acknowledged write has its index");
    for member in group {
        let mut applied = member.raft.subscribe_applied();
        tokio::time::timeout(PATIENCE, applied.wait_for(|index| *index >= target))
            .await
            .expect("a member does not catch up")
            .expect("the member's consensus");
    }
}

/// How many operations of run `id` `member` applied.
fn applied(member: &Node, operation: Operation, id: u64) -> i64 {
    match operation {
        Operation::Event => {
            let rows = tokio::task::block_in_place(|| {
                member
                    .db
                    .write()
                    .execute_cypher(&format!("MATCH (e:Event{id}) RETURN count(e) AS n"))
            })
            .expect("count");
            match rows.first().and_then(|row| row.get("n")) {
                Some(Value::Int(n)) => *n,
                other => unreachable!("a count is an integer, got {other:?}"),
            }
        }
        Operation::Counter => member
            .engine
            .get(Partition::Counter, &counter_key(id))
            .expect("read the counter")
            .map_or(0, |sum| {
                i64::from_le_bytes(sum[..].try_into().expect("an i64"))
            }),
    }
}

/// One run of `answers`, printed as one line unless `label` is `None`.
async fn answers_run(
    group: &[&Node; 3],
    port: u16,
    operation: Operation,
    (name, concern): (&str, WriteConcern),
    id: u64,
    load: (u64, u64),
    label: Option<&str>,
) {
    let leader = group[0];
    // The label and its property are declared by the first statement naming
    // them, which is not what is measured.
    let before = if operation == Operation::Event {
        let majority = WriteConcern::majority();
        let declared = drive(leader, port, operation, majority, id, (1, 1)).await;
        assert_eq!(declared.latencies.len(), 1, "the label is declared");
        1
    } else {
        0
    };
    // Nothing of what came before runs into the time measured.
    caught_up(group).await;

    let mut answers = drive(leader, port, operation, concern, id, load).await;
    // Read once every client was joined, which is after the last answer.
    let unapplied = leader.engine.pending_commits().in_flight();
    drained(leader).await;
    let landed = answers.began.elapsed();
    let answered = answers.ended - answers.began;

    caught_up(group).await;
    let count = answers.latencies.len();
    let answered_ok = i64::try_from(count).expect("a count of samples");
    let on_members = group.map(|member| applied(member, operation, id) - before);
    // Against the answers, not one member against another: what all three
    // lack was lost too. Below zero, a refused operation applied.
    let missing = on_members.map(|on_member| answered_ok - on_member);
    let on_leader = on_members[0];

    let Some(label) = label else { return };
    answers.latencies.sort_unstable();
    println!(
        "{label} {:<7} {name:<11} clients={:>2} answered={count:>5} conflicts={} errors={} \
         p50={:>9.2?} p99={:>9.2?} answers/s={:>7.0} | in flight after the clients joined={unapplied:>4} \
         catch-up={:>9.2?} applied={on_leader:>5} applied/s={:>7.0} missing by member={missing:?}",
        match operation {
            Operation::Event => "event",
            Operation::Counter => "counter",
        },
        load.0,
        answers.conflicts,
        answers.errors,
        percentile(&answers.latencies, 0.50),
        percentile(&answers.latencies, 0.99),
        count as f64 / answered.as_secs_f64(),
        landed - answered,
        on_leader as f64 / landed.as_secs_f64(),
    );
}

/// What is proved of an answer's place against its record's own sync.
enum AgainstSync {
    /// Given while the sync was still to end.
    Before,
    /// Given late enough that neither its time nor the report says.
    NotDetermined,
    /// The leader dropped the report of the sync without making it.
    NoWitness,
}

impl std::fmt::Display for AgainstSync {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Before => "before its record's sync",
            Self::NotDetermined => "its order with its record's sync is not determined",
            Self::NoWitness => "the leader did not report its record's sync",
        })
    }
}

/// One increment answered as `concern` says while every log sync waits
/// `held` first: how long the answer took and what that proves of its order
/// with the record's own sync. The syncs are held back until a witness says
/// that sync is over.
async fn answered_against_sync(
    leader: &Node,
    concern: WriteConcern,
    id: u64,
    held: Duration,
) -> (Duration, AgainstSync) {
    use coordinode_storage::oplog::segment::SYNC_STALL_MS;
    use std::sync::atomic::Ordering;

    let stall = u64::try_from(held.as_millis()).expect("a short stall");
    let base = fresh_proposal_id_base();
    // The leader's report that the first record written from `base` is synced.
    let synced = |base: u64| {
        leader.raft.append_notifier().subscribe(
            ProposalIdGenerator::with_base(base).next(),
            LogReach::Durable,
        )
    };
    let write = |base: u64, concern: WriteConcern| {
        tokio::task::block_in_place(|| {
            CounterMember::of(leader, base).increment(&counter_key(id), concern)
        })
        .expect("the increment is answered");
    };

    // A proposal has one waiter for its append, which `w:1` is itself.
    let mut own = concern.w.is_fire_and_forget().then(|| synced(base));
    SYNC_STALL_MS.store(stall, Ordering::Relaxed);
    let t = Instant::now();
    write(base, concern);
    let took = t.elapsed();
    // The record was written after the syncs were held back, so no sync of it
    // ends sooner than one stall after the write began. A later answer may
    // still have come before it.
    let by_time = if took < held {
        AgainstSync::Before
    } else {
        AgainstSync::NotDetermined
    };
    // A zero timeout still polls once: a report already made is ready. One
    // found ready after the answer may have come on either side of it.
    let report = match &mut own {
        Some(own) => Some(tokio::time::timeout(Duration::ZERO, own).await),
        None => None,
    };
    let (order, reported, own_to_come) = match report {
        Some(Ok(Ok(_))) => (AgainstSync::NotDetermined, true, false),
        Some(Ok(Err(_))) => (AgainstSync::NoWitness, false, false),
        Some(Err(_)) => (by_time, false, true),
        None => (by_time, false, false),
    };
    if !reported {
        let witness = match own {
            Some(own) if own_to_come => own,
            // Its own sync has no other witness: a record behind it in the
            // log is synced no sooner than it is.
            _ => {
                let behind = fresh_proposal_id_base();
                let witness = synced(behind);
                write(behind, WriteConcern::w0());
                witness
            }
        };
        tokio::time::timeout(PATIENCE, witness)
            .await
            .expect("the record is not synced")
            .expect("the log reports the sync");
    }
    SYNC_STALL_MS.store(0, Ordering::Relaxed);
    drained(leader).await;
    (took, order)
}

/// The `answers` mode: `rounds` of every concern with both operations, `count`
/// with one client and eight times as many with sixteen; then the order of
/// answer and sync.
async fn run_answers(group: &[&Node; 3], port: u16, count: u64, rounds: usize) {
    let mut id = 0;
    let mut next = || {
        id += 1;
        id
    };
    for operation in [Operation::Event, Operation::Counter] {
        for concern in compared() {
            answers_run(group, port, operation, concern, next(), (16, 320), None).await;
        }
    }
    for round in 0..rounds {
        let label = format!("round {}", round + 1);
        for load in [(1, count), (16, count * 8)] {
            for operation in [Operation::Event, Operation::Counter] {
                for turn in 0..3 {
                    let concern = compared()[(round + turn) % 3];
                    answers_run(group, port, operation, concern, next(), load, Some(&label)).await;
                }
            }
        }
    }

    // Short of an election timeout and of a write's own, long beside any
    // real sync.
    const HELD: Duration = Duration::from_millis(300);
    println!("== every log sync held back {HELD:?}: not a performance figure ==");
    for (name, concern) in compared() {
        caught_up(group).await;
        let (took, order) = answered_against_sync(group[0], concern, next(), HELD).await;
        println!("{name:<11} answered in {took:>9.2?}: {order}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench")
        .collect();
    let mode = args.first().map_or("insert", String::as_str).to_owned();
    if mode == "answers" {
        let operations: u64 = args.get(1).map_or(600, |a| a.parse().expect("operations"));
        let rounds: usize = args.get(2).map_or(3, |a| a.parse().expect("rounds"));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let (nodes, port) = open_group(SyncMethod::Full).await;
            println!(
                "== one group of three on one host, writes to the leader, its log synced \
                 ({:?}) ==",
                SyncMethod::Full
            );
            let [n1, n2, n3] = &nodes;
            run_answers(&[n1, n2, n3], port, operations, rounds).await;
            for n in [n3, n2, n1] {
                n.raft.shutdown().await.expect("shutdown");
            }
        });
        return;
    }
    let threads: u64 = args.get(1).map_or(16, |a| a.parse().expect("threads"));
    let seconds: u64 = args.get(2).map_or(30, |a| a.parse().expect("seconds"));
    let profile = args.get(3).map_or("resolved", String::as_str).to_owned();
    let sync = match args.get(4).map_or("full", String::as_str) {
        "full" => SyncMethod::Full,
        "fsync" => SyncMethod::Fsync,
        "open_datasync" => SyncMethod::OpenDatasync,
        other => {
            eprintln!("sync must be full, fsync or open_datasync, got {other}");
            std::process::exit(2);
        }
    };
    let txn = match mode.as_str() {
        "insert" | "mix" => false,
        "txn" => true,
        other => {
            eprintln!("mode must be insert, txn, mix or answers, got {other}");
            std::process::exit(2);
        }
    };

    // RUST_LOG traces the group to stderr (elections, stalls), off otherwise.
    if std::env::var_os("RUST_LOG").is_some() {
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_writer(std::io::stderr)
            .init();
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let ([n1, n2, n3], port) = open_group(sync).await;

        let ddl = format!(
            "CREATE INDEX user_email ON :User(email) OPTIONS {{maintenance: '{profile}'}}"
        );
        tokio::task::block_in_place(|| n1.db.write().execute_cypher(&ddl)).expect("index");

        println!(
            "== one group of three, {threads} clients over gRPC to the leader, w:majority, {profile} index, sync {sync:?} =="
        );
        if mode == "mix" {
            run_mix(port, (1, threads, 3), "warm-up").await;
            run_mix(port, (2, threads, seconds), &format!("mix {profile}")).await;
        } else {
            run(&n1, port, txn, (1, threads, 3), "warm-up").await;
            run(
                &n1,
                port,
                txn,
                (2, threads, seconds),
                &format!("{mode} {profile}"),
            )
            .await;
        }

        for n in [&n3, &n2, &n1] {
            n.raft.shutdown().await.expect("shutdown");
        }
    });
}
