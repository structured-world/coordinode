//! What routing a command to the leader costs against running it at the
//! leader, on a three-member group on this host: latency (P50/P99/P999) and
//! allocations per command for an autonomous write, a read the leader must
//! serve, and a transaction of one statement, each sent through the leader
//! and through a follower in alternating order. Then a large answer read
//! slowly through a follower: the heap it takes stays a few batches,
//! whatever the answer's size. Then the same writes from many clients at
//! once through each, and writes through a third member while the lead
//! moves: the latency of those that commit and how the others are refused.
//!
//! Both members run in this process, so a routed command's allocations
//! include the leader's share; the difference between the arms is what the
//! route adds.
#![allow(clippy::expect_used, clippy::print_stdout, clippy::unwrap_used)]

use std::alloc::System;
use std::path::Path;
use std::time::{Duration, Instant};

use coordinode_core::txn::command::{ActingContext, AdmissionSignal};
use coordinode_core::txn::read_concern::ReadConcernLevel;
use coordinode_embed::db::draw_transaction_id;
use coordinode_embed::replication::admission::Requested;
use coordinode_embed::replication::ingress::{Placement, Statement};
use coordinode_embed::replication::routing::{
    RoutedCommit, RoutedSettings, RoutedStatement, TransactionStart,
};
use coordinode_embed::replication::{
    ElectionPreference, Founding, MemberOptions, PeerTimeouts, Peering, ReplicatedDatabase,
};
use coordinode_raft::read_fence::ReadPreference;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

/// Bytes allocated and not yet freed since `region` began. A reallocation
/// is already counted in both totals by its growth or shrinkage.
fn held(region: &Region<'_, System>) -> isize {
    let change = region.change();
    change.bytes_allocated as isize - change.bytes_deallocated as isize
}

/// Commands per arm.
const ROUNDS: usize = 1000;

/// Nodes the large answer returns (`ROUTING_BENCH_ROWS` overrides it, to see
/// the slow consumer's heap stay flat as the answer grows), and the bytes of
/// each one's payload.
const LARGE_ROWS: usize = 40_000;
const PAYLOAD: usize = 512;

fn large_rows() -> usize {
    std::env::var("ROUTING_BENCH_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(LARGE_ROWS)
}

static PKI: std::sync::LazyLock<coordinode_test_fixtures::TestPki> =
    std::sync::LazyLock::new(coordinode_test_fixtures::TestPki::new);

/// One arm's measurements.
#[derive(Default)]
struct Arm {
    times: Vec<Duration>,
    allocs: usize,
    bytes: usize,
}

impl Arm {
    async fn measure<F: std::future::Future<Output = ()>>(&mut self, run: F) {
        let region = Region::new(GLOBAL);
        let start = Instant::now();
        run.await;
        self.times.push(start.elapsed());
        let change = region.change();
        self.allocs += change.allocations;
        self.bytes += change.bytes_allocated;
    }

    fn report(mut self, label: &str) {
        let n = self.times.len();
        self.times.sort_unstable();
        let at = |q: usize| self.times[(n - 1) * q / 1000];
        println!(
            "{label}: n={n} p50={:?} p99={:?} p999={:?} allocs/op={} bytes/op={}",
            at(500),
            at(990),
            at(999),
            self.allocs / n,
            self.bytes / n
        );
    }
}

fn storage(dir: &Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Ssd,
        Durability::Durable,
        Tier::Warm,
    )])
}

async fn open(id: u64, dir: &Path, port: u16, founding: Founding) -> ReplicatedDatabase {
    let mut options = MemberOptions::new(id);
    options.preference = ElectionPreference::Ordinary;
    options.peering = Some(Peering {
        security: PKI.context(id),
        advertise: format!("127.0.0.1:{port}"),
        founding,
        timeouts: PeerTimeouts::default(),
    });
    ReplicatedDatabase::open(
        &storage(dir),
        options,
        Some(format!("127.0.0.1:{port}").parse().unwrap()),
    )
    .await
    .expect("open a member")
}

/// Members 1..=3, member 1 leading, every follower knowing where it is.
async fn group(dirs: &[tempfile::TempDir]) -> Vec<ReplicatedDatabase> {
    let ports: Vec<u16> = dirs
        .iter()
        .map(|_| coordinode_test_fixtures::alloc_port())
        .collect();
    let founder = open(
        1,
        dirs[0].path(),
        ports[0],
        Founding::Form { deployment: None },
    )
    .await;
    let enrollment = founder
        .enrollment(format!("127.0.0.1:{}", ports[0]))
        .expect("enrollment");
    let mut members = vec![founder];
    for (i, dir) in dirs.iter().enumerate().skip(1) {
        let id = i as u64 + 1;
        // A joiner's open returns once it serves, which the leader's adding
        // it brings about.
        let (joined, added) = tokio::join!(
            open(id, dir.path(), ports[i], Founding::Join(enrollment.clone())),
            members[0].add_learner(id, format!("127.0.0.1:{}", ports[i]), PKI.identity(id)),
        );
        added.expect("add");
        members.push(joined);
        members[0].promote(id).await.expect("promote");
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    while !members[1..]
        .iter()
        .all(|m| m.leader() == Some(1) && m.member().node().member_target(1).is_some())
    {
        assert!(Instant::now() < deadline, "the followers find the leader");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    members
}

/// `statement` with `$k` bound to `k`: one text per arm, as a client sends
/// it, so its plan is cached.
fn with_k(mut statement: Statement, k: usize) -> Statement {
    statement.params.insert(
        "k".into(),
        coordinode_core::graph::types::Value::Int(k as i64),
    );
    statement
}

/// A statement that touches no data: the arms differ by the route alone.
/// The leader has to serve it, so a follower routes it.
fn bare_statement() -> Statement {
    Statement {
        requested: Requested {
            read_preference: Some(ReadPreference::Primary),
            ..Requested::default()
        },
        ..Statement::new("RETURN 1 AS one")
    }
}

/// A read the leader has to serve: a follower may not answer it.
fn leader_read(k: usize) -> Statement {
    with_k(
        Statement {
            requested: Requested {
                read_concern: Some(ReadConcernLevel::Majority),
                read_preference: Some(ReadPreference::Primary),
                ..Requested::default()
            },
            ..Statement::new("MATCH (n:Bench {k: $k}) RETURN n.k AS k")
        },
        k,
    )
}

/// A transaction of one statement: the statement opens it, then a commit.
async fn transaction(member: &ReplicatedDatabase, k: usize) {
    let id = draw_transaction_id();
    let ingress = member.ingress();
    ingress
        .execute_in_transaction(
            RoutedStatement {
                namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
                actor: ActingContext::Trusted,
                query: "CREATE (:InTxn {k: $k})".to_owned(),
                params: std::collections::HashMap::from([(
                    "k".to_owned(),
                    coordinode_core::graph::types::Value::Int(k as i64),
                )]),
                settings: RoutedSettings::default(),
                transaction: Some(id),
                operation: None,
                deadline: None,
                source: None,
                start: Some(TransactionStart::default()),
                for_update: false,
            },
            &AdmissionSignal::new(|| {}),
            &coordinode_core::budget::CancelFlag::new(),
            Placement::Anywhere,
        )
        .await
        .expect("statement");
    ingress
        .commit(
            RoutedCommit {
                namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
                actor: ActingContext::Trusted,
                transaction: id,
                operation: None,
                deadline: None,
                expect: Vec::new(),
                overlap_wait: None,
            },
            Placement::Anywhere,
        )
        .await
        .expect("commit");
}

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
    let members = group(&dirs).await;
    let (leader, follower) = (&members[0], &members[1]);

    // ROUTING_BENCH_BARE=N sends only N bare statements through the
    // follower, after a line a profiler can start at: the route alone, long
    // enough to sample.
    if let Some(n) = std::env::var("ROUTING_BENCH_BARE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        println!("bare route: start");
        let mut bare = Arm::default();
        for _ in 0..n {
            bare.measure(async {
                follower
                    .ingress()
                    .execute(bare_statement())
                    .await
                    .expect("bare");
            })
            .await;
        }
        bare.report("RETURN 1 through a follower");
        // The transport alone: a unary call on the same channel that does
        // almost nothing at the leader.
        let router = follower.ingress().admitter().router(1).expect("router");
        let unknown = coordinode_embed::operation::OperationDescriptor {
            op: coordinode_core::txn::operation::OperationId {
                issuer: coordinode_embed::operation::IssuerId([9; 16]),
                incarnation: 1,
                sequence: 1,
            },
            deployment: coordinode_core::group::DeploymentId([0xee; 16]),
        };
        let mut unary = Arm::default();
        for _ in 0..n {
            unary
                .measure(async {
                    // Either answer is a full round trip; which one is not
                    // what is measured.
                    std::hint::black_box(
                        router
                            .operation(
                                &ActingContext::Trusted,
                                coordinode_embed::replication::routing::RoutedOperationCall::Resolve(
                                    unknown,
                                    coordinode_embed::operation::Resolve::Lookup,
                                ),
                            )
                            .await
                            .is_ok(),
                    );
                })
                .await;
        }
        unary.report("unary operation call on the same channel");
        // The floor: the version exchange answers on the runtime without the
        // blocking pool, on the same authenticated connection.
        let node = follower.member().node();
        let channel = node
            .connections()
            .expect("peers")
            .channel(&node.member_target(1).expect("the leader's target"))
            .expect("channel");
        let mut client =
            coordinode_raft::proto::internode::version_handshake_client::VersionHandshakeClient::new(
                channel,
            );
        let mut floor = Arm::default();
        for _ in 0..n {
            floor
                .measure(async {
                    // Refused or answered, it is one call on the channel.
                    std::hint::black_box(
                        client
                            .exchange(coordinode_raft::proto::internode::HandshakeRecord {
                                record: Vec::new(),
                            })
                            .await
                            .is_ok(),
                    );
                })
                .await;
        }
        floor.report("version exchange on the same channel");
        // The host's own floor: a byte there and back over loopback TCP,
        // between two tasks of this runtime.
        {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.expect("accept");
                socket.set_nodelay(true).expect("nodelay");
                let mut byte = [0u8; 1];
                while socket.read_exact(&mut byte).await.is_ok() {
                    if socket.write_all(&byte).await.is_err() {
                        break;
                    }
                }
            });
            let mut socket = tokio::net::TcpStream::connect(addr).await.expect("connect");
            socket.set_nodelay(true).expect("nodelay");
            let mut tcp = Arm::default();
            let mut byte = [7u8; 1];
            for _ in 0..n {
                tcp.measure(async {
                    socket.write_all(&byte).await.expect("write");
                    socket.read_exact(&mut byte).await.expect("read");
                })
                .await;
            }
            tcp.report("TCP ping-pong over loopback");
        }
        // The floor a framed protocol on the members' connection could
        // reach: the same mutual TLS (identities, provider, no resumption)
        // between members 2 and 1, echoing a message the size of a routed
        // statement's request, one task on each side.
        {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            const MESSAGE: usize = 256;
            let server_config = PKI
                .context(1)
                .server_config(coordinode_wire::peer::InboundAuth::NodeOnly)
                .expect("server config");
            let client_config = PKI
                .context(2)
                .client_config(PKI.identity(1))
                .expect("client config");
            let acceptor = tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(server_config));
            let connector = tokio_rustls::TlsConnector::from(std::sync::Arc::new(client_config));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            tokio::spawn(async move {
                let (socket, _) = listener.accept().await.expect("accept");
                socket.set_nodelay(true).expect("nodelay");
                let mut tls = acceptor.accept(socket).await.expect("tls accept");
                let mut message = [0u8; MESSAGE];
                while tls.read_exact(&mut message).await.is_ok() {
                    if tls.write_all(&message).await.is_err() || tls.flush().await.is_err() {
                        break;
                    }
                }
            });
            let socket = tokio::net::TcpStream::connect(addr).await.expect("connect");
            socket.set_nodelay(true).expect("nodelay");
            let name = rustls_pki_types::ServerName::try_from("peer.invalid").expect("name");
            let mut tls = connector.connect(name, socket).await.expect("tls connect");
            let mut tls_echo = Arm::default();
            let mut message = [7u8; MESSAGE];
            for _ in 0..n {
                tls_echo
                    .measure(async {
                        tls.write_all(&message).await.expect("write");
                        tls.flush().await.expect("flush");
                        tls.read_exact(&mut message).await.expect("read");
                    })
                    .await;
            }
            tls_echo.report("mutual TLS echo of 256 bytes over loopback");
        }
        for m in members.into_iter().rev() {
            m.shutdown().await.expect("shutdown");
        }
        return;
    }

    let (mut bare_direct, mut bare_routed) = (Arm::default(), Arm::default());
    let (mut write_direct, mut write_routed) = (Arm::default(), Arm::default());
    let (mut read_direct, mut read_routed) = (Arm::default(), Arm::default());
    let (mut txn_direct, mut txn_routed) = (Arm::default(), Arm::default());
    for round in 0..ROUNDS {
        // Neither arm always runs first.
        let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        for arm in order {
            let (member, bare, write, read, txn) = if arm == 0 {
                (
                    leader,
                    &mut bare_direct,
                    &mut write_direct,
                    &mut read_direct,
                    &mut txn_direct,
                )
            } else {
                (
                    follower,
                    &mut bare_routed,
                    &mut write_routed,
                    &mut read_routed,
                    &mut txn_routed,
                )
            };
            let k = round * 2 + arm;
            bare.measure(async {
                member
                    .ingress()
                    .execute(bare_statement())
                    .await
                    .expect("bare");
            })
            .await;
            write
                .measure(async {
                    member
                        .ingress()
                        .execute(with_k(Statement::new("CREATE (:Bench {k: $k})"), k))
                        .await
                        .expect("write");
                })
                .await;
            read.measure(async {
                member
                    .ingress()
                    .execute(leader_read(k))
                    .await
                    .expect("read");
            })
            .await;
            txn.measure(transaction(member, k)).await;
        }
    }
    bare_direct.report("RETURN 1 at the leader");
    bare_routed.report("RETURN 1 through a follower");
    write_direct.report("write at the leader");
    write_routed.report("write through a follower");
    read_direct.report("leader read at the leader");
    read_routed.report("leader read through a follower");
    txn_direct.report("transaction at the leader");
    txn_routed.report("transaction through a follower");

    slow_consumer(leader, follower).await;
    concurrent(leader, follower).await;
    leader_changes(&members).await;

    for m in members.into_iter().rev() {
        m.shutdown().await.expect("shutdown");
    }
}

/// Clients writing at once, and the writes each sends.
const CLIENTS: usize = 32;
const WRITES_PER_CLIENT: usize = 50;

/// The same writes from many clients at once, through the leader and then
/// through a follower: latency under load, throughput and allocations per
/// write. Every client of an arm shares its member's one session to the
/// leader, as a host's callers do.
async fn concurrent(leader: &ReplicatedDatabase, follower: &ReplicatedDatabase) {
    for (label, member) in [
        ("concurrent writes at the leader", leader),
        ("concurrent writes through a follower", follower),
    ] {
        let times = std::sync::Arc::new(parking_lot::Mutex::new(Vec::with_capacity(
            CLIENTS * WRITES_PER_CLIENT,
        )));
        let region = Region::new(GLOBAL);
        let start = Instant::now();
        let clients: Vec<_> = (0..CLIENTS)
            .map(|client| {
                let ingress = member.ingress().clone();
                let times = std::sync::Arc::clone(&times);
                tokio::spawn(async move {
                    for i in 0..WRITES_PER_CLIENT {
                        let k = client * WRITES_PER_CLIENT + i;
                        let sent = Instant::now();
                        ingress
                            .execute(with_k(Statement::new("CREATE (:Load {k: $k})"), k))
                            .await
                            .expect("write");
                        times.lock().push(sent.elapsed());
                    }
                })
            })
            .collect();
        for client in clients {
            client.await.expect("client");
        }
        let elapsed = start.elapsed();
        let change = region.change();
        let times = std::mem::take(&mut *times.lock());
        let n = times.len();
        println!(
            "{label} ({CLIENTS} clients): ops/s={:.0} allocs/op={} bytes/op={}",
            n as f64 / elapsed.as_secs_f64(),
            change.allocations / n,
            change.bytes_allocated / n
        );
        Arm {
            times,
            allocs: change.allocations,
            bytes: change.bytes_allocated,
        }
        .report(label);
    }
}

/// Times the lead moves between members 1 and 2 while member 3 writes.
const TRANSFERS: usize = 6;

/// Writes sent one after another through member 3 while the lead moves
/// between members 1 and 2: the latency of those that commit, and how many
/// are refused and how. A refusal before admission says the write did not
/// run; an unknown outcome is one a host resolves by its operation.
async fn leader_changes(members: &[ReplicatedDatabase]) {
    use coordinode_embed::DatabaseError;

    let ingress = members[2].ingress().clone();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let writer = {
        let stop = std::sync::Arc::clone(&stop);
        tokio::spawn(async move {
            let mut committed = Arm::default();
            let (mut not_run, mut unknown, mut other) = (0usize, 0usize, 0usize);
            // The longest a host went without a commit: what a leader change
            // costs it, refusals and retries included.
            let mut last_commit = Instant::now();
            let mut longest_gap = Duration::ZERO;
            let mut k = 0usize;
            while !stop.load(std::sync::atomic::Ordering::Acquire) {
                k += 1;
                let region = Region::new(GLOBAL);
                let sent = Instant::now();
                let outcome = ingress
                    .execute(with_k(Statement::new("CREATE (:Moving {k: $k})"), k))
                    .await;
                let refused = match outcome {
                    Ok(_) => {
                        let now = Instant::now();
                        committed.times.push(now - sent);
                        let change = region.change();
                        committed.allocs += change.allocations;
                        committed.bytes += change.bytes_allocated;
                        longest_gap = longest_gap.max(now - last_commit);
                        last_commit = now;
                        false
                    }
                    Err(
                        DatabaseError::NotLeader { .. } | DatabaseError::PeerUnreachable { .. },
                    ) => {
                        not_run += 1;
                        true
                    }
                    Err(DatabaseError::PeerOutcomeUnknown { .. }) => {
                        unknown += 1;
                        true
                    }
                    Err(e) => {
                        other += 1;
                        println!("leader change: unexpected refusal: {e}");
                        true
                    }
                };
                if refused {
                    // A host waits a moment before it sends again, as the
                    // refusal tells it no leader is reachable yet.
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
            (committed, not_run, unknown, other, longest_gap)
        })
    };

    let mut moves = Vec::with_capacity(TRANSFERS);
    for i in 0..TRANSFERS {
        // 1 leads first; it alternates with 2.
        let (from, to) = if i % 2 == 0 { (0, 2) } else { (1, 1) };
        tokio::time::sleep(Duration::from_millis(300)).await;
        let start = Instant::now();
        members[from]
            .transfer_leadership(to)
            .await
            .expect("transfer");
        let deadline = Instant::now() + Duration::from_secs(30);
        while members[2].leader() != Some(to) {
            assert!(Instant::now() < deadline, "member 3 follows the new leader");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        moves.push(start.elapsed());
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    stop.store(true, std::sync::atomic::Ordering::Release);
    let (committed, not_run, unknown, other, longest_gap) = writer.await.expect("writer");
    println!(
        "writes through member 3 across {TRANSFERS} leader changes: committed={} refused, did not run={not_run} \
         outcome unknown={unknown} other={other} longest without a commit={longest_gap:?} \
         transfer times={moves:?}",
        committed.times.len()
    );
    committed.report("committed writes across leader changes");
}

/// A large answer read through a follower by a consumer that takes a batch
/// at a time with a pause between: the heap held at the peak, above what was
/// live before the read, against the answer's size.
async fn slow_consumer(leader: &ReplicatedDatabase, follower: &ReplicatedDatabase) {
    use coordinode_core::graph::types::Value;
    // Payloads that barely compress, so the answer's size on the wire is
    // close to its size here.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut payload = || {
        (0..PAYLOAD)
            .map(|_| {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let n = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 58) as u8;
                char::from(
                    b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_"[n as usize],
                )
            })
            .collect::<String>()
    };
    const SEED_CHUNK: usize = 2000;
    for base in (0..large_rows()).step_by(SEED_CHUNK) {
        let mut statement = Statement::new(
            "UNWIND range(0, size($ps) - 1) AS i CREATE (:Large {k: $base + i, payload: $ps[i]})",
        );
        statement
            .params
            .insert("base".into(), Value::Int(base as i64));
        statement.params.insert(
            "ps".into(),
            Value::Array((0..SEED_CHUNK).map(|_| Value::String(payload())).collect()),
        );
        leader.ingress().execute(statement).await.expect("seed");
    }
    let query = "MATCH (n:Large) RETURN n.k AS k, n.payload AS payload";
    let routed = || RoutedStatement {
        namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
        actor: ActingContext::Trusted,
        query: query.to_owned(),
        params: Default::default(),
        settings: RoutedSettings {
            read_concern: Some(ReadConcernLevel::Majority),
            ..RoutedSettings::default()
        },
        transaction: None,
        operation: None,
        deadline: None,
        source: None,
        start: None,
        for_update: false,
    };
    let router = follower
        .ingress()
        .admitter()
        .router(1)
        .expect("a router to the leader");

    assert!(
        leader.database().read().keyset_pageable(query),
        "the leader answers it page by page"
    );
    // Once whole first, so the storage's caches are warm and what follows
    // measures the answer, not the cache filling.
    drop(
        router
            .execute(routed(), &AdmissionSignal::new(|| {}))
            .await
            .expect("warm-up"),
    );

    let region = Region::new(GLOBAL);
    let start = Instant::now();
    let mut rows = router
        .execute_rows(routed(), &AdmissionSignal::new(|| {}))
        .await
        .expect("answering");
    let mut read = 0;
    let mut slow_peak = 0;
    loop {
        let piece = rows.next_rows(256).await.expect("rows");
        // Sampled at each piece: the leader has had a pause to run ahead.
        slow_peak = slow_peak.max(held(&region));
        if piece.is_empty() {
            break;
        }
        read += piece.len();
        drop(piece);
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    println!(
        "slow consumer through a follower: rows={read} answer~{} KiB elapsed={:?} peak heap above start={} KiB",
        read * (PAYLOAD + 16) / 1024,
        start.elapsed(),
        slow_peak / 1024
    );
    drop(rows);

    // For scale: the same answer taken whole holds all of it at once.
    let region = Region::new(GLOBAL);
    let start = Instant::now();
    let whole = router
        .execute(routed(), &AdmissionSignal::new(|| {}))
        .await
        .expect("answer");
    println!(
        "whole answer collected at the ingress: rows={} elapsed={:?} heap held by it={} KiB",
        whole.rows.len(),
        start.elapsed(),
        held(&region) / 1024
    );
}
