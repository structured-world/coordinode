//! What an indexed point read costs at the leader of a replicated group on
//! this host, run as a server runs a client's statement: on the shared path
//! of the member's database, under its read lock, with the database's read
//! concern and with a majority one. The same reads as `statement_cost`, so
//! the two together tell what a replicated member adds to a read over a
//! store of its own. `REPLICATED_READ_MEMBERS` sets the group's size
//! (default 3; 1 is a group of one, with no peer to reach).
#![allow(clippy::expect_used, clippy::print_stdout, clippy::unwrap_used)]

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use coordinode_core::graph::types::Value;
use coordinode_embed::db::StatementOptions;
use coordinode_embed::replication::{
    ElectionPreference, Founding, MemberOptions, PeerTimeouts, Peering, ReplicatedDatabase,
};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};

/// Nodes the reads look up.
const NODES: i64 = 1000;
/// Reads measured per arm.
const READS: usize = 20_000;
/// The read, as `statement_cost` runs it.
const READ: &str = "MATCH (n:User) WHERE n.id = $id RETURN n.name";

static PKI: std::sync::LazyLock<coordinode_test_fixtures::TestPki> =
    std::sync::LazyLock::new(coordinode_test_fixtures::TestPki::new);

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

/// Members 1..=`dirs.len()`, member 1 leading, every follower knowing where
/// it is.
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

/// CPU seconds of the calling thread, from `/proc`, where it is.
fn thread_cpu() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/thread-self/stat").ok()?;
    let rest = stat.rsplit_once(')')?.1;
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let ticks = fields.get(11)?.parse::<u64>().ok()? + fields.get(12)?.parse::<u64>().ok()?;
    // USER_HZ is 100 on Linux.
    Some(ticks as f64 / 100.0)
}

/// Run the reads under `options` and print their latency and thread CPU.
fn measure(db: &coordinode_embed::Database, label: &str, options: &StatementOptions) {
    let mut times = Vec::with_capacity(READS);
    let cpu0 = thread_cpu();
    let started = Instant::now();
    for i in 0..READS {
        let params = HashMap::from([("id".to_string(), Value::Int(i as i64 % NODES))]);
        let at = Instant::now();
        let result = db
            .execute_cypher_shared_with(READ, Some(params), None, options)
            .expect("read");
        times.push(at.elapsed());
        assert_eq!(result.rows.len(), 1, "one node per key");
    }
    let wall = started.elapsed();
    let cpu = cpu0.zip(thread_cpu()).map_or_else(
        || "n/a".to_string(),
        |(a, b)| format!("{:.1}", (b - a) * 1e6 / READS as f64),
    );
    times.sort_unstable();
    let at = |q: usize| times[(times.len() - 1) * q / 1000];
    println!(
        "{label}: n={READS} {:.1} us/op cpu us/op thread {cpu} p50={:?} p99={:?} p999={:?}",
        wall.as_secs_f64() * 1e6 / READS as f64,
        at(500),
        at(990),
        at(999)
    );
}

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    let size: usize = std::env::var("REPLICATED_READ_MEMBERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let dirs: Vec<tempfile::TempDir> = (0..size)
        .map(|_| tempfile::tempdir().expect("tempdir"))
        .collect();
    let members = group(&dirs).await;
    let leader = Arc::clone(members[0].database());
    // The statements block on consensus: they run off the runtime's workers,
    // as a server runs them.
    tokio::task::spawn_blocking(move || {
        {
            let mut db = leader.write();
            db.execute_cypher(&format!(
                "UNWIND range(0, {}) AS i CREATE (:User {{id: i, name: 'u' + toString(i)}})",
                NODES - 1
            ))
            .expect("seed");
            db.execute_cypher("CREATE INDEX user_id ON :User(id)")
                .expect("index");
        }
        let db = leader.read();
        let majority = StatementOptions {
            read_concern: Some(coordinode_core::txn::read_concern::ReadConcern::majority()),
            ..Default::default()
        };
        // Warm the plan and the storage paths, outside the timing.
        for i in 0..1000 {
            let params = HashMap::from([("id".to_string(), Value::Int(i % NODES))]);
            db.execute_cypher_shared_with(READ, Some(params), None, &majority)
                .expect("warm");
        }
        println!("members={size}");
        measure(&db, "replicated shared read", &StatementOptions::default());
        measure(&db, "replicated shared majority read", &majority);
    })
    .await
    .expect("reads");
    drop(members);
}
