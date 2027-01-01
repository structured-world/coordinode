//! What a statement of an interactive transaction costs as the transaction
//! grows, its commit apart: a read of one node by its id, which adds nothing
//! to it, and a one-node write, at each size of what is already buffered.
//! Beside them, the question asked after every statement, how much the
//! transaction buffers, on its own.
#![allow(clippy::expect_used, clippy::print_stdout)]

use coordinode_core::graph::node::{NodeId, encode_node_key};
use coordinode_core::graph::types::Value;
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_embed::Database;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::{Transaction, TransactionState};
use std::collections::HashMap;
use std::hint::black_box;
use std::time::{Duration, Instant};

const SAMPLES: usize = 500;
/// Transactions committed at each size.
const COMMITS: usize = 5;
/// Nodes one statement creates while the transaction is grown.
const BATCH: usize = 1024;
/// Times one sample asks the size: one answer is shorter than the clock.
const ASKED: u32 = 64;

const SIZES: [usize; 5] = [0, 1024, 4096, 16384, 65536];

fn report(label: &str, mut times: Vec<Duration>) {
    times.sort_unstable();
    println!(
        "{label}: n={} p50={:?} p99={:?}",
        times.len(),
        times[times.len() / 2],
        times[(times.len() - 1) * 99 / 100]
    );
}

/// A state buffering `writes` node records.
fn buffering(db: &Database, writes: usize) -> TransactionState {
    let engine = db.engine();
    let oracle = TimestampOracle::new();
    let mut state = Transaction::begin(engine, Some(&oracle), oracle.next()).into_state();
    state.keep_buffered_size();
    let mut txn = Transaction::resume(engine, Some(&oracle), state);
    for id in 0..writes {
        let key = encode_node_key(0, NodeId::from_raw(id as u64));
        txn.put(Partition::Node, &key, &[7; 64]).expect("buffer");
    }
    txn.into_state()
}

fn main() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let rows = db
        .execute_cypher("CREATE (n:Point {value: 1}) RETURN n")
        .expect("the node read");
    let Some(&Value::Int(point)) = rows[0].get("n") else {
        unreachable!("the id of the node read: {rows:?}");
    };
    let params = HashMap::from([("id".to_owned(), Value::Int(point))]);
    // The names the transactions write are in the catalog before them.
    db.execute_cypher("CREATE (n:Grown {value: 1}), (m:Single {value: 1})")
        .expect("seed");
    let grow = format!("UNWIND range(1, {BATCH}) AS i CREATE (n:Grown {{value: i}})");

    for nodes in SIZES {
        let mut reads = Vec::with_capacity(SAMPLES);
        let mut writes = Vec::with_capacity(SAMPLES);
        let mut commits = Vec::with_capacity(COMMITS);
        for _ in 0..COMMITS {
            let tx = db.begin_transaction().expect("begin");
            for _ in 0..nodes / BATCH {
                db.execute_in_transaction(tx, &grow, None).expect("grow");
            }
            // Every round reads, so the commits are of like transactions.
            for _ in 0..SAMPLES / COMMITS {
                let params = Some(params.clone());
                let start = Instant::now();
                let rows = db
                    .execute_in_transaction(
                        tx,
                        "MATCH (n:Point) WHERE id(n) = $id RETURN n.value AS value",
                        params,
                    )
                    .expect("read");
                reads.push(start.elapsed());
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0].get("value"), Some(&Value::Int(1)));
                let start = Instant::now();
                db.execute_in_transaction(tx, "CREATE (n:Single {value: 2})", None)
                    .expect("write");
                writes.push(start.elapsed());
            }
            let start = Instant::now();
            db.commit_transaction(tx).expect("commit");
            commits.push(start.elapsed());
        }
        report(&format!("read {nodes}"), reads);
        report(&format!("write {nodes}"), writes);
        commits.sort_unstable();
        println!(
            "commit {nodes}: n={COMMITS} median={:?} max={:?}",
            commits[COMMITS / 2],
            commits[COMMITS - 1]
        );
    }

    for writes in SIZES {
        let state = buffering(&db, writes);
        let expected = writes * (encode_node_key(0, NodeId::from_raw(0)).len() + 64);
        assert_eq!(state.buffered_bytes(), expected);
        let mut asked = Vec::with_capacity(SAMPLES);
        for _ in 0..SAMPLES {
            let start = Instant::now();
            for _ in 0..ASKED {
                black_box(black_box(&state).buffered_bytes());
            }
            asked.push(start.elapsed() / ASKED);
        }
        report(&format!("size asked at {writes}"), asked);
    }

    // A statement of its own, whose size nobody asks.
    let mut alone = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        db.execute_cypher("CREATE (n:Single {value: 3})")
            .expect("write");
        alone.push(start.elapsed());
    }
    report("autocommit write", alone);
}
