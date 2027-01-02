//! Throughput and latency of statements that collect, measure and slice
//! lists, by the number of items and the size of each. The memory of the same
//! statements is counted by `expression_cost_alloc`.
#![allow(clippy::expect_used, clippy::panic, clippy::print_stdout)]

use std::time::{Duration, Instant};

#[path = "support/expression_cost.rs"]
mod expression_cost;

/// Runs of a case at least, for its 99th percentile, and the time it is
/// repeated for.
const RUNS: usize = 200;
const FOR: Duration = Duration::from_secs(1);

fn main() {
    for shape @ (items, bytes) in expression_cost::SHAPES {
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut db, texts) = expression_cost::open(dir.path(), shape);
        for case in &expression_cost::CASES {
            let mut once = || {
                let given = case.given(&texts);
                let started = Instant::now();
                let rows = case.run(&mut db, given);
                let took = started.elapsed();
                case.check(items, &rows.expect("all the room there is"));
                took
            };
            for _ in 0..RUNS / 10 {
                once();
            }
            let mut times = Vec::new();
            let mut spent = Duration::ZERO;
            while times.len() < RUNS || spent < FOR {
                let took = once();
                spent += took;
                times.push(took);
            }
            times.sort_unstable();
            let at = |percent: usize| times[(times.len() - 1) * percent / 100];
            println!(
                "{items} x {bytes} B, {}: n={} {:.1}/s p50={:?} p99={:?}",
                case.label,
                times.len(),
                times.len() as f64 / spent.as_secs_f64(),
                at(50),
                at(99),
            );
        }
    }
}
