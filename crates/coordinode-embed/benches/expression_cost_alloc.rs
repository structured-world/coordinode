//! The memory of the statements `expression_cost` times: allocations and
//! bytes of a run and the most it held at once, all of the thread that runs
//! it, the most it was charged at once, and the lowest limit it is admitted
//! under. That limit is a threshold and not a peak: a statement may be refused
//! under one it would never have been charged in full.
//! Counting changes what an allocation costs, so this binary reports no
//! times.
#![allow(clippy::expect_used, clippy::panic, clippy::print_stdout)]

use std::alloc::System;

use tracking_allocator::Allocator;

#[path = "support/alloc_peak.rs"]
mod alloc_peak;
#[path = "support/expression_cost.rs"]
mod expression_cost;

#[global_allocator]
static GLOBAL: Allocator<System> = Allocator::system();

/// Runs before the counted one: what is cached by then is not a statement's.
const WARM: usize = 3;

fn main() {
    alloc_peak::install();
    for shape @ (items, bytes) in expression_cost::SHAPES {
        let dir = tempfile::tempdir().expect("tempdir");
        let (mut db, texts) = expression_cost::open(dir.path(), shape);
        for case in &expression_cost::CASES {
            // Whether it answers within `limit`, and the most it held.
            let mut answers = |limit: u64| {
                db.set_query_memory_limit(limit).expect("limit");
                let given = case.given(&texts);
                let (rows, held) = alloc_peak::peak_of(|| case.run(&mut db, given));
                if let Some(rows) = &rows {
                    case.check(items, rows);
                }
                let budget = db.take_last_budget().expect("the statement's budget");
                (rows.is_some(), held, budget.memory_peak())
            };
            for _ in 0..WARM {
                answers(expression_cost::ALL);
            }
            let (answered, held, charged) = answers(expression_cost::ALL);
            assert!(answered, "{} has all the room there is", case.label);
            let made = alloc_peak::sample_allocations();
            let allocated = alloc_peak::sample_allocated();
            // Told to a thousandth.
            let (mut refused, mut admitted) = (0, expression_cost::ALL);
            while admitted - refused > (admitted / 1_000).max(1) {
                let limit = refused + (admitted - refused) / 2;
                if answers(limit).0 {
                    admitted = limit;
                } else {
                    refused = limit;
                }
            }
            println!(
                "{items} x {bytes} B, {}: {made} allocations {allocated} B, held at most {held} B, \
                 charged at most {charged} B, admitted from a limit of {admitted} B",
                case.label,
            );
        }
    }
}
