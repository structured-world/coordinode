//! The barriers a member's stop runs side by side: each item's barrier runs
//! once, whatever the others did, and a failure or a panic of one is the
//! result even when the rest succeed.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::barriers_side_by_side;
use crate::error::StorageError;

/// One failed barrier among successful ones fails the whole, and every
/// other barrier still ran: none is skipped after the failure.
#[test]
fn one_failed_barrier_fails_the_whole_and_the_others_still_run() {
    for workers in [1, 2, 4] {
        let items: Vec<usize> = (0..8).collect();
        let ran = AtomicUsize::new(0);
        let result = barriers_side_by_side(&items, workers, |&item| {
            ran.fetch_add(1, Ordering::Relaxed);
            if item == 5 {
                Err(StorageError::Io("barrier 5".into()))
            } else {
                Ok(())
            }
        });
        assert!(
            matches!(&result, Err(StorageError::Io(m)) if m == "barrier 5"),
            "{workers} workers: {result:?}"
        );
        assert_eq!(ran.load(Ordering::Relaxed), 8, "{workers} workers");
    }
}

/// A barrier that panics is a failure, on the caller's own share as on a
/// helper's, and the rest still run.
#[test]
fn a_panicking_barrier_is_a_failure() {
    for workers in [1, 3] {
        let items: Vec<usize> = (0..6).collect();
        let ran = AtomicUsize::new(0);
        let result = barriers_side_by_side(&items, workers, |&item| {
            ran.fetch_add(1, Ordering::Relaxed);
            if item == 0 {
                panic!("barrier 0");
            }
            Ok(())
        });
        assert!(result.is_err(), "{workers} workers: {result:?}");
        assert_eq!(ran.load(Ordering::Relaxed), 6, "{workers} workers");
    }
}

/// A stop over more trees than its bound runs no more barriers at once than
/// the bound, however many trees the namespaces bring, and still runs every
/// one, a failure among them included.
#[test]
fn a_stop_over_more_trees_than_its_bound_keeps_to_it() {
    let workers = super::STOP_BARRIER_THREADS;
    let items: Vec<usize> = (0..workers * 4 + 3).collect();
    let (running, most, ran) = (
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(0),
    );
    let result = barriers_side_by_side(&items, workers, |&item| {
        let now = running.fetch_add(1, Ordering::AcqRel) + 1;
        most.fetch_max(now, Ordering::AcqRel);
        // Long enough for the others to start beside it.
        std::thread::sleep(std::time::Duration::from_millis(2));
        running.fetch_sub(1, Ordering::AcqRel);
        ran.fetch_add(1, Ordering::Relaxed);
        if item == 7 {
            Err(StorageError::Io("barrier 7".into()))
        } else {
            Ok(())
        }
    });
    assert!(
        matches!(&result, Err(StorageError::Io(m)) if m == "barrier 7"),
        "{result:?}"
    );
    assert_eq!(ran.load(Ordering::Relaxed), items.len(), "none skipped");
    let most = most.load(Ordering::Acquire);
    assert!(most <= workers, "{most} at once over a bound of {workers}");
    assert!(most > 1, "the barriers ran side by side");
}

/// Every barrier succeeding is success, each run exactly once, with no
/// items and with more workers than items too.
#[test]
fn every_barrier_runs_once() {
    for (count, workers) in [(0, 2), (1, 4), (5, 2), (5, 16)] {
        let items: Vec<usize> = (0..count).collect();
        let seen: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
        barriers_side_by_side(&items, workers, |&item| {
            seen[item].fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .expect("every barrier succeeds");
        assert!(
            seen.iter().all(|s| s.load(Ordering::Relaxed) == 1),
            "{count} items, {workers} workers"
        );
    }
}
