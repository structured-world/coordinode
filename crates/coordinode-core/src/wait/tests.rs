use super::*;
use crate::budget::{BudgetStop, CancelFlag};

/// Past any wait these tests make, so a lost wake fails instead of hanging.
const LONG: Duration = Duration::from_secs(30);

fn clock() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(Instant::now);
    u64::try_from(start.elapsed().as_nanos()).expect("a short test")
}

fn later(after: Duration) -> Option<Instant> {
    Instant::now().checked_add(after)
}

/// Until `count` waits are registered with `changes`.
fn await_waiting(changes: &Changes, count: usize) {
    let deadline = Instant::now() + LONG;
    while changes.waiting() < count {
        assert!(Instant::now() < deadline, "nobody came to wait");
        std::thread::yield_now();
    }
}

/// A change recorded after the state was looked at and before the wait began
/// ends it without a park, whichever of the watched it is of. Bug prevented:
/// the change was missed and the wait lasted until its end.
#[test]
fn a_change_before_the_wait_is_not_missed() {
    let (still, moved) = (Changes::default(), Changes::default());
    let seen = (still.seen(), moved.seen());
    moved.changed();
    let before = parks();
    wait_past(&[(&still, seen.0), (&moved, seen.1)], later(LONG), None);
    wait_past(&[(&moved, seen.1), (&still, seen.0)], later(LONG), None);
    assert_eq!(parks(), before, "nothing to sleep for");
    assert_eq!((still.waiting(), moved.waiting()), (0, 0));
}

/// A change of any of the watched wakes everyone waiting for it, each after
/// one park however long it slept, and the places are given up.
#[test]
fn a_change_wakes_everyone_waiting_for_it() {
    let (still, moved) = (Changes::default(), Changes::default());
    let seen = (still.seen(), moved.seen());
    std::thread::scope(|scope| {
        let waits = [(); 3].map(|()| {
            scope.spawn(|| {
                while moved.seen() == seen.1 {
                    wait_past(&[(&still, seen.0), (&moved, seen.1)], later(LONG), None);
                }
                parks()
            })
        });
        await_waiting(&moved, 3);
        std::thread::sleep(Duration::from_millis(200));
        let changed = Instant::now();
        moved.changed();
        for wait in waits {
            assert!(wait.join().expect("a waiter") <= 2, "it polled");
        }
        assert!(changed.elapsed() < LONG / 2, "woken by the change");
    });
    assert_eq!((still.waiting(), moved.waiting()), (0, 0));
}

/// A wait ends with its statement: a cancellation wakes it, one before the
/// wait keeps it from parking, and a deadline or the wait's own end, the
/// earlier of the two, bounds it.
#[test]
fn a_wait_ends_with_its_statement() {
    let changes = Changes::default();
    let flag = CancelFlag::new();
    let budget = QueryBudget::new(1).with_cancel(flag.clone());
    std::thread::scope(|scope| {
        let wait = scope.spawn(|| {
            while budget.check().is_ok() {
                wait_past(&[(&changes, 0)], later(LONG), Some(&budget));
            }
            parks()
        });
        await_waiting(&changes, 1);
        std::thread::sleep(Duration::from_millis(200));
        let cancelled = Instant::now();
        flag.cancel();
        assert!(wait.join().expect("a waiter") <= 2, "it polled");
        assert!(cancelled.elapsed() < LONG / 2, "woken by the cancellation");
    });
    let before = parks();
    // A rest watching nothing is cut short too.
    wait_past(&[], later(LONG), Some(&budget));
    assert_eq!(parks(), before, "cancelled already");

    let short = Duration::from_millis(50);
    let started = Instant::now();
    let deadline = clock() + short.as_nanos() as u64;
    let late = QueryBudget::new(1).with_deadline(deadline, clock);
    while late.check().is_ok() {
        wait_past(&[(&changes, 0)], later(LONG), Some(&late));
    }
    assert_eq!(late.check(), Err(BudgetStop::Deadline));
    let end = later(short);
    while end.is_some_and(|end| Instant::now() < end) {
        wait_past(&[(&changes, 0)], end, Some(&QueryBudget::new(1)));
    }
    assert!(started.elapsed() >= short * 2);
    assert!(started.elapsed() < LONG / 2);
    assert_eq!(changes.waiting(), 0);
}
