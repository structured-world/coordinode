use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

// Each test runs on its own thread, so the counters are per test.
std::thread_local! {
    static STEPPED: Cell<u32> = const { Cell::new(0) };
    static GIVEN_UP: Cell<u32> = const { Cell::new(0) };
}

static NOW: AtomicU64 = AtomicU64::new(0);

fn step_aside(work: &mut dyn FnMut()) {
    STEPPED.with(|c| c.set(c.get() + 1));
    work();
}

fn give_up() {
    GIVEN_UP.with(|c| c.set(c.get() + 1));
}

fn clock() -> u64 {
    NOW.load(Ordering::Relaxed)
}

fn hooks(portion_ends: u64) -> Hooks {
    Hooks {
        step_aside,
        give_up_worker: give_up,
        clock,
        portion_ends,
    }
}

/// Outside a section, work that may block runs as is and a checkpoint does
/// nothing: every thread but a worker running a statement in place.
#[test]
fn outside_a_section_work_runs_as_is() {
    assert!(!in_section());
    assert_eq!(may_block(|| 7), 7);
    checkpoint();
    assert_eq!(STEPPED.with(Cell::get), 0);
    assert_eq!(GIVEN_UP.with(Cell::get), 0);
}

/// In a section, marked work steps aside once, work marked inside it runs as
/// is, and leaving the section restores the thread.
#[test]
fn in_a_section_marked_work_steps_aside_once() {
    {
        let _section = Section::enter(hooks(u64::MAX));
        assert!(in_section());
        let answer = may_block(|| may_block(|| 3) + 1);
        assert_eq!(answer, 4);
        assert_eq!(STEPPED.with(Cell::get), 1, "the inner work ran as is");
        assert!(in_section(), "the section goes on after the work");
    }
    assert!(!in_section());
    assert_eq!(may_block(|| 1), 1);
    assert_eq!(STEPPED.with(Cell::get), 1);
}

/// A checkpoint gives the worker up only once the portion is spent, and only
/// once; work marked after it still steps aside.
#[test]
fn a_spent_portion_gives_the_worker_up_once() {
    NOW.store(10, Ordering::Relaxed);
    let _section = Section::enter(hooks(100));
    checkpoint();
    assert_eq!(GIVEN_UP.with(Cell::get), 0, "the portion is not spent yet");
    // The clock is shared by the tests of this module, which only move it
    // forward past every portion they set.
    NOW.store(200, Ordering::Relaxed);
    checkpoint();
    checkpoint();
    assert_eq!(GIVEN_UP.with(Cell::get), 1);
    assert_eq!(may_block(|| 5), 5);
    assert_eq!(STEPPED.with(Cell::get), 1);
}

/// A hook that does not run the work leaves it to run where it was marked.
#[test]
fn work_a_hook_left_runs_where_it_was_marked() {
    fn decline(_work: &mut dyn FnMut()) {}
    let _section = Section::enter(Hooks {
        step_aside: decline,
        ..hooks(u64::MAX)
    });
    assert_eq!(may_block(|| 9), 9);
}
