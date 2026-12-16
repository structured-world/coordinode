use super::*;

// Each test runs on its own thread, so the counter is per test.
std::thread_local! {
    static STEPPED: Cell<u32> = const { Cell::new(0) };
}

fn step_aside(work: &mut dyn FnMut()) {
    STEPPED.with(|c| c.set(c.get() + 1));
    work();
}

/// Outside a section, work that may block runs as is: every thread but a
/// worker running a statement in place.
#[test]
fn outside_a_section_work_runs_as_is() {
    assert!(!in_section());
    assert_eq!(may_block(|| 7), 7);
    assert_eq!(STEPPED.with(Cell::get), 0);
}

/// In a section, marked work steps aside once, work marked inside it runs as
/// is, and leaving the section restores the thread.
#[test]
fn in_a_section_marked_work_steps_aside_once() {
    {
        let _section = Section::enter(step_aside);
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

/// A hook that does not run the work leaves it to run where it was marked.
#[test]
fn work_a_hook_left_runs_where_it_was_marked() {
    fn decline(_work: &mut dyn FnMut()) {}
    let _section = Section::enter(decline);
    assert_eq!(may_block(|| 9), 9);
}
