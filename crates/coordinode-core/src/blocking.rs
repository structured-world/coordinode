//! Work that may block the thread running it, marked where it happens, so a
//! statement run on an asynchronous worker can let the worker's other tasks
//! go on elsewhere at that point, and only there.
//!
//! A caller that runs a statement in place enters a [`Section`] with the two
//! things its runtime does to step aside: run a piece of work that may block
//! after moving the worker's other tasks to another thread, and move them for
//! good once the statement has run its portion. Storage I/O, a wait for state
//! another thread publishes and a long lock wait go through [`may_block`];
//! the query budget's periodic check goes through [`checkpoint`]. Outside a
//! section both run the work as is, which is every thread that is not an
//! asynchronous worker running a statement in place.
//!
//! The statement keeps its stack, so what it holds (its snapshot, its slot,
//! its cancel switch and its deadline) stays with it: nothing is run again.

use core::cell::Cell;

use crate::budget::MonotonicNanos;

/// Runs `work` after moving the calling worker's other tasks to another
/// thread.
pub type StepAside = fn(&mut dyn FnMut());

/// Moves the calling worker's other tasks to another thread for the rest of
/// the section.
pub type GiveUpWorker = fn();

/// How a section steps aside, and when its portion ends.
#[derive(Clone, Copy)]
pub struct Hooks {
    /// What [`may_block`] does with its work.
    pub step_aside: StepAside,
    /// What [`checkpoint`] does once the portion is spent.
    pub give_up_worker: GiveUpWorker,
    /// The clock the portion is counted on.
    pub clock: MonotonicNanos,
    /// When the portion ends, on `clock`.
    pub portion_ends: u64,
}

// no-std: a caller-provided parker would need every blocking site to take it
// as a parameter; the file system the storage engine reads through is shared,
// so the section is per thread.
std::thread_local! {
    static SECTION: Cell<Option<Hooks>> = const { Cell::new(None) };
}

/// A statement running in place on this thread: while it lives, work marked
/// with [`may_block`] steps aside and a spent portion gives the worker up.
/// Dropped, the thread is as it was before.
#[must_use = "the section ends when this is dropped"]
pub struct Section {
    before: Option<Hooks>,
    /// A section belongs to the thread it was entered on.
    _thread: core::marker::PhantomData<*const ()>,
}

impl Section {
    /// Enter a section on the calling thread.
    pub fn enter(hooks: Hooks) -> Self {
        Self {
            before: SECTION.with(|s| s.replace(Some(hooks))),
            _thread: core::marker::PhantomData,
        }
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        SECTION.with(|s| s.set(self.before));
    }
}

/// Whether the calling thread runs a statement in place.
pub fn in_section() -> bool {
    SECTION.with(|s| s.get().is_some())
}

/// Run `work`, which may block the thread: in a section, after the worker's
/// other tasks have moved to another thread; elsewhere, as is.
pub fn may_block<R>(work: impl FnOnce() -> R) -> R {
    let Some(hooks) = SECTION.with(Cell::get) else {
        return work();
    };
    // Inside, the worker is already given up: work marked again runs as is.
    let _outside = Section {
        before: SECTION.with(|s| s.replace(None)),
        _thread: core::marker::PhantomData,
    };
    let mut work = Some(work);
    let mut out = None;
    (hooks.step_aside)(&mut || {
        if let Some(work) = work.take() {
            out = Some(work());
        }
    });
    match (out, work) {
        (Some(out), _) => out,
        // A hook that did not run the work leaves it to run here.
        (None, Some(work)) => work(),
        (None, None) => unreachable!("taken work either answered or unwound"),
    }
}

/// A point where a statement may stop for a moment: once its portion is
/// spent, the worker's other tasks move to another thread for the rest of the
/// section. Cheap outside a section, and before the portion ends.
pub fn checkpoint() {
    let Some(hooks) = SECTION.with(Cell::get) else {
        return;
    };
    if (hooks.clock)() < hooks.portion_ends {
        return;
    }
    // Given up once. Work marked later still steps aside: should the worker
    // have stayed after all, it does not block it.
    SECTION.with(|s| {
        s.set(Some(Hooks {
            portion_ends: u64::MAX,
            ..hooks
        }));
    });
    (hooks.give_up_worker)();
}

#[cfg(test)]
mod tests;
