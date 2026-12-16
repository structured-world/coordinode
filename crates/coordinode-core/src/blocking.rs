//! Work that may block the thread running it, marked where it happens, so a
//! statement run on an asynchronous worker can let the worker's other tasks
//! go on elsewhere at that point, and only there.
//!
//! A caller that runs a statement in place enters a [`Section`] with what its
//! runtime does to step aside: run a piece of work that may block after
//! moving the worker's other tasks to another thread. Storage I/O, a wait for
//! state another thread publishes and a long lock wait go through
//! [`may_block`]. Outside a section it runs the work as is, which is every
//! thread that is not an asynchronous worker running a statement in place.
//!
//! The statement keeps its stack, so what it holds (its snapshot, its slot,
//! its cancel switch and its deadline) stays with it: nothing is run again.

use core::cell::Cell;

/// Runs `work` after moving the calling worker's other tasks to another
/// thread.
pub type StepAside = fn(&mut dyn FnMut());

// no-std: a caller-provided parker would need every blocking site to take it
// as a parameter; the file system the storage engine reads through is shared,
// so the section is per thread.
std::thread_local! {
    static SECTION: Cell<Option<StepAside>> = const { Cell::new(None) };
}

/// A statement running in place on this thread: while it lives, work marked
/// with [`may_block`] steps aside. Dropped, the thread is as it was before.
#[must_use = "the section ends when this is dropped"]
pub struct Section {
    before: Option<StepAside>,
    /// A section belongs to the thread it was entered on.
    _thread: core::marker::PhantomData<*const ()>,
}

impl Section {
    /// Enter a section on the calling thread.
    pub fn enter(step_aside: StepAside) -> Self {
        Self {
            before: SECTION.with(|s| s.replace(Some(step_aside))),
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
    let Some(step_aside) = SECTION.with(Cell::get) else {
        return work();
    };
    // Inside, the worker's tasks are already elsewhere: work marked again
    // runs as is.
    let _outside = Section {
        before: SECTION.with(|s| s.replace(None)),
        _thread: core::marker::PhantomData,
    };
    let mut work = Some(work);
    let mut out = None;
    step_aside(&mut || {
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

#[cfg(test)]
mod tests;
