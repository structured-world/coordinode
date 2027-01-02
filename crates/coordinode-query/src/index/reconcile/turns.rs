//! Turns between the fold of concluded parts and the changes of the catalog
//! that rewrite the definitions it drops them from.
//!
//! A fold rewrites a definition with every step that drops a part, one commit
//! right after another. A change that reads the same definition, stages over
//! it and commits would lose to a step of the fold each time, for as long as
//! parts are left. The two take turns instead, neither passed over for good: a
//! step waits for the changes asked for before it, and a change for no more
//! than one step. Changes do not wait for one another here.

use core::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use crate::index::build::{BackfillError, check_stop};

/// Whose turn it is on one member, which runs one fold at a time.
#[derive(Default)]
pub(crate) struct FoldTurns {
    state: parking_lot::Mutex<Turns>,
    /// Signalled, under `state`, when a step ends, when the last change it
    /// waits for does and when the service stops.
    moved: parking_lot::Condvar,
}

#[derive(Default)]
struct Turns {
    /// Steps asked for so far.
    asked: u64,
    /// Steps of those that ended, all but the last one asked for.
    ended: u64,
    /// Changes asked for before the last step was, which it waits for.
    before: usize,
    /// Changes asked for since.
    since: usize,
}

impl FoldTurns {
    /// Keep the fold from taking a step for as long as the answer is kept.
    /// Returns once the step asked for before this call, if one is, has
    /// ended, so that the caller's reads hold what it wrote, or after `wait`:
    /// a change that then meets the step's commit is refused for it as for
    /// any other.
    pub(crate) fn hold(&self, wait: Duration) -> FoldsHeld<'_> {
        let until = Instant::now() + wait;
        let mut state = self.state.lock();
        // Counted before the wait: the next step waits for this change.
        state.since += 1;
        let after = state.asked;
        if state.ended < after {
            coordinode_core::blocking::may_block(|| {
                while state.ended < after && !self.moved.wait_until(&mut state, until).timed_out() {
                }
            });
        }
        FoldsHeld { turns: self, after }
    }

    /// Ask for a step of the fold and begin it once every change asked for
    /// before has ended.
    ///
    /// # Errors
    ///
    /// [`BackfillError::Stopped`] once `stop` is set.
    pub(super) fn step(&self, stop: Option<&AtomicBool>) -> Result<FoldStep<'_>, BackfillError> {
        let mut state = self.state.lock();
        debug_assert_eq!(state.asked, state.ended, "one fold at a time");
        state.asked += 1;
        state.before += core::mem::take(&mut state.since);
        loop {
            if let Err(stopped) = check_stop(stop) {
                state.ended = state.asked;
                self.moved.notify_all();
                return Err(stopped);
            }
            if state.before == 0 {
                return Ok(FoldStep(self));
            }
            self.moved.wait(&mut state);
        }
    }

    /// Have a fold waiting for its turn look at its stop flag, set before
    /// this call.
    pub(crate) fn wake(&self) {
        let _state = self.state.lock();
        self.moved.notify_all();
    }
}

/// No step of this member's fold asked for since is taken while this is kept.
/// Kept for the attempts of one change, never through a wait for a fold.
#[must_use = "the fold goes on once this is dropped"]
pub struct FoldsHeld<'a> {
    turns: &'a FoldTurns,
    /// The steps asked for before this change.
    after: u64,
}

impl Drop for FoldsHeld<'_> {
    fn drop(&mut self) {
        let mut state = self.turns.state.lock();
        if state.asked == self.after {
            state.since -= 1;
            return;
        }
        state.before -= 1;
        if state.before == 0 {
            self.turns.moved.notify_all();
        }
    }
}

/// A step of the fold, from before its reads until its commit has an outcome.
pub(super) struct FoldStep<'a>(&'a FoldTurns);

impl Drop for FoldStep<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock();
        state.ended = state.asked;
        self.0.moved.notify_all();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
