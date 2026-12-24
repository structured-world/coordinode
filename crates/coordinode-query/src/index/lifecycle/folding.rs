//! Folding of the parts concluded changes of what a type implies left in
//! the indexes, on one executor of the service, started when asked for.
//!
//! It takes no seat among the builds and holds up no outcome: a commit in
//! flight may hold a fold back for as long as it stays in flight, while the
//! change is in force and readers are correct over its parts.

use std::sync::Arc;
use std::time::Instant;

use super::{Shared, panic_message};
use crate::index::build::BackfillError;
use crate::index::reconcile::Fold;

/// The folds asked for and the ones done.
#[derive(Default)]
pub(super) struct FoldRequests {
    state: parking_lot::Mutex<State>,
    /// Signalled, under `state`, when a pass ends and when the executor does.
    ended: parking_lot::Condvar,
}

#[derive(Default)]
struct State {
    /// Whether an executor runs. It ends under the lock, having found
    /// nothing asked for since its last pass began, so no request is lost.
    running: bool,
    /// The requests made, numbered from one.
    asked: u64,
    /// The requests answered: a pass begun after them has ended.
    answered: u64,
    /// Why the last pass left parts, when it did.
    left: Option<String>,
}

impl FoldRequests {
    /// Wake everyone waiting for a fold once the service is stopping. No
    /// executor starts after this returns.
    pub(super) fn stop(&self) {
        let _state = self.state.lock();
        self.ended.notify_all();
    }
}

impl Shared {
    /// Ask for every part a concluded change left to be folded, starting the
    /// executor when none runs. Waits for nothing; the number returned is
    /// what [`Self::await_folded`] waits for.
    ///
    /// # Errors
    ///
    /// The service is stopping, or the executor could not be started.
    pub(super) fn request_fold(self: &Arc<Self>) -> Result<u64, String> {
        let mut state = self.folding.state.lock();
        if self.stopping.load(core::sync::atomic::Ordering::Acquire) {
            return Err("the index build service is shutting down".into());
        }
        if !state.running {
            let shared = Arc::clone(self);
            let executor = std::thread::Builder::new()
                .name("index-fold".into())
                .spawn(move || shared.fold_as_asked())
                .map_err(|e| format!("start the fold executor: {e}"))?;
            state.running = true;
            self.keep_executor(executor);
        }
        state.asked += 1;
        Ok(state.asked)
    }

    /// Wait until `until` for a pass begun after `request` was made to end.
    ///
    /// # Errors
    ///
    /// Why parts may still be left: the pass failed, the service is
    /// stopping, or `until` came first, the fold then going on.
    pub(super) fn await_folded(&self, request: u64, until: Instant) -> Result<(), String> {
        let mut state = self.folding.state.lock();
        loop {
            if state.answered >= request {
                return state.left.clone().map_or(Ok(()), Err);
            }
            if !state.running || self.stopping.load(core::sync::atomic::Ordering::Acquire) {
                return Err("the index build service is shutting down".into());
            }
            let timed_out = coordinode_core::blocking::may_block(|| {
                self.folding.ended.wait_until(&mut state, until)
            })
            .timed_out();
            if timed_out && state.answered < request {
                return Err("the fold goes on in the background".into());
            }
        }
    }

    /// The executor: a pass for the requests made before it, until none is
    /// left or the service stops.
    fn fold_as_asked(&self) {
        let mut state = self.folding.state.lock();
        while state.answered < state.asked
            && !self.stopping.load(core::sync::atomic::Ordering::Acquire)
        {
            let asked = state.asked;
            let left = parking_lot::MutexGuard::unlocked(&mut state, || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.fold_parts()))
                    .unwrap_or_else(|panic| Some(panic_message(&*panic)))
            });
            state.answered = asked;
            state.left = left;
            self.folding.ended.notify_all();
        }
        state.running = false;
        self.folding.ended.notify_all();
    }

    /// Fold every part a concluded change left. Returns what stopped it,
    /// logged: readers stay correct over unfolded parts, and the next change
    /// to conclude or the next open asks again.
    fn fold_parts(&self) -> Option<String> {
        let env = self.env.as_ref();
        // Copied before the fold runs: a guard held through it would hold up
        // a retune of the configuration for as long as the fold takes.
        let config = *self.config.read();
        let folded = Fold {
            engine: env.engine(),
            oracle: env.oracle(),
            stop: Some(&self.stopping),
            registry: Some(env.registry()),
            page: config.fold_page,
            page_bytes: config.maintenance_page_bytes,
        }
        .run(&mut |txn| env.commit_page(txn));
        let error = folded.err()?;
        if !matches!(error, BackfillError::Stopped) {
            tracing::warn!(
                %error,
                "parts an implication change left are not folded yet; the next change or open folds them"
            );
        }
        Some(error.to_string())
    }
}
