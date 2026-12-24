//! Folding of the parts concluded changes of what a type implies left in
//! the indexes, on one executor of the service, started when asked for.
//!
//! It takes no seat among the builds and holds up no outcome: a commit in
//! flight may hold a fold back for as long as it stays in flight, while the
//! change is in force and readers are correct over its parts.

use std::sync::Arc;
use std::time::Instant;

use coordinode_core::budget::QueryBudget;
use coordinode_modality::{LocalIndexStore, PartState, SelectionPart, StoreError};

use super::{Shared, panic_message};
use crate::index::build::BackfillError;
use crate::index::reconcile::Fold;

/// Whether a fold is asked for and how far the folding is.
#[derive(Default)]
pub(super) struct FoldRequests {
    state: parking_lot::Mutex<State>,
    /// Signalled, under `state`, when a part is dropped, when a pass ends
    /// and when the executor does.
    moved: parking_lot::Condvar,
}

#[derive(Default)]
struct State {
    /// Whether an executor runs. It ends under the lock, having found
    /// nothing asked for since its last pass began, so no request is lost.
    running: bool,
    /// Whether a pass was asked for since the last one began.
    asked: bool,
    /// Moves with every signal: a waiter that read the parts left before it
    /// moved reads them again instead of parking.
    progress: u64,
    /// Why the last pass left parts, when it did.
    left: Option<String>,
}

impl FoldRequests {
    /// Wake everyone waiting for a fold once the service is stopping. No
    /// executor starts after this returns.
    pub(super) fn stop(&self) {
        let _state = self.state.lock();
        self.moved.notify_all();
    }

    /// Have every waiter look again at the parts left.
    fn signal(&self, state: &mut State) {
        state.progress += 1;
        self.moved.notify_all();
    }
}

const STOPPING: &str = "the index build service is shutting down";

impl Shared {
    /// Ask for every part a concluded change left to be folded, starting the
    /// executor when none runs. Waits for nothing.
    ///
    /// # Errors
    ///
    /// The service is stopping, or the executor could not be started.
    pub(super) fn request_fold(self: &Arc<Self>) -> Result<(), String> {
        let mut state = self.folding.state.lock();
        if self.stopping.load(core::sync::atomic::Ordering::Acquire) {
            return Err(STOPPING.into());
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
        state.asked = true;
        Ok(())
    }

    /// Wait until `until` for the concluded parts `awaited` names to be
    /// folded, asking for a pass when some are left: what the indexes keep
    /// answers, never how a pass ended, which may have gone on to parts
    /// nobody here waits for or failed on one.
    ///
    /// Returns `None` once none is left, otherwise why some may still be:
    /// the last pass failed, the service is stopping, or `until` came first,
    /// the fold then going on.
    ///
    /// # Errors
    ///
    /// The index catalog could not be read.
    pub(super) fn await_parts_folded(
        self: &Arc<Self>,
        awaited: &dyn Fn(&SelectionPart) -> bool,
        until: Instant,
    ) -> Result<Option<String>, StoreError> {
        let store = LocalIndexStore::new(self.env.engine());
        let page_bytes = self.config.read().maintenance_page_bytes;
        let mut requested = false;
        loop {
            // Both before the parts are read: a part dropped after the read
            // has moved the progress, and one dropped by the deadline is seen.
            let seen = self.folding.state.lock().progress;
            let late = Instant::now() >= until;
            let left = store.definitions_with_part(
                |p| p.state != PartState::Proposed && awaited(p),
                &Arc::new(QueryBudget::new(page_bytes)),
            )?;
            if left.is_empty() {
                return Ok(None);
            }
            if !requested {
                // Also takes up what a pass that ended with an error left.
                if let Err(why) = self.request_fold() {
                    return Ok(Some(why));
                }
                requested = true;
            }
            let mut state = self.folding.state.lock();
            if self.stopping.load(core::sync::atomic::Ordering::Acquire) {
                return Ok(Some(STOPPING.into()));
            }
            if late {
                return Ok(Some("the fold goes on in the background".into()));
            }
            if state.progress != seen {
                continue;
            }
            if !state.running {
                // The pass asked for is over, and the parts were read after it.
                return Ok(Some(state.left.clone().unwrap_or_else(|| {
                    "the fold ended with parts concluded since".into()
                })));
            }
            coordinode_core::blocking::may_block(|| {
                self.folding.moved.wait_until(&mut state, until)
            });
        }
    }

    /// The executor: a pass for the requests made before it, until none is
    /// left or the service stops.
    fn fold_as_asked(&self) {
        let mut state = self.folding.state.lock();
        while state.asked && !self.stopping.load(core::sync::atomic::Ordering::Acquire) {
            state.asked = false;
            let left = parking_lot::MutexGuard::unlocked(&mut state, || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.fold_parts()))
                    .unwrap_or_else(|panic| Some(panic_message(&*panic)))
            });
            state.left = left;
            self.folding.signal(&mut state);
        }
        state.running = false;
        self.folding.signal(&mut state);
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
            dropped: Some(&|| self.folding.signal(&mut self.folding.state.lock())),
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
