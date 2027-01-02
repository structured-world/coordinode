//! Folding of the parts concluded changes of what a type implies left in
//! the indexes, on one executor of the service, started when asked for.
//!
//! It takes no seat among the builds and holds up no outcome: a commit in
//! flight may hold a fold back for as long as it stays in flight, while the
//! change is in force and readers are correct over its parts.

use std::sync::Arc;
use std::time::Instant;

use coordinode_core::budget::{BudgetStop, QueryBudget, Thrown};
use coordinode_modality::{LocalIndexStore, PartState, SelectionPart, StoreError};

use super::{Shared, panic_message};
use crate::index::build::BackfillError;
use crate::index::reconcile::{Fold, FoldTurns, FoldsHeld};

/// Whether a fold is asked for and how far the folding is.
#[derive(Default)]
pub(super) struct FoldRequests {
    state: parking_lot::Mutex<State>,
    /// Signalled, under `state`, when a part is dropped, when a pass ends
    /// and when the executor does.
    moved: parking_lot::Condvar,
    /// Where the fold stands aside for a change of the definitions it
    /// rewrites.
    turns: FoldTurns,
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
        {
            let _state = self.state.lock();
            self.moved.notify_all();
        }
        self.turns.wake();
    }

    /// [`Self::signal`] for a caller that does not hold the state.
    pub(super) fn moved_on(&self) {
        self.signal(&mut self.state.lock());
    }

    /// Have every waiter look again at the parts left.
    fn signal(&self, state: &mut State) {
        state.progress += 1;
        self.moved.notify_all();
    }
}

/// Wakes the waiters of a fold when the call one of them waits for is
/// cancelled: that one ends its wait, the others look again and go on. Weak:
/// a switch its caller keeps does not keep the service, and with it the
/// storage, open.
struct WakeOnCancel(std::sync::Weak<Shared>);

impl std::task::Wake for WakeOnCancel {
    fn wake(self: Arc<Self>) {
        if let Some(shared) = self.0.upgrade() {
            shared.folding.moved_on();
        }
    }
}

/// Wake the waiters of a fold once `cancelled` resolves, for as long as it is
/// kept. Taken before the lock of the folding: a switch thrown meanwhile may
/// take that lock at once. One already thrown wakes nobody, and the waiter
/// finds it so ([`Thrown::is_thrown`]) before it parks.
fn wake_on_cancel(shared: &Arc<Shared>, cancelled: &mut Thrown<'_>) {
    let waker = std::task::Waker::from(Arc::new(WakeOnCancel(Arc::downgrade(shared))));
    let mut cx = std::task::Context::from_waker(&waker);
    let thrown = std::future::Future::poll(std::pin::Pin::new(cancelled), &mut cx);
    debug_assert!(thrown.is_pending() || cancelled.is_thrown());
}

const STOPPING: &str = "the index build service is shutting down";

impl super::IndexBuildService {
    /// Have the fold of concluded parts stand aside for one change of what a
    /// type implies, for as long as the answer is kept: it rewrites the same
    /// definitions, once for every part it drops. Taken before the change
    /// reads the catalog and dropped before anything waits for a fold.
    /// Returns once the step asked for before it has ended, within the time a
    /// catalog change waits for the commits it overlaps: the fold goes on by a
    /// step between changes that leave no gap.
    pub fn hold_folds(&self) -> FoldsHeld<'_> {
        self.shared.hold_folds()
    }
}

impl Shared {
    /// [`IndexBuildService::hold_folds`](super::IndexBuildService::hold_folds).
    pub(super) fn hold_folds(&self) -> FoldsHeld<'_> {
        self.folding
            .turns
            .hold(crate::executor::runner::CATALOG_ADMISSION_WAIT)
    }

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
    /// [`BudgetStop::Cancelled`] once `cancelled` resolves, the fold going
    /// on; the index catalog could not be read.
    pub(super) fn await_parts_folded(
        self: &Arc<Self>,
        awaited: &dyn Fn(&SelectionPart) -> bool,
        until: Instant,
        mut cancelled: Option<Thrown<'_>>,
    ) -> Result<Option<String>, StoreError> {
        if let Some(cancelled) = &mut cancelled {
            wake_on_cancel(self, cancelled);
        }
        let store = LocalIndexStore::new(self.env.engine());
        let page_bytes = self.config.read().maintenance_page_bytes;
        let mut requested = false;
        // Whether the parts were read again for progress met past `until`.
        let mut reread_late = false;
        loop {
            // All before the parts are read: a part dropped after the read
            // has moved the progress, one dropped by the deadline is seen,
            // and a cancellation after the look at it moves the progress.
            let seen = self.folding.state.lock().progress;
            if cancelled.as_ref().is_some_and(Thrown::is_thrown) {
                return Err(StoreError::Budget(BudgetStop::Cancelled));
            }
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
            // Moved while the parts were read, so what was read may be gone.
            // Past `until` they are read once more, not for as long as the
            // fold keeps moving on parts nobody here waits for.
            if state.progress != seen && !reread_late {
                reread_late = late;
                continue;
            }
            if late {
                return Ok(Some("the fold goes on in the background".into()));
            }
            if !state.running {
                // The pass asked for is over, and the parts were read after it.
                return Ok(Some(state.left.clone().unwrap_or_else(|| {
                    "the fold ended with parts concluded since".into()
                })));
            }
            // Under the lock every signal takes: whoever the hook tells moves
            // nothing before this waiter is parked.
            #[cfg(any(test, feature = "test-hooks"))]
            super::on_fold_wait();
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
            dropped: Some(&|| self.folding.moved_on()),
            turns: Some(&self.folding.turns),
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
