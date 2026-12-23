//! Wakes the workers of the indexes kept outside the store (full-text,
//! vector) when the catalog changes what a label's carriers are.
//!
//! Those workers follow the node writes applied on this member; a change of
//! what a type implies writes no node, only label schemas and the label
//! lookup's definition. [`CatalogWatch`] follows the applied Schema entries
//! and nudges each worker when one of them writes a label schema or an index
//! definition, so the worker brings its indexes to the new interpretations
//! without waiting for an unrelated write.
//!
//! An entry is handed out once applied, which can be before its commit is no
//! longer in flight, and a snapshot stays below every commit in flight. The
//! watch therefore nudges only once no commit at or below the entry is: a
//! worker nudged before would read the catalog without the change and sleep,
//! with nothing left to wake it.

use std::sync::Arc;

use coordinode_storage::engine::applied::{
    AppliedEvent, AppliedNudge, AppliedStop, AppliedWaitEnd,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::pending::ViewScope;

/// Queue of applied Schema events the watch may fall behind on; a full queue
/// arrives as "replaced", which nudges as well.
const QUEUE: usize = 256;

/// Whether a write of the Schema key `key` may change a label's carriers.
fn changes_carriers(key: &[u8]) -> bool {
    key.starts_with(b"schema:label")
        || key.starts_with(coordinode_modality::IndexDefinition::SCHEMA_PREFIX)
}

/// The changes the workers are owed a wake-up for, by commit timestamp.
#[derive(Debug, Default)]
struct Wakes {
    /// The change waited for now.
    owed: Option<u64>,
    /// The last one applied since: kept apart, so changes that keep coming
    /// never put the first one off.
    later: Option<u64>,
}

impl Wakes {
    /// Note the changes of `first` and of the events `next` still holds, at
    /// most [`QUEUE`] in all: a schema written without a pause must not keep
    /// the watch from the wake-up already due. `now` stamps an event that
    /// names no change.
    fn take_portion(
        &mut self,
        first: AppliedEvent,
        next: impl FnMut() -> Option<AppliedEvent>,
        now: impl Fn() -> u64,
    ) {
        for event in std::iter::once(first)
            .chain(std::iter::from_fn(next))
            .take(QUEUE)
        {
            let change = match event {
                AppliedEvent::Keys {
                    keys, commit_ts, ..
                } => keys
                    .iter()
                    .any(|key| changes_carriers(key))
                    .then_some(commit_ts),
                // A command or a replaced partition: which keys changed, and
                // when, is not known, only that it was before now.
                AppliedEvent::Replaced => Some(now()),
            };
            if self.owed.is_none() {
                self.owed = change;
            } else {
                self.later = self.later.max(change);
            }
        }
    }
}

/// The watch thread, stopped and joined when dropped.
pub(crate) struct CatalogWatch {
    stop: AppliedStop,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl CatalogWatch {
    /// Follow `engine`'s applied Schema entries, nudging every one of
    /// `workers` once an entry that may change a label's carriers is in the
    /// view they read the catalog at.
    pub(crate) fn spawn(engine: &Arc<StorageEngine>, workers: Vec<AppliedNudge>) -> Self {
        // Changes only: a rise of the closed bound writes no schema.
        let applied = engine.subscribe_applied_changes(Partition::Schema, QUEUE);
        let stop = applied.stopper();
        let stopped = stop.clone();
        let engine = Arc::clone(engine);
        let pending = Arc::clone(engine.pending_commits());
        let thread = std::thread::Builder::new()
            .name("catalog-watch".to_string())
            .spawn(move || {
                let mut wakes = Wakes::default();
                loop {
                    // A wait hands out a queued event before it looks at the
                    // stop, which events that keep coming would put off.
                    if stopped.is_stopped() {
                        return;
                    }
                    let first = match wakes.owed {
                        // Asleep until a Schema entry applies.
                        None => applied.next(None),
                        Some(change)
                            if pending
                                .in_flight_at(change, ViewScope::Deployment)
                                .is_none() =>
                        {
                            for worker in &workers {
                                worker.nudge();
                            }
                            wakes.owed = wakes.later.take();
                            continue;
                        }
                        Some(change) => {
                            let mut landed = pending.complete_at(change, ViewScope::Deployment);
                            match applied.next_or(None, std::pin::Pin::new(&mut landed)) {
                                AppliedWaitEnd::Event(event) => Some(event),
                                AppliedWaitEnd::Ready => continue,
                                AppliedWaitEnd::Interrupted => None,
                            }
                        }
                    };
                    // Nothing nudges the watch: a wait without an event is
                    // its stop.
                    let Some(first) = first else { return };
                    wakes.take_portion(first, || applied.try_next(), || engine.current_seqno());
                }
            })
            .map_err(|e| tracing::error!(%e, "could not start the catalog watch"))
            .ok();
        Self { stop, thread }
    }
}

impl Drop for CatalogWatch {
    fn drop(&mut self) {
        self.stop.stop();
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("the catalog watch panicked");
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
