//! Which interpretation of a label an index maintained outside the store
//! (full-text, vector) answers with while a change of what a type implies
//! keeps the label's carriers apart.
//!
//! Such an index records the interpretations its documents were written
//! under: the base its shared and retired documents hold, and while it
//! follows a change, the candidate its shared and gained documents hold,
//! once every stored node was written in its scope. A reader brings the
//! label's carriers as its own view of the catalog has them. The index
//! answers a reader whose carriers are one of those, leaving the other's
//! own documents out; any other reader, however its view relates in time,
//! is read from the store instead.

use core::sync::atomic::{AtomicBool, Ordering};

use coordinode_search::tantivy::Scope;
use coordinode_storage::engine::applied::AppliedNudge;

use super::membership::LabelCarriers;

/// How an index answers a reader of one view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    /// Every document it holds belongs to the reader's interpretation.
    Whole,
    /// Its documents of this scope do not belong to the reader's
    /// interpretation and are left out.
    Without(Scope),
    /// It is being prepared for the reader's interpretation and does not
    /// hold it whole yet: the reader is refused as not ready, never
    /// answered by reading every node instead.
    Preparing,
    /// It does not hold the reader's interpretation: every node is read
    /// from the store instead.
    Unable,
}

/// The interpretations an index's documents were written under. `None`
/// inside for a label without an identity, which no node carries.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Held {
    /// What the shared and retired documents hold; `None` until the index
    /// is first built, and while its retired documents are being removed.
    pub base: Option<Option<LabelCarriers>>,
    /// While the index follows a change: what the shared and gained
    /// documents hold, and whether every stored node has been written in
    /// its scope since, without which the gained documents are partial.
    pub candidate: Option<(Option<LabelCarriers>, bool)>,
}

impl Held {
    /// An index built under `base` alone.
    pub fn built(base: Option<LabelCarriers>) -> Self {
        Self {
            base: Some(base),
            candidate: None,
        }
    }
}

/// A label's carriers in force and with every published candidate put in
/// force, of one catalog state.
pub type BothCarriers = (Option<LabelCarriers>, Option<LabelCarriers>);

/// Whether an index holding `held` answers readers of both `in_force` and
/// `candidate`, the label's carriers before and after a change of what a
/// type implies: always when the change leaves them alone, otherwise once
/// it holds the facts in force and every stored node was written in the
/// candidate's scope.
pub fn prepared(
    held: &Held,
    in_force: &Option<LabelCarriers>,
    candidate: &Option<LabelCarriers>,
) -> bool {
    in_force == candidate
        || (held.base.as_ref() == Some(in_force)
            && held
                .candidate
                .as_ref()
                .is_some_and(|(c, prepared)| *prepared && c == candidate))
}

/// Why an index was not brought in line with the catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FollowError {
    /// The store could not be read: a later look may succeed with nothing
    /// written meanwhile.
    Unread(String),
    /// The index does not take what was read: another look meets the same
    /// until something is written.
    Refused(String),
}

impl FollowError {
    /// The failure of the store call that was to do `what`.
    pub fn of_store(what: &str, e: &coordinode_modality::StoreError) -> Self {
        use coordinode_modality::StoreError;
        use coordinode_storage::error::StorageError;
        let why = format!("{what}: {e}");
        match e {
            // Damaged data reads no better the next time.
            StoreError::Storage(
                StorageError::ChecksumMismatch { .. } | StorageError::Serialization(_),
            ) => Self::Refused(why),
            StoreError::Storage(_) => Self::Unread(why),
            _ => Self::Refused(why),
        }
    }

    /// The failure to view the field dictionary: a storage call that failed
    /// comes as a failed registration, any other is what the stored bindings
    /// say.
    pub fn of_dictionary(e: &coordinode_core::graph::intern::DictionaryError) -> Self {
        use coordinode_core::graph::intern::DictionaryError;
        let why = format!("read the field dictionary: {e}");
        match e {
            DictionaryError::Registration(_) => Self::Unread(why),
            _ => Self::Refused(why),
        }
    }

    /// Whether another look may succeed with nothing written meanwhile.
    pub fn is_unread(&self) -> bool {
        matches!(self, Self::Unread(_))
    }
}

/// What `read` gives, read once more at once when the store could not be
/// read; anything else it failed with stands.
///
/// # Errors
///
/// What the last read failed with.
pub fn read_again_if_unread<T>(
    read: impl Fn() -> Result<T, FollowError>,
) -> Result<T, FollowError> {
    match read() {
        Err(FollowError::Unread(_)) => read(),
        ended => ended,
    }
}

impl core::fmt::Display for FollowError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Unread(why) | Self::Refused(why) => f.write_str(why),
        }
    }
}

impl From<FollowError> for String {
    fn from(e: FollowError) -> Self {
        match e {
            FollowError::Unread(why) | FollowError::Refused(why) => why,
        }
    }
}

/// The pause after the second look in a row that failed; each further one
/// doubles it. The first is followed by none.
const FIRST_PAUSE: core::time::Duration = core::time::Duration::from_millis(50);

/// The longest pause between two looks somebody waits for: a store that
/// reads again is noticed well within the wait of a query.
const LONGEST_PAUSE: core::time::Duration = core::time::Duration::from_secs(1);

/// The pause before the next look once `failures` in a row failed.
fn pause_after(failures: u32) -> core::time::Duration {
    match failures.checked_sub(2) {
        None => core::time::Duration::ZERO,
        // Saturated on purpose: past the longest pause every value is it.
        Some(doublings) => FIRST_PAUSE
            .saturating_mul(2u32.saturating_pow(doublings))
            .min(LONGEST_PAUSE),
    }
}

/// The looks at the catalog that failed in a row.
#[derive(Debug, Default)]
struct FailedLooks {
    count: u32,
    /// When the next may be asked for; `None` with none failed.
    ask_from: Option<std::time::Instant>,
}

/// The step a test runs when a caller waiting for an index parks, taken by
/// the next one to: under the lock the changes are told through, so what the
/// test does once told finds the caller waiting.
#[cfg(any(test, feature = "test-hooks"))]
pub static ON_HELD_WAIT: parking_lot::Mutex<Option<super::lifecycle::ProofHook>> =
    parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn on_held_wait() {
    let hook = ON_HELD_WAIT.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// Counts the changes of what a registry's indexes hold, so a caller
/// waiting for one to hold an interpretation sleeps until something
/// changed rather than asking again on a timer.
///
/// It also carries the way back to the indexes' maintainer. A change of the
/// catalog wakes the maintainer once; when it could not read the store
/// then, whoever waits for an index to follow the change asks it to look
/// again ([`Self::ask_again`]), and nothing looks while nobody waits.
#[derive(Debug, Default)]
pub struct HeldChanges {
    count: parking_lot::Mutex<u64>,
    changed: parking_lot::Condvar,
    /// The maintainer's last look failed, and nobody asked for another yet.
    look_failed: AtomicBool,
    failed_looks: parking_lot::Mutex<FailedLooks>,
    maintainer: parking_lot::Mutex<Option<AppliedNudge>>,
}

impl HeldChanges {
    /// Have `maintainer` woken by those who ask for another look.
    pub fn maintained_by(&self, maintainer: AppliedNudge) {
        *self.maintainer.lock() = Some(maintainer);
    }

    /// Record how the maintainer's look at the catalog ended: `unread` when
    /// the store could not be read, the one failure another look may mend.
    /// It wakes every waiter, for one of them to ask for the next.
    pub fn looked(&self, unread: bool) {
        {
            let mut failed = self.failed_looks.lock();
            if unread {
                // Saturated on purpose: only the length of the pause reads
                // it, which is at its longest far below.
                failed.count = failed.count.saturating_add(1);
                failed.ask_from = Some(std::time::Instant::now() + pause_after(failed.count));
            } else {
                *failed = FailedLooks::default();
            }
            self.look_failed.store(unread, Ordering::Release);
        }
        if unread {
            self.changed();
        }
    }

    /// Have the maintainer look at the catalog again if its last look failed
    /// and nobody asked since. For a caller the indexes cannot answer, never
    /// on the way of one they do.
    ///
    /// Looks that keep failing are asked for ever further apart, whoever
    /// asks: until the next is due nothing is asked, and the time left is
    /// returned for a caller that waits to ask again then.
    pub fn ask_again(&self) -> Option<core::time::Duration> {
        // Read first: with nothing owed, the callers share the flag.
        if !self.look_failed.load(Ordering::Relaxed) {
            return None;
        }
        let due = self.failed_looks.lock().ask_from;
        let left = due.map_or(core::time::Duration::ZERO, |due| {
            due.saturating_duration_since(std::time::Instant::now())
        });
        if !left.is_zero() {
            return Some(left);
        }
        if self.look_failed.swap(false, Ordering::AcqRel) {
            self.look();
        }
        None
    }

    /// Have the maintainer, if there is one yet, look at the catalog: its
    /// first look comes as it starts.
    pub fn look(&self) {
        if let Some(maintainer) = &*self.maintainer.lock() {
            maintainer.nudge();
        }
    }

    /// Record a change and wake every waiter.
    pub fn changed(&self) {
        let mut count = self.count.lock();
        // One per change of an index, far below u64::MAX.
        *count += 1;
        self.changed.notify_all();
    }

    /// How many changes were recorded: the mark a wait starts from.
    pub fn seen(&self) -> u64 {
        *self.count.lock()
    }

    /// Have every waiter look again with no change recorded: one of them was
    /// cancelled.
    pub(crate) fn wake(&self) {
        let _count = self.count.lock();
        self.changed.notify_all();
    }

    /// Wait until a change after `seen` is recorded, `limit` passed or the
    /// waiter is woken by a cancellation; returns the count then. A waiter
    /// whose `cancelled` was thrown does not wait.
    pub fn wait_past(
        &self,
        seen: u64,
        limit: core::time::Duration,
        cancelled: Option<&coordinode_core::budget::Thrown<'_>>,
    ) -> u64 {
        let mut count = self.count.lock();
        // Read under the lock the wake takes: one thrown after this finds
        // the waiter parked.
        let given_up = cancelled.is_some_and(coordinode_core::budget::Thrown::is_thrown);
        if *count == seen && !given_up {
            #[cfg(any(test, feature = "test-hooks"))]
            on_held_wait();
            coordinode_core::blocking::may_block(|| self.changed.wait_for(&mut count, limit));
        }
        *count
    }
}

/// How an index holding `held` answers a reader for whom the label's
/// carriers are `reader`.
pub fn answer(reader: Option<&LabelCarriers>, held: &Held) -> Answer {
    let is = |carriers: &Option<LabelCarriers>| carriers.as_ref() == reader;
    match (&held.base, &held.candidate) {
        (Some(base), None) if is(base) => Answer::Whole,
        (Some(base), Some(_)) if is(base) => Answer::Without(Scope::Gained),
        (_, Some((candidate, true))) if is(candidate) => Answer::Without(Scope::Retired),
        (_, Some((candidate, false))) if is(candidate) => Answer::Preparing,
        _ => Answer::Unable,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
