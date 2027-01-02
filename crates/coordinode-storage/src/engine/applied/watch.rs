//! What lands under a view while one operation reads it.
//!
//! A view at snapshot S holds every entry stamped below S, and entries need
//! not land in the order of their stamps: a commit numbered before S can
//! still be applying, and a member of a group applies entries as its log
//! hands them over. Two reads of one view can therefore differ by such an
//! entry, and one read of several keys can hold half of it. An operation
//! that has to answer from one state of the store keeps its own place in the
//! feed from before its first read: from the events queued past it, it
//! learns which keys such entries wrote, and reads those again. The feed
//! keeps nothing for it and no apply looks at it.

use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, QueryBudget};

use super::{AppliedEvent, AppliedPosition, PendingKeys, Subscriber};

/// One operation's place in the events of a retained subscription, for the
/// entries that land under its view.
#[derive(Debug)]
pub struct AppliedWatch {
    subscriber: Arc<Subscriber>,
    /// The view holds the entries stamped below it.
    below: u64,
    /// Every event numbered up to it is accounted for: in the store before
    /// the watch opened, or reported.
    seen: u64,
    /// The events reported while their writes were still landing.
    landing: Vec<u64>,
}

impl AppliedPosition {
    /// Watch the entries stamped below `below` land. Whatever landed whole
    /// before this call is in every read made after it; whatever a read made
    /// after it can see besides is reported by [`AppliedWatch::landed`].
    pub fn watch(&self, below: u64) -> AppliedWatch {
        // Under the queue's lock with the place read: an entry released
        // before is whole and before it, one released after is compared with
        // this view.
        let mut queue = self.0.queue.lock();
        queue.watches += 1;
        queue.watched_below = queue.watched_below.max(below);
        AppliedWatch {
            // The unbroken published prefix: an entry still landing is after
            // it, and so is reported.
            seen: queue.published(),
            subscriber: Arc::clone(&self.0),
            below,
            landing: Vec::new(),
        }
    }
}

impl AppliedWatch {
    /// The keys of the entries that began to land since the last report,
    /// without waiting: every write a read made before this call could see
    /// and that was not whole when the watch opened is in a report by now.
    /// Such an entry may still be landing, until [`Self::settle`].
    ///
    /// [`PendingKeys::Unknown`] when the events since cannot all be read any
    /// more: one was dropped for lack of room, the partition was replaced, or
    /// the consumer released, before this call, the keys of an entry stamped
    /// below an open watch's view.
    pub fn landed(&mut self) -> PendingKeys {
        let queue = self.subscriber.queue.lock();
        let since = self.seen;
        if queue.staged == since {
            return PendingKeys::Known(Vec::new());
        }
        self.seen = queue.staged;
        if queue.unknown_through > since || queue.keys_gone_through > since {
            // The stamp of a dropped event is not known either.
            if queue.unknown_through > since {
                self.landing
                    .extend(queue.applying.range(since + 1..=queue.unknown_through));
            }
            return PendingKeys::Unknown;
        }
        let first = queue.events.partition_point(|(seq, _)| *seq <= since);
        let mut landed = Vec::new();
        for (seq, event) in queue.events.range(first..) {
            // A replacement is among the unknown.
            let AppliedEvent::Keys {
                commit_ts, keys, ..
            } = event
            else {
                continue;
            };
            if *commit_ts >= self.below || keys.is_empty() {
                continue;
            }
            landed.push(Arc::clone(keys));
            if queue.applying.contains(seq) {
                self.landing.push(*seq);
            }
        }
        PendingKeys::Known(landed)
    }

    /// Wait until every entry reported so far is whole in the store. Each
    /// wait is for one entry already landing here, ended by its publication;
    /// no other entry wakes it, and none that landed since is waited for.
    ///
    /// # Errors
    ///
    /// The stop of `budget`: its deadline or cancellation.
    pub fn settle(&mut self, budget: &QueryBudget) -> Result<(), BudgetStop> {
        let mut queue = self.subscriber.queue.lock();
        for seq in self.landing.drain(..) {
            while queue.applying.contains(&seq) {
                budget.check()?;
                // Far below u64::MAX: one per wait.
                queue.last_wait += 1;
                let wait = queue.last_wait;
                coordinode_core::wait::park(
                    &mut queue,
                    |queue, waker| {
                        queue.awaited.insert((seq, wait), waker);
                    },
                    |queue| {
                        queue.awaited.remove(&(seq, wait));
                    },
                    None,
                    Some(budget),
                );
            }
        }
        Ok(())
    }
}

impl Drop for AppliedWatch {
    fn drop(&mut self) {
        let mut queue = self.subscriber.queue.lock();
        // Counted up as this watch opened.
        queue.watches -= 1;
        if queue.watches == 0 {
            queue.watched_below = 0;
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;
