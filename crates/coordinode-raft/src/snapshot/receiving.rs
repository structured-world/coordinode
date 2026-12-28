//! One leader's snapshot received at a time.
//!
//! A receive writes a store beside the member's own, so two at once cost the
//! disk twice for one install. A leader that sends again has given its former
//! transfer up, and a newer leader's snapshot is the one to take: the latest
//! transfer ends the one before it and begins once that one's files are gone.
//! A transfer openraft has been handed cannot be ended; the next one waits
//! until it is installed.

use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use coordinode_storage::engine::store_transfer::ReceivedStore;
use tokio::sync::{Mutex, OwnedMutexGuard, watch};

use crate::storage::Vote;

/// The transfers of one group's snapshot to this member.
#[derive(Default)]
pub(crate) struct Receiving {
    latest: watch::Sender<Latest>,
    slot: Arc<Mutex<()>>,
}

/// The last transfer admitted.
#[derive(Clone, Copy, Default)]
struct Latest {
    /// Its place among them all.
    number: u64,
    /// Its leader's vote; `None` before any.
    vote: Option<Vote>,
}

/// One admitted transfer.
pub(crate) struct Transfer {
    number: u64,
    latest: watch::Receiver<Latest>,
    slot: Arc<Mutex<()>>,
}

/// The right to hold a received store, until dropped.
#[derive(Debug)]
pub(crate) struct Slot(#[expect(dead_code, reason = "held")] OwnedMutexGuard<()>);

impl Receiving {
    /// Admit the transfer of a leader with `vote`, which ends the one before
    /// it; `None` when that one is of a newer leader, and goes on.
    pub(crate) fn admit(&self, vote: Vote) -> Option<Transfer> {
        let mut number = None;
        self.latest.send_if_modified(|latest| {
            if latest.vote.is_some_and(|newest| vote < newest) {
                return false;
            }
            // One per transfer received: never overflows.
            latest.number += 1;
            latest.vote = Some(vote);
            number = Some(latest.number);
            true
        });
        Some(Transfer {
            number: number?,
            latest: self.latest.subscribe(),
            slot: Arc::clone(&self.slot),
        })
    }
}

impl Transfer {
    /// Until a later transfer takes this one's place.
    pub(crate) async fn superseded(&self) {
        let mut latest = self.latest.clone();
        // An error means the group's intake is gone, and this with it.
        drop(latest.wait_for(|latest| latest.number != self.number).await);
    }

    /// The slot, once no other transfer holds a received store.
    pub(crate) async fn slot(&self) -> Slot {
        Slot(Arc::clone(&self.slot).lock_owned().await)
    }
}

/// A received store and the slot it holds, let go once the store is removed.
#[derive(Debug)]
pub(crate) struct Staged {
    // Dropped in this order.
    pub(crate) store: ReceivedStore,
    pub(crate) slot: Slot,
}

/// Whether anybody still waits for a receive running on a blocking thread:
/// not once the [`Waiting`] made with it is dropped.
#[derive(Clone)]
pub(crate) struct GivenUp(Arc<AtomicBool>);

/// Held by who waits for a receive.
pub(crate) struct Waiting(Arc<AtomicBool>);

impl GivenUp {
    pub(crate) fn watch() -> (Waiting, Self) {
        let given_up = Arc::new(AtomicBool::new(false));
        (Waiting(Arc::clone(&given_up)), Self(given_up))
    }

    pub(crate) fn is_set(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
