//! Keeping entries a leader sends out of the way of a snapshot install.
//!
//! On an endpoint with a hard limit an entry reserves its room in the log
//! before the consensus is handed it. An install grows the files of the same
//! endpoint, and the consensus writes no entry it accepts meanwhile until the
//! install is over: the install could take the room of such an entry, whose
//! write would then meet the limit and stop the member. So no entry is on its
//! way to the log while an install runs: those let in before are answered
//! first, and later ones are refused, which their leader answers by sending
//! them again.

use std::sync::Arc;

use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock};

/// Lets requests with entries through to the consensus, or closes the way.
#[derive(Clone, Default)]
pub(crate) struct AppendBoundary(Arc<RwLock<()>>);

/// One request let through, until it is answered.
pub(super) struct Passage(#[expect(dead_code, reason = "held")] OwnedRwLockReadGuard<()>);

/// The way is closed, until dropped.
pub(super) struct AppendsClosed(#[expect(dead_code, reason = "held")] OwnedRwLockWriteGuard<()>);

impl AppendBoundary {
    /// Let a request through; `None` while the way is closed or closing.
    pub(super) fn pass(&self) -> Option<Passage> {
        Arc::clone(&self.0).try_read_owned().ok().map(Passage)
    }

    /// Close the way at once, then wait until every request let through
    /// before is answered. Given up, it is open again.
    pub(super) async fn close(&self) -> AppendsClosed {
        // Fair: once this waits, no reader is let in before it.
        AppendsClosed(Arc::clone(&self.0).write_owned().await)
    }
}
