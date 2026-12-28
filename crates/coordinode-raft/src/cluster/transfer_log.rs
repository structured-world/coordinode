//! Test builds only: what became of the snapshot transfers of this process.

use core::sync::atomic::{AtomicU64, Ordering};

/// Snapshot calls a member began to answer.
pub(crate) static RECEIVED: AtomicU64 = AtomicU64::new(0);
/// Of those, the ones still answered.
pub(crate) static OPEN: AtomicU64 = AtomicU64::new(0);
/// Why each snapshot sent and not taken failed at its sender.
pub(crate) static FAILED: parking_lot::Mutex<Vec<String>> = parking_lot::Mutex::new(Vec::new());

/// A snapshot call being answered, until it is answered or given up.
pub(crate) struct Call(());

impl Call {
    pub(crate) fn begin() -> Self {
        OPEN.fetch_add(1, Ordering::SeqCst);
        RECEIVED.fetch_add(1, Ordering::SeqCst);
        Self(())
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        OPEN.fetch_sub(1, Ordering::SeqCst);
    }
}
