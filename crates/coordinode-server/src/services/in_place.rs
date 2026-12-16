//! A read run in place on an asynchronous worker.
//!
//! A read served from the block cache is done in microseconds: passing it to
//! the blocking pool and back costs more than running it, and while the pool
//! is busy it waits behind work it does not depend on. So an admitted read is
//! run on the runtime, in a [`coordinode_core::blocking`] section: where it
//! would wait on a device, on another thread's state or on a lock, the
//! worker's other tasks move to another thread first. The read keeps its
//! stack throughout, and with it its snapshot, its slot, its cancel switch
//! and its deadline; nothing of it runs twice.

use coordinode_core::blocking::Section;

/// Whether a read can run in place here: on a worker of a multi-thread
/// runtime, whose other tasks another thread can take over. A current-thread
/// runtime has no other thread to give them to.
pub(crate) fn available() -> bool {
    matches!(
        tokio::runtime::Handle::try_current().map(|h| h.runtime_flavor()),
        Ok(tokio::runtime::RuntimeFlavor::MultiThread)
    )
}

/// Run `read` in place.
pub(crate) fn run<R>(read: impl FnOnce() -> R) -> R {
    let _section = Section::enter(step_aside);
    #[cfg(test)]
    tests_support::RAN_IN_PLACE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    read()
}

/// Run `work`, which may block, with the worker's other tasks moved to
/// another thread.
fn step_aside(work: &mut dyn FnMut()) {
    #[cfg(test)]
    tests_support::STEPPED_ASIDE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    tokio::task::block_in_place(work);
}

/// What tests of the callers observe of reads run in place.
#[cfg(test)]
pub(crate) mod tests_support {
    use std::sync::atomic::AtomicUsize;

    /// Reads run in place.
    pub(crate) static RAN_IN_PLACE: AtomicUsize = AtomicUsize::new(0);
    /// Waits that stepped aside.
    pub(crate) static STEPPED_ASIDE: AtomicUsize = AtomicUsize::new(0);
}
