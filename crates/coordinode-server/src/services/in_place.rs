//! A read run in place on the asynchronous worker that admitted it.
//!
//! A read served from the block cache is done in microseconds: passing it to
//! the blocking pool and back costs more than running it, and while the pool
//! is busy it waits behind work it does not depend on. So an admitted read is
//! run where it is, in a [`coordinode_core::blocking`] section: where it
//! would wait on a device, on another thread's state or on a lock, the
//! worker's other tasks move to another thread first, and once it has run
//! its portion the worker is given up for the rest of it. The read keeps its
//! stack throughout, and with it its snapshot, its slot, its cancel switch
//! and its deadline; nothing of it runs twice.

use std::time::{Duration, Instant};

use coordinode_core::blocking::{Hooks, Section};

/// How long a read runs on its worker before it gives the worker up: well
/// past a read served from the cache (tens of microseconds), short enough
/// that the worker's other tasks are not held back noticeably by one that is
/// not.
const PORTION: Duration = Duration::from_micros(250);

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
    let _section = Section::enter(Hooks {
        step_aside,
        give_up_worker,
        clock: monotonic_nanos,
        // Nanoseconds since the process started, far below u64::MAX.
        portion_ends: monotonic_nanos() + PORTION.as_nanos() as u64,
    });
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

/// Give the worker up for the rest of the read: its other tasks move to
/// another thread, which is told to run a task queued on it first; once that
/// task has run, the worker is that thread's, and the read goes on here off
/// it. Should another worker take the task first, the read may get its worker
/// back, and its waits still step aside.
fn give_up_worker() {
    #[cfg(test)]
    tests_support::GAVE_UP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let taken = tokio::spawn(async {});
    tokio::task::block_in_place(|| {
        if let Err(e) = tokio::runtime::Handle::current().block_on(taken) {
            tracing::debug!(error = %e, "the task telling a worker was taken over is lost");
        }
    });
}

/// Nanoseconds on this process's monotonic clock.
fn monotonic_nanos() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    // A process does not run for 584 years.
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// What tests of the callers observe of reads run in place.
#[cfg(test)]
pub(crate) mod tests_support {
    use std::sync::atomic::AtomicUsize;

    /// Reads run in place.
    pub(crate) static RAN_IN_PLACE: AtomicUsize = AtomicUsize::new(0);
    /// Waits that stepped aside.
    pub(crate) static STEPPED_ASIDE: AtomicUsize = AtomicUsize::new(0);
    /// Workers given up.
    pub(crate) static GAVE_UP: AtomicUsize = AtomicUsize::new(0);
}
