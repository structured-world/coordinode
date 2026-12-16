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

/// How long a read waits for another thread to take its worker over before
/// it goes on holding the worker: a blocking thread starts well within it,
/// and with none free (every blocking thread taken) the read loses no more.
const HANDOVER: Duration = Duration::from_millis(1);

/// Give the worker up for the rest of the read: its other tasks move to a
/// thread the blocking pool starts for them. A task queued first on the
/// worker, which only the thread holding the worker runs, tells the read the
/// worker was taken over; the read then goes on here off it. With no thread
/// free to take it within [`HANDOVER`], the read takes its worker back and
/// goes on; its waits still step aside. The wait is on this thread's own
/// clock: with the worker in no thread's hands, the runtime's timers stop.
fn give_up_worker() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[cfg(test)]
    tests_support::GAVE_UP.fetch_add(1, Ordering::Relaxed);
    let taken = Arc::new(AtomicBool::new(false));
    let reader = std::thread::current();
    // Detached: run late or never, it only sets a flag nobody reads any more.
    drop(tokio::spawn({
        let taken = Arc::clone(&taken);
        async move {
            taken.store(true, Ordering::Release);
            reader.unpark();
        }
    }));
    tokio::task::block_in_place(|| {
        let until = Instant::now() + HANDOVER;
        while !taken.load(Ordering::Acquire) {
            match until.checked_duration_since(Instant::now()) {
                Some(left) if !left.is_zero() => std::thread::park_timeout(left),
                _ => break,
            }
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
