//! A command's wait under a table lock, woken by events only: the change it
//! waits for, its cancellation, or its end.

use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Wake, Waker};
use std::time::{Duration, Instant};

use coordinode_core::budget::QueryBudget;
use parking_lot::MutexGuard;

/// Wakes the thread parked in [`park`].
struct ThreadWaker(std::thread::Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

#[cfg(test)]
std::thread_local! {
    /// How many times waits on this thread parked, for tests telling a wait
    /// woken by its events from one that polls.
    pub(crate) static PARKS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Release `guard` and park this thread until `register`'s waker is woken (by
/// whoever changes what the caller waits for, under the same lock), `stop`'s
/// command is cancelled, or `until`, when the wait has an end of its own, or
/// the command's deadline passes; then take the lock again and `unregister`.
/// Returns whether that end came. The waker is registered and the
/// cancellation looked at before the lock is released, and a wake landing
/// before the park is kept by the park token, so none is lost; a spurious
/// return is answered by the caller's loop looking again.
pub(crate) fn park<T>(
    guard: &mut MutexGuard<'_, T>,
    register: impl FnOnce(&mut T, Waker),
    unregister: impl FnOnce(&mut T),
    until: Option<Instant>,
    stop: Option<&QueryBudget>,
) -> bool {
    let deadline = stop
        .and_then(QueryBudget::time_left_nanos)
        .and_then(|left| Instant::now().checked_add(Duration::from_nanos(left)));
    let wake = deadline.into_iter().chain(until).min();
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    register(guard, waker.clone());
    let cancelled = stop.is_some_and(|stop| {
        let mut thrown = stop.cancelled();
        std::pin::Pin::new(&mut thrown)
            .poll(&mut Context::from_waker(&waker))
            .is_ready()
    });
    let over = || wake.is_some_and(|wake| Instant::now() >= wake);
    if !cancelled && !over() {
        #[cfg(test)]
        PARKS.with(|parks| parks.set(parks.get() + 1));
        MutexGuard::unlocked(guard, || match wake {
            Some(wake) => {
                std::thread::park_timeout(wake.saturating_duration_since(Instant::now()));
            }
            None => std::thread::park(),
        });
    }
    unregister(guard);
    over()
}
