//! A thread's wait woken by events only: the change it waits for, the
//! cancellation of its statement, or its end. Nothing here looks again on a
//! timer.

// no-std: a caller-provided parker in place of the thread's own, and
// spin::Mutex for the lists of who waits.
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use parking_lot::{Mutex, MutexGuard};
use smallvec::SmallVec;

use crate::budget::{QueryBudget, Thrown};

/// Those waiting for one event. Each has a place of its own, so one coming to
/// wait never takes another's.
#[derive(Debug, Default)]
pub(crate) struct Waiters {
    /// Places given so far, far below `u64::MAX`: one per wait.
    given: u64,
    /// One waiter at a time is the ordinary case, and allocates nothing.
    waiting: SmallVec<[(u64, Waker); 1]>,
}

impl Waiters {
    /// Give `waker` a place.
    pub(crate) fn enter(&mut self, waker: &Waker) -> u64 {
        self.given += 1;
        self.waiting.push((self.given, waker.clone()));
        self.given
    }

    /// Have `waker` woken at `place` from now on. The waker it replaces is
    /// the caller's to drop once no lock is held.
    pub(crate) fn renew(&mut self, place: u64, waker: &Waker) -> Option<Waker> {
        let (_, held) = self.waiting.iter_mut().find(|(at, _)| *at == place)?;
        (!held.will_wake(waker)).then(|| core::mem::replace(held, waker.clone()))
    }

    /// Give `place` up; `None` when its waiter was woken already. The waker
    /// is the caller's to drop once no lock is held.
    pub(crate) fn leave(&mut self, place: u64) -> Option<Waker> {
        let at = self.waiting.iter().position(|(at, _)| *at == place)?;
        Some(self.waiting.swap_remove(at).1)
    }

    /// Everyone waiting, to be woken once no lock is held.
    pub(crate) fn take(&mut self) -> impl Iterator<Item = Waker> + use<> {
        core::mem::take(&mut self.waiting)
            .into_iter()
            .map(|(_, waker)| waker)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn len(&self) -> usize {
        self.waiting.len()
    }
}

/// Counts the changes of something threads wait on, and wakes them at each.
///
/// Whoever changes it calls [`Self::changed`] once the change can be seen. A
/// waiter reads [`Self::seen`] first, looks at the state, and gives what it
/// read to [`wait_past`], which does not sleep when a change came between.
#[derive(Debug, Default)]
pub struct Changes(Mutex<Counted>);

#[derive(Debug, Default)]
struct Counted {
    count: u64,
    waiters: Waiters,
}

impl Changes {
    /// Record a change and wake everyone waiting for one.
    pub fn changed(&self) {
        let woken = {
            let mut counted = self.0.lock();
            // One per change, far below u64::MAX.
            counted.count += 1;
            counted.waiters.take()
        };
        woken.for_each(Waker::wake);
    }

    /// How many changes were recorded: the mark a wait starts from.
    pub fn seen(&self) -> u64 {
        self.0.lock().count
    }

    /// How many waits for a change are registered now, for a test acting
    /// once one has begun.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn waiting(&self) -> usize {
        self.0.lock().waiters.len()
    }
}

/// A wait's place among those waiting for a change, given up when dropped.
struct Place<'c> {
    changes: &'c Changes,
    at: u64,
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        let left = self.changes.0.lock().waiters.leave(self.at);
        drop(left);
    }
}

/// Park this thread until any of `watched` changes past what its waiter had
/// [seen](Changes::seen), `statement` is cancelled or reaches its deadline,
/// or `until` comes. With nothing watched it is a rest only a stop cuts
/// short.
///
/// Returns without a reason: the caller looks at its state and at its ends
/// again, in the order that tells an outcome before a stop. It may return
/// with nothing changed.
pub fn wait_past(
    watched: &[(&Changes, u64)],
    until: Option<Instant>,
    statement: Option<&QueryBudget>,
) {
    let mut parking = Parking::new(until, statement);
    let mut places = SmallVec::<[Place<'_>; 2]>::new();
    for &(changes, seen) in watched {
        let mut counted = changes.0.lock();
        // Compared under the lock a change is counted under: one that came
        // since is seen here, a later one finds the place.
        if counted.count != seen {
            return;
        }
        let at = counted.waiters.enter(&parking.waker);
        places.push(Place { changes, at });
    }
    if parking.armed() {
        crate::blocking::may_block(|| parking.park());
    }
}

/// Release `guard` and park this thread until `register`'s waker is woken (by
/// whoever changes what the caller waits for, under the same lock), `stop`'s
/// command is cancelled, or `until`, when the wait has an end of its own, or
/// the command's deadline passes; then take the lock again and `unregister`.
/// Returns whether that end came. The waker is registered and the
/// cancellation looked at before the lock is released, and a wake landing
/// before the park is kept by the park token, so none is lost; a spurious
/// return is answered by the caller's loop looking again.
pub fn park<T>(
    guard: &mut MutexGuard<'_, T>,
    register: impl FnOnce(&mut T, Waker),
    unregister: impl FnOnce(&mut T),
    until: Option<Instant>,
    stop: Option<&QueryBudget>,
) -> bool {
    let mut parking = Parking::new(until, stop);
    register(guard, parking.waker.clone());
    if parking.armed() {
        MutexGuard::unlocked(guard, || parking.park());
    }
    unregister(guard);
    parking.over()
}

/// Wakes the thread that parks.
struct ThreadWaker(std::thread::Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// One wait of this thread: what wakes it, and when it ends by itself.
struct Parking<'b> {
    waker: Waker,
    end: Option<Instant>,
    /// Kept for the whole wait: dropped, it gives its place up.
    thrown: Option<Thrown<'b>>,
}

impl<'b> Parking<'b> {
    fn new(until: Option<Instant>, statement: Option<&'b QueryBudget>) -> Self {
        let deadline = statement
            .and_then(QueryBudget::time_left_nanos)
            .and_then(|left| Instant::now().checked_add(Duration::from_nanos(left)));
        Self {
            waker: Waker::from(Arc::new(ThreadWaker(std::thread::current()))),
            end: deadline.into_iter().chain(until).min(),
            thrown: statement.map(QueryBudget::cancelled),
        }
    }

    /// Register for the statement's cancellation: whether there is still
    /// something to park for.
    fn armed(&mut self) -> bool {
        let cancelled = self.thrown.as_mut().is_some_and(|thrown| {
            core::pin::Pin::new(thrown).poll(&mut Context::from_waker(&self.waker))
                == Poll::Ready(())
        });
        !cancelled && !self.over()
    }

    fn over(&self) -> bool {
        self.end.is_some_and(|end| Instant::now() >= end)
    }

    fn park(&self) {
        #[cfg(any(test, feature = "test-hooks"))]
        PARKS.with(|parks| parks.set(parks.get() + 1));
        match self.end {
            // Saturating by design: an end already passed leaves no time.
            Some(end) => {
                std::thread::park_timeout(end.saturating_duration_since(Instant::now()));
            }
            None => std::thread::park(),
        }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
std::thread_local! {
    static PARKS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// How many times waits on this thread parked, for tests telling a wait woken
/// by its events from one that polls.
#[cfg(any(test, feature = "test-hooks"))]
pub fn parks() -> usize {
    PARKS.with(core::cell::Cell::get)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
