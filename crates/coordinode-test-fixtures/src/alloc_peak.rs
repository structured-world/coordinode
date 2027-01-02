//! The most bytes a piece of work held at once, counted by the allocator:
//! each allocation is attributed to the allocation group that made it,
//! whichever thread frees it, so a test compares what work really held
//! against what it reserved. Allocations of other threads are not counted,
//! except by [`held_against`], which also counts the rayon pool's.
//!
//! The test binary's global allocator must be the tracking one:
//!
//! ```ignore
//! #[global_allocator]
//! static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
//!     tracking_allocator::Allocator::system();
//! ```
//!
//! Without it nothing is recorded and every peak reads zero.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock, PoisonError};

use tracking_allocator::{
    AllocationGroupId, AllocationGroupToken, AllocationRegistry, AllocationTracker,
};

/// The group being counted, `0` for none.
static COUNTED: AtomicUsize = AtomicUsize::new(0);
/// Bytes the counted group holds now.
static LIVE: AtomicIsize = AtomicIsize::new(0);
/// The most it held at once.
static PEAK: AtomicIsize = AtomicIsize::new(0);

/// Whether [`held_against`] is recording events.
static TRACING: AtomicBool = AtomicBool::new(false);
/// The group [`held_against`] traces, `0` for none.
static TRACED: AtomicUsize = AtomicUsize::new(0);
/// Events claimed since the process started, over every run. Never reset: a
/// thread that took a slot during one run and writes it late writes a
/// position before the next run's, which that run never reads.
static LOGGED: AtomicUsize = AtomicUsize::new(0);
/// Room for this many events of one run; positions wrap around the log.
const LOG_EVENTS: usize = 1 << 21;
/// Words per event: address, signed size, maker, the reservation read at
/// the event, and the event's position plus one, written last, which says
/// the slot holds that event.
const EVENT_WORDS: usize = 5;
/// The events. Allocated once, before any tracing.
static LOG: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
/// The reservation of an event recorded while no run was set to read one:
/// a thread outside the work, late from a run that had ended.
const NO_READING: u64 = u64::MAX;
/// What the work holds reserved now, read at every event.
type Reserved = Arc<dyn Fn() -> u64 + Send + Sync>;
static RESERVED: Mutex<Option<Reserved>> = Mutex::new(None);

struct Peaks;

/// Which thread made a traced allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Maker {
    /// The thread running the traced work.
    Traced,
    /// A thread of the rayon pool, by its index.
    Rayon(usize),
    /// Any other thread: not counted.
    Other,
}

impl Maker {
    fn encode(self) -> u64 {
        match self {
            Self::Other => 0,
            Self::Traced => 1,
            Self::Rayon(index) => 2 + index as u64,
        }
    }

    fn decode(word: u64) -> Self {
        match word {
            0 => Self::Other,
            1 => Self::Traced,
            index => Self::Rayon((index - 2) as usize),
        }
    }

    fn counted(self) -> bool {
        self != Self::Other
    }
}

/// A slot of the trace taken for one event, with the reservation read for
/// it; the event is written into the slot by [`Peaks::record`].
struct Claim {
    at: usize,
    reserved: u64,
}

impl Peaks {
    fn log(addr: usize, size: isize, maker: Maker) {
        if let Some(claim) = Self::claim() {
            Self::record(&claim, addr, size, maker);
        }
    }

    /// Take the next position of the trace and read the reservation, both
    /// under one lock: no event falls between them. Taken apart, a thread
    /// outside the work could read, for its early position, the reservation
    /// of a later instant, when the work had freed what it held at that
    /// position and released its room.
    fn claim() -> Option<Claim> {
        LOG.get()?;
        // Reading the reservation allocates nothing; the lock is never held
        // across an allocation (see `held_against`).
        let slot = RESERVED.lock().unwrap_or_else(PoisonError::into_inner);
        let at = LOGGED.fetch_add(1, Ordering::AcqRel);
        #[cfg(test)]
        tests::position_taken();
        let reserved = slot.as_ref().map_or(NO_READING, |read| read());
        Some(Claim { at, reserved })
    }

    /// Write an event into the slot of the position `claim` took.
    fn record(claim: &Claim, addr: usize, size: isize, maker: Maker) {
        let Some(log) = LOG.get() else {
            return;
        };
        let slot = slot_of(log, claim.at);
        // A later position already holds the slot: this event is of a run
        // that has ended, and the slot is no longer its.
        if slot[4].load(Ordering::Acquire) > claim.at as u64 + 1 {
            return;
        }
        slot[0].store(addr as u64, Ordering::Relaxed);
        slot[1].store(size as u64, Ordering::Relaxed);
        slot[2].store(maker.encode(), Ordering::Relaxed);
        slot[3].store(claim.reserved, Ordering::Relaxed);
        slot[4].store(claim.at as u64 + 1, Ordering::Release);
    }
}

/// The words of the slot holding position `at`.
fn slot_of(log: &[AtomicU64], at: usize) -> &[AtomicU64] {
    let start = (at % LOG_EVENTS) * EVENT_WORDS;
    &log[start..start + EVENT_WORDS]
}

impl AllocationTracker for Peaks {
    fn allocated(&self, addr: usize, size: usize, _wrapped: usize, group: AllocationGroupId) {
        let group = group.as_usize().get();
        if group == COUNTED.load(Ordering::Relaxed) {
            let live = LIVE.fetch_add(size.cast_signed(), Ordering::Relaxed) + size.cast_signed();
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        if TRACING.load(Ordering::Relaxed) {
            let maker = if group == TRACED.load(Ordering::Relaxed) {
                Maker::Traced
            } else {
                rayon::current_thread_index().map_or(Maker::Other, Maker::Rayon)
            };
            Self::log(addr, size.cast_signed(), maker);
        }
    }

    fn deallocated(
        &self,
        addr: usize,
        size: usize,
        _wrapped: usize,
        source: AllocationGroupId,
        current: AllocationGroupId,
    ) {
        if source.as_usize().get() == COUNTED.load(Ordering::Relaxed) {
            LIVE.fetch_sub(size.cast_signed(), Ordering::Relaxed);
        }
        if TRACING.load(Ordering::Relaxed) {
            // Which thread frees it: one outside the work was handed it.
            let freer = if current.as_usize().get() == TRACED.load(Ordering::Relaxed) {
                Maker::Traced
            } else {
                rayon::current_thread_index().map_or(Maker::Other, Maker::Rayon)
            };
            Self::log(addr, -size.cast_signed(), freer);
        }
    }
}

fn install() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        // A second tracker is refused only if one is set: this is the one.
        let _ = AllocationRegistry::set_global_tracker(Peaks);
        AllocationRegistry::enable_tracking();
    });
}

/// What `f` returns, and the most bytes the allocations it made held at
/// once. Calls on several threads at once would count into one another: a
/// test that uses it runs alone in its process, as nextest runs each.
///
/// # Panics
///
/// No allocation group can be registered.
pub fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let (value, peak, _) = peak_and_kept_of(f);
    (value, peak)
}

/// [`peak_of`], with the bytes `f`'s allocations still held once it
/// returned: what work handed on to a longer-lived owner (a store's
/// memtables, the trees it opened) rather than held only while it ran.
///
/// # Panics
///
/// No allocation group can be registered.
#[allow(clippy::expect_used)]
pub fn peak_and_kept_of<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    install();
    let mut token = AllocationGroupToken::register().expect("an allocation group");
    LIVE.store(0, Ordering::Relaxed);
    PEAK.store(0, Ordering::Relaxed);
    COUNTED.store(token.id().as_usize().get(), Ordering::Relaxed);
    let value = {
        let _counted = token.enter();
        f()
    };
    COUNTED.store(0, Ordering::Relaxed);
    let kept = LIVE.load(Ordering::Relaxed).max(0).cast_unsigned();
    (value, PEAK.load(Ordering::Relaxed).cast_unsigned(), kept)
}

/// What `then` returns, handed what `work` made, with the bytes of `work`'s
/// allocations held once it returned and those of them still held once `then`
/// did: whether what the one took ends with the other. What `then` allocates
/// itself is not counted.
///
/// Like [`peak_of`], a test using it runs alone in its process.
///
/// # Panics
///
/// No allocation group can be registered.
#[allow(clippy::expect_used)]
pub fn kept_and_left_of<T, U>(
    work: impl FnOnce() -> T,
    then: impl FnOnce(T) -> U,
) -> (U, usize, usize) {
    install();
    let mut token = AllocationGroupToken::register().expect("an allocation group");
    LIVE.store(0, Ordering::Relaxed);
    COUNTED.store(token.id().as_usize().get(), Ordering::Relaxed);
    let held = || LIVE.load(Ordering::Relaxed).max(0).cast_unsigned();
    let made = {
        let _counted = token.enter();
        work()
    };
    let kept = held();
    let value = then(made);
    let left = held();
    COUNTED.store(0, Ordering::Relaxed);
    (value, kept, left)
}

/// What work held beyond its reservation over its whole run, by
/// [`held_against`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Held {
    /// The most bytes held at once by allocations the work made and freed
    /// before it returned.
    pub transient: usize,
    /// Bytes of allocations the work made and still held when it returned:
    /// what it handed to a longer-lived owner.
    pub kept: usize,
    /// The event at which the transient bytes stood furthest above the
    /// reservation read at the same event, if they ever did: `(event, held,
    /// reserved)`.
    pub over: Option<(usize, usize, u64)>,
    /// The transient allocations live at that event, `(event, bytes, maker)`:
    /// what stood over the reservation, and which thread made it.
    pub over_live: Vec<(usize, usize, Maker)>,
    /// The most bytes held at once by all the allocations the work made,
    /// those it handed on among them.
    pub whole: usize,
    /// As `over`, for all of them: for work that hands its allocations to an
    /// owner whose memory the reservation pays for too.
    pub whole_over: Option<(usize, usize, u64)>,
}

/// What `f` returns, and what its allocations held against `reserved`, read
/// at each allocation and free while it runs. An allocation counts when
/// the calling thread makes it, or any thread of the rayon pool does. The
/// bytes compared with the reservation are those of the allocations the
/// work itself freed before `f` returned; an allocation still held then, or
/// freed by a thread outside the work (both handed to a store), is left out
/// of every instant, never subtracted as a total, so memory kept late cannot
/// cover a transient held early.
///
/// Like [`peak_of`], a test using it runs alone in its process.
///
/// # Panics
///
/// No allocation group can be registered, or `f` makes more allocations
/// and frees than the trace has room for.
#[allow(clippy::expect_used, clippy::panic)]
pub fn held_against<T>(reserved: Reserved, f: impl FnOnce() -> T) -> (T, Held) {
    install();
    let log = LOG.get_or_init(|| {
        (0..LOG_EVENTS * EVENT_WORDS)
            .map(|_| AtomicU64::new(0))
            .collect()
    });
    let mut token = AllocationGroupToken::register().expect("an allocation group");
    if let Ok(mut slot) = RESERVED.lock() {
        *slot = Some(reserved);
    }
    TRACED.store(token.id().as_usize().get(), Ordering::Relaxed);
    // Every event of this run is claimed from here on.
    let first = LOGGED.load(Ordering::SeqCst);
    TRACING.store(true, Ordering::SeqCst);
    let value = {
        let _traced = token.enter();
        f()
    };
    TRACING.store(false, Ordering::SeqCst);
    let end = LOGGED.load(Ordering::SeqCst);
    TRACED.store(0, Ordering::Relaxed);
    // Taken out under the lock and dropped after it: dropping it frees.
    let taken = RESERVED.lock().ok().and_then(|mut slot| slot.take());
    drop(taken);

    let logged = end - first;
    assert!(
        logged < LOG_EVENTS,
        "the trace holds {LOG_EVENTS} events, the work made {logged}"
    );
    let events: Vec<(usize, isize, Maker, u64)> = (first..end)
        .map(|at| {
            let slot = slot_of(log, at);
            // A thread that claimed the position may still be writing it.
            let waiting = std::time::Instant::now();
            while slot[4].load(Ordering::Acquire) != at as u64 + 1 {
                assert!(
                    waiting.elapsed() < std::time::Duration::from_secs(10),
                    "event {at} of the trace was claimed but never written"
                );
                std::thread::yield_now();
            }
            (
                slot[0].load(Ordering::Relaxed) as usize,
                slot[1].load(Ordering::Relaxed) as i64 as isize,
                Maker::decode(slot[2].load(Ordering::Relaxed)),
                slot[3].load(Ordering::Relaxed),
            )
        })
        .collect();

    // Which counted allocations were still live when `f` returned, and which
    // a thread outside the work freed: both were handed to another owner.
    let mut live: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut handed_at = std::collections::HashSet::new();
    for (at, &(addr, size, maker, _)) in events.iter().enumerate() {
        if size > 0 && maker.counted() {
            live.insert(addr, (at, size.cast_unsigned()));
        } else if size < 0
            && let Some((made_at, _)) = live.remove(&addr)
            && !maker.counted()
        {
            handed_at.insert(made_at);
        }
    }
    let mut kept_at: std::collections::HashSet<usize> = live.values().map(|&(at, _)| at).collect();
    let kept = live.values().map(|&(_, size)| size).sum();
    kept_at.extend(handed_at);

    // Each counted allocation live now: its address, event, size and maker.
    type Live = HashMap<usize, (usize, usize, Maker)>;
    type Handed = std::collections::HashSet<usize>;
    // Takes the event `at` into `live`, unless it is one of `aside`, and
    // gives what is held after it.
    let step = |aside: &Handed, live: &mut Live, held: usize, at: usize| {
        let (addr, size, maker, _) = events[at];
        if size > 0 && maker.counted() && !aside.contains(&at) {
            live.insert(addr, (at, size.cast_unsigned(), maker));
            return held + size.cast_unsigned();
        }
        match (size < 0).then(|| live.remove(&addr)).flatten() {
            Some((_, freed, _)) => held - freed,
            None => held,
        }
    };
    // The most held at once without those of `aside`, and where that stood
    // furthest above the reservation.
    let measure = |aside: &Handed| {
        let mut live = Live::new();
        let mut held = 0usize;
        let mut most = 0usize;
        let mut over: Option<(usize, usize, u64)> = None;
        for (at, &(_, _, _, reserved)) in events.iter().enumerate() {
            held = step(aside, &mut live, held, at);
            most = most.max(held);
            // Only an instant held above its reservation is a finding; an
            // event that read no reservation says nothing of this run's.
            if reserved != NO_READING
                && let Some(excess) = (held as u64).checked_sub(reserved).filter(|&e| e > 0)
                && over.is_none_or(|(_, h, r)| excess > (h as u64) - r)
            {
                over = Some((at, held, reserved));
            }
        }
        (most, over)
    };
    let (transient, over) = measure(&kept_at);
    let (whole, whole_over) = measure(&Handed::new());
    // What was live then is found by going there once more: work that pays for
    // nothing is further over at each allocation it makes.
    let mut live = Live::new();
    if let Some((furthest, _, _)) = over {
        (0..=furthest).fold(0, |held, at| step(&kept_at, &mut live, held, at));
    }
    let mut over_live: Vec<(usize, usize, Maker)> = live.into_values().collect();
    over_live.sort_unstable_by_key(|&(event, _, _)| event);
    (
        value,
        Held {
            transient,
            kept,
            over,
            over_live,
            whole,
            whole_over,
        },
    )
}

#[cfg(test)]
mod tests;
