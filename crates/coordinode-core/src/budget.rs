//! The execution budget of one query: query-owned memory, examined work,
//! a deadline and cancellation, shared by every operator, access path and
//! alternative plan the query runs.
//!
//! Memory is reserved before the allocation or growth it pays for, and the
//! reservation lives in a [`MemoryCharge`] that returns it when the memory is
//! no longer owned. A reservation that would pass the limit is refused and
//! leaves the budget as it was. Work is counted as it is done, including work
//! on candidates that are then rejected; the deadline and cancellation are
//! checked as work accrues, every [`CHECK_EVERY`] units, so a loop over cheap
//! items does not read the clock per item.
//!
//! The budget is bound when a request is admitted and is never replaced while
//! it runs: an alternative path after damage is found, a retry or a parallel
//! operator spends from the same one. An evaluation that ends before the
//! query does (a subquery run once per row) spends through a [part] of it,
//! which returns what that evaluation kept when it ends.
//!
//! [part]: QueryBudget::part

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

mod sort;
mod tree;
pub use sort::{put_in_order, sort_bytes, sort_metered};
pub use tree::{TREE_PLACES, tree_bytes, tree_leaf_bytes, tree_least_bytes, tree_path_bytes};

/// The switch that cancels a query, held by whoever may cancel it (a
/// session's Cancel, a client that went away) and by the query's budget,
/// which refuses every later check once it is set.
#[derive(Debug, Clone, Default)]
pub struct CancelFlag(Arc<CancelState>);

#[derive(Debug, Default)]
struct CancelState {
    thrown: AtomicBool,
    /// Those waiting in [`CancelFlag::thrown`], woken when it is thrown.
    // no-std: spin::Mutex
    waiters: parking_lot::Mutex<crate::wait::Waiters>,
}

impl CancelFlag {
    /// A switch not yet thrown.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cancel the query.
    pub fn cancel(&self) {
        self.0.thrown.store(true, Ordering::Release);
        let woken = self.0.waiters.lock().take();
        woken.for_each(core::task::Waker::wake);
    }

    /// Whether the query was cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.0.thrown.load(Ordering::Acquire)
    }

    /// Resolves once the switch is thrown: what a task waiting on work done
    /// elsewhere (a statement passed to another member) races its answer
    /// against. Any number may wait on one switch at once (a session for its
    /// statement, and the statement for an index build): each is woken.
    pub fn thrown(&self) -> Thrown<'_> {
        Thrown {
            flag: self,
            place: None,
        }
    }
}

/// The future [`CancelFlag::thrown`] returns.
#[derive(Debug)]
#[must_use = "a future does nothing unless polled"]
pub struct Thrown<'f> {
    flag: &'f CancelFlag,
    /// Its place among those waiting, once polled.
    place: Option<u64>,
}

impl Thrown<'_> {
    /// Whether it has resolved, without registering anyone to be woken: what
    /// a waiter already registered looks at each time it wakes.
    pub fn is_thrown(&self) -> bool {
        self.flag.is_cancelled()
    }
}

impl core::future::Future for Thrown<'_> {
    type Output = ();

    fn poll(
        self: core::pin::Pin<&mut Self>,
        cx: &mut core::task::Context<'_>,
    ) -> core::task::Poll<()> {
        let this = self.get_mut();
        if this.flag.is_cancelled() {
            return core::task::Poll::Ready(());
        }
        let replaced = {
            let mut waiters = this.flag.0.waiters.lock();
            // Read again under the lock a throw takes its waiters under: one
            // that already took them set the switch before.
            if this.flag.is_cancelled() {
                return core::task::Poll::Ready(());
            }
            match this.place {
                Some(place) => waiters.renew(place, cx.waker()),
                None => {
                    this.place = Some(waiters.enter(cx.waker()));
                    None
                }
            }
        };
        drop(replaced);
        core::task::Poll::Pending
    }
}

impl Drop for Thrown<'_> {
    fn drop(&mut self) {
        if let Some(place) = self.place {
            let left = self.flag.0.waiters.lock().leave(place);
            drop(left);
        }
    }
}

/// Default `query_memory_limit`: 256 MiB.
pub const DEFAULT_QUERY_MEMORY_LIMIT: u64 = 256 << 20;

/// The administrative ceiling a session cannot raise `query_memory_limit`
/// past: 4 GiB.
pub const QUERY_MEMORY_CEILING: u64 = 4 << 30;

/// Units of work between two checks of the deadline and of cancellation.
pub const CHECK_EVERY: u64 = 1024;

/// A monotonic clock in nanoseconds from an arbitrary origin, supplied by the
/// caller (the engine has no clock of its own below `std`).
pub type MonotonicNanos = fn() -> u64;

/// Slots of a hash table with room for `capacity` entries.
pub(crate) const fn table_buckets(capacity: usize) -> usize {
    match capacity {
        0 => 0,
        1..4 => 4,
        4..8 => 8,
        // Seven of every eight are used.
        _ => (capacity * 8 / 7).next_power_of_two(),
    }
}

/// Bytes a hash table with room for `capacity` entries of `T` (a map's are
/// pairs, padding included) allocates at most: every slot whether it is used
/// or not, a control byte for each and the group of them past the end.
pub const fn table_bytes<T>(capacity: usize) -> u64 {
    const GROUP: usize = 16;
    let buckets = table_buckets(capacity);
    if buckets == 0 {
        return 0;
    }
    let slots = (buckets * core::mem::size_of::<T>()).next_multiple_of(GROUP);
    (slots + buckets + GROUP) as u64
}

/// Bytes the table that one of `len` entries of `T`, with room for `room`,
/// moves to when one more comes takes; nothing while it has room. The table
/// it leaves is there beside it until the entries have moved.
///
/// An entry removed can leave a slot of no use, and `room` then tells less
/// than the table was made for. It still tells its size while it is above the
/// room of the next smaller one, which an owner that removes entries sees to
/// by moving to a smaller table there.
pub const fn table_growth<T>(len: usize, room: usize) -> u64 {
    if len < room {
        return 0;
    }
    let full = match table_buckets(room) {
        0 => 0,
        // Of eight slots or fewer one stays free.
        buckets @ 1..=8 => buckets - 1,
        buckets => buckets / 8 * 7,
    };
    table_bytes::<T>(full + 1)
}

/// Makes room in `list` for `more` items, `charge` paying for the list and
/// for nothing else it holds: a list without the room at least doubles, the
/// new one charged before it is made and the old one until it is gone.
///
/// # Errors
///
/// [`BudgetStop::Memory`]; the list stays as it was.
pub fn reserve_charged<T>(
    list: &mut alloc::vec::Vec<T>,
    more: usize,
    charge: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    let (len, room) = (list.len(), list.capacity());
    if room - len >= more {
        return Ok(());
    }
    let slot = core::mem::size_of::<T>();
    let want = (len + more).max(2 * room).max(4);
    charge.grow((want * slot) as u64)?;
    list.reserve_exact(want - len);
    charge.shrink((room * slot) as u64);
    Ok(())
}

/// Puts `item` on `list`, which [`reserve_charged`] makes room in. What
/// `item` holds elsewhere is the caller's to pay.
///
/// # Errors
///
/// As [`reserve_charged`]; `item` is dropped.
pub fn push_charged<T>(
    list: &mut alloc::vec::Vec<T>,
    item: T,
    charge: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    reserve_charged(list, 1, charge)?;
    list.push(item);
    Ok(())
}

/// Why a query was stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BudgetStop {
    /// Reserving `requested` bytes on top of `used` would pass `limit`.
    Memory {
        /// The reservation refused.
        requested: u64,
        /// Bytes reserved when it was refused.
        used: u64,
        /// The query's memory limit.
        limit: u64,
    },
    /// The query ran past its deadline.
    Deadline,
    /// The query was cancelled.
    Cancelled,
}

impl core::fmt::Display for BudgetStop {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Memory {
                requested,
                used,
                limit,
            } => write!(
                f,
                "the query needs {requested} more bytes with {used} of its {limit}-byte memory \
                 limit in use"
            ),
            Self::Deadline => f.write_str("the query ran past its deadline"),
            Self::Cancelled => f.write_str("the query was cancelled"),
        }
    }
}

impl core::error::Error for BudgetStop {}

/// The budget of one query. Shared by reference: every method takes `&self`
/// and is safe to call from the operators of one query running in parallel.
#[derive(Debug)]
pub struct QueryBudget {
    limit: u64,
    /// The bytes reserved, of a query's budget; of a part, only those kept
    /// until it ends.
    used: AtomicU64,
    peak: AtomicU64,
    work: AtomicU64,
    /// Work at the last deadline and cancellation check.
    checked_at: AtomicU64,
    cancelled: CancelFlag,
    /// The deadline on `clock`, or `None` without one.
    deadline: Option<(u64, MonotonicNanos)>,
    /// The budget this one is a part of, itself a part or the query's. Every
    /// reservation is made of the query's, however deep the part is, and work
    /// is counted and checked there: a charge that returns its own bytes costs
    /// no more in a part. `used` alone is a part's own, what no charge
    /// returns and it does when it is dropped. What its own parts keep is
    /// theirs, until they hand it over.
    whole: Option<Arc<QueryBudget>>,
}

impl QueryBudget {
    /// A budget of `memory_limit` bytes with no deadline.
    pub fn new(memory_limit: u64) -> Self {
        Self {
            limit: memory_limit,
            used: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            work: AtomicU64::new(0),
            checked_at: AtomicU64::new(0),
            cancelled: CancelFlag::new(),
            deadline: None,
            whole: None,
        }
    }

    /// A part of this budget for an evaluation that ends before the query
    /// does, such as a subquery run once per row. It spends from this
    /// budget's limit, deadline and cancellation; memory kept in it "until
    /// the query ends" is kept until the part is dropped, which is when that
    /// evaluation ends, and returns to this budget then.
    pub fn part(self: &Arc<Self>) -> Self {
        Self {
            limit: self.limit,
            used: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            work: AtomicU64::new(0),
            checked_at: AtomicU64::new(0),
            cancelled: self.cancelled.clone(),
            deadline: self.deadline,
            whole: Some(Arc::clone(self)),
        }
    }

    /// The same budget ending at `deadline_nanos` on `clock`.
    #[must_use]
    pub fn with_deadline(mut self, deadline_nanos: u64, clock: MonotonicNanos) -> Self {
        self.deadline = Some((deadline_nanos, clock));
        self
    }

    /// The same budget cancelled by `flag`, which its holder throws.
    #[must_use]
    pub fn with_cancel(mut self, flag: CancelFlag) -> Self {
        self.cancelled = flag;
        self
    }

    /// The query's memory limit in bytes.
    pub fn memory_limit(&self) -> u64 {
        self.limit
    }

    /// What is left of the query's time now: zero once its deadline has
    /// passed, `None` when it has no deadline.
    pub fn time_left(&self) -> Option<core::time::Duration> {
        self.deadline.map(|(at, clock)| {
            // Saturating by design: a deadline already passed leaves no
            // time, not a negative amount.
            core::time::Duration::from_nanos(at.saturating_sub(clock()))
        })
    }

    /// The query's budget: this one, or the one it is a part of at any depth.
    fn query(&self) -> &Self {
        let mut query = self;
        while let Some(whole) = &query.whole {
            query = whole;
        }
        query
    }

    /// Bytes reserved now by the whole query; of a [part](Self::part), those
    /// kept until it ends, without what live charges on it or its own parts
    /// hold.
    pub fn memory_used(&self) -> u64 {
        self.used.load(Ordering::Acquire)
    }

    /// Bytes the query can still reserve now, asked of it or of any part.
    pub fn memory_left(&self) -> u64 {
        // The query refuses every reservation past its limit.
        self.limit - self.query().used.load(Ordering::Acquire)
    }

    /// The refusal of `requested` bytes there is no room for now.
    pub fn out_of_memory(&self, requested: u64) -> BudgetStop {
        BudgetStop::Memory {
            requested,
            used: self.query().used.load(Ordering::Acquire),
            limit: self.limit,
        }
    }

    /// The most bytes the query reserved at once so far.
    pub fn memory_peak(&self) -> u64 {
        self.query().peak.load(Ordering::Acquire)
    }

    /// Units of work the query did so far.
    pub fn work_done(&self) -> u64 {
        self.query().work.load(Ordering::Acquire)
    }

    /// Stop the query: every later check refuses with
    /// [`BudgetStop::Cancelled`].
    pub fn cancel(&self) {
        self.cancelled.cancel();
    }

    /// Resolves once the query is cancelled: what a wait on the query's
    /// behalf races the event it waits for against, so the cancellation
    /// wakes it rather than a timer.
    pub fn cancelled(&self) -> Thrown<'_> {
        self.cancelled.thrown()
    }

    /// Reserve `bytes` before allocating them. The returned charge returns
    /// them when dropped, so it is kept as long as the memory is owned.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Memory`] when the reservation would pass the limit; the
    /// budget is left as it was.
    pub fn reserve(&self, bytes: u64) -> Result<MemoryCharge<'_>, BudgetStop> {
        self.take(bytes)?;
        Ok(MemoryCharge {
            budget: self,
            bytes,
        })
    }

    /// Reserve `bytes` of the query itself, past any [part](Self::part) this
    /// budget is: for memory one evaluation makes and later ones use, whose
    /// owner may let go of it before the query ends.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Memory`], as [`Self::reserve`].
    pub fn hold_for_query(self: &Arc<Self>, bytes: u64) -> Result<QueryCharge, BudgetStop> {
        let mut query = self;
        while let Some(whole) = &query.whole {
            query = whole;
        }
        query.take(bytes)?;
        Ok(QueryCharge {
            query: Arc::clone(query),
            bytes,
        })
    }

    /// A charge of no bytes, to grow as memory is kept.
    pub fn empty_charge(&self) -> MemoryCharge<'_> {
        MemoryCharge {
            budget: self,
            bytes: 0,
        }
    }

    /// Give back `bytes` a charge [kept until the query
    /// ends](MemoryCharge::keep_until_query_ends), for memory freed before
    /// that: the holder of the memory knows what was paid for it.
    pub fn give_back_kept(&self, bytes: u64) {
        // Most lists that take one more had the room: nothing was freed, and
        // neither count is touched.
        if bytes == 0 {
            return;
        }
        if self.whole.is_some() {
            let kept = self.used.fetch_sub(bytes, Ordering::AcqRel);
            debug_assert!(kept >= bytes, "returned {bytes} bytes with {kept} kept");
        }
        self.give(bytes);
    }

    /// Count `bytes` a charge lets go of as this part's to return: the query,
    /// which has no end before them, counts them already.
    fn keep(&self, bytes: u64) {
        if self.whole.is_some() && bytes > 0 {
            self.used.fetch_add(bytes, Ordering::AcqRel);
        }
    }

    /// Move `bytes` this [part](Self::part) keeps to `to`, a charge on the
    /// budget it is directly a part of: for memory made by the evaluation the
    /// part served that lives on in its result, and is paid for once. The
    /// part no longer returns them when it is dropped, `to` does.
    ///
    /// Taken by the part's one owner, once the evaluation is over: every
    /// charge on the part borrows it and every part of it shares it, so what
    /// it holds then is only what was kept until it ends, and none of it is
    /// returned by anyone else.
    ///
    /// # Errors
    ///
    /// [`TransferRefused`] when `to` is not a charge on the budget this one is
    /// directly a part of, or when this part keeps fewer than `bytes`: the
    /// evaluation made memory it did not pay for. Neither changes then.
    pub fn hand_to_whole(
        &mut self,
        bytes: u64,
        to: &mut MemoryCharge<'_>,
    ) -> Result<(), TransferRefused> {
        if !self
            .whole
            .as_deref()
            .is_some_and(|whole| core::ptr::eq(whole, to.budget))
        {
            return Err(TransferRefused::OtherBudget);
        }
        // The query counts the bytes all along, so no other reservation can
        // take them in between.
        let held = self.used.get_mut();
        let Some(left) = held.checked_sub(bytes) else {
            return Err(TransferRefused::MoreThanHeld {
                held: *held,
                asked: bytes,
            });
        };
        *held = left;
        // Within what the query admitted, so it cannot overflow.
        to.bytes += bytes;
        Ok(())
    }

    /// Count `units` of work, then check the deadline and cancellation when
    /// [`CHECK_EVERY`] units have accrued since the last check.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Deadline`] or [`BudgetStop::Cancelled`].
    pub fn work(&self, units: u64) -> Result<(), BudgetStop> {
        let query = self.query();
        let done = query
            .work
            .fetch_add(units, Ordering::AcqRel)
            .wrapping_add(units);
        let last = query.checked_at.load(Ordering::Acquire);
        if done.wrapping_sub(last) < CHECK_EVERY {
            return Ok(());
        }
        query.checked_at.store(done, Ordering::Release);
        query.check()
    }

    /// Nanoseconds left before the deadline (`0` once it passed), or `None`
    /// without one: how long a wait on the query's behalf may last.
    pub fn time_left_nanos(&self) -> Option<u64> {
        // Floored at zero on purpose: a passed deadline leaves no time, it is
        // not an error.
        self.deadline
            .map(|(deadline, clock)| deadline.saturating_sub(clock()))
    }

    /// Check the deadline and cancellation now.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Deadline`] or [`BudgetStop::Cancelled`].
    pub fn check(&self) -> Result<(), BudgetStop> {
        if self.cancelled.is_cancelled() {
            return Err(BudgetStop::Cancelled);
        }
        if let Some((deadline, clock)) = self.deadline
            && clock() >= deadline
        {
            return Err(BudgetStop::Deadline);
        }
        Ok(())
    }

    fn take(&self, bytes: u64) -> Result<(), BudgetStop> {
        // Nothing asked needs no exclusive access to the count.
        if bytes == 0 {
            return Ok(());
        }
        self.query().admit(bytes)
    }

    /// Reserves `bytes` of this budget, the query's.
    fn admit(&self, bytes: u64) -> Result<(), BudgetStop> {
        // Compare-and-swap, not add-then-undo: a refused reservation never
        // shows in `used`, so a concurrent one is not refused for it, and a
        // request near u64::MAX is refused rather than wrapping the counter.
        let mut before = self.used.load(Ordering::Acquire);
        loop {
            let after = match before.checked_add(bytes) {
                Some(after) if after <= self.limit => after,
                _ => {
                    return Err(BudgetStop::Memory {
                        requested: bytes,
                        used: before,
                        limit: self.limit,
                    });
                }
            };
            match self.used.compare_exchange_weak(
                before,
                after,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    // Most reservations are below the peak, which only grows:
                    // reading it first spares them a second exclusive access.
                    if after > self.peak.load(Ordering::Acquire) {
                        self.peak.fetch_max(after, Ordering::AcqRel);
                    }
                    return Ok(());
                }
                Err(now) => before = now,
            }
        }
    }

    /// Returns `bytes` to the query.
    fn give(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let before = self.query().used.fetch_sub(bytes, Ordering::AcqRel);
        debug_assert!(
            before >= bytes,
            "returned {bytes} bytes with {before} reserved"
        );
    }
}

impl Drop for QueryBudget {
    fn drop(&mut self) {
        // Every charge borrows the budget, so none is left: what is still
        // held was kept for the evaluation this part served, which is over.
        let held = *self.used.get_mut();
        if let Some(whole) = &self.whole {
            whole.give(held);
        }
    }
}

/// Work and scratch memory of a loop too hot for a shared counter update per
/// item, such as a library's search: units are counted locally and handed to
/// the budget [`CHECK_EVERY`] at a time, so the deadline and cancellation are
/// still checked as the work accrues, and scratch memory reserved through it
/// is held until it is dropped.
#[derive(Debug)]
pub struct BatchedWork<'b> {
    budget: &'b QueryBudget,
    pending: u64,
    scratch: MemoryCharge<'b>,
}

impl<'b> BatchedWork<'b> {
    /// A batch over `budget` with nothing counted or held yet.
    pub fn new(budget: &'b QueryBudget) -> Self {
        Self {
            budget,
            pending: 0,
            scratch: budget.empty_charge(),
        }
    }

    /// A batch over `budget` that goes on from the units another one was
    /// [paused](Self::pause) with: for a short loop that runs once for every
    /// row, whose units only together fill a batch.
    pub fn resumed(budget: &'b QueryBudget, pending: u64) -> Self {
        Self {
            pending,
            ..Self::new(budget)
        }
    }

    /// Ends the loop without a shared counter update. The units not handed to
    /// the budget yet, fewer than [`CHECK_EVERY`], are the caller's to
    /// [resume](Self::resumed) from.
    pub fn pause(self) -> u64 {
        self.pending
    }

    /// Ends the loop by handing the budget the units it has not counted yet,
    /// if there are any: it checks the deadline and cancellation as for any
    /// other work, once a batch of the query's has accrued.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Deadline`] or [`BudgetStop::Cancelled`].
    pub fn hand_over(self) -> Result<(), BudgetStop> {
        if self.pending == 0 {
            return Ok(());
        }
        self.budget.work(self.pending)
    }

    /// The budget this batch charges, for a wait the loop makes: its deadline
    /// and cancellation end that too.
    pub fn budget(&self) -> &'b QueryBudget {
        self.budget
    }

    /// Count `units` of work.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Deadline`] or [`BudgetStop::Cancelled`], from the check
    /// a full batch makes.
    #[inline]
    pub fn add(&mut self, units: u64) -> Result<(), BudgetStop> {
        // Bounded by CHECK_EVERY plus one call's units before every flush.
        self.pending += units;
        if self.pending < CHECK_EVERY {
            return Ok(());
        }
        self.budget.work(core::mem::take(&mut self.pending))
    }

    /// Reserve `bytes` of scratch memory, held until this batch is dropped.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Memory`].
    pub fn reserve(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        self.scratch.grow(bytes)
    }

    /// Hand the work counted since the last full batch to the budget, and
    /// check the deadline and cancellation once more as the loop ends.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Deadline`] or [`BudgetStop::Cancelled`].
    pub fn finish(self) -> Result<(), BudgetStop> {
        let budget = self.budget;
        self.hand_over()?;
        budget.check()
    }
}

/// The progress a library loop (an index search, a scorer) reports as it
/// runs: the units of work it does and the scratch memory it is about to
/// allocate. A report that returns an error stops the loop there.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot meter a search",
    label = "this type does not implement `Meter`",
    note = "pass `&mut Unmetered` to run without a budget, or a `BatchedWork` to charge one"
)]
pub trait Meter {
    /// Why the loop was stopped.
    type Stop;

    /// `units` more units of work were done.
    ///
    /// # Errors
    ///
    /// The loop must stop.
    fn work(&mut self, units: u64) -> Result<(), Self::Stop>;

    /// The loop is about to allocate `bytes` of scratch it holds until it
    /// returns, or [settles](Self::settle).
    ///
    /// # Errors
    ///
    /// The loop must not allocate it.
    fn scratch(&mut self, bytes: u64) -> Result<(), Self::Stop>;

    /// The bytes of scratch held now, for a step to [settle](Self::settle)
    /// from. A meter that takes nothing back holds none.
    fn held(&self) -> u64 {
        0
    }

    /// A step that began with `before` bytes held is over, and of all it
    /// allocated since `kept` bytes live on: the rest is given back. The
    /// work counted stays counted.
    ///
    /// # Errors
    ///
    /// More was kept than the step reserved, and there is no room for it.
    fn settle(&mut self, _before: u64, _kept: u64) -> Result<(), Self::Stop> {
        Ok(())
    }
}

/// Goes over `items`, each a unit of work of `meter`, in parts of a batch at
/// most: a part is counted before `part` is given it, so a long list ends
/// where the loop is stopped, for no check of every item.
///
/// # Errors
///
/// What `meter` stops it with.
pub(crate) fn in_batches<T, M: Meter>(
    items: &[T],
    meter: &mut M,
    mut part: impl FnMut(&[T]),
) -> Result<(), M::Stop> {
    for items in items.chunks(CHECK_EVERY as usize) {
        meter.work(items.len() as u64)?;
        part(items);
    }
    Ok(())
}

/// A loop nobody stops: index construction, and callers that run under no
/// query budget.
#[derive(Debug, Default, Clone, Copy)]
pub struct Unmetered;

impl Meter for Unmetered {
    type Stop = core::convert::Infallible;

    #[inline(always)]
    fn work(&mut self, _units: u64) -> Result<(), Self::Stop> {
        Ok(())
    }

    #[inline(always)]
    fn scratch(&mut self, _bytes: u64) -> Result<(), Self::Stop> {
        Ok(())
    }
}

impl Meter for BatchedWork<'_> {
    type Stop = BudgetStop;

    #[inline]
    fn work(&mut self, units: u64) -> Result<(), BudgetStop> {
        self.add(units)
    }

    fn scratch(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        self.reserve(bytes)
    }

    fn held(&self) -> u64 {
        self.scratch.bytes()
    }

    fn settle(&mut self, before: u64, kept: u64) -> Result<(), BudgetStop> {
        let (held, stays) = (self.scratch.bytes(), before + kept);
        if stays > held {
            return self.scratch.grow(stays - held);
        }
        self.scratch.shrink(held - stays);
        Ok(())
    }
}

/// Why [`MemoryCharge::transfer`] or [`QueryBudget::hand_to_whole`] moved
/// nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TransferRefused {
    /// The part of a budget is still shared after the evaluation it served:
    /// what it holds may be returned by another owner.
    #[error("a part of a budget still in use cannot give what it holds")]
    StillShared,
    /// The charges belong to different budgets.
    #[error("a memory charge cannot move to another budget's charge")]
    OtherBudget,
    /// The charge holds fewer bytes than were to move.
    #[error("a memory charge of {held} bytes cannot give {asked}")]
    MoreThanHeld {
        /// Bytes the charge holds.
        held: u64,
        /// Bytes asked to move.
        asked: u64,
    },
}

/// Memory reserved from a [`QueryBudget`], returned when dropped.
#[derive(Debug)]
pub struct MemoryCharge<'b> {
    budget: &'b QueryBudget,
    bytes: u64,
}

impl<'b> MemoryCharge<'b> {
    /// Bytes this charge holds.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The budget it is reserved from.
    pub fn budget(&self) -> &'b QueryBudget {
        self.budget
    }

    /// An empty charge on the same budget, for memory owned apart from this.
    pub fn empty_like(&self) -> MemoryCharge<'b> {
        self.budget.empty_charge()
    }

    /// Reserve `bytes` more under this charge, before the growth they pay
    /// for.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Memory`]; the charge keeps what it held.
    pub fn grow(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        self.budget.take(bytes)?;
        // Within the limit the budget just admitted, so it cannot overflow.
        self.bytes += bytes;
        Ok(())
    }

    /// Return `bytes` of this charge, at most what it holds, once that
    /// memory is no longer owned.
    pub fn shrink(&mut self, bytes: u64) {
        let returned = bytes.min(self.bytes);
        self.budget.give(returned);
        self.bytes -= returned;
    }

    /// Move `bytes` of this charge to `to`, a charge on the same budget: for
    /// memory that changes owner (a record moved from a batch into the
    /// results) and is paid for once.
    ///
    /// # Errors
    ///
    /// [`TransferRefused`] when `to` belongs to another budget, whose drop
    /// would return bytes this budget lent, or when this charge holds fewer
    /// than `bytes`, so part of the memory moved would go unpaid. Neither
    /// charge changes then.
    pub fn transfer(
        &mut self,
        bytes: u64,
        to: &mut MemoryCharge<'b>,
    ) -> Result<(), TransferRefused> {
        if !core::ptr::eq(self.budget, to.budget) {
            return Err(TransferRefused::OtherBudget);
        }
        let Some(left) = self.bytes.checked_sub(bytes) else {
            return Err(TransferRefused::MoreThanHeld {
                held: self.bytes,
                asked: bytes,
            });
        };
        self.bytes = left;
        // Within what the budget admitted for both, so it cannot overflow.
        to.bytes += bytes;
        Ok(())
    }

    /// Keep this charge's bytes reserved for the rest of the query: for
    /// memory handed to the query's later stages (rows an operator returns),
    /// whose release no single owner sees. A query's budget ends with the
    /// query, so the reservation ends with it.
    pub fn keep_until_query_ends(mut self) {
        self.budget.keep(self.bytes);
        self.bytes = 0;
    }
}

impl Drop for MemoryCharge<'_> {
    fn drop(&mut self) {
        self.budget.give(self.bytes);
    }
}

/// Memory reserved from a query with [`QueryBudget::hold_for_query`],
/// returned when dropped. Owned, so it is kept beside the memory it pays for.
#[derive(Debug)]
pub struct QueryCharge {
    query: Arc<QueryBudget>,
    bytes: u64,
}

impl QueryCharge {
    /// Bytes this charge holds.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// An empty charge on the same query, for memory owned apart from this.
    pub fn empty_like(&self) -> Self {
        Self {
            query: Arc::clone(&self.query),
            bytes: 0,
        }
    }

    /// Run `change` with all this holds as a [`MemoryCharge`], and hold
    /// afterwards what it leaves there: for a change of memory this pays for
    /// made by code that charges a budget it borrows.
    pub fn with_charge<R>(&mut self, change: impl FnOnce(&mut MemoryCharge<'_>) -> R) -> R {
        let mut charge = MemoryCharge {
            budget: &self.query,
            bytes: core::mem::take(&mut self.bytes),
        };
        let result = change(&mut charge);
        self.bytes = core::mem::take(&mut charge.bytes);
        result
    }

    /// Reserve `bytes` more under this charge, before the growth they pay
    /// for.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Memory`]; the charge keeps what it held.
    pub fn grow(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        self.query.take(bytes)?;
        // Within the limit the query just admitted, so it cannot overflow.
        self.bytes += bytes;
        Ok(())
    }

    /// Return `bytes` of this charge, at most what it holds, once that
    /// memory is no longer owned.
    pub fn shrink(&mut self, bytes: u64) {
        let returned = bytes.min(self.bytes);
        self.query.give(returned);
        self.bytes -= returned;
    }
}

impl Drop for QueryCharge {
    fn drop(&mut self) {
        self.query.give(self.bytes);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
