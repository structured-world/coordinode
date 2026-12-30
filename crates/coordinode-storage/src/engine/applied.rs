//! A feed of the commits this node has applied.
//!
//! State derived from the replicated data but kept outside it (a vector
//! index's graph) has to follow the entries in the order they apply, and only
//! once they have: an entry appended to the log may never commit, and one
//! committed is not in the store until it applies. The Raft state machine
//! applies through the engine, so the engine is where an entry becomes part
//! of the store; a subscriber receives each applied entry's keys there, with
//! the entry's log index and commit timestamp. An engine without Raft reports
//! its local commits the same way, with their journal index (or 0 when it
//! keeps no journal).
//!
//! The feed never slows the applies down. Each subscriber has a bounded
//! queue; when it is full the event is dropped and the subscription marked
//! lost, and the subscriber rebuilds from the store, which holds every entry
//! the events it missed carried. A store replaced wholesale (a snapshot
//! installed, a partition installed from a peer, a range removed) cannot be
//! listed key by key and arrives as [`AppliedEvent::Replaced`].
//!
//! A retained subscription keeps each event after handing it out, until the
//! consumer releases it: readers then see which keys the consumer has not
//! folded yet ([`AppliedPosition::pending`]) and answer for those themselves
//! instead of waiting for it.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::task::{Context, Waker};
use std::time::{Duration, Instant};

use coordinode_core::txn::proposal::Mutation;
use coordinode_core::txn::wake::Wake;
use parking_lot::RwLock;

use crate::engine::partition::Partition;
use crate::engine::scope::{NamespaceId, Scope, TreeId};

mod watch;

pub use watch::AppliedWatch;

/// What happened to a subscribed partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppliedEvent {
    /// Entry `index` applied at `commit_ts`, writing `keys` (each once per
    /// mutation, in the entry's order) in the subscribed partition.
    Keys {
        /// This event's number in the subscription, from 1 in the order
        /// events were queued; a dropped event takes a number too. Every
        /// event numbered up to [`AppliedPosition::delivered`] is in the store.
        seq: u64,
        /// The entry's position in the Raft log, or in the journal of an
        /// engine without Raft; 0 for a local commit with no journal.
        index: u64,
        /// The commit timestamp the entry applied at.
        commit_ts: u64,
        /// The keys the entry wrote in the subscribed partition, shared with
        /// the copy a retained subscription keeps. Empty when an applied
        /// closure control entry advanced history without changing its keys.
        keys: Arc<[Vec<u8>]>,
    },
    /// The partition was replaced wholesale, or events were dropped: the
    /// keys that changed are not known, so the subscriber reads the store
    /// afresh.
    Replaced,
}

/// Which applied events a subscription is handed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AppliedInterest {
    /// Entries that changed the followed tree's keys, and replacements of
    /// it. A rise of the closed bound that changed none of its keys is not
    /// reported: a consumer that only rereads changed keys has nothing to do.
    Changes,
    /// [`Self::Changes`], and every rise of the closed bound as a
    /// [`AppliedEvent::Keys`] with no keys: a derived index certifies the
    /// entries it already folded without waiting for another write.
    ChangesAndClosedBounds,
}

/// The subscribers of one engine.
#[derive(Default)]
pub(crate) struct AppliedFeed {
    /// How many subscriptions are open. Read on every apply, so an apply
    /// with none open pays one load.
    open: AtomicUsize,
    /// How many open subscriptions follow the closed bound
    /// ([`AppliedInterest::ChangesAndClosedBounds`]). Read on every rise of
    /// the bound, so a rise with none of them pays one load.
    following_closed_bounds: AtomicUsize,
    subscribers: RwLock<Vec<Arc<Subscriber>>>,
    /// Run between an entry's store write and its publication, so a test can
    /// look at what a reader sees in that window.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) between_write_and_publish: parking_lot::Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl std::fmt::Debug for AppliedFeed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppliedFeed")
            .field("open", &self.open)
            .field("following_closed_bounds", &self.following_closed_bounds)
            .field("subscribers", &self.subscribers)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct Subscriber {
    /// The tree followed: a partition of one namespace, or of the system set.
    tree: TreeId,
    /// Whether events stay after they are handed out.
    retained: bool,
    /// Which events it is handed.
    interest: AppliedInterest,
    /// Most events the queue holds, handed out and retained ones included.
    capacity: usize,
    /// The number of the last event published: every event numbered up to
    /// it is in the store. Written under `queue`.
    delivered: AtomicU64,
    /// Numbering an event and queueing it happen under this lock: local
    /// commits apply concurrently, and a later number queued ahead of an
    /// earlier one would let the consumer claim the earlier one folded.
    // no-std: spin::Mutex; held for one counter bump and one queue push.
    queue: parking_lot::Mutex<Queue>,
    /// Notified on every event queued or lost, so a waiting subscriber sleeps
    /// until there is something to take.
    wake: Wake,
    /// Set by [`AppliedStop::stop`]; a waiting subscriber returns `None`.
    stopped: AtomicBool,
    /// Set by [`AppliedNudge::nudge`]; the next wait returns `None` once and
    /// clears it.
    nudged: AtomicBool,
}

#[derive(Debug, Default)]
struct Queue {
    /// Numbered events, oldest first: the ones not handed out yet and, on a
    /// retained subscription, the ones handed out and not released.
    events: VecDeque<(u64, AppliedEvent)>,
    /// How many events at the front were handed out.
    taken: usize,
    /// The number of the first event that could not be queued and has not
    /// been reported: handed out as [`AppliedEvent::Replaced`] once it is
    /// published, before the events queued after it.
    lost: Option<u64>,
    /// The last event whose keys are not known: one dropped, or a
    /// replacement.
    unknown_through: u64,
    /// The last event the consumer released.
    released: u64,
    /// The number of the last event staged (queued or dropped).
    staged: u64,
    /// Events staged whose writes are not in the store yet. Readers already
    /// count their keys as pending; the consumer is handed none of them, nor
    /// any event after the first of them.
    applying: std::collections::BTreeSet<u64>,
    /// The last event taken out of `events` with keys some open watch may
    /// need, one stamped below `watched_below`: a reader whose place is
    /// before it can no longer learn those keys.
    keys_gone_through: u64,
    /// How many watches are open.
    watches: usize,
    /// No open watch follows an entry stamped at or above it. Raised as a
    /// watch opens and let go with the last one, so the consumer compares one
    /// stamp per event it releases and looks at no watch.
    watched_below: u64,
    /// Whom to wake once an applying event is published, by the event and
    /// the wait's own number: a publication reaches its own waits without
    /// looking at any other.
    awaited: std::collections::BTreeMap<(u64, u64), Waker>,
    /// The number of the last such wait.
    last_wait: u64,
}

impl Queue {
    /// The last event whose writes, and every earlier event's, are in the
    /// store: what the consumer may be handed.
    fn published(&self) -> u64 {
        self.applying.first().map_or(self.staged, |first| first - 1)
    }

    /// Take the oldest event out.
    fn pop(&mut self) -> Option<AppliedEvent> {
        let (seq, event) = self.events.pop_front()?;
        // A watch opened later starts past every event released before it.
        if matches!(&event, AppliedEvent::Keys { commit_ts, keys, .. }
            if *commit_ts < self.watched_below && !keys.is_empty())
        {
            self.keys_gone_through = seq;
        }
        Some(event)
    }
}

/// An open subscription. Closes when dropped.
#[derive(Debug)]
pub struct AppliedSubscription {
    subscriber: Arc<Subscriber>,
    feed: Weak<AppliedFeed>,
}

/// How far the events of one subscription have been offered, readable from
/// any thread.
#[derive(Debug, Clone)]
pub struct AppliedPosition(Arc<Subscriber>);

/// The keys a retained subscription's consumer has not released yet.
#[derive(Debug, Clone)]
pub enum PendingKeys {
    /// The keys of every unreleased event, one slice per event; every entry
    /// applied before [`AppliedPosition::pending`] was called is either
    /// released or here.
    Known(Vec<Arc<[Vec<u8>]>>),
    /// An unreleased event's keys are not known (it was dropped, or the
    /// partition was replaced): any key may have changed.
    Unknown,
}

impl AppliedPosition {
    /// The number of the last event offered to the subscription: the end of
    /// the unbroken published prefix, every entry numbered at or below it in
    /// the store. An entry still landing keeps every later one out of it
    /// though their writes may be visible; what covers every visible write
    /// is [`Self::staged`].
    pub fn delivered(&self) -> u64 {
        self.0.delivered.load(Ordering::Acquire)
    }

    /// The number of the last event staged: one queued or dropped, published
    /// or with its writes still landing. Every entry whose write a reader
    /// could already see is numbered at or below it, even where an earlier
    /// entry still landing keeps it from being offered, so a consumer that
    /// folded up to this number covers every write visible before the call.
    pub fn staged(&self) -> u64 {
        self.0.queue.lock().staged
    }

    /// The keys written by the events the consumer has not released: what a
    /// reader evaluates itself, since the consumer's state may not hold them
    /// yet. Only a retained subscription keeps events after handing them out.
    pub fn pending(&self) -> PendingKeys {
        let queue = self.0.queue.lock();
        if queue.unknown_through > queue.released {
            return PendingKeys::Unknown;
        }
        PendingKeys::Known(
            queue
                .events
                .iter()
                .filter_map(|(_, event)| match event {
                    AppliedEvent::Keys { keys, .. } => Some(Arc::clone(keys)),
                    AppliedEvent::Replaced => None,
                })
                .collect(),
        )
    }

    /// Record that the consumer's state holds every event numbered up to
    /// `seq`: the ones handed out are dropped, and a gap at or below `seq` is
    /// known again.
    pub fn release(&self, seq: u64) {
        let mut queue = self.0.queue.lock();
        queue.released = queue.released.max(seq);
        // Only handed-out events: one still queued is the consumer's to take,
        // and taking it twice costs a repeated fold, never a missed one.
        while queue.taken > 0 && queue.events.front().is_some_and(|(s, _)| *s <= seq) {
            queue.pop();
            queue.taken -= 1;
        }
    }
}

/// What ended a wait of [`AppliedSubscription::next_or`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppliedWaitEnd {
    /// The next event.
    Event(AppliedEvent),
    /// The future waited on beside the events resolved.
    Ready,
    /// The subscription was stopped or nudged, or the wait ran out.
    Interrupted,
}

/// Wakes a subscription's consumer for a future it waits on beside its
/// events.
struct SubscriberWaker(Arc<Subscriber>);

impl std::task::Wake for SubscriberWaker {
    fn wake(self: Arc<Self>) {
        self.0.wake.notify();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.wake.notify();
    }
}

/// Ends the waits of one subscription from another thread.
#[derive(Debug, Clone)]
pub struct AppliedStop(Arc<Subscriber>);

impl AppliedStop {
    /// Make every current and later [`AppliedSubscription::next`] that would
    /// wait return `None` instead.
    pub fn stop(&self) {
        self.0.stopped.store(true, Ordering::Release);
        self.0.wake.interrupt();
    }

    /// Whether [`Self::stop`] was called. A wait hands out a queued event
    /// first, so a consumer whose events keep coming asks this between them.
    pub fn is_stopped(&self) -> bool {
        self.0.stopped.load(Ordering::Acquire)
    }
}

/// Wakes the consumer of one subscription from another thread for work its
/// events do not carry, without ending its waits for good.
#[derive(Debug, Clone)]
pub struct AppliedNudge(Arc<Subscriber>);

impl AppliedNudge {
    /// Make the current or next [`AppliedSubscription::next`] that waits
    /// return `None` once. Nudges given before that return count as one.
    pub fn nudge(&self) {
        self.0.nudged.store(true, Ordering::Release);
        self.0.wake.notify();
    }
}

impl AppliedSubscription {
    /// The next event, waiting at most `wait`, or until one arrives or the
    /// subscription is stopped when `wait` is `None`. `None` when none
    /// arrived, or the wait was [nudged](AppliedNudge::nudge). An event the
    /// queue could not hold comes back as [`AppliedEvent::Replaced`], once,
    /// before the events queued after it.
    ///
    /// The thread that waits is the one the events wake, so one thread
    /// consumes a subscription.
    pub fn next(&self, wait: Option<Duration>) -> Option<AppliedEvent> {
        let deadline = wait.map(|wait| Instant::now() + wait);
        loop {
            if let Some(event) = self.try_next() {
                return Some(event);
            }
            if self.subscriber.stopped.load(Ordering::Acquire)
                || self.subscriber.nudged.swap(false, Ordering::AcqRel)
            {
                return None;
            }
            let timeout = match deadline {
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return None;
                    }
                    Some(deadline - now)
                }
                None => None,
            };
            // An event queued between the take above and this wait has
            // already notified, so the wait returns at once.
            self.subscriber.wake.bind();
            self.subscriber.wake.wait(timeout);
        }
    }

    /// [`Self::next`] that also ends when `ready` resolves: the subscription's
    /// own wakeup is `ready`'s waker, so the consumer sleeps on one wait for
    /// whichever comes first. An event already queued comes before `ready`;
    /// a stop, a nudge or the wait running out ends it as
    /// [`AppliedWaitEnd::Interrupted`], as `next` returns `None`.
    pub fn next_or<F>(&self, wait: Option<Duration>, mut ready: Pin<&mut F>) -> AppliedWaitEnd
    where
        F: Future<Output = ()> + ?Sized,
    {
        let deadline = wait.map(|wait| Instant::now() + wait);
        let waker = Waker::from(Arc::new(SubscriberWaker(Arc::clone(&self.subscriber))));
        let mut cx = Context::from_waker(&waker);
        loop {
            if let Some(event) = self.try_next() {
                return AppliedWaitEnd::Event(event);
            }
            if self.subscriber.stopped.load(Ordering::Acquire)
                || self.subscriber.nudged.swap(false, Ordering::AcqRel)
            {
                return AppliedWaitEnd::Interrupted;
            }
            // Registered with the wakeup the wait below sleeps on: readiness
            // that comes after this poll notifies it, and the notification
            // outlives the gap before the wait.
            if ready.as_mut().poll(&mut cx).is_ready() {
                return AppliedWaitEnd::Ready;
            }
            let timeout = match deadline {
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return AppliedWaitEnd::Interrupted;
                    }
                    Some(deadline - now)
                }
                None => None,
            };
            self.subscriber.wake.bind();
            self.subscriber.wake.wait(timeout);
        }
    }

    /// Whether the consumer was [nudged](AppliedNudge::nudge) since a wait or
    /// this call last said so. A wait looks at it only once no event is
    /// queued, so a consumer whose events keep coming takes it between its
    /// batches, before the work it is for: a nudge given during that work is
    /// then answered by the next one.
    pub fn take_nudge(&self) -> bool {
        self.subscriber.nudged.swap(false, Ordering::AcqRel)
    }

    /// A handle that stops this subscription's waits.
    pub fn stopper(&self) -> AppliedStop {
        AppliedStop(Arc::clone(&self.subscriber))
    }

    /// A handle that wakes this subscription's consumer once.
    pub fn nudger(&self) -> AppliedNudge {
        AppliedNudge(Arc::clone(&self.subscriber))
    }

    /// A handle reading how far this subscription's events were offered.
    pub fn position(&self) -> AppliedPosition {
        AppliedPosition(Arc::clone(&self.subscriber))
    }

    /// An event already queued, without waiting.
    pub fn try_next(&self) -> Option<AppliedEvent> {
        let mut queue = self.subscriber.queue.lock();
        let published = queue.published();
        if queue.lost.is_some_and(|lost| lost <= published) {
            queue.lost = None;
            return Some(AppliedEvent::Replaced);
        }
        if !self.subscriber.retained {
            if queue.events.front()?.0 > published {
                return None;
            }
            return queue.pop();
        }
        let index = queue.taken;
        let (seq, event) = queue.events.get(index)?;
        if *seq > published {
            return None;
        }
        let event = event.clone();
        queue.taken += 1;
        Some(event)
    }

    /// The partition this subscription follows.
    pub fn partition(&self) -> Partition {
        self.subscriber.tree.part
    }

    /// The tree this subscription follows.
    pub fn tree(&self) -> TreeId {
        self.subscriber.tree
    }
}

impl Drop for AppliedSubscription {
    fn drop(&mut self) {
        if let Some(feed) = self.feed.upgrade() {
            let mut subscribers = feed.subscribers.write();
            subscribers.retain(|s| !Arc::ptr_eq(s, &self.subscriber));
            feed.count_open(&subscribers);
        }
    }
}

impl AppliedFeed {
    /// How many subscriptions are open.
    #[cfg(test)]
    pub(crate) fn open(&self) -> usize {
        self.open.load(Ordering::Acquire)
    }

    /// Publish how many subscriptions are open, and how many of them follow
    /// the closed bound. Called under the `subscribers` write lock.
    fn count_open(&self, subscribers: &[Arc<Subscriber>]) {
        let following = subscribers
            .iter()
            .filter(|s| s.interest == AppliedInterest::ChangesAndClosedBounds)
            .count();
        self.following_closed_bounds
            .store(following, Ordering::Release);
        self.open.store(subscribers.len(), Ordering::Release);
    }

    /// Subscribe to the entries applied to `tree` from now on, queueing at
    /// most `capacity` of them; `retained` keeps each event after it is
    /// handed out until [`AppliedPosition::release`] passes it, and
    /// `interest` says whether rises of the closed bound are handed out too.
    pub(crate) fn subscribe(
        self: &Arc<Self>,
        tree: TreeId,
        capacity: usize,
        retained: bool,
        interest: AppliedInterest,
    ) -> AppliedSubscription {
        let subscriber = Arc::new(Subscriber {
            tree,
            retained,
            interest,
            capacity: capacity.max(1),
            delivered: AtomicU64::new(0),
            queue: parking_lot::Mutex::new(Queue::default()),
            wake: Wake::default(),
            stopped: AtomicBool::new(false),
            nudged: AtomicBool::new(false),
        });
        {
            let mut subscribers = self.subscribers.write();
            subscribers.push(Arc::clone(&subscriber));
            self.count_open(&subscribers);
        }
        AppliedSubscription {
            subscriber,
            feed: Arc::downgrade(self),
        }
    }

    /// Run the test pause between an entry's store write and its publication.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) fn pause_after_write(&self) {
        let hook = self.between_write_and_publish.lock().clone();
        if let Some(hook) = hook {
            hook();
        }
    }

    /// Announce that entry `index` is about to write `mutations` at
    /// `commit_ts`. Call before they reach the store and publish the result
    /// once they have: from this call on a reader counts the keys as pending,
    /// so no reader can see a write that a consumer's state lacks without
    /// being told; the consumer is handed the entry only once published.
    #[inline]
    pub(crate) fn stage(&self, index: u64, commit_ts: u64, mutations: &[Mutation]) -> StagedApply {
        if self.open.load(Ordering::Acquire) == 0 {
            return StagedApply::default();
        }
        self.stage_entry(index, commit_ts, mutations)
    }

    /// A persisted control entry closed history without changing this
    /// partition's keys. Queue it after publishing the bound, so an idle
    /// derived-index consumer can certify the entries it already folded; a
    /// subscription to [`AppliedInterest::Changes`] is neither queued nor
    /// woken.
    pub(crate) fn closed(&self, index: u64, at: u64) {
        if self.following_closed_bounds.load(Ordering::Acquire) == 0 {
            return;
        }
        let keys: Arc<[Vec<u8>]> = Arc::from([]);
        for subscriber in self.subscribers.read().iter() {
            if subscriber.interest != AppliedInterest::ChangesAndClosedBounds {
                continue;
            }
            let seq = stage(subscriber, |seq| AppliedEvent::Keys {
                seq,
                index,
                commit_ts: at,
                keys: Arc::clone(&keys),
            });
            publish(subscriber, seq);
        }
    }

    /// Report that `tree` was replaced wholesale, or every tree when `None`.
    #[inline]
    pub(crate) fn replaced(&self, tree: Option<TreeId>) {
        if self.open.load(Ordering::Acquire) == 0 {
            return;
        }
        for subscriber in self.subscribers.read().iter() {
            if tree.is_none_or(|t| t == subscriber.tree) {
                let seq = stage(subscriber, |_| AppliedEvent::Replaced);
                publish(subscriber, seq);
            }
        }
    }

    #[cold]
    fn stage_entry(&self, index: u64, commit_ts: u64, mutations: &[Mutation]) -> StagedApply {
        let mut staged = StagedApply::default();
        for subscriber in self.subscribers.read().iter() {
            let EntryEffect { keys, replaced } = entry_effect(subscriber.tree, mutations);
            let seq = if replaced {
                stage(subscriber, |_| AppliedEvent::Replaced)
            } else if !keys.is_empty() {
                let keys: Arc<[Vec<u8>]> = keys.into();
                stage(subscriber, |seq| AppliedEvent::Keys {
                    seq,
                    index,
                    commit_ts,
                    keys,
                })
            } else {
                continue;
            };
            staged.events.push((Arc::clone(subscriber), seq));
        }
        staged
    }
}

/// What an entry's mutations change in one followed tree.
struct EntryEffect {
    /// The keys of the tree the entry names, in the entry's order.
    keys: Vec<Vec<u8>>,
    /// The entry changes the tree in a way its keys do not name, so its
    /// follower rereads it whole.
    replaced: bool,
}

/// What `mutations` of one entry change in `tree`.
fn entry_effect(tree: TreeId, mutations: &[Mutation]) -> EntryEffect {
    let mut keys = Vec::new();
    let mut replaced = false;
    // The namespace the mutations from here on write: the last marker's. A
    // deployment partition's tree is the system set's whatever marker
    // precedes it.
    let mut namespace: Option<NamespaceId> = None;
    let follows =
        |part: Partition, namespace: Option<NamespaceId>| follows_tree(tree, part, namespace);
    for mutation in mutations {
        match mutation {
            Mutation::Namespace(id) => namespace = Some(*id),
            // An engine-reserved key is the engine's own bookkeeping (the
            // closure ledger): no consumer reads it.
            Mutation::Put { partition, key, .. }
            | Mutation::Delete { partition, key }
            | Mutation::Merge { partition, key, .. } => {
                let part = Partition::from(*partition);
                // A follower of node rows follows the versions of temporal
                // nodes too, kept in their timeline.
                let node_row = part == Partition::NodeHistory
                    && Partition::of_node_row(key) == part
                    && follows(Partition::Node, namespace);
                if (follows(part, namespace) || node_row)
                    && !crate::engine::coverage::is_reserved(key)
                {
                    keys.push(key.clone());
                }
            }
            Mutation::RemoveRange { partition, .. } => {
                replaced |= follows(Partition::from(*partition), namespace);
            }
            // A conditional registry write names the keys it may write: a
            // follower rereads those, and finds them changed or not as the
            // condition decided.
            Mutation::Command(
                coordinode_core::txn::proposal::MetadataCommand::ConditionalRegistryWrite {
                    put,
                    ..
                },
            ) => {
                if follows(Partition::Registry, namespace) {
                    keys.extend(put.iter().map(|(key, _)| key.clone()));
                }
            }
            // The keys any other command writes are decided as it applies
            // and are not in the entry, so a follower of its partition
            // rereads.
            Mutation::Command(command) => {
                replaced |= follows(Partition::from(command.partition()), namespace);
            }
            Mutation::Operation(_) => {
                replaced |= follows(Partition::Deployment, namespace);
            }
            // Derived entry keys are likewise decided as the unit applies, so
            // an index-partition follower rereads.
            Mutation::Derive(_) => {
                replaced |= follows(Partition::Idx, namespace);
            }
            // Writes nothing: the keys it names are written by the unit's own
            // row changes, staged above.
            Mutation::Effects(_) => {}
            // Writes nothing. A unit its principal may not write applies
            // nothing; a follower that rereads the keys staged above finds
            // them unchanged.
            Mutation::Actor(_) => {}
            // Lands in the table's own tree, which no consumer follows.
            Mutation::TableRow { .. } => {}
        }
    }
    EntryEffect { keys, replaced }
}

/// Whether a write to `part`, under the namespace marker `namespace`, lands
/// in `tree`: a deployment partition's write lands in the system set's tree,
/// any other in the tree of the namespace its marker names.
fn follows_tree(tree: TreeId, part: Partition, namespace: Option<NamespaceId>) -> bool {
    tree.part == part
        && match tree.scope {
            Scope::System => part.is_deployment(),
            Scope::Namespace(followed) => !part.is_deployment() && namespace == Some(followed),
        }
}

/// An entry announced to the subscribers and not yet published. Publishing
/// it, explicitly or by dropping it, hands it to the consumers; an entry
/// whose apply failed is published too, since the consumers read the store
/// and must not wait on it forever.
#[derive(Default)]
#[must_use = "publish the entry once it is in the store"]
pub(crate) struct StagedApply {
    events: Vec<(Arc<Subscriber>, u64)>,
}

impl StagedApply {
    /// The entry is in the store: hand it to the consumers.
    pub(crate) fn publish(self) {
        drop(self);
    }
}

impl Drop for StagedApply {
    fn drop(&mut self) {
        for (subscriber, seq) in self.events.drain(..) {
            publish(subscriber.as_ref(), seq);
        }
    }
}

/// Number the event `make` builds and queue it without waiting, as applying:
/// readers count its keys as pending at once, the consumer gets it only once
/// [`publish`]ed. A full queue marks the subscription lost from this event.
fn stage(subscriber: &Subscriber, make: impl FnOnce(u64) -> AppliedEvent) -> u64 {
    let mut queue = subscriber.queue.lock();
    // Under `queue`: one writer at a time, so a plain add cannot overflow
    // before 2^64 events.
    let seq = queue.staged + 1;
    queue.staged = seq;
    queue.applying.insert(seq);
    let event = make(seq);
    if matches!(event, AppliedEvent::Replaced) {
        queue.unknown_through = seq;
    }
    if queue.events.len() < subscriber.capacity {
        queue.events.push_back((seq, event));
    } else {
        queue.lost = Some(queue.lost.unwrap_or(seq));
        queue.unknown_through = seq;
    }
    seq
}

/// Event `seq` is in the store: the consumer may take it, and every event
/// before it that is in the store too.
fn publish(subscriber: &Subscriber, seq: u64) {
    let mut queue = subscriber.queue.lock();
    queue.applying.remove(&seq);
    let published = queue.published();
    // Under `queue`, with the events it covers queued or the subscription
    // marked lost, so a reader that sees the number finds one or the other.
    subscriber.delivered.store(published, Ordering::Release);
    // Those waiting for this event alone; nearly always there are none.
    let waiting: Vec<Waker> = queue
        .awaited
        .extract_if((seq, 0)..=(seq, u64::MAX), |_, _| true)
        .map(|(_, waker)| waker)
        .collect();
    drop(queue);
    subscriber.wake.notify();
    for waker in waiting {
        waker.wake();
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;
