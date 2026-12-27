//! Commits that have been admitted but whose writes have not landed yet.
//!
//! Validation reads committed state, and committed state is exactly what a
//! commit in flight is not yet part of. Between the moment one commit decides
//! that nothing has written its keys and the moment its own writes appear,
//! another commit can decide the same thing about the same keys, and both are
//! then applied: the later one silently replaces the earlier, which is the
//! lost update first-committer-wins exists to prevent.
//!
//! So a commit registers what it is about to write before it validates, and
//! validates against the registrations as well as against the state. The
//! registration is what closes the window: it is visible to everyone else from
//! the moment the timestamp is allocated, so there is no interval in which a
//! writer sees neither the effect nor the obligation.
//!
//! An overlap refuses whoever arrives second, in either direction. Letting the
//! earlier timestamp through because it lands first is wrong in the way that
//! is easy to argue oneself into: the commit already in flight read its value
//! at a snapshot that does not contain the arriving one, so when it applies
//! afterwards it overwrites it. Both orders lose an update, so both are
//! refused, and the loser retries against a state that now contains the
//! winner.
//!
//! A registration lasts until the writes are this store's state or are proven
//! never to be, not until the caller is answered: a caller may be answered
//! while the entry is in the log and not applied, or give up on one that still
//! commits. The hand-over to the log ([`PendingCommits::hand_over`]) keeps it
//! from there on.
//!
//! The table is leader-local and in memory: a registration stands for a commit
//! this process is running or handed to the log, and a commit it is no longer
//! running needs no registration. Durable protection for work that has reached
//! a promise is the prepared-participant mechanism, with its own lifetime.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use smallvec::SmallVec;

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::txn::invariant::ClaimScope;
use coordinode_core::txn::proposal::ProposalId;

use crate::engine::claims::Reservation;
use crate::engine::scope::{NamespaceId, TreeId};

/// A key a commit writes or conditions on, with the tree it lives in: keys
/// carry no namespace, so the same bytes in two namespaces' trees are two
/// keys, while a deployment partition's tree is one for every namespace.
pub type TreeKey = (TreeId, Vec<u8>);

/// Whose views a registered commit's complete effects can change: what a
/// view confined to one namespace waits for while the commit is in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectOwner {
    /// Rows of this namespace's trees only.
    Namespace(NamespaceId),
    /// State every namespace may depend on (the deployment's records, the
    /// catalog), effects of several namespaces, or effects whose extent is
    /// not known.
    Shared,
}

/// How completely a registered commit's keys describe its effects: whether a
/// reader may judge from them alone that the commit changes nothing it
/// reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Footprint {
    /// The commit's one effect is a write of its one registered key,
    /// replacing or removing that record: no other write, range removal,
    /// merge operand, kept count, stamped history, derived maintenance or
    /// catalog command.
    SinglePoint,
    /// The commit may have effects its keys do not name, or nothing is known
    /// of them.
    Unknown,
}

/// What a reader of one namespace reads of its node rows: rows of `trees`
/// (its namespace's node trees) under `prefix` for a scan of one shard, or
/// none of them (`None`) for a reader of catalog records only. A commit in
/// flight whose one effect is a write of a row of those trees it does not
/// read changes nothing it reads, nor the catalog it reads beside them.
#[derive(Debug, Clone, Copy)]
pub struct NodeScan<'s> {
    /// The node trees whose rows the reader may read.
    pub trees: &'s [TreeId],
    /// The prefix of the rows it reads in them; `None` when it reads none.
    pub prefix: Option<&'s [u8]>,
}

impl NodeScan<'_> {
    /// Whether `commit` is proven to change nothing this reader reads:
    /// confined to one namespace, its one effect
    /// ([`Footprint::SinglePoint`]) writes a row of the node trees the reader
    /// does not read. Any other commit, a shared one included, is waited for.
    fn excludes(&self, commit: &Admitted) -> bool {
        commit.footprint == Footprint::SinglePoint
            && matches!(commit.owner, EffectOwner::Namespace(_))
            && matches!(
                commit.scope.as_slice(),
                [(tree, key)] if self.trees.contains(tree)
                    && self.prefix.is_none_or(|prefix| !key.starts_with(prefix))
            )
    }
}

/// The commits in flight a view waits for and stays below.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewScope {
    /// Every commit in flight: a view of the whole deployment, or one that
    /// must hold for every namespace at its timestamp.
    Deployment,
    /// The commits whose effects a view confined to this namespace can see:
    /// its own and the shared ones.
    Namespace(NamespaceId),
}

impl ViewScope {
    /// Whether a commit owned by `owner` can change a view of this scope.
    fn sees(self, owner: EffectOwner) -> bool {
        match (self, owner) {
            (Self::Deployment, _) | (_, EffectOwner::Shared) => true,
            (Self::Namespace(view), EffectOwner::Namespace(commit)) => view == commit,
        }
    }
}

/// How an admission treats a commit already admitted on its keys.
#[derive(Debug, Clone, Copy)]
pub enum AdmissionWait {
    /// Refused at once ([`PendingCommits::admit_allocated`]).
    Refuse,
    /// Waits until the instant ([`PendingCommits::admit_allocated_waiting`]).
    Waiting(Instant),
    /// Waits until the instant, behind other waiters too
    /// ([`PendingCommits::admit_allocated_in_turn`]).
    InTurn(Instant),
}

/// What a commit's complete effects are to the views and the commits beside
/// it, recorded or decided under the lock it is admitted in.
pub struct CommitEffects<'c> {
    /// Whose views they can change.
    pub owner: EffectOwner,
    /// Whether its scope names every one of them.
    pub footprint: Footprint,
    /// What its writes were judged by; `None` for a commit nothing judged.
    pub judged: Option<Judged<'c>>,
    /// The records of the rules it settles: one held by another commit
    /// refuses it as [`Refusal::RuleHeld`].
    pub rules: RuleKeys,
    /// Where those rules are in force: changed for the commits after it once
    /// it is withdrawn.
    pub changes: Vec<ClaimScope>,
}

/// The records a commit settling rules others are judged by depends on, held
/// with its own keys once it is admitted.
#[derive(Debug, Clone, Default)]
pub struct RuleKeys {
    /// The rules' own records, which it writes.
    pub written: Vec<TreeKey>,
    /// The records the rules rest on, which it only needs to stand.
    pub rests_on: Vec<TreeKey>,
}

/// The rules a commit's writes were judged by.
#[derive(Clone, Copy)]
pub struct Judged<'c> {
    /// Their version ([`PendingCommits::judging_rules`]), read before the
    /// judging.
    pub under: u64,
    /// Whether the rules of a scope the commit writes under changed after
    /// `under`: it asks the versions for its own scopes, and only once some
    /// rules changed since.
    pub changed: &'c dyn Fn(&RuleVersions) -> bool,
}

/// When the rules of each scope last changed, by the scope's hash in a table
/// of a fixed size: it keeps no name and does not grow with the scopes there
/// ever were, and a scope dropped and created again is still known to have
/// changed. Two scopes sharing a slot share the later change, so a writer
/// under one may be judged again for a change of the other; none is missed.
#[derive(Debug)]
pub struct RuleVersions {
    /// Seeded per store: which names share a slot cannot be chosen.
    hasher: std::collections::hash_map::RandomState,
    /// The version of the last change of a scope in each slot; 0 before one.
    changed: Box<[u64]>,
}

impl Default for RuleVersions {
    fn default() -> Self {
        Self {
            hasher: std::collections::hash_map::RandomState::new(),
            changed: vec![0; Self::SLOTS].into_boxed_slice(),
        }
    }
}

impl RuleVersions {
    /// 8 KiB per store. A writer reads a few labels, so with every slot but
    /// theirs changed since it began, it still meets no change of its own.
    const SLOTS: usize = 1024;

    fn slot(&self, scope: &ClaimScope) -> usize {
        use std::hash::BuildHasher as _;
        // Below SLOTS, so it fits.
        (self.hasher.hash_one(scope) % Self::SLOTS as u64) as usize
    }

    fn change(&mut self, scope: &ClaimScope, version: u64) {
        let slot = self.slot(scope);
        self.changed[slot] = version;
    }

    /// Whether the rules of `scope` changed after `version`.
    pub fn changed_since(&self, scope: &ClaimScope, version: u64) -> bool {
        self.changed[self.slot(scope)] > version
    }
}

impl From<(EffectOwner, Footprint)> for CommitEffects<'_> {
    /// Effects nothing judged, changing no rule.
    fn from((owner, footprint): (EffectOwner, Footprint)) -> Self {
        Self {
            owner,
            footprint,
            judged: None,
            rules: RuleKeys::default(),
            changes: Vec::new(),
        }
    }
}

/// What [`AFTER_WAKE`] runs.
#[cfg(test)]
type WakeHook = Box<dyn FnOnce(&mut Table)>;

#[cfg(test)]
std::thread_local! {
    /// Runs once on this thread right after a waiting admission wakes, with
    /// the table held: what a landing commit and a cancellation arriving
    /// together leave.
    pub(super) static AFTER_WAKE: core::cell::RefCell<Option<WakeHook>> =
        const { core::cell::RefCell::new(None) };
}

/// Run this thread's [`AFTER_WAKE`] hook, if one is set.
#[cfg(test)]
fn after_wake(table: &mut Table) {
    AFTER_WAKE.with(|hook| {
        if let Some(hook) = hook.borrow_mut().take() {
            hook(table);
        }
    });
}

/// One admitted commit's write scope, keyed by the timestamp it will land at.
#[derive(Debug)]
struct Admitted {
    commit_ts: u64,
    /// Whose views its complete effects can change.
    owner: EffectOwner,
    /// Whether `scope` names every effect it has.
    footprint: Footprint,
    /// The keys this commit will write, excluding the commutative partitions
    /// whose concurrency story is the merge operator rather than exclusion.
    scope: Vec<TreeKey>,
    /// The keys this commit's writes are conditioned on without writing them.
    /// A writer of one of them in flight beside this commit would move it
    /// after the condition was checked; two commits that only condition on
    /// the same key leave it where both found it, so they do not collide.
    guards: Vec<TreeKey>,
    /// The conditions it reserved, once its write is sealed into a proposal:
    /// they protect what its keys do, for as long.
    claims: Option<Reservation>,
    /// See [`CommitEffects::changes`].
    changes: Vec<ClaimScope>,
}

/// A commit asking to be admitted, with what only its admission decides.
struct Candidate<'c> {
    /// Its scope and guards without the records of `rules`.
    commit: Admitted,
    /// See [`CommitEffects::rules`].
    rules: RuleKeys,
    /// See [`CommitEffects::judged`].
    judged: Option<Judged<'c>>,
}

/// The registered commits holding one key, by identity.
#[derive(Debug, Default)]
struct Holders {
    /// Commits that write the key.
    writers: Vec<u64>,
    /// Commits conditioned on the key without writing it.
    conditions: Vec<u64>,
}

impl Table {
    /// Index `commit`'s keys under `id`.
    fn index(&mut self, id: u64, commit: &Admitted) {
        for key in &commit.scope {
            self.by_key.entry(key.clone()).or_default().writers.push(id);
        }
        for key in &commit.guards {
            self.by_key
                .entry(key.clone())
                .or_default()
                .conditions
                .push(id);
        }
    }

    /// Remove `commit`'s keys indexed under `id`.
    fn unindex(&mut self, id: u64, commit: &Admitted) {
        let keys = commit.scope.iter().chain(commit.guards.iter());
        for key in keys {
            if let Some(holders) = self.by_key.get_mut(key) {
                holders.writers.retain(|h| *h != id);
                holders.conditions.retain(|h| *h != id);
                if holders.writers.is_empty() && holders.conditions.is_empty() {
                    self.by_key.remove(key);
                }
            }
        }
    }

    /// The timestamp registered commit `id` lands at.
    fn holder_ts(&self, id: u64) -> u64 {
        self.admitted.get(&id).map_or(0, |a| a.commit_ts)
    }
}

/// The admitted commits and the keys reserved by commits waiting to be.
#[derive(Debug, Default)]
struct Table {
    /// Keyed by an identity of its own rather than by the commit timestamp.
    /// Two commits sharing a timestamp are not something the clock produces,
    /// but a table that assumes it silently drops one of them and releases
    /// the other's registration early, which is a lost update arriving
    /// through the mechanism that exists to prevent it. The assumption is
    /// cheaper to remove than to rely on.
    admitted: HashMap<u64, Admitted>,
    /// Commits waiting for the admitted ones they overlap to land, by the
    /// same identity. Their keys turn away newcomers, so a waiter is not
    /// overtaken forever by writers that keep arriving.
    reserved: HashMap<u64, Admitted>,
    /// The admitted commits that write or condition on each key, by
    /// identity: an overlap check looks up its own keys instead of reading
    /// every commit registered, and the check runs on every commit. Keys
    /// hashed with the default, collision-resistant hasher: they carry user
    /// values.
    by_key: HashMap<TreeKey, Holders>,
    /// Timestamps allocated for log entries that are not in the log yet, by
    /// the same identity: metadata proposed outside a commit. They do not
    /// hold back this node's own snapshots, only the closed bound.
    unlogged: HashMap<u64, u64>,
    /// The proposal each registration's write travels in, by registration
    /// identity, once the caller has sealed it into one: the entry carrying
    /// that proposal applies its write before its own bound, so the bound
    /// that entry carries need not stay below it.
    sealed: HashMap<u64, ProposalId>,
    /// Each proposal a registration is sealed into, while one is: how many
    /// are, the leadership it was last appended to this member's log under,
    /// and whether this member applied it.
    proposals: HashMap<ProposalId, SealedProposal>,
    /// The highest bound handed out for a log entry.
    last_closed: u64,
    /// The highest timestamp withdrawn from the table: a timestamp at or
    /// above `last_closed` is in the log, but no entry says so yet.
    max_released: u64,
    /// How many timestamps were withdrawn, for a waiter on the next one.
    withdrawals: u64,
    /// The tasks waiting without a thread for a commit to finish or a term
    /// to begin applying ([`PendingWait`]), each under its wait's own number
    /// and only while that wait lives: as many as the waits in progress.
    /// Woken with the threads that wait for one.
    wakers: HashMap<u64, Waker>,
    /// The view (exclusive) through the last entry applied here that this
    /// member appended while it led ([`PendingCommits::note_led_through`]); 0
    /// before one was.
    led_below: u64,
    /// The lowest and the highest timestamp of the writes the log gave up
    /// without applying them here: another leader may still commit them.
    given_up: Option<(u64, u64)>,
    /// The exact times reads of a member wait for, by the number of the wait:
    /// one the log has to close past even when no write comes.
    awaited_times: HashMap<u64, u64>,
    /// See [`PendingCommits::judging_rules`], which reads it without the
    /// table. Raised only with the table held.
    judging_rules: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// The version the rules of each scope last changed at.
    rules_changed: RuleVersions,
}

/// A proposal registrations are sealed into.
#[derive(Debug, Default)]
struct SealedProposal {
    /// How many registrations are sealed into it.
    registrations: u32,
    /// The leadership it was last appended to this member's log under.
    appended: Option<Leadership>,
    /// Whether this member applied it.
    applied: bool,
    /// The term its commit was decided in ([`Admission::seal`]), or its write
    /// was asked for in ([`Unlogged::seal_in_term`]); `None` for a proposal
    /// any leader may append.
    decided_in: Option<u64>,
    /// How many hand-overs of it to the log have no outcome yet
    /// ([`PendingCommits::hand_over`]).
    handed: u32,
    /// The commit registrations sealed into it whose callers are gone while
    /// it can still apply: released when it applies here, or when its last
    /// hand-over ends.
    left: SmallVec<[u64; 1]>,
    /// Whether an admitted commit was sealed into it: its registration names
    /// whose views the proposal can change, and stands for as long as it can.
    commit: bool,
}

/// Registrations taken out of the table, to drop once it is unlocked: a
/// reservation wakes its own waiters. One proposal carries one commit, so
/// one fits without an allocation.
type Released = SmallVec<[Admitted; 1]>;

impl Table {
    /// Remove commit registration `id` and count it withdrawn; the removed
    /// registration, whose reservation the caller drops once the table is
    /// unlocked. `None` when it was released before.
    fn release(&mut self, id: u64) -> Option<Admitted> {
        self.unseal(id);
        let mut admitted = self.admitted.remove(&id)?;
        self.unindex(id, &admitted);
        self.max_released = self.max_released.max(admitted.commit_ts);
        self.withdrawals += 1;
        // Only here, not at its admission too: until now its records keep
        // every other commit settling the same rule out.
        for scope in std::mem::take(&mut admitted.changes) {
            self.change_rules(&scope);
        }
        Some(admitted)
    }

    /// Record that the rules of `scope` changed.
    fn change_rules(&mut self, scope: &ClaimScope) {
        let version = 1 + self
            .judging_rules
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        self.rules_changed.change(scope, version);
    }

    /// Whether rules `judged` writes under changed since it was judged.
    fn outdated(&self, judged: &Judged<'_>) -> bool {
        judged.under
            != self
                .judging_rules
                .load(std::sync::atomic::Ordering::Acquire)
            && (judged.changed)(&self.rules_changed)
    }

    /// What holds one of the records of `rules` now, as its refusal: a commit
    /// in flight, or one waiting for its turn, that writes it, or that is
    /// conditioned on one `rules` writes. The one answer both the admission
    /// of a commit settling them and its wait go by.
    fn rule_holder(&self, rules: &RuleKeys) -> Option<Refusal> {
        let held = |rule: &TreeKey, writes: bool| {
            if let Some(holders) = self.by_key.get(rule)
                && let Some(holder) = holders
                    .writers
                    .first()
                    .or_else(|| holders.conditions.first().filter(|_| writes))
            {
                return Some(Refusal::Overlap {
                    tree: rule.0,
                    key: rule.1.clone(),
                    holder_ts: self.holder_ts(*holder),
                });
            }
            self.reserved
                .values()
                .any(|waiter| {
                    waiter.scope.contains(rule) || (writes && waiter.guards.contains(rule))
                })
                .then(|| Refusal::Reserved {
                    tree: rule.0,
                    key: rule.1.clone(),
                })
        };
        rules
            .written
            .iter()
            .find_map(|rule| held(rule, true))
            .or_else(|| rules.rests_on.iter().find_map(|rule| held(rule, false)))
    }

    /// Whether commit registration `id` stays past its caller: its proposal
    /// was handed to the log, where it can still apply, and has not applied
    /// here. Recorded as left to that proposal.
    fn leave_to_log(&mut self, id: u64) -> bool {
        if !self.admitted.contains_key(&id) {
            return false;
        }
        let Some(sealing) = self
            .sealed
            .get(&id)
            .and_then(|proposal| self.proposals.get_mut(proposal))
        else {
            return false;
        };
        let stays = sealing.handed > 0 && !sealing.applied;
        if stays {
            sealing.left.push(id);
        }
        stays
    }

    /// Release the registrations `left` to a proposal.
    fn release_left(&mut self, left: SmallVec<[u64; 1]>, released: &mut Released) {
        released.extend(left.into_iter().filter_map(|id| self.release(id)));
    }

    /// Seal registration `id` into `proposal`; what is kept of that proposal.
    fn seal(&mut self, id: u64, proposal: ProposalId) -> &mut SealedProposal {
        let was = self.sealed.insert(id, proposal);
        if let Some(was) = was
            && was != proposal
        {
            self.release_seal(was);
        }
        let sealing = self.proposals.entry(proposal).or_default();
        if was != Some(proposal) {
            sealing.registrations += 1;
        }
        sealing
    }

    /// End registration `id`'s seal, if it has one.
    fn unseal(&mut self, id: u64) {
        if let Some(proposal) = self.sealed.remove(&id) {
            self.release_seal(proposal);
        }
    }

    fn release_seal(&mut self, proposal: ProposalId) {
        if let std::collections::hash_map::Entry::Occupied(mut sealing) =
            self.proposals.entry(proposal)
        {
            // Counted up once per registration sealed into it.
            sealing.get_mut().registrations -= 1;
            if sealing.get().registrations == 0 {
                sealing.remove();
            }
        }
    }

    /// The view (exclusive) the group's log brings nothing under any more but
    /// the commits admitted here: `settled`, or a later one proven by what this
    /// member appended while it led.
    ///
    /// An entry it appended has applied here, so every entry before it has,
    /// and every later one is either its own, registered in this table until
    /// it applies or is given up, or a later leader's. That leader applies
    /// this entry before it stamps anything, and refuses to append a write
    /// stamped no later than what the earlier terms committed
    /// ([`PendingCommits::earlier_leaders_below`]). So up to that entry only
    /// what this table still holds can land, whoever leads by then: an admitted
    /// commit, whose owner says which views it can change and which the reader
    /// of this view counts for its own scope; a write whose owner is not known
    /// and one the log gave up, both of which hold every view back.
    fn log_view(&self, settled: u64) -> u64 {
        let mut below = self.led_below;
        if let Some((lowest, _)) = self.given_up {
            below = below.min(lowest);
        }
        // Nothing led here reaches past the settled view: the holds are not
        // looked through.
        if below <= settled {
            return settled;
        }
        for (id, commit_ts) in &self.unlogged {
            if *commit_ts < below && self.may_change_any_view(id) {
                below = *commit_ts;
            }
        }
        below.max(settled)
    }

    /// Whether the write of the not-yet-logged hold `id` can still land in a
    /// view nobody said it cannot change. Not once its proposal applied here,
    /// nor when the commit sealed into that proposal answers for it.
    fn may_change_any_view(&self, id: &u64) -> bool {
        self.sealed
            .get(id)
            .and_then(|proposal| self.proposals.get(proposal))
            .is_none_or(|sealing| !sealing.applied && !sealing.commit)
    }

    /// Whether `proposal` was appended to this member's log under `leading`.
    fn appended_under(&self, proposal: &ProposalId, leading: Leadership) -> bool {
        self.proposals
            .get(proposal)
            .is_some_and(|sealing| sealing.appended == Some(leading))
    }

    /// The earliest time a read waits for that no bound handed out is past.
    fn first_awaited_time(&self) -> Option<u64> {
        self.awaited_times
            .values()
            .copied()
            .filter(|ts| *ts >= self.last_closed)
            .min()
    }

    /// Whether any of `proposals` carries a commit decided in a term other
    /// than `term` and not applied here.
    fn any_decided_outside(&self, proposals: &[ProposalId], term: u64) -> bool {
        proposals.iter().any(|proposal| {
            self.proposals.get(proposal).is_some_and(|sealing| {
                !sealing.applied && sealing.decided_in.is_some_and(|decided| decided != term)
            })
        })
    }
}

/// The leadership a log entry was appended under: the term and the node that
/// led it in that term. No two leaderships share both, and a leader never
/// removes an entry it appended while it still leads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Leadership {
    /// The leader's term.
    pub term: u64,
    /// The node that led in it.
    pub node: u64,
}

impl Leadership {
    /// Whether this leadership comes after `other` in the group's log: in a
    /// later term, or in the same one by the node that won it from `other`'s.
    fn follows(self, other: Self) -> bool {
        (self.term, self.node) > (other.term, other.node)
    }
}

/// The commits this leader has admitted but not yet applied.
#[derive(Debug)]
pub struct PendingCommits {
    inner: Mutex<Table>,
    next_id: std::sync::atomic::AtomicU64,
    /// Woken whenever a commit finishes, so a reader waiting for the view it
    /// asked for does not have to poll for it.
    finished: Condvar,
    max_in_flight: usize,
    /// The lowest commit timestamp applied here and not yet durable in this
    /// store's own journal; `u64::MAX` when everything applied is durable. A
    /// durable view and the GC watermark stay below it. The journal lowers it
    /// before an entry is applied and raises it after a sync.
    durable_ceiling: std::sync::atomic::AtomicU64,
    /// The term of the last entry of the group's log applied here
    /// ([`Self::note_leadership`]); 0, in which no member leads, before any
    /// was.
    applied_term: std::sync::atomic::AtomicU64,
    /// The node that led in [`Self::applied_term`] when it appended that
    /// entry: two can lead in one term, one after the other.
    applied_node: std::sync::atomic::AtomicU64,
    /// See [`Self::earlier_leaders_below`].
    earlier_leaders_below: std::sync::atomic::AtomicU64,
    /// The view a read of a member applying a group's log stands on
    /// ([`Self::settled_view`]); 0 while there is none.
    settled: std::sync::atomic::AtomicU64,
    /// See [`Self::judging_rules`]. The table's own, read without it.
    judging_rules: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

/// Why a wait for the commits a scan waits for ended before they finished
/// ([`PendingCommits::await_scan_complete_at`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AwaitEnd {
    /// The waiter's stop was set.
    Stopped,
    /// The deadline passed with this commit still in flight.
    TimedOut(u64),
}

/// Why an admission was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// Another commit in flight writes a key this one writes or conditions
    /// on, or conditions on a key this one writes.
    Overlap {
        /// The tree of the key both commits touch.
        tree: TreeId,
        /// The key itself, for the message the caller has to produce.
        key: Vec<u8>,
        /// The timestamp the commit holding it will land at.
        holder_ts: u64,
    },
    /// A commit waiting for its turn has reserved a key this one writes or
    /// conditions on; retried, this one lands after it.
    Reserved {
        /// The tree of the key both commits touch.
        tree: TreeId,
        /// The key itself, for the message the caller has to produce.
        key: Vec<u8>,
    },
    /// The table is at its bound. Admitting more would let the memory the
    /// guard holds grow with load, so the commit is refused while it can
    /// still be retried, rather than the bound being discovered later as
    /// exhaustion somewhere else.
    AtCapacity {
        /// The number of commits the table admits at once.
        limit: usize,
    },
    /// The command reached its own deadline or was cancelled before it was
    /// admitted; nothing is held.
    Stopped(BudgetStop),
    /// The rules its writes were judged by changed since
    /// ([`PendingCommits::change_judging_rules`]). No timestamp was taken and
    /// nothing is held: judged again, it is admitted.
    RulesChanged,
    /// Another commit holds the record of a rule this one settles. No
    /// timestamp was taken and nothing is held: once that commit ended
    /// ([`PendingCommits::await_rules`]) this one goes on by what it left.
    RuleHeld,
}

impl PendingCommits {
    /// An empty table admitting at most `max_in_flight` commits at once.
    pub fn new(max_in_flight: usize) -> Self {
        let table = Table::default();
        let judging_rules = std::sync::Arc::clone(&table.judging_rules);
        Self {
            inner: Mutex::new(table),
            next_id: std::sync::atomic::AtomicU64::new(0),
            finished: Condvar::new(),
            max_in_flight,
            durable_ceiling: std::sync::atomic::AtomicU64::new(u64::MAX),
            applied_term: std::sync::atomic::AtomicU64::new(0),
            applied_node: std::sync::atomic::AtomicU64::new(0),
            earlier_leaders_below: std::sync::atomic::AtomicU64::new(0),
            settled: std::sync::atomic::AtomicU64::new(0),
            judging_rules,
        }
    }

    /// The version of the rules a writer judges the state it leaves by, what
    /// the vector indexes take among them: one for all of them, so rules that
    /// stand cost a comparison. Read before judging and named at the
    /// admission ([`Judged::under`]), which refuses a commit writing where
    /// they changed since.
    pub fn judging_rules(&self) -> u64 {
        self.judging_rules
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Put the rules already published for `scope` in force: every commit
    /// writing under it admitted after this call was judged by them. The
    /// commits admitted before it, which earlier rules judged, are those in
    /// flight now or landed: what reads the store once they land
    /// ([`Self::await_scan_complete_at`]) misses none of them.
    pub fn change_judging_rules(&self, scope: &ClaimScope) {
        self.inner.lock().change_rules(scope);
    }

    /// Whether the rules changed where `judged` writes since it was judged.
    pub fn is_outdated(&self, judged: &Judged<'_>) -> bool {
        // Rules that stand answer most askers without the lock.
        judged.under != self.judging_rules() && self.inner.lock().outdated(judged)
    }

    /// Wait until no other commit holds one of the records of `rules`
    /// ([`Refusal::RuleHeld`]), up to the instant `wait` names. Without one
    /// it waits until the holder ends or the command does: who settles a rule
    /// first is no conflict of the callers', who named no such record. Woken
    /// by the commits that end; holds nothing meanwhile.
    ///
    /// # Errors
    ///
    /// [`Refusal::Stopped`] when the command's own deadline or cancellation
    /// (`stop`) came first, or a wait in turn ran out; otherwise what still
    /// holds the record when the wait ran out.
    pub fn await_rules(
        &self,
        rules: &RuleKeys,
        wait: AdmissionWait,
        stop: Option<&QueryBudget>,
    ) -> Result<(), Refusal> {
        let until = match wait {
            AdmissionWait::Refuse => None,
            AdmissionWait::Waiting(until) | AdmissionWait::InTurn(until) => Some(until),
        };
        let mut table = self.inner.lock();
        loop {
            if let Some(stopped) = Self::stopped(stop) {
                return Err(stopped);
            }
            let Some(held) = table.rule_holder(rules) else {
                return Ok(());
            };
            if until.is_some_and(|until| Instant::now() >= until) {
                return Err(if matches!(wait, AdmissionWait::InTurn(_)) {
                    Refusal::Stopped(BudgetStop::Deadline)
                } else {
                    held
                });
            }
            let wait = self
                .next_id
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::engine::wait::park(
                &mut table,
                |table, waker| {
                    table.wakers.insert(wait, waker);
                },
                |table| {
                    table.wakers.remove(&wait);
                },
                until,
                stop,
            );
        }
    }

    /// The latest view (exclusive) no entry of the group's log still to apply
    /// here lands under and every tree serves; 0 while there is none.
    pub fn settled_view(&self) -> u64 {
        self.settled.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The latest view (exclusive) of `scope` at or below the clock's value
    /// that nothing still to come lands under: below every commit in flight it
    /// can see and, on a `member` applying a group's log, under what that log
    /// brings nothing more to. `None` on a member with no
    /// [`Self::settled_view`]. A commit confined to another namespace holds a
    /// view back only through the settled view, and a member that led proves
    /// more than that one.
    ///
    /// One lock covers the clock and both looks: a commit admitted after it is
    /// stamped above the clock value read here.
    pub fn whole_view_in(
        &self,
        scope: ViewScope,
        member: bool,
        read_clock: impl FnOnce() -> u64,
    ) -> Option<u64> {
        let table = self.inner.lock();
        let latest = read_clock();
        let below = if member {
            latest.min(self.log_view(&table)?)
        } else {
            latest
        };
        Some(Self::floor_of(&table, below, scope))
    }

    /// [`Self::whole_view_in`] of a member whose log has `closed` its bound,
    /// whether or not every tree serves it yet: how far the commits of
    /// `scope` are known here, not a view to read.
    pub(crate) fn known_view_in(
        &self,
        scope: ViewScope,
        closed: u64,
        read_clock: impl FnOnce() -> u64,
    ) -> u64 {
        let table = self.inner.lock();
        let latest = read_clock();
        Self::floor_of(&table, latest.min(table.log_view(closed)), scope)
    }

    /// How much of `view` (exclusive) of `scope` is complete here now: below
    /// the commits in flight it can see and the journal entries not yet
    /// durable and, on a `member` applying a group's log, under what that log
    /// brings nothing more to; 0 on a member with no settled view.
    pub fn complete_below(&self, view: u64, scope: ViewScope, member: bool) -> u64 {
        self.complete_below_in(&self.inner.lock(), view, scope, member)
    }

    fn complete_below_in(&self, table: &Table, view: u64, scope: ViewScope, member: bool) -> u64 {
        // The floor is read before the ceiling, as in [`Self::durable_floor`].
        let landed = Self::floor_of(table, view, scope);
        let durable = landed.min(self.durable_ceiling());
        if member {
            durable.min(self.log_view(table).unwrap_or(0))
        } else {
            durable
        }
    }

    /// [`Table::log_view`] over the settled view; `None` while there is none.
    fn log_view(&self, table: &Table) -> Option<u64> {
        match self.settled_view() {
            0 => None,
            settled => Some(table.log_view(settled)),
        }
    }

    /// Record that an entry this member appended while it led has applied
    /// here in full, every commit applied so far being below `below`, and
    /// wake the tasks waiting for a view. Only for an entry whose writer this
    /// process answers: one it finds in its log after a restart says nothing
    /// of the others it appended with it. A group's only voter, leading, that
    /// has applied the whole log it opened with and has taken no new write
    /// yet may record it too: every entry still to come is one it appends
    /// from here on. Called by the one task that applies, or while none can.
    pub(crate) fn note_led_through(&self, below: u64) {
        let mut table = self.inner.lock();
        // Of the same height too: an apply releases what held a view back.
        table.led_below = table.led_below.max(below);
        Self::wake_tasks(table);
    }

    /// Wake the tasks waiting without a thread, leaving the threads that wait
    /// for a commit to finish asleep.
    fn wake_tasks(mut table: parking_lot::MutexGuard<'_, Table>) {
        if table.wakers.is_empty() {
            return;
        }
        let wakers = std::mem::take(&mut table.wakers);
        drop(table);
        for waker in wakers.into_values() {
            waker.wake();
        }
    }

    /// Publish `view` as [`Self::settled_view`], or withdraw it with 0, and
    /// wake the tasks waiting for one. Withdrawn, what this member proved
    /// while it led goes too: the store can hold another history now. Called
    /// by the one task that applies.
    pub(crate) fn note_settled(&self, view: u64) {
        // Stored before the table is locked to take the wakers: a wait checks
        // it and registers under that lock, so it finds one or the other.
        self.settled
            .store(view, std::sync::atomic::Ordering::Release);
        let mut table = self.inner.lock();
        if view == 0 {
            table.led_below = 0;
            table.given_up = None;
            return;
        }
        // No entry still to come lands under the bound, given up or not.
        if table.given_up.is_some_and(|(_, highest)| highest < view) {
            table.given_up = None;
        }
        // Raised with every entry: nobody waiting costs one look.
        Self::wake_tasks(table);
    }

    /// Record that an entry of `leading` is about to apply here, every entry
    /// of an earlier leadership that will ever commit having applied: their
    /// commits are below `committed_below`. Called by the one task that
    /// applies, once per leadership: every attempt reads the term as it opens,
    /// and a store per entry would take the line from them each time.
    pub(crate) fn note_leadership(&self, leading: Leadership, committed_below: u64) {
        use std::sync::atomic::Ordering;
        self.earlier_leaders_below
            .store(committed_below, Ordering::Release);
        let mut table = self.inner.lock();
        // What the log gave up either applied by now or never will.
        table.given_up = None;
        self.applied_node.store(leading.node, Ordering::Release);
        // Released after those entries' effects, so whoever reads the term
        // finds them. Stored before the wakers are taken, under the lock a
        // wait registers under.
        self.applied_term.store(leading.term, Ordering::Release);
        self.wake_all(table);
    }

    /// The leadership of the last entry applied here; term 0 before any was.
    pub(crate) fn applied_leadership(&self) -> Leadership {
        Leadership {
            term: self.applied_term(),
            node: self.applied_node.load(std::sync::atomic::Ordering::Acquire),
        }
    }

    /// The view (exclusive) of what the leaderships before the last one
    /// applied here committed. A leader appends no new write stamped below
    /// it: a member that led one of them may have answered a read there.
    pub fn earlier_leaders_below(&self) -> u64 {
        self.earlier_leaders_below
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// The term whose predecessors' entries are all in the state read from
    /// here on. A commit decided against that state holds for the log only
    /// while a member leads in this very term: before a later one, another
    /// leader may write what the decision did not see, and under a timestamp
    /// below its view when that leader's clock is behind.
    pub fn applied_term(&self) -> u64 {
        self.applied_term.load(std::sync::atomic::Ordering::Acquire)
    }

    /// See the field: the first commit timestamp a durable view excludes.
    pub fn durable_ceiling(&self) -> u64 {
        self.durable_ceiling
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Lower [`Self::durable_ceiling`] to `commit_ts`: a journal entry
    /// stamped there is appended and not yet durable.
    pub(crate) fn lower_durable_ceiling(&self, commit_ts: u64) {
        self.durable_ceiling
            .fetch_min(commit_ts, std::sync::atomic::Ordering::AcqRel);
    }

    /// Set [`Self::durable_ceiling`] after a sync made the journal durable
    /// below `ceiling`, and wake the waits for a durable bound
    /// ([`Self::durable_at`]). Stored before the table is locked to take the
    /// wakers, so a wait that checks the ceiling under that lock and then
    /// registers either sees the new value or is woken by it.
    /// A sync that leaves the ceiling where it was (a journaled write found
    /// nothing unsynced) unblocks no wait and wakes none.
    pub(crate) fn raise_durable_ceiling(&self, ceiling: u64) {
        let before = self
            .durable_ceiling
            .swap(ceiling, std::sync::atomic::Ordering::AcqRel);
        if ceiling > before {
            self.wake_all(self.inner.lock());
        }
    }

    /// Whether a durable view of `scope` at a bound of `ts` is ready now: no
    /// commit it can see at or below it in flight, and every journal entry at
    /// or below it synced.
    fn durable_met(&self, table: &Table, ts: u64, scope: ViewScope) -> bool {
        Self::first_at(table, ts, scope).is_none() && self.durable_ceiling() > ts
    }

    /// How far a durable view of `scope` bounded below by `ts` is complete
    /// now: just below the first commit it can see at or below it in flight,
    /// or below the first entry not yet synced; `None` when the bound is met,
    /// or when what holds it back is the first timestamp there is.
    pub fn durable_ready_through(&self, ts: u64, scope: ViewScope) -> Option<u64> {
        let table = self.inner.lock();
        // One position decides and is reported: a sync raises the ceiling
        // without the table lock, so a second read could find the bound met
        // and report a position above it.
        let blocking = Self::durable_blocking(&table, self.durable_ceiling(), ts, scope)?;
        blocking.checked_sub(1)
    }

    /// The first timestamp holding a durable view of `scope` bounded below by
    /// `ts` back: the first commit it can see at or below it in flight, or the
    /// ceiling when it is at or below `ts`, whichever is lower; `None` when
    /// neither holds it. The journal is the deployment's one prefix, so its
    /// unsynced tail holds every scope back.
    fn durable_blocking(table: &Table, ceiling: u64, ts: u64, scope: ViewScope) -> Option<u64> {
        let unsynced = (ceiling <= ts).then_some(ceiling);
        match (Self::first_at(table, ts, scope), unsynced) {
            (Some(in_flight), Some(unsynced)) => Some(in_flight.min(unsynced)),
            (in_flight, unsynced) => in_flight.or(unsynced),
        }
    }

    /// Whether a durable view of `scope` bounded below by `ts` would be held
    /// back now, by a commit it can see in flight or a journal entry not yet
    /// synced at or below it.
    pub fn durable_blocked_at(&self, ts: u64, scope: ViewScope) -> bool {
        !self.durable_met(&self.inner.lock(), ts, scope)
    }

    /// The highest snapshot at or below `view` holding only durable effects:
    /// below every commit in flight and every journal entry not yet durable.
    /// The in-flight floor is read first: a commit no longer in flight
    /// lowered the ceiling before it released its registration, so read
    /// after that release the ceiling already covers it.
    pub fn durable_floor(&self, view: u64) -> u64 {
        self.durable_floor_in(ViewScope::Deployment, view)
    }

    /// [`Self::durable_floor`] for a view of `scope`: below the commits in
    /// flight it can see, and below every journal entry not yet durable,
    /// whoever's: the journal is the deployment's one prefix.
    pub fn durable_floor_in(&self, scope: ViewScope, view: u64) -> u64 {
        self.snapshot_floor_in(scope, || view)
            .min(self.durable_ceiling())
    }

    /// Wait until no commit at or below `ts` is still in flight, so a read at
    /// exactly `ts` sees a complete state.
    ///
    /// This is for a caller that named its timestamp: a time-travel read, a
    /// causal read with a lower bound, a cursor resuming at the cut it
    /// started on. Such a timestamp is preserved rather than lowered, so the
    /// only way to make it complete is to let the commits under it land.
    ///
    /// Returns the timestamp of a commit still in flight when the deadline
    /// passed. A caller answers that with an explicit timeout: waiting longer
    /// is its decision to make, and quietly reading an incomplete state or
    /// moving to another timestamp is not.
    pub fn await_complete_at(&self, ts: u64, timeout: Duration) -> Result<(), u64> {
        let deadline = Instant::now() + timeout;
        let mut table = self.inner.lock();
        loop {
            let Some(blocking) = Self::first_at(&table, ts, ViewScope::Deployment) else {
                return Ok(());
            };
            if self.finished.wait_until(&mut table, deadline).timed_out() {
                return Err(blocking);
            }
        }
    }

    /// [`Self::await_complete_at`] for `scan` in a view of `scope`, up to
    /// `deadline` (`None`: for as long as such a commit is in flight), ending
    /// early once `stop` is set: it waits for every commit
    /// that view can see at or below `ts`, never another namespace's, except
    /// one proven to change nothing the scan reads ([`NodeScan`]). `stop` is
    /// read under the lock the waiter parks on, before it parks and each
    /// time it wakes, so a [`Self::wake_waiters`] after setting it is never
    /// missed. Returns whether there was a commit to wait for.
    pub fn await_scan_complete_at(
        &self,
        ts: u64,
        scope: ViewScope,
        scan: NodeScan<'_>,
        deadline: Option<Instant>,
        stop: &core::sync::atomic::AtomicBool,
    ) -> Result<bool, AwaitEnd> {
        let mut waited = false;
        let mut table = self.inner.lock();
        loop {
            if stop.load(core::sync::atomic::Ordering::Acquire) {
                return Err(AwaitEnd::Stopped);
            }
            let Some(blocking) = Self::first_for_scan(&table, ts, scope, scan) else {
                return Ok(waited);
            };
            waited = true;
            let Some(deadline) = deadline else {
                self.finished.wait(&mut table);
                continue;
            };
            if self.finished.wait_until(&mut table, deadline).timed_out()
                && !stop.load(core::sync::atomic::Ordering::Acquire)
                && Self::first_for_scan(&table, ts, scope, scan).is_some()
            {
                return Err(AwaitEnd::TimedOut(blocking));
            }
        }
    }

    /// [`Self::snapshot_floor_in`] for `scan`: below every commit in flight
    /// a view of `scope` can see, except one proven to change nothing the
    /// scan reads ([`NodeScan`]), by the rule
    /// [`Self::await_scan_complete_at`] waits by. The clock is read under
    /// the same lock that admits a commit, as for every floor.
    pub fn snapshot_floor_for_scan(
        &self,
        scope: ViewScope,
        scan: NodeScan<'_>,
        read_clock: impl FnOnce() -> u64,
    ) -> u64 {
        let table = self.inner.lock();
        let latest = read_clock();
        Self::first_for_scan(&table, latest, scope, scan).unwrap_or(latest)
    }

    /// The first commit at or below `ts` that `scan` in a view of `scope`
    /// stays below and waits for, if any.
    fn first_for_scan(table: &Table, ts: u64, scope: ViewScope, scan: NodeScan<'_>) -> Option<u64> {
        table
            .admitted
            .values()
            .filter(|a| a.commit_ts <= ts && scope.sees(a.owner) && !scan.excludes(a))
            .map(|a| a.commit_ts)
            .min()
    }

    /// Wake every thread waiting for commits to finish, under the lock they
    /// park on: one that set a flag its waiters read
    /// ([`Self::await_scan_complete_at`]) before calling this is seen by each
    /// of them. Returns how many were parked.
    pub fn wake_waiters(&self) -> usize {
        let _table = self.inner.lock();
        self.finished.notify_all()
    }

    /// [`Self::await_complete_at`] for a task and a view of `scope`, holding
    /// no thread while it waits: ready once no commit that view can see at or
    /// below `ts` is in flight. Woken by the commits that finish, as the
    /// threads waiting for one are; its caller bounds the wait.
    pub fn complete_at(self: &Arc<Self>, ts: u64, scope: ViewScope) -> PendingWait {
        self.wait_until(Until::Complete { ts, scope })
    }

    /// [`Self::complete_at`] for a view that holds only durable effects:
    /// ready once, besides, every journal entry at or below `ts` is synced.
    /// Woken by the commits that finish and by the journal's syncs.
    pub fn durable_at(self: &Arc<Self>, ts: u64, scope: ViewScope) -> PendingWait {
        self.wait_until(Until::Durable { ts, scope })
    }

    /// Ready once [`Self::applied_term`] is `term` or later: a view chosen
    /// from then on holds all that the leaders before `term` committed.
    /// Holds no thread while it waits; its caller bounds the wait.
    pub fn term_applied(self: &Arc<Self>, term: u64) -> PendingWait {
        self.wait_until(Until::TermApplied(term))
    }

    /// Whether this member has a view, and its log brings no commit at or
    /// below `bound` any more but those in flight here: past the settled
    /// view, or through what it appended while it led.
    pub fn is_settled_above(&self, bound: u64) -> bool {
        // The settled view answers most askers without the lock.
        self.settled_view() > bound || self.is_settled_above_in(&self.inner.lock(), bound)
    }

    fn is_settled_above_in(&self, table: &Table, bound: u64) -> bool {
        self.log_view(table).is_some_and(|view| view > bound)
    }

    /// Whether a view of `scope` on a member applying a group's log holds
    /// every commit at or below `bound`: [`Self::is_settled_above`] it, and
    /// none the view can see in flight there.
    pub fn is_whole_above(&self, bound: u64, scope: ViewScope) -> bool {
        self.settled_view() > bound || self.is_whole_above_in(&self.inner.lock(), bound, scope)
    }

    fn is_whole_above_in(&self, table: &Table, bound: u64, scope: ViewScope) -> bool {
        self.is_settled_above_in(table, bound) && Self::first_at(table, bound, scope).is_none()
    }

    /// Ready once [`Self::is_settled_above`] `bound`. Holds no thread while
    /// it waits; its caller bounds the wait.
    pub fn settled_above(self: &Arc<Self>, bound: u64) -> PendingWait {
        self.wait_until(Until::SettledAbove(bound))
    }

    /// Ready once [`Self::is_whole_above`] `bound` for `scope`. Holds no
    /// thread while it waits; its caller bounds the wait.
    pub fn whole_above(self: &Arc<Self>, bound: u64, scope: ViewScope) -> PendingWait {
        self.wait_until(Until::WholeAbove { bound, scope })
    }

    /// Whether a read of `scope` at exactly `ts` has every commit it covers
    /// here, durable; on a `member` applying a group's log also none still to
    /// come. A later view does not stand in for it: the time is the read's.
    pub fn holds_time(&self, ts: u64, scope: ViewScope, member: bool) -> bool {
        self.holds_time_in(&self.inner.lock(), ts, scope, member)
    }

    fn holds_time_in(&self, table: &Table, ts: u64, scope: ViewScope, member: bool) -> bool {
        // At the top of the domain nothing is above `ts` to be missing.
        let view = ts.saturating_add(1);
        self.complete_below_in(table, view, scope, member) >= view
    }

    /// Ready once [`Self::holds_time`]. While it waits on a `member` that
    /// leads, that member closes its log past `ts` as soon as it may, without
    /// waiting for a write to do so. On any other member the wait is not
    /// known to the leader and asks nothing of it: it ends with an entry that
    /// comes for a reason of its own, or with the caller's bound. Holds no
    /// thread; its caller bounds the wait.
    pub fn time_held(self: &Arc<Self>, ts: u64, scope: ViewScope, member: bool) -> PendingWait {
        self.wait_until(Until::TimeHeld { ts, scope, member })
    }

    /// Whether a read waits for a time no bound handed out is past yet
    /// ([`Self::time_held`]).
    pub fn awaits_a_time(&self) -> bool {
        let table = self.inner.lock();
        table.first_awaited_time().is_some()
    }

    fn wait_until(self: &Arc<Self>, until: Until) -> PendingWait {
        PendingWait {
            pending: Arc::clone(self),
            until,
            registered: None,
        }
    }

    /// How many commits are waiting their turn behind commits on their keys,
    /// holding a reservation.
    pub fn waiting(&self) -> usize {
        self.inner.lock().reserved.len()
    }

    /// The first commit a view of `scope` can see at or below `ts` still in
    /// flight, if any.
    pub fn in_flight_at(&self, ts: u64, scope: ViewScope) -> Option<u64> {
        Self::first_at(&self.inner.lock(), ts, scope)
    }

    fn first_at(table: &Table, ts: u64, scope: ViewScope) -> Option<u64> {
        table
            .admitted
            .values()
            .filter(|a| scope.sees(a.owner))
            .map(|a| a.commit_ts)
            .filter(|c| *c <= ts)
            .min()
    }

    /// Wake every thread and task waiting for a commit to finish.
    fn wake_all(&self, mut table: parking_lot::MutexGuard<'_, Table>) {
        // Taken out, not left: a wait still pending registers again when it
        // is next polled.
        let wakers = std::mem::take(&mut table.wakers);
        drop(table);
        // Every waiter is woken rather than one: they are waiting on
        // different timestamps, and the one this commit unblocks is not
        // necessarily the one a single wake would reach.
        self.finished.notify_all();
        for waker in wakers.into_values() {
            waker.wake();
        }
    }

    /// Admit a commit writing `scope` and conditioned on `guards`, or name
    /// the commit that already holds one of its keys.
    ///
    /// Any overlap of a written key with a key the other commit writes or
    /// conditions on refuses, whichever of the two has the lower timestamp.
    /// The commit already in flight read its inputs at a snapshot that cannot
    /// contain this one, so whether it lands before or after, one of the two
    /// is computed from a state the other replaced.
    ///
    /// The timestamp is allocated and the keys registered without a gap
    /// between the two.
    ///
    /// Two separate steps leave an interval in which the clock has already
    /// passed a number whose commit is not registered anywhere, and a snapshot
    /// taken in that interval covers a commit nobody can be told about. The
    /// allocation happens under the same lock the registration and the
    /// snapshot floor take, so a reader sees either the registration or a
    /// clock that has not reached it. A command already stopped (`stop`) is
    /// not admitted.
    pub fn admit_allocated<'p>(
        &'p self,
        allocate: impl FnOnce() -> u64,
        scope: Vec<TreeKey>,
        guards: Vec<TreeKey>,
        stop: Option<&QueryBudget>,
    ) -> Result<(u64, Admission<'p>), Refusal> {
        self.admit(
            allocate,
            scope,
            guards,
            (EffectOwner::Shared, Footprint::Unknown),
            AdmissionWait::Refuse,
            stop,
        )
    }

    /// Admit a commit writing `scope` and conditioned on `guards`, whose
    /// complete effects `effects` describes ([`CommitEffects`], from their
    /// owner and footprint alone for one nothing judged), treating commits already
    /// admitted on its keys as `wait` says: [`Self::admit_allocated`],
    /// [`Self::admit_allocated_waiting`] and [`Self::admit_allocated_in_turn`]
    /// for a commit whose effects are known. Both are recorded with the
    /// registration, under the lock a view's bound is read under.
    ///
    /// # Errors
    ///
    /// As the admission `wait` names; once nothing holds its keys,
    /// [`Refusal::RulesChanged`] for a commit judged by rules no longer in
    /// force and [`Refusal::RuleHeld`] for one settling a rule another commit
    /// holds the record of.
    pub fn admit<'p, 'c>(
        &'p self,
        allocate: impl FnOnce() -> u64,
        scope: Vec<TreeKey>,
        guards: Vec<TreeKey>,
        effects: impl Into<CommitEffects<'c>>,
        wait: AdmissionWait,
        stop: Option<&QueryBudget>,
    ) -> Result<(u64, Admission<'p>), Refusal> {
        let effects = effects.into();
        let candidate = Candidate {
            commit: Admitted {
                commit_ts: 0,
                owner: effects.owner,
                footprint: effects.footprint,
                scope,
                guards,
                claims: None,
                changes: effects.changes,
            },
            rules: effects.rules,
            judged: effects.judged,
        };
        match wait {
            AdmissionWait::Refuse => {
                let mut table = self.inner.lock();
                if let Some(stop) = stop {
                    stop.check().map_err(Refusal::Stopped)?;
                }
                Self::refuse_reserved(&table, &candidate.commit)?;
                if let Some(refusal) = Self::overlap(&table, &candidate.commit) {
                    return Err(refusal);
                }
                self.insert_admitted(&mut table, allocate, candidate)
            }
            AdmissionWait::Waiting(until) => {
                self.admit_waiting(allocate, candidate, until, stop, false)
            }
            AdmissionWait::InTurn(until) => {
                self.admit_waiting(allocate, candidate, until, stop, true)
            }
        }
    }

    /// [`Self::admit_allocated`] for a commit that waits its turn instead of
    /// being refused by commits already admitted on its keys: a catalog
    /// change, which every writer of the catalogued object conditions on and
    /// which would otherwise lose to whichever of them came first.
    ///
    /// While it waits its keys are reserved, so a commit arriving later on
    /// them is refused and retried after it rather than overtaking it. The
    /// timestamp is taken only once the overlapping commits have landed, so
    /// this commit is ordered after them. A wait past `until` gives up with
    /// the overlap still standing; a reservation by another waiter is
    /// refused at once, as two waiters on one key would only queue behind
    /// each other's retries.
    ///
    /// # Errors
    ///
    /// [`Refusal::Reserved`] when another waiter holds one of its keys,
    /// [`Refusal::Overlap`] when an admitted commit still holds one at the
    /// deadline, [`Refusal::Stopped`] when the command's own deadline or
    /// cancellation comes first, [`Refusal::AtCapacity`] at the table's
    /// bound.
    pub fn admit_allocated_waiting<'p>(
        &'p self,
        allocate: impl FnOnce() -> u64,
        scope: Vec<TreeKey>,
        guards: Vec<TreeKey>,
        until: Instant,
        stop: Option<&QueryBudget>,
    ) -> Result<(u64, Admission<'p>), Refusal> {
        self.admit(
            allocate,
            scope,
            guards,
            (EffectOwner::Shared, Footprint::Unknown),
            AdmissionWait::Waiting(until),
            stop,
        )
    }

    /// [`Self::admit_allocated_waiting`] for a commit that also waits out
    /// another waiter's reservation on its keys instead of being refused by
    /// it: a statement the database runs again itself, for which a refusal
    /// costs a whole run. It takes no reservation while it waits behind
    /// another waiter, so it is ordered after that one; once that one is
    /// admitted, it waits for it to land like any commit on its keys.
    ///
    /// # Errors
    ///
    /// As [`Self::admit_allocated_waiting`], except that a commit or waiter
    /// still holding one of its keys at `until` ends the wait with
    /// [`Refusal::Stopped`] for its [`BudgetStop::Deadline`]: it waited its
    /// turn and ran out of time, nobody refused it.
    pub fn admit_allocated_in_turn<'p>(
        &'p self,
        allocate: impl FnOnce() -> u64,
        scope: Vec<TreeKey>,
        guards: Vec<TreeKey>,
        until: Instant,
        stop: Option<&QueryBudget>,
    ) -> Result<(u64, Admission<'p>), Refusal> {
        self.admit(
            allocate,
            scope,
            guards,
            (EffectOwner::Shared, Footprint::Unknown),
            AdmissionWait::InTurn(until),
            stop,
        )
    }

    /// The waiting admission of `candidate`; `in_turn` waits out other
    /// waiters' reservations rather than being refused by them.
    fn admit_waiting<'p>(
        &'p self,
        allocate: impl FnOnce() -> u64,
        asking: Candidate<'_>,
        until: Instant,
        stop: Option<&QueryBudget>,
        in_turn: bool,
    ) -> Result<(u64, Admission<'p>), Refusal> {
        let deadline = until;
        let candidate = &asking.commit;
        let mut table = self.inner.lock();
        if !in_turn {
            Self::refuse_reserved(&table, candidate)?;
        }
        let mut reservation = None;
        // The wait ends once the commits on its keys landed (and, in turn,
        // the other waiters on them are gone). The command's own deadline and
        // cancellation are checked on every pass, the last one included,
        // under the lock the admission is taken in.
        let outcome = loop {
            if let Some(stopped) = Self::stopped(stop) {
                break Err(stopped);
            }
            // Behind another waiter: no reservation of its own until that one
            // is gone, so it does not jump the queue. Holding one, no other
            // waiter collides with it: a waiter reserves only when none does.
            if Self::behind_waiter(&table, candidate, in_turn, reservation).is_none() {
                if Self::overlap(&table, candidate).is_none() {
                    break Ok(());
                }
                reservation.get_or_insert_with(|| self.reserve(&mut table, candidate));
            }
            let wait = self
                .next_id
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let timed_out = crate::engine::wait::park(
                &mut table,
                |table, waker| {
                    table.wakers.insert(wait, waker);
                },
                |table| {
                    table.wakers.remove(&wait);
                },
                Some(deadline),
                stop,
            );
            #[cfg(test)]
            after_wake(&mut table);
            // The command's own stop first: resumed past both its deadline
            // and the wait's, it ends with its own reason.
            if let Some(stopped) = Self::stopped(stop) {
                break Err(stopped);
            }
            if timed_out
                && Instant::now() >= deadline
                && let Some(refusal) = Self::expired(&table, candidate, in_turn, reservation)
            {
                break Err(refusal);
            }
        };
        if let Some(id) = reservation {
            table.reserved.remove(&id);
        }
        let admitted = outcome.and_then(|()| self.insert_admitted(&mut table, allocate, asking));
        if reservation.is_some() {
            // A waiter in turn behind this reservation looks again, whether
            // it went with an admission or without one.
            self.wake_all(table);
        }
        admitted
    }

    /// The reservation of another waiter that a waiter in turn without one
    /// of its own stands behind on `candidate`'s keys, as its refusal; none
    /// for a waiter not in turn or holding its reservation.
    fn behind_waiter(
        table: &Table,
        candidate: &Admitted,
        in_turn: bool,
        reservation: Option<u64>,
    ) -> Option<Refusal> {
        if in_turn && reservation.is_none() {
            Self::refuse_reserved(table, candidate).err()
        } else {
            None
        }
    }

    /// The refusal of a command whose own deadline passed or that was
    /// cancelled, if it was.
    fn stopped(stop: Option<&QueryBudget>) -> Option<Refusal> {
        if let Some(stop) = stop
            && let Err(stopped) = stop.check()
        {
            return Some(Refusal::Stopped(stopped));
        }
        None
    }

    /// How a wait that reached its deadline ends, if `candidate` still waits
    /// behind another waiter or a commit on its keys: in turn, the commit was
    /// never refused by the holder or the waiter ahead; it ran out of the
    /// time it was given to wait for them, which is its deadline, not a
    /// conflict.
    fn expired(
        table: &Table,
        candidate: &Admitted,
        in_turn: bool,
        reservation: Option<u64>,
    ) -> Option<Refusal> {
        let still = Self::behind_waiter(table, candidate, in_turn, reservation)
            .or_else(|| Self::overlap(table, candidate))?;
        Some(if in_turn {
            Refusal::Stopped(BudgetStop::Deadline)
        } else {
            still
        })
    }

    /// Reserve `candidate`'s keys for a waiter in `table`, under a new id.
    fn reserve(&self, table: &mut Table, candidate: &Admitted) -> u64 {
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        table.reserved.insert(
            id,
            Admitted {
                commit_ts: 0,
                owner: candidate.owner,
                footprint: candidate.footprint,
                scope: candidate.scope.clone(),
                guards: candidate.guards.clone(),
                claims: None,
                changes: Vec::new(),
            },
        );
        id
    }

    /// Register `candidate` under a freshly allocated timestamp.
    fn insert_admitted<'p>(
        &'p self,
        table: &mut Table,
        allocate: impl FnOnce() -> u64,
        Candidate {
            commit: mut candidate,
            rules,
            judged,
        }: Candidate<'_>,
    ) -> Result<(u64, Admission<'p>), Refusal> {
        // Accounted before the timestamp is taken: a number allocated and then
        // refused is a hole in the clock nobody closes.
        if table.admitted.len() >= self.max_in_flight {
            return Err(Refusal::AtCapacity {
                limit: self.max_in_flight,
            });
        }
        // Under the lock the rules change in, so a commit is either admitted
        // before a change, and in flight or landed for whoever made it, or
        // judged by what it changed them to.
        if judged.is_some_and(|judged| table.outdated(&judged)) {
            return Err(Refusal::RulesChanged);
        }
        if table.rule_holder(&rules).is_some() {
            return Err(Refusal::RuleHeld);
        }
        candidate.scope.extend(rules.written);
        candidate.guards.extend(rules.rests_on);
        candidate.commit_ts = allocate();
        let commit_ts = candidate.commit_ts;
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        table.index(id, &candidate);
        table.admitted.insert(id, candidate);
        Ok((commit_ts, Admission { pending: self, id }))
    }

    /// The first admitted commit `candidate` collides with: a key
    /// it writes that the other writes or conditions on, or a key it
    /// conditions on that the other writes.
    fn overlap(table: &Table, candidate: &Admitted) -> Option<Refusal> {
        let refusal = |key: &TreeKey, holder: u64| Refusal::Overlap {
            tree: key.0,
            key: key.1.clone(),
            holder_ts: table.holder_ts(holder),
        };
        for key in &candidate.scope {
            if let Some(holders) = table.by_key.get(key)
                && let Some(holder) = holders.writers.first().or(holders.conditions.first())
            {
                return Some(refusal(key, *holder));
            }
        }
        for key in &candidate.guards {
            if let Some(holder) = table.by_key.get(key).and_then(|h| h.writers.first()) {
                return Some(refusal(key, *holder));
            }
        }
        None
    }

    /// Refuse `candidate` when a waiter reserved a key it collides with.
    fn refuse_reserved(table: &Table, candidate: &Admitted) -> Result<(), Refusal> {
        match table
            .reserved
            .values()
            .find_map(|waiter| Self::colliding_key(candidate, waiter))
        {
            Some((tree, key)) => Err(Refusal::Reserved { tree, key }),
            None => Ok(()),
        }
    }

    /// A key `candidate` writes that `other` writes or conditions on, or a
    /// key `candidate` conditions on that `other` writes. The relation is
    /// symmetric: a key one side conditions on and the other writes collides
    /// whichever side is asked first.
    fn colliding_key(candidate: &Admitted, other: &Admitted) -> Option<TreeKey> {
        let holds = |keys: &[TreeKey], tree: &TreeId, key: &[u8]| {
            keys.iter().any(|(t, k)| t == tree && k == key)
        };
        candidate
            .scope
            .iter()
            .find(|(p, k)| holds(&other.scope, p, k) || holds(&other.guards, p, k))
            .or_else(|| {
                candidate
                    .guards
                    .iter()
                    .find(|(p, k)| holds(&other.scope, p, k))
            })
            .cloned()
    }

    /// The highest snapshot that covers no commit still in flight, given the
    /// clock's current value.
    ///
    /// The clock is read under the same lock that admits a commit, so the
    /// answer cannot fall between a timestamp being allocated and its scope
    /// being registered.
    pub fn snapshot_floor(&self, read_clock: impl FnOnce() -> u64) -> u64 {
        self.snapshot_floor_in(ViewScope::Deployment, read_clock)
    }

    /// [`Self::snapshot_floor`] for a view of `scope`: below the commits in
    /// flight whose effects it can see, and no others. A commit confined to
    /// another namespace adds nothing such a view can miss.
    pub fn snapshot_floor_in(&self, scope: ViewScope, read_clock: impl FnOnce() -> u64) -> u64 {
        let table = self.inner.lock();
        let latest = read_clock();
        Self::floor_of(&table, latest, scope)
    }

    /// The freshest complete snapshot, waiting briefly for the commits in
    /// flight to land rather than stepping back behind them.
    ///
    /// Stepping back is correct and was the first answer, but it is paid for
    /// by everyone: the floor is the oldest commit in flight anywhere on the
    /// node, so under any concurrency a transaction is handed a view older
    /// than its own last commit. It then reads its own stale value and
    /// conflicts with itself. Measured with eight writers on keys they did
    /// not share: 59% of attempts refused, none of them for a real overlap.
    ///
    /// A commit holds its registration only from validation to local apply,
    /// which is microseconds, so waiting for that window to pass costs less
    /// than reading behind it. The wait is bounded, and its expiry falls back
    /// to the floor: an older complete view, never an incomplete fresh one.
    /// Only the commits a view of `scope` can see are waited for.
    pub fn complete_snapshot(
        &self,
        scope: ViewScope,
        read_clock: impl Fn() -> u64,
        wait: Duration,
    ) -> u64 {
        let start = Instant::now();
        let deadline = start + wait;
        let mut table = self.inner.lock();
        #[cfg(feature = "stage-timing")]
        let mut waited = false;
        loop {
            let latest = read_clock();
            if table.admitted.is_empty() {
                #[cfg(feature = "stage-timing")]
                if waited {
                    crate::stage_timing::record("snapshot.wait", start);
                }
                return latest;
            }
            let floor = Self::floor_of(&table, latest, scope);
            if floor == latest {
                #[cfg(feature = "stage-timing")]
                if waited {
                    crate::stage_timing::record("snapshot.wait", start);
                }
                return latest;
            }
            #[cfg(feature = "stage-timing")]
            {
                waited = true;
            }
            if self.finished.wait_until(&mut table, deadline).timed_out() {
                #[cfg(feature = "stage-timing")]
                {
                    crate::stage_timing::record("snapshot.wait", start);
                    crate::stage_timing::record("snapshot.timeout", start);
                }
                let latest = read_clock();
                return Self::floor_of(&table, latest, scope);
            }
        }
    }

    fn floor_of(table: &Table, latest: u64, scope: ViewScope) -> u64 {
        table
            .admitted
            .values()
            .filter(|a| scope.sees(a.owner))
            .map(|a| a.commit_ts)
            .filter(|ts| *ts <= latest)
            .min()
            .unwrap_or(latest)
    }

    /// How many commits are admitted and not yet applied.
    pub fn in_flight(&self) -> usize {
        self.inner.lock().admitted.len()
    }

    /// Allocate a timestamp for a log entry and hold it as not yet logged
    /// until the returned [`Unlogged`] is dropped, which the caller does once
    /// the entry is handed to the log (or will never be). Allocation and
    /// registration take one lock, so no bound computed in between can pass
    /// over the timestamp.
    pub fn obligate(self: &Arc<Self>, allocate: impl FnOnce() -> u64) -> (u64, Unlogged) {
        let mut table = self.inner.lock();
        let commit_ts = allocate();
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        table.unlogged.insert(id, commit_ts);
        (
            commit_ts,
            Unlogged {
                pending: Arc::clone(self),
                id,
                local: false,
                handed: None,
            },
        )
    }

    /// [`Self::obligate`] for a write that never goes to the log (a member's
    /// own records): its timestamp holds
    /// the bound while it is written, and its release makes no closing entry
    /// due, since no entry reached the log for one to cover.
    pub fn obligate_local(self: &Arc<Self>, allocate: impl FnOnce() -> u64) -> (u64, Unlogged) {
        let (commit_ts, mut held) = self.obligate(allocate);
        held.local = true;
        (commit_ts, held)
    }

    /// Hand `proposal`, writing at `commit_ts`, over to the log: taken before
    /// the log is given its entry, while the caller still holds the timestamp
    /// (an [`Admission`] or another [`Unlogged`]), so no bound passes over it
    /// in between. Dropped only once the hand-over has an outcome: the entry
    /// applied here, or the log refused it or gave it up.
    ///
    /// Until then the commits sealed into the proposal keep their keys and
    /// their reserved conditions, whether their callers were answered or gave
    /// up: the entry can still apply. They are let go when it applies here
    /// ([`Self::mark_applied`]) or when its last hand-over ends without
    /// that. An entry the log gave up to another leader's may still commit
    /// there: that leader's log answers for it, no longer this table.
    #[must_use = "the hand-over holds its commits' keys until it drops"]
    pub fn hand_over(self: &Arc<Self>, proposal: ProposalId, commit_ts: u64) -> Unlogged {
        let mut table = self.inner.lock();
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        table.unlogged.insert(id, commit_ts);
        // A retry hands over the same proposal: its entry may close this
        // hold as it closes the caller's.
        table.seal(id, proposal).handed += 1;
        Unlogged {
            pending: Arc::clone(self),
            id,
            local: false,
            handed: Some(proposal),
        }
    }

    /// The bound a log entry handed to the log now carries: every timestamp
    /// below it is in the log before that entry, or never will be.
    ///
    /// A timestamp still admitted or not yet logged is at or above it. Any
    /// other allocated timestamp was withdrawn after its entry was handed to
    /// the log, which takes entries in the order they are handed over, or
    /// was refused before it was. Read under the lock that allocates, so the
    /// clock cannot pass a timestamp between its allocation and its
    /// registration.
    pub fn stamp_closed_below(&self, read_clock: impl FnOnce() -> u64) -> u64 {
        Self::raise_closed(&mut self.inner.lock(), &[], None, read_clock)
    }

    /// The bound an entry carrying `sealed`, sorted by id, takes now,
    /// recorded in `table` as handed out.
    fn raise_closed(
        table: &mut Table,
        sealed: &[ProposalId],
        leading: Option<Leadership>,
        read_clock: impl FnOnce() -> u64,
    ) -> u64 {
        let bound = Self::closed_below_except(table, read_clock(), sealed, leading);
        table.last_closed = table.last_closed.max(bound);
        bound
    }

    /// Record that each proposal was appended to this member's log under
    /// its leadership. A registration sealed into one appended under the
    /// leadership that stamps a later entry is in every log holding that
    /// entry, before it (see [`Self::stamp_closed_below_sealing`]).
    ///
    /// Only a proposal something is sealed into keeps its mark, and only
    /// while it is: a member appending entries it does not lead keeps none.
    pub fn mark_appended(&self, appended: impl IntoIterator<Item = (ProposalId, Leadership)>) {
        let mut table = self.inner.lock();
        if table.proposals.is_empty() {
            return;
        }
        for (proposal, leadership) in appended {
            if let Some(sealing) = table.proposals.get_mut(&proposal) {
                sealing.appended = Some(leadership);
            }
        }
    }

    /// [`Self::stamp_closed_below`] for the entry carrying the proposals
    /// `sealed`: a registration sealed into one of them (see
    /// [`Admission::seal`], [`Unlogged::seal`]) does not hold the bound,
    /// since a member applies every proposal of the entry before its bound.
    /// Nor does one sealed into a proposal appended under `leading`
    /// ([`Self::mark_appended`]), when the entry will be appended only under
    /// that same leadership: a leader appends in order and removes nothing
    /// it appended while it leads, so every log holding the entry holds that
    /// proposal before it. The registration itself stays: every other
    /// entry's bound, and every overlap check, still sees it until it is
    /// withdrawn.
    ///
    /// `None`, with nothing recorded, when one of them carries a commit not
    /// applied here that was decided in a term other than `leading`'s
    /// ([`Self::applied_term`]): the entry must not be appended. A commit
    /// applied here can only settle to what it made.
    ///
    /// `sealed` is sorted in place, so each registration is checked against
    /// a batch entry's proposals by search rather than by a scan of them.
    pub fn stamp_closed_below_sealing(
        &self,
        sealed: &mut [ProposalId],
        leading: Option<Leadership>,
        read_clock: impl FnOnce() -> u64,
    ) -> Option<u64> {
        sealed.sort_unstable_by_key(|p| p.as_raw());
        let mut table = self.inner.lock();
        if leading.is_some_and(|leading| table.any_decided_outside(sealed, leading.term)) {
            return None;
        }
        Some(Self::raise_closed(&mut table, sealed, leading, read_clock))
    }

    /// Whether any of `proposals` carries a commit
    /// [`Self::stamp_closed_below_sealing`] refuses to a leader in `term`.
    pub fn any_decided_outside(&self, proposals: &[ProposalId], term: u64) -> bool {
        self.inner.lock().any_decided_outside(proposals, term)
    }

    /// The bound a closing entry stamped under `leading` would carry now,
    /// when it covers a timestamp withdrawn since the last bound was handed
    /// out, or a time a read waits for ([`Self::time_held`]); `None` when it
    /// would cover nothing new. A closing entry carries
    /// no timestamp of its own, so stamping it does not make another one due.
    pub fn closure_due(
        &self,
        leading: Option<Leadership>,
        read_clock: impl FnOnce() -> u64,
    ) -> Option<u64> {
        let table = self.inner.lock();
        let bound = Self::closed_below_except(&table, read_clock(), &[], leading);
        let withdrawn = table.max_released >= table.last_closed && bound > table.last_closed;
        let awaited = table.first_awaited_time().is_some_and(|ts| bound > ts);
        (withdrawn || awaited).then_some(bound)
    }

    /// Wait until more than `seen` withdrawals have happened, or until
    /// `timeout`; the count then. A closing entry becomes due through a
    /// withdrawal, or through a read that begins to wait for a time, which
    /// counts as one.
    pub fn await_withdrawal(&self, seen: u64, timeout: Duration) -> u64 {
        let deadline = Instant::now() + timeout;
        let mut table = self.inner.lock();
        while table.withdrawals <= seen {
            if self.finished.wait_until(&mut table, deadline).timed_out() {
                break;
            }
        }
        table.withdrawals
    }

    /// The bound below every registration except those sealed into one of
    /// the proposals `sealed`, which is sorted by id, or into one appended
    /// under `leading`.
    fn closed_below_except(
        table: &Table,
        latest: u64,
        sealed: &[ProposalId],
        leading: Option<Leadership>,
    ) -> u64 {
        let held_elsewhere = |id: &u64| {
            table.sealed.get(id).is_none_or(|proposal| {
                sealed
                    .binary_search_by_key(&proposal.as_raw(), |p| p.as_raw())
                    .is_err()
                    && leading.is_none_or(|leading| !table.appended_under(proposal, leading))
            })
        };
        let held = table
            .admitted
            .iter()
            .filter(|(id, _)| held_elsewhere(id))
            .map(|(_, a)| a.commit_ts)
            .chain(
                table
                    .unlogged
                    .iter()
                    .filter(|(id, _)| held_elsewhere(id))
                    .map(|(_, ts)| *ts),
            )
            .min();
        // A clock in microseconds since the epoch is far below u64::MAX, so
        // the bound one past it cannot overflow.
        held.unwrap_or(latest + 1)
    }

    /// The caller of commit registration `id` is done with it: released,
    /// unless its proposal is in the log's hands and can still apply.
    fn withdraw(&self, id: u64) {
        let mut table = self.inner.lock();
        if table.leave_to_log(id) {
            return;
        }
        // One already landed ([`Self::land_sealed`]) changes nothing a waiter
        // waits on: no one is woken for it.
        let released = table.release(id);
        if released.is_some() {
            self.wake_all(table);
        }
        // Its reserved conditions wake their own waiters: after the table.
        drop(released);
    }

    /// Whether a commit admitted or not yet logged below `ts` still holds the
    /// bound: a timestamp allocated before `ts` that has not reached the log
    /// or been withdrawn. None can appear once there is none, since the
    /// clock hands out only later ones. For tests.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn held_below(&self, ts: u64) -> bool {
        let table = self.inner.lock();
        table.admitted.values().any(|a| a.commit_ts < ts)
            || table.unlogged.values().any(|&held| held < ts)
    }

    /// Whether a registration still standing is sealed into `proposal`.
    pub fn holds_sealed(&self, proposal: ProposalId) -> bool {
        self.inner.lock().proposals.contains_key(&proposal)
    }

    /// Record that each proposal of `applied` was applied here. Only a
    /// proposal something is sealed into keeps the mark, and only while it
    /// is (see [`Self::settles_where_it_landed`]). The commits left to it by
    /// their callers ([`Self::hand_over`]) are released: their writes are
    /// this store's state now.
    pub fn mark_applied(&self, applied: impl IntoIterator<Item = ProposalId>) {
        // Declared before the table, so it is dropped after it is unlocked.
        let mut released = Released::new();
        let mut table = self.inner.lock();
        if table.proposals.is_empty() {
            return;
        }
        for proposal in applied {
            if let Some(sealing) = table.proposals.get_mut(&proposal) {
                sealing.applied = true;
                let left = std::mem::take(&mut sealing.left);
                table.release_left(left, &mut released);
            }
        }
        if !released.is_empty() {
            self.wake_all(table);
        }
    }

    /// Whether `proposal`, handed over again under `leading` below a closed
    /// bound already handed out, can only settle to the commit it already
    /// made: this member applied it, or the leadership handing it over
    /// appended it before every entry it stamps now. A proposal appended
    /// only under an earlier leadership may have been cut from the log while
    /// another leader's entries closed past its timestamp; appended now it
    /// would land below that bound.
    pub fn settles_where_it_landed(&self, proposal: ProposalId, leading: Leadership) -> bool {
        self.inner
            .lock()
            .proposals
            .get(&proposal)
            .is_some_and(|sealing| sealing.applied || sealing.appended == Some(leading))
    }

    /// Seal the not-yet-logged hold `id` into `proposal`, if it still stands;
    /// `decided_in` is the only term it may be appended in, when it has one.
    fn seal(&self, id: u64, proposal: ProposalId, decided_in: Option<u64>) {
        let mut table = self.inner.lock();
        if table.unlogged.contains_key(&id) {
            let sealing = table.seal(id, proposal);
            // A hold sealed beside a commit's registration keeps its term.
            if decided_in.is_some() {
                sealing.decided_in = decided_in;
            }
        }
    }

    /// [`Self::seal`] for a commit decided in the term `decided_in`, whose
    /// registration takes over `claims`.
    fn seal_commit(
        &self,
        id: u64,
        proposal: ProposalId,
        claims: Option<Reservation>,
        decided_in: Option<u64>,
    ) {
        let mut table = self.inner.lock();
        if let Some(admitted) = table.admitted.get_mut(&id) {
            admitted.claims = claims;
            let sealing = table.seal(id, proposal);
            sealing.decided_in = decided_in;
            sealing.commit = true;
        }
    }

    /// Withdraw the commit registrations sealed into `proposal`, once its
    /// entry has applied here: its writes are this store's state now, so it
    /// no longer holds a view, a write-set check or the closed bound of a
    /// later entry, while its caller may still wait for more members to hold
    /// it. Called with the outcome of that very attempt's apply, never on
    /// its being appended, a lost leadership or a timeout. The caller's own
    /// release of the registration afterwards finds nothing left to do; a
    /// not-yet-logged hold sealed into the proposal stays the caller's.
    ///
    /// Only the rare path that waits for acknowledgements past the apply
    /// calls it, so it looks the registrations up among those sealed, which
    /// are the commits handed to the log and not yet withdrawn, rather than
    /// have every seal keep an index for it.
    pub fn land_sealed(&self, proposal: ProposalId) {
        let mut table = self.inner.lock();
        let landing: SmallVec<[u64; 1]> = table
            .sealed
            .iter()
            .filter(|(id, sealed)| **sealed == proposal && table.admitted.contains_key(id))
            .map(|(id, _)| *id)
            .collect();
        if landing.is_empty() {
            return;
        }
        let mut released = Released::new();
        table.release_left(landing, &mut released);
        self.wake_all(table);
        // Its reserved conditions wake their own waiters: after the table.
        drop(released);
    }

    /// Register a write applied straight to the trees, outside any log, under
    /// a timestamp `allocate` takes: like a commit, so no complete snapshot
    /// covers it before all of it has landed. It conditions on nothing and
    /// is never refused: the table counts it, but its caller writes one key
    /// at a time and holds it only across that write.
    pub fn admit_direct(&self, allocate: impl FnOnce() -> u64) -> (u64, DirectWrite<'_>) {
        let (commit_ts, id) = self.admit_unkeyed(allocate);
        (commit_ts, DirectWrite { pending: self, id })
    }

    /// Keep every view bound from now on below a timestamp `allocate` takes,
    /// until [`Self::release_views`] is given the id returned: for a
    /// replacement of the trees that outlives one call, whose steps a view
    /// must see all of or none.
    pub(crate) fn hold_views(&self, allocate: impl FnOnce() -> u64) -> u64 {
        self.admit_unkeyed(allocate).1
    }

    /// End what [`Self::hold_views`] began as `id`.
    pub(crate) fn release_views(&self, id: u64) {
        self.withdraw_direct(id);
    }

    /// Register a change naming no key under a timestamp `allocate` takes,
    /// and return that timestamp with the registration's id.
    fn admit_unkeyed(&self, allocate: impl FnOnce() -> u64) -> (u64, u64) {
        let mut table = self.inner.lock();
        // A direct write names no keys and no namespace: every view waits
        // for it.
        let candidate = Admitted {
            commit_ts: allocate(),
            owner: EffectOwner::Shared,
            footprint: Footprint::Unknown,
            scope: Vec::new(),
            guards: Vec::new(),
            claims: None,
            changes: Vec::new(),
        };
        let commit_ts = candidate.commit_ts;
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        table.index(id, &candidate);
        table.admitted.insert(id, candidate);
        (commit_ts, id)
    }

    /// Release a direct write: it stops holding snapshots, and makes no
    /// closing entry due, since no entry reached the log for one to cover.
    fn withdraw_direct(&self, id: u64) {
        let mut table = self.inner.lock();
        if let Some(admitted) = table.admitted.remove(&id) {
            table.unindex(id, &admitted);
        }
        self.wake_all(table);
    }

    /// Release an unlogged timestamp. One whose entry went to the log counts
    /// toward a closing entry; a `local` one never reaches the log, so only
    /// stops holding the bound. The end of the last hand-over of `handed`
    /// releases the commits left to it.
    fn withdraw_unlogged(&self, id: u64, local: bool, handed: Option<ProposalId>) {
        // Declared before the table, so it is dropped after it is unlocked.
        let mut released = Released::new();
        let mut table = self.inner.lock();
        if let Some(proposal) = handed
            && let Some(sealing) = table.proposals.get_mut(&proposal)
        {
            // Counted up once by the hand-over that ends here.
            sealing.handed -= 1;
            if sealing.handed == 0 {
                let left = std::mem::take(&mut sealing.left);
                // Not applied here, it may be in a log another leader goes
                // on from, which nothing in this table answers for. One
                // appended under a leadership already followed by another
                // met its fate before that one's first entry applied.
                let undecided = !sealing.applied
                    && sealing
                        .appended
                        .is_none_or(|under| !self.applied_leadership().follows(under));
                if undecided && let Some(&commit_ts) = table.unlogged.get(&id) {
                    table.given_up = Some(match table.given_up {
                        Some((low, high)) => (low.min(commit_ts), high.max(commit_ts)),
                        None => (commit_ts, commit_ts),
                    });
                }
                table.release_left(left, &mut released);
            }
        }
        table.unseal(id);
        if let Some(commit_ts) = table.unlogged.remove(&id)
            && !local
        {
            table.max_released = table.max_released.max(commit_ts);
            table.withdrawals += 1;
        }
        self.wake_all(table);
    }
}

/// What a [`PendingWait`] waits for.
#[derive(Debug, Clone, Copy)]
enum Until {
    /// No commit at or below `ts` a view of `scope` can see is in flight.
    Complete { ts: u64, scope: ViewScope },
    /// That, and every journal entry at or below `ts` is synced.
    Durable { ts: u64, scope: ViewScope },
    /// An entry of this term or a later one reached the apply.
    TermApplied(u64),
    /// The log brings nothing more at or below this timestamp.
    SettledAbove(u64),
    /// A view of `scope` holds every commit at or below `bound`.
    WholeAbove { bound: u64, scope: ViewScope },
    /// A read of `scope` at exactly `ts` is complete here.
    TimeHeld {
        ts: u64,
        scope: ViewScope,
        /// On a member applying a group's log.
        member: bool,
    },
}

/// The wait of [`PendingCommits::complete_at`],
/// [`PendingCommits::durable_at`], [`PendingCommits::term_applied`],
/// [`PendingCommits::settled_above`], [`PendingCommits::whole_above`] and
/// [`PendingCommits::time_held`]. Its waker is registered under its own
/// number while it waits, and withdrawn when it is met or dropped.
#[derive(Debug)]
pub struct PendingWait {
    pending: Arc<PendingCommits>,
    until: Until,
    /// The number this wait's waker is registered under, once it was.
    registered: Option<u64>,
}

impl Future for PendingWait {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        let mut table = this.pending.inner.lock();
        let met = match this.until {
            Until::Complete { ts, scope } => PendingCommits::first_at(&table, ts, scope).is_none(),
            Until::Durable { ts, scope } => this.pending.durable_met(&table, ts, scope),
            Until::TermApplied(term) => this.pending.applied_term() >= term,
            Until::SettledAbove(bound) => this.pending.is_settled_above_in(&table, bound),
            Until::WholeAbove { bound, scope } => {
                this.pending.is_whole_above_in(&table, bound, scope)
            }
            Until::TimeHeld { ts, scope, member } => {
                this.pending.holds_time_in(&table, ts, scope, member)
            }
        };
        if met {
            if let Some(id) = this.registered.take() {
                table.wakers.remove(&id);
                table.awaited_times.remove(&id);
            }
            return Poll::Ready(());
        }
        // Registered under the lock the finishing commit, a raised durable
        // ceiling, a new term and a raised view take, so their wake cannot
        // fall between this check and the registration. A wake takes every
        // registration out, so one may be gone: it is made again.
        let id = *this.registered.get_or_insert_with(|| {
            this.pending
                .next_id
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        });
        match table.wakers.get_mut(&id) {
            Some(waker) => waker.clone_from(cx.waker()),
            None => {
                table.wakers.insert(id, cx.waker().clone());
            }
        }
        if let Until::TimeHeld {
            ts, member: true, ..
        } = this.until
            && table.awaited_times.insert(id, ts).is_none()
        {
            // Told to the closer of this member, once per wait.
            table.withdrawals += 1;
            drop(table);
            this.pending.finished.notify_all();
        }
        Poll::Pending
    }
}

impl Drop for PendingWait {
    fn drop(&mut self) {
        if let Some(id) = self.registered {
            let mut table = self.pending.inner.lock();
            table.wakers.remove(&id);
            table.awaited_times.remove(&id);
        }
    }
}

/// A timestamp allocated for a log entry that is not in the log yet.
/// Withdraws it on drop: hand the entry to the log first.
#[derive(Debug)]
pub struct Unlogged {
    pending: Arc<PendingCommits>,
    id: u64,
    /// Taken for a write that never goes to the log.
    local: bool,
    /// The proposal this is a hand-over of ([`PendingCommits::hand_over`]).
    handed: Option<ProposalId>,
}

impl Unlogged {
    /// Record that this timestamp's write travels in `proposal`, sealed:
    /// the entry carrying it may close the bound past it (see
    /// [`PendingCommits::stamp_closed_below_sealing`]). Seal only the
    /// proposal that carries the whole write.
    pub fn seal(&self, proposal: ProposalId) {
        self.pending.seal(self.id, proposal, None);
    }

    /// [`Self::seal`] for a write whose caller asked for it in `term`
    /// ([`PendingCommits::applied_term`]) and runs again in a later one: only
    /// a leader in that term may append it, and one of another term refuses
    /// it at once instead of holding the caller until it is ready.
    pub fn seal_in_term(&self, proposal: ProposalId, term: u64) {
        self.pending.seal(self.id, proposal, Some(term));
    }
}

impl Drop for Unlogged {
    fn drop(&mut self) {
        self.pending
            .withdraw_unlogged(self.id, self.local, self.handed);
    }
}

/// An admitted commit's registration. Withdraws it on drop, so a commit that
/// fails after admission holds nothing, and one that succeeds holds nothing
/// once its writes are the state everyone else validates against. One whose
/// proposal is still in the log's hands is left to that hand-over
/// ([`PendingCommits::hand_over`]).
#[derive(Debug)]
pub struct Admission<'p> {
    pending: &'p PendingCommits,
    id: u64,
}

impl Admission<'_> {
    /// Record that this commit's writes travel in `proposal`, sealed: the
    /// entry carrying it may close the bound past it (see
    /// [`PendingCommits::stamp_closed_below_sealing`]). Seal only the
    /// proposal that carries every write of the commit. The conditions it
    /// reserved, `claims`, are released with the registration. `decided_in`
    /// is the term it was decided in ([`PendingCommits::applied_term`], read
    /// before any state it depends on): only a leader in that term may append
    /// it. `None` for a write that depends on no state read.
    pub fn seal(&self, proposal: ProposalId, claims: Option<Reservation>, decided_in: Option<u64>) {
        self.pending
            .seal_commit(self.id, proposal, claims, decided_in);
    }
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        self.pending.withdraw(self.id);
    }
}

/// A direct write's registration ([`PendingCommits::admit_direct`]), held
/// until all of it has landed.
#[derive(Debug)]
#[must_use = "the registration holds snapshots below the write until it drops"]
pub struct DirectWrite<'p> {
    pending: &'p PendingCommits,
    id: u64,
}

impl Drop for DirectWrite<'_> {
    fn drop(&mut self) {
        self.pending.withdraw_direct(self.id);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;
