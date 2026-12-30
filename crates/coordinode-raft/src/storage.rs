//! Storage-backed Raft log storage and state machine.
//!
//! Implements openraft's `RaftLogStorage` and `RaftStateMachine` traits
//! on top of the CoordiNode LSM storage engine.
//!
//! ## Partition & Key Namespace Convention
//!
//! Two partitions are used, with strict key-prefix namespaces:
//!
//! **`Partition::Raft`** — log entries, vote, purge tracking (raw writes, no MVCC):
//! - `raft:vote` — persisted vote (term + voted_for)
//! - `raft:log:{index:020}` — log entries (zero-padded for sorted iteration)
//! - `raft:committed` — last committed log id
//! - `raft:purged` — last purged log id
//! - `raft:oplog:last_log_id` — oplog-based last log id
//!
//! **`Partition::Deployment`**, among the deployment's other records (leases,
//! operation records), each under a prefix of its own:
//! - `raft:sm:applied`: last applied log id (state machine)
//! - `raft:sm:membership`: membership of the last membership entry applied,
//!   absent from a snapshot's install to the next such entry
//! - `raft:sm:installed_membership`: membership of the snapshot installed
//!   last, finished or not, with the position it reaches and the membership
//!   applied before it
//! - `raft:snapshot:meta`: snapshot metadata
//! - `raft:snapshot:file`: the snapshot's file name; the bytes live in the
//!   engine's `raft-snapshot` directory, outside the store

use std::collections::HashMap;
use std::fmt::Debug;
use std::io;
use std::ops::RangeBounds;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use coordinode_storage::oplog::{OplogEntry, OplogManager, OplogOp};

use futures_util::stream::StreamExt;
use openraft::entry::RaftEntry;
use openraft::storage::{IOFlushed, LogState, RaftLogStorage, RaftStateMachine};
use openraft::{OptionalSend, RaftLogReader, RaftSnapshotBuilder};
use serde::{Deserialize, Serialize};

use coordinode_core::group::MemberBinding;
use coordinode_core::txn::frame::{DecodeLimits, decode_proposal, encode_proposal};
use coordinode_core::txn::proposal::{MetadataCommand, Mutation, RaftProposal};
use coordinode_storage::engine::core::{
    AppliedRecord, ConsensusBinding, LocalSync, LocalWrite, RaftApplyFence, RaftApplyState,
    RaftCoverage, RaftPosition, StorageEngine, UnitTree,
};
use coordinode_storage::engine::footprint::Lack;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::promise::{Incarnation, PromiseCopy};
use coordinode_storage::error::{StorageError, StorageResult};

use crate::snapshot::SnapshotData;

/// Maximum age for dedup entries before GC (10 minutes): far longer than
/// any proposal retry window, so an entry this old can no longer meet a
/// retry of its proposal.
const DEDUP_MAX_AGE_SECS: u64 = 600;

/// GC interval for dedup map (5 minutes = max age / 2), so no entry outlives
/// its age by more than half of it.
const DEDUP_GC_INTERVAL_SECS: u64 = 300;

// ── Type Configuration ──────────────────────────────────────────────

/// Application request data: one or more proposals batched into a single
/// Raft log entry.
///
/// Batching reduces the number of Raft round-trips for concurrent writers:
/// N individual `client_write()` calls become 1 batched entry.
/// [`WaitForMajorityService`](crate::wait_majority::WaitForMajorityService)
/// uses this to coalesce proposals from multiple writers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Request {
    pub proposals: Vec<RaftProposal>,
    /// The leader's closed bound when it handed this entry to the log: every
    /// commit timestamp below it is in an earlier entry or never will be.
    /// `0` carries none (an entry handed over before the leader could vouch
    /// for its term's prefix). Exclusive, so a reader at T may rely on it
    /// only for `T < closed_below`.
    pub closed_below: u64,
}

impl Request {
    /// Create a request from a single proposal (non-batched path).
    pub fn single(proposal: RaftProposal) -> Self {
        Self {
            proposals: vec![proposal],
            closed_below: 0,
        }
    }

    /// Create a request from a batch of proposals (coalesced path).
    pub fn batch(proposals: Vec<RaftProposal>) -> Self {
        Self {
            proposals,
            closed_below: 0,
        }
    }

    /// An entry carrying only a closed bound: what a leader appends when the
    /// last entries it handed over left timestamps uncovered and nothing
    /// else is coming to cover them.
    pub fn closing(closed_below: u64) -> Self {
        Self {
            proposals: Vec::new(),
            closed_below,
        }
    }
}

impl std::fmt::Display for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let total_mutations: usize = self.proposals.iter().map(|p| p.mutations.len()).sum();
        write!(
            f,
            "Request(proposals={}, mutations={})",
            self.proposals.len(),
            total_mutations
        )
    }
}

/// Application response after applying a proposal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Response {
    /// Number of mutations applied.
    pub mutations_applied: usize,
    /// The proposals of the entry, by position, that applied as a refusal
    /// because their principal lacked a right, each with the refusal's
    /// encoded bytes ([`coordinode_core::access::AccessRefusal::encode`]).
    pub refused: Vec<(u32, Vec<u8>)>,
    /// The proposals of the entry, by position, left out whole, each with
    /// why: a metadata command of a namespace dropped ahead of it, or a
    /// catalog change ordered below the last accepted one.
    pub skipped: Vec<(u32, coordinode_core::txn::proposal::UnitSkip)>,
}

impl Response {
    /// A response that applied `count` mutations and refused nothing.
    #[must_use]
    pub fn applied(count: usize) -> Self {
        Self {
            mutations_applied: count,
            refused: Vec::new(),
            skipped: Vec::new(),
        }
    }

    /// Why the proposal at position `sub` of the entry was left out, if it
    /// was.
    #[must_use]
    pub fn skip_of(&self, sub: u32) -> Option<coordinode_core::txn::proposal::UnitSkip> {
        self.skipped
            .iter()
            .find(|(at, _)| *at == sub)
            .map(|(_, skip)| *skip)
    }

    /// Why the proposal at position `sub` of the entry was refused, if it
    /// was.
    #[must_use]
    pub fn refusal_of(&self, sub: u32) -> Option<coordinode_core::access::AccessRefusal> {
        self.refused
            .iter()
            .find(|(at, _)| *at == sub)
            .and_then(|(_, bytes)| coordinode_core::access::AccessRefusal::decode(bytes))
    }
}

impl std::fmt::Display for Response {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Response(applied={})", self.mutations_applied)
    }
}

openraft::declare_raft_types!(
    /// CoordiNode Raft type configuration.
    pub TypeConfig:
        D = Request,
        R = Response,
        Node = MemberNode,
);

pub use crate::member::MemberNode;

// Type aliases for convenience
pub type CommittedLeaderId = openraft::vote::leader_id_adv::CommittedLeaderId<u64, u64>;
pub type LeaderId = openraft::impls::leader_id_adv::LeaderId<u64, u64>;
pub type LogId = openraft::LogId<CommittedLeaderId>;
pub type Vote = openraft::impls::Vote<LeaderId>;
pub type Membership = openraft::impls::Membership<u64, MemberNode>;
pub type Entry =
    openraft::impls::Entry<CommittedLeaderId, openraft::impls::EntryPayload<Request, Membership>>;
pub type SnapshotMeta = openraft::storage::SnapshotMeta<CommittedLeaderId, Membership>;
pub type Snapshot = openraft::storage::Snapshot<CommittedLeaderId, Membership, SnapshotData>;
pub type StoredMembership = openraft::StoredMembership<CommittedLeaderId, Membership>;

// ── Key Prefixes ────────────────────────────────────────────────────

const KEY_VOTE: &[u8] = b"raft:vote";
const KEY_COMMITTED: &[u8] = b"raft:committed";
const KEY_SM_APPLIED: &[u8] = b"raft:sm:applied";
/// The membership entry applied last, with its position; absent from an
/// install to the next membership entry applied. [`stored_membership`] says
/// which membership the member stands at.
const KEY_SM_MEMBERSHIP: &[u8] = coordinode_core::group::APPLIED_MEMBERSHIP_KEY;
/// The [`SnapshotMembership`] of the snapshot installed last, finished or
/// not: its voters are the member's own only once the snapshot is whole.
const KEY_SM_INSTALLED: &[u8] = coordinode_core::group::INSTALLED_MEMBERSHIP_KEY;
const KEY_PURGED: &[u8] = b"raft:purged";
/// The committed entry a member's disk lost and its peers still hold; present
/// until the member has caught up past it.
const KEY_CATCH_UP: &[u8] = b"raft:catch-up";
/// The member and group the store's consensus records belong to.
const KEY_MEMBER: &[u8] = coordinode_core::group::MEMBER_KEY;
/// The position, within entry `request`, of its closure record: past the
/// proposals and one position left free. `None` past 2^32 positions.
fn closure_position(request: &Request) -> Option<u32> {
    u32::try_from(request.proposals.len()).ok()?.checked_add(1)
}

/// An existing member whose promise (its vote) neither copy can prove: the
/// Raft tree lost it and the second copy is gone, damaged or another
/// store's. Opening it as a fresh member would let it vote again in a term
/// it already voted in, so it takes no part in its group; its store is left
/// as it was. Carried inside the [`io::Error`] the log's open returns.
#[derive(Debug, thiserror::Error)]
#[error(
    "this member's vote cannot be proved ({reason}); it takes no part in its group until it \
     is replaced under a new identity through the group's membership"
)]
pub struct PromiseUnqualified {
    /// What each copy showed.
    pub reason: String,
}

impl PromiseUnqualified {
    /// The refusal inside `err`, if `err` is one.
    pub fn of(err: &io::Error) -> Option<&Self> {
        err.get_ref()
            .and_then(<dyn std::error::Error + Send + Sync>::downcast_ref::<Self>)
    }
}

/// What a member keeps twice, in its Raft tree and in the second copy: the
/// records it cannot lose without breaking a promise (its vote, a loss of
/// committed entries it has to catch up on) or reading entries that are gone
/// (its purge point). The commit point is not among them: one lower than it
/// was is learnt again from the leader.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct Promises {
    /// The member these records are of; `None` until the store is first
    /// opened as one.
    member: Option<MemberBinding>,
    /// The vote; `None` only before the member first voted.
    vote: Option<Vote>,
    /// The last log entry purged; the segments up to it are gone.
    purged: Option<LogId>,
    /// The highest committed entry the disk lost, until caught up.
    catch_up: Option<LogId>,
}

/// One record as a copy holds it.
enum Read<T> {
    /// The copy holds this value.
    Holds(T),
    /// No record: never written, or lost.
    Absent,
    /// A record that cannot be this member's.
    Damaged(String),
}

impl<T> Read<T> {
    fn describe(&self) -> String {
        match self {
            Read::Holds(_) => "holds it".to_string(),
            Read::Absent => "has none".to_string(),
            Read::Damaged(why) => why.clone(),
        }
    }
}

/// The record at `key` in the Raft tree.
fn tree_record<T: serde::de::DeserializeOwned>(
    engine: &StorageEngine,
    key: &[u8],
) -> Result<Read<T>, io::Error> {
    match engine.get(Partition::Raft, key) {
        Ok(Some(bytes)) => Ok(match rmp_serde::from_slice::<T>(&bytes) {
            Ok(value) => Read::Holds(value),
            Err(e) => Read::Damaged(format!(
                "the Raft tree's {} does not decode: {e}",
                String::from_utf8_lossy(key)
            )),
        }),
        Ok(None) => Ok(Read::Absent),
        Err(e) if e.is_data_damage() => Ok(Read::Damaged(format!(
            "the Raft tree's {} is unreadable: {e}",
            String::from_utf8_lossy(key)
        ))),
        Err(e) => Err(io::Error::other(e.to_string())),
    }
}

/// The records as the Raft tree holds them now, for the second copy.
fn live_promises(engine: &StorageEngine) -> StorageResult<Vec<u8>> {
    let read = |key: &[u8]| -> StorageResult<Option<LogId>> {
        load_stored(engine, Partition::Raft, key).map_err(|e| StorageError::Io(e.to_string()))
    };
    let vote: Option<Vote> = load_stored(engine, Partition::Raft, KEY_VOTE)
        .map_err(|e| StorageError::Io(e.to_string()))?;
    let member: Option<MemberBinding> = load_stored(engine, Partition::Raft, KEY_MEMBER)
        .map_err(|e| StorageError::Io(e.to_string()))?;
    let promises = Promises {
        member,
        vote,
        purged: read(KEY_PURGED)?,
        catch_up: read(KEY_CATCH_UP)?,
    };
    rmp_serde::to_vec(&promises).map_err(|e| StorageError::Io(e.to_string()))
}

/// Bring the second copy up to what the Raft tree holds now, after a write
/// to one of the records it keeps. Durable when this returns.
fn refresh_promises(engine: &StorageEngine, incarnation: &Incarnation) -> Result<(), io::Error> {
    engine
        .refresh_promise_copy(incarnation, || live_promises(engine))
        .map_err(|e| io::Error::other(format!("persist the second copy of the vote: {e}")))
}

/// The second copy, if it belongs to `incarnation` (or, with none named yet,
/// to whichever incarnation it names).
fn copy_promises(copy: &PromiseCopy, incarnation: Option<&Incarnation>) -> Read<Promises> {
    match copy {
        PromiseCopy::Absent => Read::Absent,
        PromiseCopy::Damaged(why) => Read::Damaged(format!("the second copy is {why}")),
        PromiseCopy::Held {
            incarnation: held, ..
        } if incarnation.is_some_and(|bound| bound != held) => {
            Read::Damaged("the second copy belongs to another store".into())
        }
        PromiseCopy::Held { payload, .. } => match rmp_serde::from_slice::<Promises>(payload) {
            Ok(promises) => Read::Holds(promises),
            Err(e) => Read::Damaged(format!("the second copy does not decode: {e}")),
        },
    }
}

/// The later of a log record the tree and the second copy hold: a purge
/// point or a loss only moves forward, so the one ahead is the one written
/// last. With the tree's record damaged and no second copy, nothing proves
/// it.
fn later_record(
    tree: &Read<LogId>,
    copy: Option<Option<LogId>>,
    what: &str,
) -> Result<Option<LogId>, io::Error> {
    let tree = match tree {
        Read::Holds(id) => Some(*id),
        Read::Absent => None,
        Read::Damaged(why) if copy.is_none() => {
            return Err(io::Error::other(format!(
                "this member's {what} cannot be read and has no second copy: {why}"
            )));
        }
        Read::Damaged(_) => None,
    };
    Ok(tree.max(copy.flatten()))
}

/// This member's records as both copies together prove them, nothing written.
struct ProvedPromises {
    incarnation: Incarnation,
    promises: Promises,
    /// What the Raft tree lags in.
    owed_to_tree: Vec<LocalWrite>,
}

/// This member's records, read from both copies: the greater vote of the
/// copies that hold one, by the engine's own vote order, and the later purge
/// point and loss. `history` says whether the store already keeps a
/// group's history (log, commit point, applied membership): with no copy
/// holding a vote, only a store without one, and never bound under an
/// incarnation, is a new member. Changes nothing: the store may yet be
/// refused for what its trees hold.
///
/// # Errors
///
/// A copy cannot be read; the copies hold votes the vote order cannot rank; a
/// purge point or loss is damaged in the tree with no second copy; an
/// existing member's vote cannot be proved ([`PromiseUnqualified`]).
fn prove_promises(engine: &StorageEngine, history: bool) -> Result<ProvedPromises, io::Error> {
    let storage = |e: StorageError| io::Error::other(e.to_string());
    let binding = engine.consensus_binding().map_err(storage)?;
    let copy = engine.read_promise_copy().map_err(storage)?;
    let incarnation = match (&binding, &copy) {
        (ConsensusBinding::Bound(bound), _) => *bound,
        // A copy written before its marker (a crash in between, or a marker
        // that predates incarnations) names the store's incarnation.
        (_, PromiseCopy::Held { incarnation, .. }) => *incarnation,
        _ => coordinode_storage::engine::promise::new_incarnation(),
    };
    let named = matches!(binding, ConsensusBinding::Bound(_)).then_some(&incarnation);
    let tree_vote: Read<Vote> = tree_record(engine, KEY_VOTE)?;
    let tree_purged: Read<LogId> = tree_record(engine, KEY_PURGED)?;
    let tree_catch_up: Read<LogId> = tree_record(engine, KEY_CATCH_UP)?;
    let tree_member: Read<MemberBinding> = tree_record(engine, KEY_MEMBER)?;
    let second = copy_promises(&copy, named);
    let held_copy = match &second {
        Read::Holds(promises) => Some(*promises),
        Read::Absent | Read::Damaged(_) => None,
    };
    // What is left of the tree's own history may end with an earlier vote
    // than the last one given, so alone it proves none.
    if engine.member_records_lost() && held_copy.is_none() {
        return Err(io::Error::other(PromiseUnqualified {
            reason: format!(
                "the Raft tree lost its records with the beginning of their journal; the second \
                 copy {}",
                second.describe()
            ),
        }));
    }

    let mut vote: Option<Option<Vote>> = None;
    let tree_held = match &tree_vote {
        Read::Holds(v) => Some(Some(*v)),
        Read::Absent | Read::Damaged(_) => None,
    };
    for held in [tree_held, held_copy.map(|p| p.vote)].into_iter().flatten() {
        vote = Some(match vote {
            None => held,
            Some(other) => match held.partial_cmp(&other) {
                Some(std::cmp::Ordering::Greater) => held,
                Some(_) => other,
                None => {
                    return Err(io::Error::other(format!(
                        "the copies of this member's vote cannot be ranked: {other:?} and \
                         {held:?}"
                    )));
                }
            },
        });
    }
    let purged = later_record(&tree_purged, held_copy.map(|p| p.purged), "purge point")?;
    let catch_up = later_record(&tree_catch_up, held_copy.map(|p| p.catch_up), "loss record")?;
    // The member is never chosen between: two records that name different
    // members mean the copies are of two stores.
    let copy_member = held_copy.and_then(|p| p.member);
    let member = match (&tree_member, copy_member) {
        (Read::Holds(tree), Some(copy)) if *tree != copy => {
            return Err(io::Error::other(format!(
                "the Raft tree holds the records of {tree} and the second copy those of {copy}"
            )));
        }
        (Read::Holds(tree), _) => Some(*tree),
        (Read::Absent | Read::Damaged(_), copy) => copy,
    };
    let history = history || purged.is_some() || catch_up.is_some() || member.is_some();
    let vote = match vote {
        Some(vote) => vote,
        None if !history && !matches!(binding, ConsensusBinding::Bound(_)) => None,
        None => {
            return Err(io::Error::other(PromiseUnqualified {
                reason: format!(
                    "the Raft tree {}; the second copy {}",
                    tree_vote.describe(),
                    second.describe()
                ),
            }));
        }
    };
    let promises = Promises {
        member,
        vote,
        purged,
        catch_up,
    };

    let mut writes = Vec::new();
    let mut restore = |key: &[u8], bytes: Vec<u8>| {
        writes.push(LocalWrite::Put {
            partition: Partition::Raft,
            key: key.to_vec(),
            value: bytes,
        });
    };
    let encoded = |e: rmp_serde::encode::Error| io::Error::other(e.to_string());
    if let Some(v) = vote.filter(|v| !matches!(tree_vote, Read::Holds(t) if t == *v)) {
        restore(KEY_VOTE, rmp_serde::to_vec(&v).map_err(encoded)?);
    }
    if let Some(p) = purged.filter(|p| !matches!(tree_purged, Read::Holds(t) if t == *p)) {
        restore(KEY_PURGED, rmp_serde::to_vec(&p).map_err(encoded)?);
    }
    if let Some(c) = catch_up.filter(|c| !matches!(tree_catch_up, Read::Holds(t) if t == *c)) {
        restore(KEY_CATCH_UP, rmp_serde::to_vec(&c).map_err(encoded)?);
    }
    if let Some(m) = member.filter(|m| !matches!(tree_member, Read::Holds(t) if t == *m)) {
        restore(KEY_MEMBER, rmp_serde::to_vec(&m).map_err(encoded)?);
    }
    Ok(ProvedPromises {
        incarnation,
        promises,
        owed_to_tree: writes,
    })
}

/// Make this member's records whole before the consensus engine sees them:
/// each copy takes back what it lags, and the store's consensus log is bound
/// to its incarnation.
///
/// # Errors
///
/// A copy cannot be written, or the binding cannot.
fn restore_promises(
    engine: &StorageEngine,
    proved: ProvedPromises,
) -> Result<(Incarnation, Promises), io::Error> {
    let ProvedPromises {
        incarnation,
        promises,
        owed_to_tree,
    } = proved;
    if !owed_to_tree.is_empty() {
        // One synced append.
        engine
            .commit_local(owed_to_tree, LocalSync::BeforeUse)
            .map_err(|e| io::Error::other(format!("restore the member's records: {e}")))?;
        tracing::warn!(
            ?promises,
            "raft: the Raft tree took back the member's records"
        );
    }
    // Written even when the copy reads the same: bytes read back are not
    // proof they reached the disk, after a sync that failed in an earlier
    // process. One write per open; while the records stay, none after.
    let bytes = rmp_serde::to_vec(&promises).map_err(|e| io::Error::other(e.to_string()))?;
    engine
        .write_promise_copy(&incarnation, &bytes)
        .map_err(|e| io::Error::other(format!("write the second copy: {e}")))?;
    engine
        .bind_consensus_log(&incarnation)
        .map_err(|e| io::Error::other(e.to_string()))?;
    Ok((incarnation, promises))
}

/// Whether any of `dirs` holds a segment of the log: a store that ever wrote
/// one belongs to a group's history. A directory that does not exist holds
/// none.
fn holds_segments(dirs: &[std::path::PathBuf]) -> Result<bool, io::Error> {
    for dir in dirs {
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        for entry in entries {
            let name = entry?.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("oplog-") && name.ends_with(".bin") {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The last log entry every partition tree holds: the entries up to it are in
/// the data whatever the log still holds of them. `None` before any applied.
///
/// # Errors
///
/// The coverage records or the purge point cannot be read or decoded; a tree
/// may lack entries the log was purged of ([`resume_after`]).
pub(crate) fn applied_point(engine: &StorageEngine) -> Result<Option<LogId>, io::Error> {
    let coverage = engine
        .raft_coverage()
        .map_err(|e| io::Error::other(format!("read raft coverage: {e}")))?;
    let purged = load_stored(engine, Partition::Raft, KEY_PURGED)?;
    resume_after(engine, &coverage, purged)
}

/// The entry the applies resume after over trees recorded as `coverage` and a
/// log purged through `purged`: the one before the lowest base, or the purge
/// point when only namespaces closed for being idle stand below it.
///
/// A closed namespace's trees keep the base they closed with while the log is
/// purged past it for the others: the purge waits until every entry it drops
/// is in tables, theirs included. A tree of the deployment's own set never
/// closes, so one below the purge point keeps the lowest base, and the start
/// is refused as behind the log. So does a namespace's tree below it whose
/// rebuild did not finish, or beside a table whose rebuild did not, and any
/// tree or table that lost rows, whatever its base. A rebuild of a tree not
/// below the purge point changes nothing for the closed ones: it stays owed,
/// as it does with no namespace closed.
///
/// A tree without a base of its own that nothing shows to be whole may lack
/// entries the log no longer holds: the bases beside it say nothing of it, so
/// the start is refused and the store left as it is.
///
/// # Errors
///
/// Such a tree, named with the entries it may lack; a base's log id or the
/// record of the owed rebuilds cannot be read or decoded.
fn resume_after(
    engine: &StorageEngine,
    coverage: &RaftCoverage,
    purged: Option<LogId>,
) -> Result<Option<LogId>, io::Error> {
    if let Some(purged) = purged
        && let Some((tree, from)) = coverage.lacking(purged.index)
    {
        return Err(io::Error::other(format!(
            "nothing shows that the tree {} holds the log entries {from} through {}, and the \
             log no longer holds them: the tree may have lost them",
            tree.name(),
            purged.index
        )));
    }
    let Some((next, payload)) = coverage.resume_point() else {
        return Ok(None);
    };
    let lowest = if payload.is_empty() {
        None
    } else {
        rmp_serde::from_slice(payload)
            .map(Some)
            .map_err(|e| io::Error::other(format!("raft coverage base log id: {e}")))?
    };
    let Some(purged) = purged.filter(|purged| purged.index >= next) else {
        return Ok(lowest);
    };
    let whole = engine
        .stands_whole_behind(coverage, purged.index)
        .map_err(|e| io::Error::other(format!("read the owed rebuilds: {e}")))?;
    Ok(if whole { Some(purged) } else { lowest })
}

/// [`StorageEngine::owes_a_rebuild`], as the log's open reports a failure.
fn owes_a_rebuild(engine: &StorageEngine) -> Result<bool, io::Error> {
    engine
        .owes_a_rebuild()
        .map_err(|e| io::Error::other(format!("read the owed rebuilds: {e}")))
}

/// What opening the log does when the disk lost entries already committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LostCommitted {
    /// Refuse the open: no peer holds them, so nothing could restore them.
    Refuse,
    /// Open with the log ending before the hole and record the loss: the
    /// member's peers hold the entries and its leader sends them again.
    CatchUp,
}

/// Whether the group has a voter other than `node_id`: one that may hold
/// entries this member's disk lost ([`known_voters`]).
///
/// # Errors
///
/// The stored membership, or where the trees stand beside one a snapshot
/// brought, cannot be read or decoded.
pub(crate) fn has_other_voters(engine: &StorageEngine, node_id: u64) -> Result<bool, io::Error> {
    Ok(known_voters(engine)?.iter().any(|&id| id != node_id))
}

/// Forget the committed entry recorded as lost, once the member holds it
/// again. Durable before it returns.
///
/// # Errors
///
/// The write or its flush fails.
pub fn clear_catch_up(engine: &StorageEngine) -> Result<(), io::Error> {
    // One synced append to the member-local journal replaces the flush of the
    // whole Raft tree.
    engine
        .commit_local(
            vec![LocalWrite::Delete {
                partition: Partition::Raft,
                key: KEY_CATCH_UP.to_vec(),
            }],
            LocalSync::BeforeUse,
        )
        .map_err(|e| io::Error::other(format!("persist the caught-up member: {e}")))?;
    // The second copy forgets the loss as well; a crash before it keeps the
    // member out of elections once more, never in them too early.
    match engine
        .consensus_binding()
        .map_err(|e| io::Error::other(e.to_string()))?
    {
        ConsensusBinding::Bound(incarnation) => refresh_promises(engine, &incarnation),
        ConsensusBinding::Unbound | ConsensusBinding::Unnamed => Err(io::Error::other(
            "a member's store whose consensus log is not bound",
        )),
    }
}

/// Whether `proposal` is a unit bound to a client operation, decided by its
/// binding whenever it applies: the binding is durable and marks a refused
/// unit for raw readers of the log, so neither the apply nor a rebuild's
/// replay drops a retransmission of it as a repeated proposal.
fn decided_by_binding(proposal: &RaftProposal) -> bool {
    matches!(proposal.mutations.last(), Some(Mutation::Operation(_)))
}

/// Rebuild `partition` from the checkpoint at `checkpoint_dir` and this
/// node's Raft log `log`, with the applies paused: the checkpoint's rows,
/// then every proposal of the log the checkpoint's tree lacks, up to where
/// the applies stand. The rebuilt tree then holds exactly what the other
/// trees do.
///
/// Proposals replay through the state machine's own rules: a repeated
/// proposal id with the same size is skipped, as far back as the replay
/// reaches (a restarted state machine starts its dedup empty the same way).
///
/// # Errors
///
/// No Raft state machine runs over `engine`, the tree holds entries the
/// applies have not reached (a rebuild would lose them), the log no longer
/// holds an entry the checkpoint lacks, or the checkpoint or a write fails.
/// Nothing is changed unless the log holds every entry needed. Without room
/// beside what admitted writes are promised it fails too, the partition owed
/// its rebuild, which can be asked for again.
pub fn rebuild_partition_from_checkpoint(
    engine: &StorageEngine,
    log: &RaftLogHandle,
    checkpoint_dir: &std::path::Path,
    partition: Partition,
) -> Result<(), io::Error> {
    let fence = engine
        .raft_fence()
        .ok_or_else(|| io::Error::other("no Raft state machine runs over this store"))?;
    fence
        .with_applies_paused(&mut |applies, payload| {
            applies.admit_replacement(engine.tree_id(partition), applies.next())?;
            // The log goes on while the applies are paused, in the room its
            // writes were promised: the rebuild takes none of it, down to
            // the tables that make the replayed tail durable.
            let _beside_promises = coordinode_storage::engine::footprint::MaintenanceScope::enter();
            let (rows, held) = engine.checkpoint_raft_partition(checkpoint_dir, partition)?;
            let (from, to) = (held.base_next(), applies.next());
            // Its rows would be recorded at a position before their entries,
            // which then apply over them once more.
            if held.next_absent() > to {
                return Err(StorageError::Io(format!(
                    "the checkpoint's {} holds entries up to {}, and this member has applied \
                     those below {to}; repair it once the member has caught up",
                    partition.name(),
                    held.next_absent()
                )));
            }
            // From the base on, which that leaves at or below `to`.
            let entries = if from < to {
                log.read_range(from, to)?
            } else {
                Vec::new()
            };
            let complete = entries.first().is_none_or(|e| e.index == from)
                && u64::try_from(entries.len()).is_ok_and(|n| n == to - from);
            if !complete {
                return Err(StorageError::Io(format!(
                    "the Raft log no longer holds entries {from}..{to} the checkpoint \
                     lacks; repair {} from a peer",
                    partition.name()
                )));
            }
            let repair = engine.begin_partition_rebuild(partition, &rows)?;
            // The checkpoint's deployment records carried its closure ledger;
            // each entry replayed after it writes its closure record as its
            // apply did, or the rebuilt tree would answer with the
            // checkpoint's.
            let mut closure = if partition == Partition::Deployment {
                Some(engine.closure_replay()?)
            } else {
                None
            };
            let mut seen: HashMap<u64, usize> = HashMap::new();
            for oplog_entry in entries {
                let index = oplog_entry.index;
                let entry = LogStore::oplog_to_entry(oplog_entry)
                    .map_err(|e| StorageError::Io(e.to_string()))?;
                let openraft::entry::EntryPayload::Normal(request) = &entry.payload else {
                    continue;
                };
                let commits =
                    replay_entry_proposals(engine, partition, &held, &mut seen, index, request)?;
                if let Some(closure) = &mut closure {
                    // At the position the apply writes it.
                    let sub = closure_position(request).ok_or_else(|| {
                        StorageError::Io(format!("entry {index} carries over 2^32 proposals"))
                    })?;
                    engine.replay_closure_record(
                        closure,
                        &commits,
                        request.closed_below,
                        index,
                        sub,
                        held.holds(index, sub),
                    )?;
                }
            }
            engine.finish_raft_rebuild(repair, to, payload)?;
            engine.serve_replaced_trees(to)
        })
        .map_err(|e| io::Error::other(format!("rebuild {}: {e}", partition.name())))
}

/// Replay the proposals of the log entry at `index` into the rebuilt tree of
/// `partition`, as its apply did: one the checkpoint lacks is applied to that
/// tree alone, and a repeated one leaves its mark there when the tree holds
/// the marks. The `(index, commit_ts)` of each proposal that counts toward
/// the entry's closure ceiling, the ones the checkpoint holds included.
fn replay_entry_proposals(
    engine: &StorageEngine,
    partition: Partition,
    held: &coordinode_storage::engine::core::RaftHeld,
    seen: &mut HashMap<u64, usize>,
    index: u64,
    request: &Request,
) -> Result<Vec<(u64, u64)>, StorageError> {
    let rebuilt = engine.tree_id(partition);
    let mut commits = Vec::with_capacity(request.proposals.len());
    for (sub, proposal) in request.proposals.iter().enumerate() {
        let sub = u32::try_from(sub)
            .map_err(|_| StorageError::Io(format!("entry {index} carries over 2^32 proposals")))?;
        // A repeated proposal is skipped as its apply skipped it: one bound
        // to an operation is decided by its binding.
        let repeated = !decided_by_binding(proposal) && {
            let size = proposal.size_estimate();
            seen.insert(proposal.id.as_raw(), size) == Some(size)
        };
        if repeated {
            // Its mark, as its apply left it, lands in the rebuilt tree only
            // when that tree holds the marks.
            if !held.holds(index, sub) {
                engine.apply_raft_repeat(proposal.commit_ts.as_raw(), index, sub, |tree| {
                    tree != rebuilt
                })?;
            }
            continue;
        }
        // A proposal the checkpoint holds still counts toward the entry's
        // ceiling; the ledger skips what it accounted for.
        commits.push((index, proposal.commit_ts.as_raw()));
        if held.holds(index, sub) {
            continue;
        }
        // Only the rebuilt tree takes the entry; every other tree, of this
        // namespace or another, already holds it.
        engine.apply_raft_proposal(
            &proposal.mutations,
            proposal.commit_ts.as_raw(),
            index,
            sub,
            |tree| tree != rebuilt,
        )?;
    }
    Ok(commits)
}

// ── Log Store ─────────────────────────────────────────────────

/// Tells a waiting writer at which log index its proposal reached this
/// member's log: written, or durable.
///
/// The proposal pipeline subscribes by proposal id before it submits. The log
/// store fires a [`LogReach::Written`] waiter once the batch holding the
/// proposal is handed to the operating system, and the log's sync thread
/// fires every remaining waiter once the batch is durable. This is what a
/// write concern of `w:1` waits for (written for a volatile `j`, durable for
/// `j: journal`), and what `w:N` counts from: the leader's own copy is the
/// first of the N.
#[derive(Default)]
pub struct AppendNotifier {
    waiters: Mutex<HashMap<coordinode_core::txn::proposal::ProposalId, Waiter>>,
    /// Waiters subscribed for [`LogReach::Written`], so an append with none
    /// skips the lookup. Raised before a waiter is registered and lowered
    /// after it is gone, so it never understates.
    written: std::sync::atomic::AtomicUsize,
}

/// How far a proposal must reach this member's log before its waiter fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogReach {
    /// Handed to the operating system, not yet synced: a volatile `j`.
    Written,
    /// Synced: `j: journal`.
    Durable,
}

struct Waiter {
    tx: tokio::sync::oneshot::Sender<u64>,
    reach: LogReach,
}

/// The wait [`AppendNotifier::subscribe`] returns: resolves to the log index
/// of the proposal. Dropped before the append answered it, it takes its
/// registration with it, so a proposal that never reaches the log leaves
/// nothing behind.
pub struct AppendWait<'n> {
    notifier: &'n AppendNotifier,
    id: coordinode_core::txn::proposal::ProposalId,
    rx: tokio::sync::oneshot::Receiver<u64>,
    /// The registration is gone: the wait resolved.
    settled: bool,
}

impl std::future::Future for AppendWait<'_> {
    type Output = Result<u64, tokio::sync::oneshot::error::RecvError>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let answered = std::pin::Pin::new(&mut self.rx).poll(cx);
        self.settled = answered.is_ready();
        answered
    }
}

impl Drop for AppendWait<'_> {
    fn drop(&mut self) {
        // An answer that arrived unread took the registration too, as every
        // append does that commits before its waiter is polled: the lock is
        // taken only for a registration still standing.
        self.rx.close();
        if !self.settled && self.rx.try_recv().is_err() {
            self.notifier.abandon(self.id);
        }
    }
}

impl AppendNotifier {
    /// Wait for `id` to reach this member's log as far as `reach`; resolves
    /// to its log index. Subscribe before submitting the proposal, or the
    /// append may fire first and the wait never resolves. A proposal has one
    /// waiter: a later one takes the place of the one before.
    pub fn subscribe(
        &self,
        id: coordinode_core::txn::proposal::ProposalId,
        reach: LogReach,
    ) -> AppendWait<'_> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        if let Ok(mut waiters) = self.waiters.lock() {
            if reach == LogReach::Written {
                self.written
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(replaced) = waiters.insert(id, Waiter { tx, reach }) {
                self.uncount(&replaced);
            }
        }
        AppendWait {
            notifier: self,
            id,
            rx,
            settled: false,
        }
    }

    /// `waiter` is no longer registered.
    fn uncount(&self, waiter: &Waiter) {
        if waiter.reach == LogReach::Written {
            self.written
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Remove the registration of `id` whose wait was dropped. One that took
    /// its place still has its wait and stays.
    fn abandon(&self, id: coordinode_core::txn::proposal::ProposalId) {
        let Ok(mut waiters) = self.waiters.lock() else {
            return;
        };
        if waiters.get(&id).is_some_and(|w| w.tx.is_closed())
            && let Some(waiter) = waiters.remove(&id)
        {
            self.uncount(&waiter);
        }
    }

    /// The waiters registered, and how many of them are counted as waiting
    /// for a write alone.
    #[cfg(test)]
    pub(crate) fn registered(&self) -> (usize, usize) {
        let waiters = self.waiters.lock().map_or(0, |waiters| waiters.len());
        let written = self.written.load(std::sync::atomic::Ordering::Relaxed);
        (waiters, written)
    }

    /// `proposals` were written to the log: answer the waiters that asked
    /// for no more.
    pub(crate) fn notify_written(
        &self,
        proposals: &[(coordinode_core::txn::proposal::ProposalId, u64)],
    ) {
        if self.written.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            return;
        }
        let Ok(mut waiters) = self.waiters.lock() else {
            return;
        };
        for &(id, index) in proposals {
            if waiters
                .get(&id)
                .is_some_and(|w| w.reach == LogReach::Written)
                && let Some(waiter) = waiters.remove(&id)
            {
                self.uncount(&waiter);
                waiter.answer(index);
            }
        }
    }

    /// `id` is durable in the log at `index`: answer its waiter, whatever it
    /// asked for.
    pub(crate) fn notify(&self, id: coordinode_core::txn::proposal::ProposalId, index: u64) {
        let waiter = match self.waiters.lock() {
            Ok(mut waiters) => waiters.remove(&id),
            Err(_) => None,
        };
        if let Some(waiter) = waiter {
            self.uncount(&waiter);
            waiter.answer(index);
        }
    }
}

impl Waiter {
    fn answer(self, index: u64) {
        if self.tx.send(index).is_err() {
            // The writer stopped waiting (its write concern timed out).
            tracing::trace!(index, "append notified after its waiter gave up");
        }
    }
}

/// Storage-backed Raft log storage.
///
/// Log entries are stored in **oplog segments** (one sealed file per segment),
/// not in the LSM KV store. This delivers:
/// - O(1) `last_log_id` via an in-memory cache (eliminates the O(N) scan)
/// - Segment-granular purge via `OplogManager::purge_before`
/// - Sequential I/O for `append` and `try_get_log_entries`
///
/// An append returns once its entries are written; a sync thread makes them
/// durable and then answers openraft, so the Raft core replicates while the
/// disk flushes and one sync covers every append queued meanwhile.
///
/// Raft metadata (vote, committed, purged, last_log_id) is stored in
/// `Partition::Raft` to separate it from application data.
///
/// All fields use `Arc` so `get_log_reader()` returns a cheap clone that
/// shares the same oplog handle and caches.
pub struct LogStore {
    engine: crate::engine_hold::EngineHold,
    /// Oplog manager for log entry segments.
    oplog: Arc<Mutex<OplogManager>>,
    /// The room of the entries coming to this log, on an endpoint with a
    /// hard limit: told what the log took and where it ends.
    room: Option<Arc<coordinode_storage::oplog::LogRoom>>,
    /// Waiters for "my proposal is durable in this log", see [`AppendNotifier`].
    append_notifier: Arc<AppendNotifier>,
    /// Writes appends and makes them durable off the Raft core, and answers
    /// them.
    sync: Arc<crate::log_sync::LogSync>,
    /// The latest entries, every one not yet written among them: reads of
    /// the log's end are served from here.
    tail: Arc<parking_lot::Mutex<crate::log_sync::Tail>>,
    /// In-memory cache of the last appended log id. Updated on every
    /// `append()` and persisted to `Partition::Raft` so it survives restarts.
    last_log_id: Arc<Mutex<Option<LogId>>>,
    /// Purges the log and knows the last purged log id, persisted to
    /// `Partition::Raft`.
    purge: LogPurge,
    /// This store's (or reader's) share of [`EngineWork`], since it holds
    /// the engine for as long as it lives.
    hold: EngineWorkGuard,
    /// The store incarnation the second copy of the vote is written for.
    incarnation: Incarnation,
    /// The vote both copies hold durably, so an unchanged one costs no sync.
    saved_vote: Arc<Mutex<Option<Vote>>>,
    /// The member the store's records belong to, once bound.
    member: Arc<Mutex<Option<MemberBinding>>>,
}

/// The Raft log's segments as a reader outside openraft sees them. The log's
/// writer thread puts appended entries in the segments a little after the
/// Raft core took them, so a read here first waits until the entries it asks
/// for are written.
#[derive(Clone)]
pub struct RaftLogHandle {
    oplog: Arc<Mutex<OplogManager>>,
    purge: LogPurge,
    /// Weak: the writer lives as long as the log store openraft owns, and
    /// writes what is queued when it goes; a handle kept past a shutdown
    /// does not keep the writer, or the engine it records through, alive.
    sync: std::sync::Weak<crate::log_sync::LogSync>,
}

impl RaftLogHandle {
    /// The purge of this log, for the work that gives room back.
    pub(crate) fn purge(&self) -> &LogPurge {
        &self.purge
    }

    /// The log's entries in `[from, to)` that it holds, once written. The
    /// log's manager is held only to name what to read, so its writer goes
    /// on appending while the segments are read. Waits on the disk.
    ///
    /// # Errors
    ///
    /// The segments cannot be read.
    pub fn read_range(&self, from: u64, to: u64) -> Result<Vec<OplogEntry>, StorageError> {
        if to > from
            && let Some(sync) = self.sync.upgrade()
        {
            sync.wait_written(to - 1);
        }
        loop {
            let plan = self
                .oplog
                .lock()
                .map_err(|_| StorageError::Io("raft log mutex poisoned".into()))?
                .plan_read(from, to)?;
            // A read the log was cut back under is planned again.
            if let Some(entries) = plan.read_std()? {
                return Ok(entries);
            }
        }
    }

    /// The segment manager itself, for what reads its state rather than its
    /// entries.
    pub fn manager(&self) -> &Arc<Mutex<OplogManager>> {
        &self.oplog
    }

    /// The last index written to the segments, as it advances; `None` once
    /// the writer is gone.
    pub(crate) fn written(&self) -> Option<tokio::sync::watch::Receiver<Option<u64>>> {
        self.sync.upgrade().map(|sync| sync.written())
    }
}

/// Where a shard's Raft log lives on disk.
pub struct RaftOplogDirs {
    /// The directory new segments are written to.
    pub active: std::path::PathBuf,
    /// Every directory that may hold segments of the log, `active` among
    /// them: a change of endpoint routing leaves older segments where they
    /// were written. Some may not exist.
    pub all: Vec<std::path::PathBuf>,
}

/// The directories of `shard_id`'s Raft log: `<endpoint>/oplog/<shard_id>/`
/// on the oplog endpoint chosen for the shard, and on every other
/// oplog-eligible endpoint for segments written under an earlier routing.
///
/// # Errors
///
/// No endpoint is eligible to hold the oplog.
pub fn raft_oplog_dirs(engine: &StorageEngine, shard_id: u32) -> Result<RaftOplogDirs, io::Error> {
    let shard_dir = |path: &std::path::Path| path.join("oplog").join(format!("{shard_id}"));
    let active = shard_dir(
        &engine
            .select_oplog_endpoint(shard_id)
            .map_err(|e| io::Error::other(e.to_string()))?
            .path,
    );
    let all = engine
        .all_oplog_eligible_endpoints()
        .iter()
        .map(|ep| shard_dir(&ep.path))
        .collect();
    Ok(RaftOplogDirs { active, all })
}

/// Bytes of `engine`'s Raft log segments on disk, over every directory that
/// may hold them. A directory that does not exist holds none.
///
/// # Errors
///
/// No endpoint is eligible to hold the log, or a directory cannot be read.
pub(crate) fn raft_log_bytes(engine: &StorageEngine) -> Result<u64, io::Error> {
    let mut bytes = 0u64;
    for dir in raft_oplog_dirs(engine, 0)?.all {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        for entry in entries {
            let meta = entry?.metadata()?;
            if meta.is_file() {
                bytes += meta.len();
            }
        }
    }
    Ok(bytes)
}

/// Why [`check_member`] refused a store.
#[derive(Debug, thiserror::Error)]
pub enum MemberCheckError {
    /// The store's consensus records belong to another member or group.
    #[error("this store keeps the consensus records of {held}; it cannot be opened as {member}")]
    Another {
        /// The member the records belong to.
        held: MemberBinding,
        /// The member the store was opened as.
        member: MemberBinding,
    },
    /// The records could not be read.
    #[error("read the consensus records: {0}")]
    Read(#[from] io::Error),
}

/// Refuse a store whose consensus records belong to a member other than
/// `member`, before anything opens on it: reads only, so a refused store is
/// left exactly as it was. A record that cannot be read is left to the log's
/// open, which settles both copies.
///
/// # Errors
///
/// [`MemberCheckError::Another`]: the Raft tree or the second copy names
/// another member or group. [`MemberCheckError::Read`]: the store cannot be
/// read.
pub fn check_member(engine: &StorageEngine, member: MemberBinding) -> Result<(), MemberCheckError> {
    let storage = |e: StorageError| io::Error::other(e.to_string());
    let named = match engine.consensus_binding().map_err(storage)? {
        ConsensusBinding::Bound(bound) => Some(bound),
        ConsensusBinding::Unbound | ConsensusBinding::Unnamed => None,
    };
    let copy = engine.read_promise_copy().map_err(storage)?;
    let in_copy = match copy_promises(&copy, named.as_ref()) {
        Read::Holds(promises) => promises.member,
        Read::Absent | Read::Damaged(_) => None,
    };
    let in_tree = match tree_record::<MemberBinding>(engine, KEY_MEMBER)? {
        Read::Holds(held) => Some(held),
        Read::Absent | Read::Damaged(_) => None,
    };
    match in_tree
        .into_iter()
        .chain(in_copy)
        .find(|held| *held != member)
    {
        Some(held) => Err(MemberCheckError::Another { held, member }),
        None => Ok(()),
    }
}

impl LogStore {
    /// Bind the store's consensus records to `member`, before the consensus
    /// engine reads them: recorded in both copies the first time, checked
    /// every time after. Durable when this returns. [`check_member`] refuses
    /// another member's store before the log's open writes to it.
    ///
    /// # Errors
    ///
    /// The records belong to another member or group (the vote they hold was
    /// given by that one), or the binding cannot be written.
    pub fn bind_member(&self, member: MemberBinding) -> Result<(), io::Error> {
        let mut bound = self
            .member
            .lock()
            .map_err(|_| io::Error::other("member mutex poisoned"))?;
        match *bound {
            Some(held) if held == member => return Ok(()),
            Some(held) => {
                return Err(io::Error::other(MemberCheckError::Another { held, member }));
            }
            None => {}
        }
        let bytes = rmp_serde::to_vec(&member).map_err(|e| io::Error::other(e.to_string()))?;
        self.engine
            .commit_local(
                vec![LocalWrite::Put {
                    partition: Partition::Raft,
                    key: KEY_MEMBER.to_vec(),
                    value: bytes,
                }],
                LocalSync::BeforeUse,
            )
            .map_err(|e| io::Error::other(format!("persist the member binding: {e}")))?;
        refresh_promises(&self.engine, &self.incarnation)?;
        *bound = Some(member);
        Ok(())
    }

    /// A shared handle to the Raft log's segments. Cloned out before the
    /// `LogStore` is moved into `openraft::Raft` so a subsystem (e.g. WAL-replay
    /// repair) can read committed entries since a checkpoint without going
    /// through openraft.
    pub fn oplog_handle(&self) -> RaftLogHandle {
        RaftLogHandle {
            oplog: Arc::clone(&self.oplog),
            purge: self.purge.clone(),
            sync: Arc::downgrade(&self.sync),
        }
    }

    /// The local-append notifier the proposal pipeline waits on for `w:1` and
    /// `w:N`. Cloned out before the `LogStore` is moved into `openraft::Raft`.
    pub fn append_notifier(&self) -> Arc<AppendNotifier> {
        Arc::clone(&self.append_notifier)
    }

    /// The [`EngineWork`] this store and its readers count in. The state
    /// machine joins it through
    /// [`CoordinodeStateMachine::with_engine_work`], so a node waits on one
    /// handle for everything openraft holds the engine through.
    pub fn engine_work(&self) -> EngineWork {
        self.hold.work()
    }

    /// Open the LogStore, routing oplog segments to the oplog-eligible
    /// endpoint chosen for shard 0, so the log lands on media fit to carry
    /// it rather than wherever the data partitions live. Path layout:
    /// `<endpoint.path>/oplog/<shard_id>/`.
    /// Recovery scans every oplog-eligible endpoint's directory for sealed
    /// segments left over from a previous config-driven routing.
    ///
    /// The log's end is read from its segments, the only record of it that
    /// is durable exactly when the entries are; `last_purged` comes from
    /// `Partition::Raft`, recorded durably before any segment goes.
    ///
    /// # Errors
    ///
    /// The log's directories or its last segment cannot be read. A log that
    /// cannot be read is refused rather than taken as empty: an empty log
    /// would let the group start over on top of acknowledged entries. So is a
    /// log whose recovery would end it at or below its committed index, and
    /// one recorded as having lost committed entries: no peer could send
    /// them again.
    pub fn open(engine: Arc<StorageEngine>) -> Result<Self, io::Error> {
        Self::open_with(engine, LostCommitted::Refuse).map(|(store, _)| store)
    }

    /// Open the log as [`open`](Self::open) does, deciding by `lost` what a
    /// disk that lost committed entries leads to. With
    /// [`LostCommitted::CatchUp`] the log ends before the first entry it no
    /// longer holds, the committed index comes down to that end, and the
    /// highest committed entry lost is recorded durably until
    /// [`clear_catch_up`]; it is returned while recorded, for the member to
    /// stay out of elections until its leader has sent it back.
    ///
    /// # Errors
    ///
    /// As [`open`](Self::open), except for lost committed entries under
    /// [`LostCommitted::CatchUp`].
    pub fn open_with(
        engine: Arc<StorageEngine>,
        lost: LostCommitted,
    ) -> Result<(Self, Option<LogId>), io::Error> {
        // Shard 0 = single Raft log shard in CE. Multi-shard EE will
        // open one LogStore per shard, each routing to its own
        // select_oplog_endpoint(shard_id).
        let shard_id: u32 = 0;
        if engine.has_journal() {
            return Err(io::Error::other(
                "a consensus log cannot start on a store opened with a journal of its own",
            ));
        }
        let RaftOplogDirs {
            active: active_dir,
            all: recovery_dirs,
        } = raft_oplog_dirs(&engine, shard_id)?;
        let settings = engine.oplog_config();
        let committed: Option<LogId> = load_stored(&engine, Partition::Raft, KEY_COMMITTED)?;
        let history = committed.is_some()
            || stored_membership(&engine, None)?.is_some()
            || holds_segments(&recovery_dirs)?;
        let proved = prove_promises(&engine, history)?;
        let coverage = engine
            .raft_coverage()
            .map_err(|e| io::Error::other(format!("read raft coverage: {e}")))?;
        // A store whose trees may lack what the log was purged of is refused
        // here, before anything in it changes.
        let applied = resume_after(&engine, &coverage, proved.promises.purged)?;
        // The member's records are made whole, and the store bound to its
        // group, before the log opens on them and before the consensus engine
        // reads them.
        let (incarnation, promises) = restore_promises(&engine, proved)?;
        // Entries the data already holds are needed from the log by nothing a
        // member alone does: a loss of their log copies loses nothing. A tree
        // owed a rebuild may lack any of them, whatever the others hold. A
        // member with peers still needs them, as its vote is judged by its log
        // and a vote cast on the shorter log could elect a leader without them.
        let held = match applied {
            Some(applied) if lost == LostCommitted::Refuse && !owes_a_rebuild(&engine)? => {
                Some(applied)
            }
            _ => None,
        };
        let in_data = |id: LogId| held.is_some_and(|a| a.index >= id.index);
        let recorded = match promises.catch_up {
            Some(stale) if in_data(stale) => {
                engine
                    .commit_local(
                        vec![LocalWrite::Delete {
                            partition: Partition::Raft,
                            key: KEY_CATCH_UP.to_vec(),
                        }],
                        LocalSync::BeforeUse,
                    )
                    .map_err(|e| io::Error::other(format!("forget the loss record: {e}")))?;
                refresh_promises(&engine, &incarnation)?;
                tracing::warn!(
                    lost_through = stale.index,
                    applied = applied.map(|a| a.index),
                    "raft: the entries recorded as lost are all applied; the record is dropped"
                );
                None
            }
            other => other,
        };
        // Recovering the segments must not end the log below an entry
        // already committed (those were acknowledged) unless peers hold it,
        // or the data does.
        let must_hold = match lost {
            LostCommitted::Refuse => {
                if let Some(lost) = recorded {
                    return Err(io::Error::other(format!(
                        "this member lost committed log entries through index {} and no \
                         peer is left to send them again",
                        lost.index
                    )));
                }
                committed.filter(|c| !in_data(*c)).map(|id| id.index)
            }
            LostCommitted::CatchUp => None,
        };
        // The log's segments are charged to the hard limit of the endpoint
        // they land on, and held to a size that limit can reclaim a segment
        // at a time, as the member-local journal is.
        let footprints = engine.footprints().clone();
        let limit = footprints.for_path(&active_dir).map_or(0, |f| f.limit());
        let mut oplog = OplogManager::open_multi(
            &active_dir,
            &recovery_dirs,
            shard_id,
            coordinode_storage::engine::footprint::journal_segment_bytes(
                limit,
                settings.max_segment_bytes,
            ),
            settings.max_segment_entries,
            settings.retention_secs,
            must_hold,
        )
        .map_err(|e| io::Error::other(e.to_string()))?
        .with_sync_method(settings.sync_method)
        // Its writer (`log_sync`) writes, syncs and answers every queued
        // append before it lets go of the log, and stops the log on a failed
        // sync, so closing the log waits on no sync of its own.
        .synced_by_owner_before_close()
        .with_footprints(footprints)
        .map_err(|e| io::Error::other(e.to_string()))?;
        // The store's change feeds read this log: they learn where it starts
        // and when a cut rewrites its segments from the log itself.
        engine.register_log(&recovery_dirs, oplog.retained_floor());
        let room = oplog.account_coming_writes();

        let last_purged = promises.purged;
        // The last entry in the segments; its recovery reads the last segment
        // (which a crash may have left without a footer). A log whose entries
        // are all purged ends where it was purged, as openraft expects of an
        // empty log (`None` sorts below every id).
        let recovered = if oplog.has_segments() {
            Self::recover_last_log_id_from_oplog(&oplog)?
        } else {
            None
        };
        let last_log_id = recovered.max(last_purged);
        let saved_vote = promises.vote;

        // Committed entries the log no longer holds: the leader sends them
        // again. Until then the replay openraft starts from must stop where
        // the log does, and the loss stays recorded across restarts.
        let mut catch_up = recorded;
        if let Some(lost) = committed.filter(|c| Some(*c) > last_log_id) {
            // Entries the data holds past need no leader to send them again.
            let lost_to_data = !in_data(lost);
            if lost_to_data {
                catch_up = catch_up.max(Some(lost));
            }
            let put = |key: &[u8], id: &LogId| -> Result<LocalWrite, io::Error> {
                Ok(LocalWrite::Put {
                    partition: Partition::Raft,
                    key: key.to_vec(),
                    value: rmp_serde::to_vec(id).map_err(|e| io::Error::other(e.to_string()))?,
                })
            };
            let mut writes = Vec::with_capacity(2);
            if let Some(through) = &catch_up {
                writes.push(put(KEY_CATCH_UP, through)?);
            }
            writes.push(match &last_log_id {
                Some(end) => put(KEY_COMMITTED, end)?,
                None => LocalWrite::Delete {
                    partition: Partition::Raft,
                    key: KEY_COMMITTED.to_vec(),
                },
            });
            // Both records in one synced journal append, in place of a flush
            // of the whole Raft tree.
            engine
                .commit_local(writes, LocalSync::BeforeUse)
                .map_err(|e| io::Error::other(format!("persist the lost entries: {e}")))?;
            refresh_promises(&engine, &incarnation)?;
            if lost_to_data {
                tracing::error!(
                    lost_through = lost.index,
                    log_ends_at = last_log_id.map(|id| id.index),
                    "raft: the disk lost committed log entries; this member stays out of \
                     elections until its leader has sent them again"
                );
            } else {
                tracing::warn!(
                    lost_through = lost.index,
                    log_ends_at = last_log_id.map(|id| id.index),
                    applied = applied.map(|a| a.index),
                    "raft: the disk lost the log copies of committed entries the data \
                     already holds; nothing is missing"
                );
            }
        }

        // Entries are admitted by it from here on, whoever hands them over.
        if let Some(room) = &room {
            room.ends_at(last_log_id.as_ref().map(crate::log_room::position));
            engine.space().admit_log_by(room);
        }

        let append_notifier = Arc::new(AppendNotifier::default());
        let oplog = Arc::new(Mutex::new(oplog));
        let tail = Arc::new(parking_lot::Mutex::new(crate::log_sync::Tail::default()));
        // What the segments hold at open is written: a replay of it applies
        // without waiting for the writer.
        let record_engine =
            crate::engine_hold::EngineHold::new(Arc::clone(&engine), "raft log writer");
        let sync = Arc::new(crate::log_sync::LogSync::start(
            Arc::clone(&append_notifier),
            Arc::clone(&oplog),
            Arc::clone(&tail),
            last_log_id.map(|id| id.index),
            Box::new(move |write| {
                // The next sync of the member-local journal covers it, as
                // the vote and the purge point are recorded.
                record_engine
                    .commit_local(vec![write], LocalSync::Deferred)
                    .map_err(|e| e.to_string())
            }),
        )?);
        let store = Self {
            engine: crate::engine_hold::EngineHold::new(engine, "raft log store"),
            purge: LogPurge::new(Arc::clone(&oplog), last_purged, incarnation),
            oplog,
            room,
            append_notifier,
            sync,
            tail,
            last_log_id: Arc::new(Mutex::new(last_log_id)),
            hold: EngineWork::default().start(),
            incarnation,
            saved_vote: Arc::new(Mutex::new(saved_vote)),
            member: Arc::new(Mutex::new(promises.member)),
        };
        Ok((store, catch_up))
    }

    /// Reconstruct `last_log_id` from oplog segment files.
    ///
    /// Delegates the segment scan to `OplogManager::recover_last_entry`, which
    /// handles both properly sealed segments (footer present) and unsealed
    /// segments that survived an unclean shutdown (entries fsynced, no footer).
    ///
    /// Returns `Ok(Some(log_id))` if at least one valid entry is found,
    /// `Ok(None)` if all segments are empty, or `Err` on I/O failure.
    fn recover_last_log_id_from_oplog(oplog: &OplogManager) -> Result<Option<LogId>, io::Error> {
        let last_oplog_entry = oplog
            .recover_last_entry()
            .map_err(|e| io::Error::other(e.to_string()))?;

        match last_oplog_entry {
            Some(entry) => {
                let raft_entry = Self::oplog_to_entry(entry)?;
                Ok(Some(raft_entry.log_id))
            }
            None => Ok(None),
        }
    }

    fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, io::Error> {
        self.engine
            .get(Partition::Raft, key)
            .map(|opt| opt.map(|v| v.to_vec()))
            .map_err(|e| io::Error::other(e.to_string()))
    }

    /// Another handle of this store, sharing its log, caches and writer,
    /// holding the engine as `name`. Cheap: every field is shared.
    fn another(&self, name: &'static str) -> LogStore {
        LogStore {
            engine: self.engine.share(name),
            oplog: Arc::clone(&self.oplog),
            room: self.room.clone(),
            last_log_id: Arc::clone(&self.last_log_id),
            purge: self.purge.clone(),
            append_notifier: Arc::clone(&self.append_notifier),
            sync: Arc::clone(&self.sync),
            tail: Arc::clone(&self.tail),
            hold: self.hold.another(),
            incarnation: self.incarnation,
            saved_vote: Arc::clone(&self.saved_vote),
            member: Arc::clone(&self.member),
        }
    }

    /// The first index not purged: everything below it may be gone.
    fn min_valid_index(&self) -> Result<u64, io::Error> {
        Ok(self.purge.purged()?.map_or(0, |id| id.index + 1))
    }

    /// Have a member added later receive the whole store, not only the log.
    ///
    /// A group formed around a store that already held data has a log that
    /// never carried it, and openraft sends a new member the log for as long
    /// as the log starts at its first entry. The purge that ends this when
    /// the group forms may not be on record: a full store puts it off, and a
    /// checkpoint can need the entries. So a store that applied the first
    /// entry, holds state of its own and records no purge starts openraft with
    /// that entry given up. A log that did carry everything loses nothing by
    /// it: a member that has the first entry still gets the rest of the log.
    ///
    /// Before openraft starts: a restored leader replicates at once. Returns
    /// whether the first entry is given up, by this or by an earlier purge.
    ///
    /// # Errors
    ///
    /// The store or the log cannot be read.
    pub(crate) fn send_store_to_new_members(&self, applied_below: u64) -> Result<bool, io::Error> {
        if self.purge.given_up_through().is_some() {
            return Ok(true);
        }
        if applied_below == 0
            || !self
                .engine
                .holds_local_state()
                .map_err(|e| io::Error::other(e.to_string()))?
        {
            return Ok(false);
        }
        let Some(first) = self.read_segments(0, 1)?.pop() else {
            return Ok(false);
        };
        self.purge.start_given_up(first.log_id);
        Ok(true)
    }

    /// [`read_log_segments`] of this log.
    fn read_segments(&self, start: u64, end: u64) -> Result<Vec<Entry>, io::Error> {
        read_log_segments(&self.engine, &self.oplog, start, end)
    }

    /// Encode a Raft Entry as an OplogEntry.
    ///
    /// The first op is the entry's envelope; a Normal entry's proposals follow
    /// it, one unit frame each, so every proposal's bytes are written once, in
    /// the encoding the embedded journal records a unit in. A change stream
    /// reads the operations out of those frames.
    pub(crate) fn entry_to_oplog(entry: &Entry) -> Result<OplogEntry, io::Error> {
        let (envelope, units) = match &entry.payload {
            openraft::entry::EntryPayload::Normal(request) => {
                let units = request
                    .proposals
                    .iter()
                    .map(|p| encode_proposal(p).map(|frame| OplogOp::Unit { frame }))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(io::Error::other)?;
                let envelope =
                    Entry::new_normal(entry.log_id, Request::closing(request.closed_below));
                (rmp_serde::to_vec(&envelope), units)
            }
            _ => (rmp_serde::to_vec(entry), Vec::new()),
        };
        let data = envelope.map_err(|e| io::Error::other(e.to_string()))?;
        // RaftEntry is always first: oplog_to_entry() relies on ops[0] being it.
        let mut ops = Vec::with_capacity(1 + units.len());
        ops.push(OplogOp::RaftEntry { data });
        ops.extend(units);
        // Proposals carry no migration flag yet.
        let is_migration = false;

        // A batched entry commits every proposal; its latest commit
        // timestamp is the entry's. Membership entries carry none.
        let ts = match &entry.payload {
            openraft::entry::EntryPayload::Normal(request) => request
                .proposals
                .iter()
                .map(|p| p.commit_ts.as_raw())
                .max()
                .unwrap_or(0),
            _ => 0,
        };

        Ok(OplogEntry {
            ts,
            term: entry.log_id.committed_leader_id().term,
            index: entry.log_id.index,
            shard: 0,
            ops,
            is_migration,
            pre_images: None,
        })
    }

    /// Decode an OplogEntry back into a Raft Entry.
    fn oplog_to_entry(oplog_entry: OplogEntry) -> Result<Entry, io::Error> {
        let mut ops = oplog_entry.ops.into_iter();
        let mut entry: Entry = match ops.next() {
            Some(OplogOp::RaftEntry { data }) => {
                rmp_serde::from_slice(&data).map_err(|e| io::Error::other(e.to_string()))?
            }
            Some(op) => {
                return Err(io::Error::other(format!(
                    "unexpected oplog op in Raft segment: expected RaftEntry, got {:?}",
                    std::mem::discriminant(&op)
                )));
            }
            None => return Err(io::Error::other("oplog entry has no ops in Raft segment")),
        };
        // An entry written before proposals were stored as unit frames holds
        // them in its envelope, followed by their operations for change
        // streams; the envelope alone is read then.
        if let openraft::entry::EntryPayload::Normal(request) = &mut entry.payload
            && request.proposals.is_empty()
        {
            for op in ops {
                if let OplogOp::Unit { frame } = op {
                    request.proposals.push(
                        decode_proposal(&frame, &DecodeLimits::DEFAULT)
                            .map_err(io::Error::other)?,
                    );
                }
            }
        }
        Ok(entry)
    }

    /// Whether an entry at index `from` or later writes data a user put
    /// there, by the measure of [`Partition::is_user_key`], or creates a
    /// namespace.
    ///
    /// Entries past the state machine's resume point exist only here until
    /// they are replayed: a crash drops what they applied to unflushed trees,
    /// so the trees alone understate what this store holds.
    ///
    /// # Errors
    ///
    /// The log cannot be read or an entry does not decode.
    pub fn writes_user_data_from(&self, from: u64) -> Result<bool, io::Error> {
        // Every entry taken is in the segments before they are read.
        self.sync.wait_idle();
        for entry in self.read_segments(from, u64::MAX)? {
            let openraft::entry::EntryPayload::Normal(request) = &entry.payload else {
                continue;
            };
            let writes = request
                .proposals
                .iter()
                .flat_map(|proposal| &proposal.mutations)
                .any(|mutation| match mutation {
                    Mutation::Put { partition, key, .. }
                    | Mutation::Merge { partition, key, .. } => {
                        Partition::from(*partition).is_user_key(key)
                    }
                    Mutation::TableRow { .. } => true,
                    // A namespace created here, written to or not, is a
                    // catalog of the store's own.
                    Mutation::Command(
                        coordinode_core::txn::proposal::MetadataCommand::CreateNamespace { .. },
                    ) => true,
                    // Removals, metadata and operation commands and index
                    // maintenance add nothing of the user's: an index entry
                    // follows a record the same unit or an earlier one wrote,
                    // and an operation record describes the unit's own data,
                    // as an effect context describes its rows.
                    // A namespace marker names where the data after it
                    // goes and writes nothing itself, as an acting
                    // principal names whom it is checked for.
                    Mutation::Delete { .. }
                    | Mutation::RemoveRange { .. }
                    | Mutation::Command(_)
                    | Mutation::Derive(_)
                    | Mutation::Operation(_)
                    | Mutation::Effects(_)
                    | Mutation::Namespace(_)
                    | Mutation::Actor(_) => false,
                });
            if writes {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether an entry of this log from index `from` on changes the
    /// membership to one naming `node_id` beside another node: the log of a
    /// member of a group whose membership was not applied yet.
    pub fn names_member_from(&self, from: u64, node_id: u64) -> Result<bool, io::Error> {
        use openraft::entry::RaftEntry as _;
        for entry in self.read_segments(from, u64::MAX)? {
            if entry
                .get_membership()
                .is_some_and(|m| names_beside_another(&m, node_id))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// Whether `membership` names `node_id` and at least one other node.
pub(crate) fn names_beside_another(
    membership: &openraft::Membership<u64, MemberNode>,
    node_id: u64,
) -> bool {
    membership.nodes().any(|(id, _)| *id == node_id) && membership.nodes().count() > 1
}

/// What the membership a member's state machine installed says about one
/// member: whether it seats that member (binds its node number to its own
/// identity), and which identity it binds each member number to. Computed
/// when a membership is installed (at open, on a membership entry, on a
/// snapshot), before the installation is published as applied, and replaced
/// whole, so a check reads both from one installed membership, in memory,
/// never the store or the group. A newer membership another member only
/// attests is not here.
#[derive(Debug)]
pub struct MembershipSeat {
    node_id: u64,
    identity: crate::member::MemberIdentity,
    // no-std: spin::RwLock; held only to read a decision or replace it whole.
    installed: parking_lot::RwLock<InstalledMembership>,
}

/// One installed membership as the seat holds it: nothing in it changes
/// apart from the rest.
#[derive(Debug, Default)]
pub struct InstalledMembership {
    seated: bool,
    /// The identity bound to each member number, by number.
    members: Vec<(u64, crate::member::MemberIdentity)>,
}

impl InstalledMembership {
    /// Whether it seats the member whose seat holds it.
    pub fn seated(&self) -> bool {
        self.seated
    }

    /// The member it binds `identity` to, if any.
    pub fn member_of(&self, identity: &crate::member::MemberIdentity) -> Option<u64> {
        self.members
            .iter()
            .find(|(_, bound)| bound == identity)
            .map(|&(id, _)| id)
    }

    /// Whether it binds member `id` to `identity`.
    pub fn binds(&self, id: u64, identity: &crate::member::MemberIdentity) -> bool {
        self.members
            .binary_search_by_key(&id, |&(member, _)| member)
            .is_ok_and(|at| &self.members[at].1 == identity)
    }
}

impl MembershipSeat {
    /// The seat of member `node_id` proving `identity`, unseated until a
    /// membership is installed.
    pub fn new(node_id: u64, identity: crate::member::MemberIdentity) -> Arc<Self> {
        Arc::new(Self {
            node_id,
            identity,
            installed: parking_lot::RwLock::new(InstalledMembership::default()),
        })
    }

    /// Recompute from the installed `membership`, both parts at once.
    pub(crate) fn update(&self, membership: &openraft::Membership<u64, MemberNode>) {
        // `nodes()` iterates a BTreeMap: the numbers come sorted, which the
        // lookup by number relies on.
        let members: Vec<_> = membership
            .nodes()
            .filter_map(|(&id, node)| node.identity.clone().map(|identity| (id, identity)))
            .collect();
        let seated = membership
            .get_node(&self.node_id)
            .is_some_and(|node| node.identity.as_ref() == Some(&self.identity));
        *self.installed.write() = InstalledMembership { seated, members };
    }

    /// Unseat, and bind no identity, while a membership is being installed.
    pub(crate) fn clear(&self) {
        *self.installed.write() = InstalledMembership::default();
    }

    /// `decide` on the installed membership, both parts as one installation
    /// left them. The read is held only while `decide` runs: it must not
    /// wait or do I/O.
    pub fn decide<R>(&self, decide: impl FnOnce(&InstalledMembership) -> R) -> R {
        decide(&self.installed.read())
    }

    /// Whether the installed membership seats this member.
    pub fn seated(&self) -> bool {
        self.installed.read().seated
    }
}

impl RaftLogReader<TypeConfig> for LogStore {
    async fn try_get_log_entries<RB: RangeBounds<u64> + Clone + Debug + OptionalSend>(
        &mut self,
        range: RB,
    ) -> Result<Vec<Entry>, io::Error> {
        let start = match range.start_bound() {
            std::ops::Bound::Included(&s) => s,
            std::ops::Bound::Excluded(&s) => s + 1,
            std::ops::Bound::Unbounded => 0,
        };
        let end_exclusive = match range.end_bound() {
            std::ops::Bound::Included(&e) => e + 1,
            std::ops::Bound::Excluded(&e) => {
                if e == 0 {
                    return Ok(Vec::new());
                }
                e
            }
            std::ops::Bound::Unbounded => u64::MAX,
        };

        if start >= end_exclusive {
            return Ok(Vec::new());
        }

        // The end of the log comes from the tail, which holds every entry
        // not yet written; below the tail every entry is in the segments.
        let (cached, tail_first) = {
            let tail = self.tail.lock();
            (tail.range(start, end_exclusive), tail.first())
        };
        let file_end = tail_first.map_or(end_exclusive, |first| first.min(end_exclusive));
        let mut entries = if start < file_end {
            // Off the runtime's threads, and with the log's writer let go
            // while the segments are read: a catch-up read of whole sealed
            // segments holds neither a worker nor the leader's appends.
            let store = self.another("raft log segment read");
            blocking(move || store.read_segments(start, file_end)).await?
        } else {
            Vec::new()
        };

        // Read after the segments: a purge records its point before it
        // removes any of them, so every entry a removed segment held lies
        // below this. When no purge happened yet this is 0 and nothing is
        // skipped, the Bootstrap entry at index 0 included.
        let min_valid_index = self.min_valid_index()?;
        // Segment granularity keeps entries below the purge point in a
        // segment that straddles it.
        entries.retain(|e| e.log_id.index >= min_valid_index);
        entries.extend(
            cached
                .iter()
                .filter(|e| e.log_id.index >= min_valid_index)
                .map(|e| Entry::clone(e)),
        );

        Ok(entries)
    }

    async fn read_vote(&mut self) -> Result<Option<Vote>, io::Error> {
        let store = self.another("raft vote read");
        let bytes = blocking(move || store.get(KEY_VOTE)).await?;
        bytes
            .map(|bytes| rmp_serde::from_slice(&bytes).map_err(|e| io::Error::other(e.to_string())))
            .transpose()
    }
}

/// Run `work`, which reads or writes the stores and may wait on the disk,
/// here on a worker that first hands its other tasks to the rest of the
/// runtime, for work that borrows its caller's state. A single-threaded
/// runtime has no other worker to hand them to, and runs it as it is.
fn in_place<T>(work: impl FnOnce() -> T) -> T {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}

/// Run `work`, which waits on the disk, on the runtime's blocking threads,
/// so no worker of the runtime waits with it.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, io::Error> + Send + 'static,
) -> Result<T, io::Error> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| io::Error::other(format!("raft storage work stopped: {e}")))?
}

impl RaftLogStorage<TypeConfig> for LogStore {
    type LogReader = LogStore;

    async fn get_log_state(&mut self) -> Result<LogState<TypeConfig>, io::Error> {
        // What openraft itself gave up, which can be past what is purged.
        let last_purged_log_id = self.purge.given_up_through();
        let last_log_id = *self
            .last_log_id
            .lock()
            .map_err(|_| io::Error::other("last_log_id mutex poisoned"))?;

        // NOTE: openraft stores the Bootstrap (initial membership) entry at index 0.
        // Returning last_purged_log_id = None when nothing was given up is correct:
        // openraft will scan from index 0 to recover membership via try_get_log_entries.
        // The purge filter in try_get_log_entries uses `oe.index < min_valid_index`
        // (with min_valid_index = 0 when no purge) so entry 0 is never incorrectly skipped.

        Ok(LogState {
            last_purged_log_id,
            last_log_id,
        })
    }

    async fn get_log_reader(&mut self) -> Self::LogReader {
        self.another("raft log reader")
    }

    async fn save_vote(&mut self, vote: &Vote) -> Result<(), io::Error> {
        // Both copies already hold it durably: no sync, no blocking thread.
        if self
            .saved_vote
            .lock()
            .map_err(|_| io::Error::other("saved vote mutex poisoned"))?
            .as_ref()
            == Some(vote)
        {
            return Ok(());
        }
        let (store, vote) = (self.another("raft vote write"), *vote);
        blocking(move || store.save_vote_now(&vote)).await
    }

    async fn save_committed(
        &mut self,
        committed: Option<openraft::type_config::alias::LogIdOf<TypeConfig>>,
    ) -> Result<(), io::Error> {
        // Recorded by the log's writer thread, as the next sync covers it
        // either way: the Raft core calls this on every commit and must not
        // wait on the journal it lands in.
        let record = match committed {
            Some(log_id) => LocalWrite::Put {
                partition: Partition::Raft,
                key: KEY_COMMITTED.to_vec(),
                value: rmp_serde::to_vec(&log_id).map_err(|e| io::Error::other(e.to_string()))?,
            },
            None => LocalWrite::Delete {
                partition: Partition::Raft,
                key: KEY_COMMITTED.to_vec(),
            },
        };
        self.sync.save_record(record);
        Ok(())
    }

    async fn read_committed(
        &mut self,
    ) -> Result<Option<openraft::type_config::alias::LogIdOf<TypeConfig>>, io::Error> {
        let store = self.another("raft committed read");
        blocking(move || store.read_committed_now()).await
    }

    async fn append<I>(
        &mut self,
        entries: I,
        callback: IOFlushed<TypeConfig>,
    ) -> Result<(), io::Error>
    where
        I: IntoIterator<Item = Entry> + OptionalSend,
        I::IntoIter: OptionalSend,
    {
        self.append_now(entries, callback)
    }

    async fn truncate_after(
        &mut self,
        last_log_id: Option<openraft::type_config::alias::LogIdOf<TypeConfig>>,
    ) -> Result<(), io::Error> {
        let store = self.another("raft log truncation");
        blocking(move || store.truncate_after_now(last_log_id)).await
    }

    async fn purge(
        &mut self,
        log_id: openraft::type_config::alias::LogIdOf<TypeConfig>,
    ) -> Result<(), io::Error> {
        let store = self.another("raft log purge");
        let held = *self
            .last_log_id
            .lock()
            .map_err(|_| io::Error::other("last_log_id mutex poisoned"))?
            >= Some(log_id);
        blocking(move || {
            if held {
                return store.purge.give_up(&store.engine, log_id, true);
            }
            // An append still queued would land after the purge, below where
            // the log then starts.
            store.sync.wait_idle();
            store.purge.give_up(&store.engine, log_id, false)?;
            // Every entry is given up: the log ends where it was purged, as
            // the next open finds it.
            *store
                .last_log_id
                .lock()
                .map_err(|_| io::Error::other("last_log_id mutex poisoned"))? = Some(log_id);
            if let Some(room) = &store.room {
                room.ends_at(Some(crate::log_room::position(&log_id)));
            }
            Ok(())
        })
        .await
    }
}

/// The work of the [`RaftLogStorage`] calls that waits on the disk, run on a
/// blocking thread.
impl LogStore {
    fn save_vote_now(&self, vote: &Vote) -> Result<(), io::Error> {
        let mut saved = self
            .saved_vote
            .lock()
            .map_err(|_| io::Error::other("saved vote mutex poisoned"))?;
        // Both copies already hold it durably.
        if saved.as_ref() == Some(vote) {
            return Ok(());
        }
        let bytes = rmp_serde::to_vec(vote).map_err(|e| io::Error::other(e.to_string()))?;
        // openraft answers the candidate once this returns; a vote lost in a
        // crash would let this node grant a second one in the same term. One
        // synced append to the member-local journal makes the tree's copy
        // durable, in place of a flush of the whole Raft tree; the second
        // copy outlives a damaged tree. A failure of either answers nothing,
        // and the next open settles on the greater copy.
        self.engine
            .commit_local(
                vec![LocalWrite::Put {
                    partition: Partition::Raft,
                    key: KEY_VOTE.to_vec(),
                    value: bytes,
                }],
                LocalSync::BeforeUse,
            )
            .map_err(|e| io::Error::other(format!("persist the vote: {e}")))?;
        refresh_promises(&self.engine, &self.incarnation)?;
        *saved = Some(*vote);
        Ok(())
    }

    fn read_committed_now(
        &self,
    ) -> Result<Option<openraft::type_config::alias::LogIdOf<TypeConfig>>, io::Error> {
        // A record still queued for the writer thread lands first, so the
        // committed index read is the one last saved.
        self.sync.wait_idle();
        match self.get(KEY_COMMITTED)? {
            Some(bytes) => {
                let log_id =
                    rmp_serde::from_slice(&bytes).map_err(|e| io::Error::other(e.to_string()))?;
                Ok(Some(log_id))
            }
            None => Ok(None),
        }
    }

    /// Hand `entries` to the log's writer thread; no file I/O here, so the
    /// Raft core calls it in place.
    fn append_now<I>(&self, entries: I, callback: IOFlushed<TypeConfig>) -> Result<(), io::Error>
    where
        I: IntoIterator<Item = Entry>,
    {
        // (proposal id, log index) of every proposal in this batch, told to
        // the waiting writers once the batch is written and durable.
        let mut appended: Vec<(coordinode_core::txn::proposal::ProposalId, u64)> = Vec::new();
        let entries: Vec<Arc<Entry>> = entries
            .into_iter()
            .map(|entry| {
                if let openraft::entry::EntryPayload::Normal(request) = &entry.payload {
                    appended.extend(request.proposals.iter().map(|p| (p.id, entry.log_id.index)));
                }
                Arc::new(entry)
            })
            .collect();
        let Some(last) = entries.last().map(|e| e.log_id) else {
            callback.io_completed(Ok(()));
            return Ok(());
        };
        // In the tail first, so a read sees the entries at once; the writer
        // thread writes and syncs them, and only then is openraft told (the
        // crash-safety boundary) and the writers answered. The Raft core does
        // no file I/O here and keeps replicating while the disk flushes.
        #[cfg(feature = "stage-timing")]
        if let Some(first) = entries.first() {
            coordinode_storage::stage_timing::trace::range(
                first.log_id.index,
                last.index,
                "submitted",
                0,
            );
        }
        self.tail.lock().push(&entries);
        *self
            .last_log_id
            .lock()
            .map_err(|_| io::Error::other("last_log_id mutex poisoned"))? = Some(last);
        // Before the writer can have written them.
        if let Some(room) = &self.room {
            for entry in &entries {
                room.taken(
                    crate::log_room::position(&entry.log_id),
                    crate::log_room::writes(entry),
                );
            }
        }
        // In this log now, each before every entry its leader appends later:
        // a bound that leadership stamps from here on need not stay below
        // them (see `PendingCommits::stamp_closed_below_sealing`).
        self.engine.pending_commits().mark_appended(
            entries
                .iter()
                .filter_map(|entry| match &entry.payload {
                    openraft::entry::EntryPayload::Normal(request) => Some((
                        request,
                        crate::closure::leadership(entry.log_id.committed_leader_id()),
                    )),
                    _ => None,
                })
                .flat_map(|(request, appended)| {
                    request.proposals.iter().map(move |p| (p.id, appended))
                }),
        );
        self.sync.submit(crate::log_sync::Append {
            callback,
            proposals: appended,
            entries,
        });
        Ok(())
    }

    fn truncate_after_now(
        &self,
        last_log_id: Option<openraft::type_config::alias::LogIdOf<TypeConfig>>,
    ) -> Result<(), io::Error> {
        let keep_exclusive = last_log_id.map_or(0, |id| id.index + 1);

        // No append may be answered after the entries it covered are gone.
        self.sync.wait_idle();

        // Cut the suffix in place: the kept entries are never rewritten, so a
        // crash midway cannot take any of them (openraft counts on a durable
        // prefix through every step of a truncation).
        self.oplog
            .lock()
            .map_err(|_| io::Error::other("oplog mutex poisoned"))?
            .truncate_from(keep_exclusive)
            .map_err(|e| io::Error::other(e.to_string()))?;
        self.tail.lock().truncate_from(keep_exclusive);
        self.sync.truncated(keep_exclusive);

        *self
            .last_log_id
            .lock()
            .map_err(|_| io::Error::other("last_log_id mutex poisoned"))? = last_log_id;
        if let Some(room) = &self.room {
            room.ends_at(last_log_id.as_ref().map(crate::log_room::position));
        }

        tracing::debug!(
            keep_through = last_log_id.map(|id| id.index),
            "raft log truncated after"
        );

        Ok(())
    }
}

/// The entries of `[start, end)` the segments of `oplog` hold, decoded. The
/// log's manager is held only to name what to read: its writer goes on
/// appending while the segments are read, through the engine's file system,
/// and decoded. A read the log was cut back under is planned again. Waits on
/// the disk.
fn read_log_segments(
    engine: &StorageEngine,
    oplog: &Mutex<OplogManager>,
    start: u64,
    end: u64,
) -> Result<Vec<Entry>, io::Error> {
    loop {
        let plan = oplog
            .lock()
            .map_err(|_| io::Error::other("oplog mutex poisoned"))?
            .plan_read(start, end)
            .map_err(|e| io::Error::other(e.to_string()))?;
        if let Some(read) = engine
            .read_journal(plan)
            .map_err(|e| io::Error::other(e.to_string()))?
        {
            return read.into_iter().map(LogStore::oplog_to_entry).collect();
        }
    }
}

// ── State Machine ───────────────────────────────────────────────────

/// Dedup entry for tracking applied proposals.
///
/// Stores the proposal size estimate and last-seen timestamp.
/// Used to detect duplicate proposals from Raft replay after leader change.
#[derive(Debug)]
struct DedupEntry {
    /// Approximate proposal size (for double-checking retried proposals).
    size: usize,
    /// When this proposal was last seen (for GC).
    seen: Instant,
    /// The refusal its first apply decided, encoded: a duplicate answers
    /// the same.
    refused: Option<Vec<u8>>,
    /// Why its first apply left it out: a duplicate answers the same.
    skipped: Option<coordinode_core::txn::proposal::UnitSkip>,
}

/// The version pairs a group recorded, oldest first. A handful over the life
/// of a group: one per version move.
pub type GroupPairs = Arc<[coordinode_core::version::RecordedPair]>;

/// The trees a snapshot holds past its own position, each with one past the
/// last entry it holds.
#[derive(Default)]
struct Positions {
    partitions: Vec<(coordinode_storage::engine::scope::TreeId, u64)>,
    /// The columnar tables, by namespace and tree id.
    tables: Vec<(coordinode_core::namespace::NamespaceId, String, u64)>,
}

impl Positions {
    fn of(received: &coordinode_storage::engine::store_transfer::ReceivedStore) -> Self {
        let partitions = received.positions().iter();
        let tables = received.table_positions().iter();
        Self {
            partitions: partitions.map(|(tree, at)| (*tree, at.next)).collect(),
            tables: tables
                .map(|(namespace, id, at)| (*namespace, id.clone(), at.next))
                .collect(),
        }
    }
}

/// Storage-backed Raft state machine.
///
/// Applies committed Raft entries (mutations) to the database via StorageEngine.
/// Tracks last-applied log id and membership in the Schema partition.
/// Includes proposal dedup tracking to handle Raft replay idempotently.
///
/// ## Applied Watermark
///
/// The state machine broadcasts the applied log index via a `watch` channel
/// after each entry is applied. Readers can subscribe to wait for a specific
/// index, enabling linearizable reads (follower waits until `Applied >= readTs`)
/// and snapshot trigger decisions.
pub struct CoordinodeStateMachine {
    engine: crate::engine_hold::EngineHold,
    /// Timestamp oracle advanced during Raft apply.
    ///
    /// Every entry is applied at its `commit_ts` as one batch (the engine
    /// stamps the seqno; see `StorageEngine::apply_proposal_at`), and the
    /// oracle is advanced to that `commit_ts` afterwards. This ensures:
    /// - Raft replay produces identical seqnos as original application
    /// - snapshot_at(commit_ts) sees the whole entry, snapshot_at(commit_ts - 1) none of it
    /// - a follower promoted to leader never allocates a timestamp it already applied
    oracle: Option<Arc<coordinode_core::txn::timestamp::TimestampOracle>>,
    /// Last applied log id, cached in memory for fast access; shared with
    /// the node, which reads it once the applies have stopped.
    last_applied: AppliedLogId,
    /// Last applied membership, cached in memory.
    last_membership: Mutex<StoredMembership>,
    /// Whether that membership seats this member, kept with it.
    seat: Option<Arc<MembershipSeat>>,
    /// Dedup map: proposal_id → (size, last_seen). Entries older than
    /// `DEDUP_MAX_AGE_SECS` are GC'd periodically. Serial access only
    /// (openraft calls `apply` serially).
    dedup: Mutex<HashMap<u64, DedupEntry>>,
    /// Last time the dedup map was GC'd.
    last_dedup_gc: Mutex<Instant>,
    /// Applied watermark: broadcasts the latest applied log index.
    /// Subscribers can wait for a specific index to be applied.
    applied_tx: tokio::sync::watch::Sender<u64>,
    /// Receiver side kept to prevent channel closure.
    applied_rx: tokio::sync::watch::Receiver<u64>,
    /// Every version pair the group recorded in its applied state, oldest
    /// first, republished whenever an applied entry or an installed snapshot
    /// moves it.
    group_pair_tx: tokio::sync::watch::Sender<GroupPairs>,
    /// The deployment's identity as the applied state records it, `None`
    /// before the founding leader's record applies here.
    deployment_tx: tokio::sync::watch::Sender<Option<coordinode_core::group::DeploymentId>>,
    /// The highest commit timestamp applied here: what a member that stops
    /// receiving entries serves its reads as of.
    applied_commit_ts: Arc<core::sync::atomic::AtomicU64>,
    /// Count of snapshots this state machine gave openraft. Observability for
    /// the snapshot trigger: before each one every tree's memtables were
    /// flushed, so redundant ones are worth monitoring.
    snapshot_builds: Arc<core::sync::atomic::AtomicU64>,
    /// What the next snapshot builder gives openraft.
    saved: SavedState,
    /// What each partition tree held when the state machine opened. Entries
    /// below [`Self::skip_until`] are re-delivered from the lowest covered
    /// prefix, and a tree that already holds a proposal is left alone; past
    /// that point nothing needs checking and this is dropped.
    replay_skip: Option<RaftCoverage>,
    skip_until: u64,
    /// The coverage base last written to every tree: all entries below it.
    folded: u64,
    /// Run with an entry's index once its proposals applied and before its
    /// closure record: what a capture taken between them holds.
    #[cfg(test)]
    after_proposals: Option<Box<dyn FnMut(u64) + Send + Sync>>,
    /// Run as each attempt to install a snapshot starts, its room already
    /// found: what takes the room meanwhile.
    #[cfg(test)]
    before_install: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Test builds only: where an entry's apply stops once its proposals
    /// landed.
    #[cfg(feature = "test-faults")]
    apply_pause: ApplyPause,
    /// Where the applies stand, held while applying; registered with the
    /// engine as its Raft apply fence.
    gate: Arc<RaftApplyGate>,
    /// Snapshot work holding the engine off the async runtime, which a
    /// shutdown waits out.
    engine_work: EngineWork,
    /// The last index the log has written to its segments. An entry is
    /// applied only once it is there, so whatever reads the segments (change
    /// streams, a partition rebuild) holds every applied entry: a commit can
    /// reach this member before its own log writer has written the entry.
    log_written: Option<tokio::sync::watch::Receiver<Option<u64>>>,
    /// Ends a wait for room when the node running this shuts down.
    closing: Option<crate::cluster::network::Closing>,
    /// This state machine's own share of `engine_work`: it holds the engine
    /// for as long as openraft keeps it. Declared last, so it is dropped after
    /// every field holding the engine: a shutdown waiting on it would
    /// otherwise return while `engine` still held the directory.
    _hold: EngineWorkGuard,
}

/// Everything that holds the engine on openraft's behalf: the log store and
/// each reader of it, the state machine, and the work the state machine runs
/// outside openraft's tasks (a snapshot capture on a blocking thread, a
/// snapshot build).
///
/// Shutting openraft down stops its core, but not everything it spawned: a
/// replication task waiting on a peer keeps its log reader until that call
/// returns, a blocking thread runs to its end, and a build task can outlive
/// the core. Until they finish they hold the engine, so the directory stays
/// locked and a restart in the same process cannot open it. The node waits
/// for this to go idle after the consensus stops.
#[derive(Clone, Default)]
pub struct EngineWork(Arc<EngineWorkInner>);

#[derive(Default)]
struct EngineWorkInner {
    running: core::sync::atomic::AtomicUsize,
    idle: tokio::sync::Notify,
}

/// One piece of [`EngineWork`] under way; finishes on drop.
pub struct EngineWorkGuard(Arc<EngineWorkInner>);

impl EngineWork {
    pub(crate) fn start(&self) -> EngineWorkGuard {
        self.0
            .running
            .fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        EngineWorkGuard(Arc::clone(&self.0))
    }

    /// Wait until no work holds the engine, for at most `timeout`. `false`
    /// when some was still running at the deadline.
    pub async fn wait_idle(&self, timeout: std::time::Duration) -> bool {
        tokio::time::timeout(timeout, self.idle()).await.is_ok()
    }

    /// Wait until no work holds the engine.
    pub async fn idle(&self) {
        loop {
            let notified = self.0.idle.notified();
            if self.0.running.load(core::sync::atomic::Ordering::SeqCst) == 0 {
                return;
            }
            notified.await;
        }
    }
}

/// Test builds only: stops the apply of one entry, once the proposals it may
/// carry have landed in the trees and before it counts as applied, until the
/// test releases it.
#[cfg(feature = "test-faults")]
#[derive(Clone, Default)]
pub struct ApplyPause(Arc<Mutex<Option<PausedEntry>>>);

/// The entry an [`ApplyPause`] stops at.
#[cfg(feature = "test-faults")]
enum PausedAt {
    /// The first at or after this index that carries proposals.
    Proposals(u64),
    /// The one that opens the term of a new leader.
    TermOpening,
}

/// The stop the next state machine this process opens begins with. A node
/// applies while it is being opened, before a test has a handle to stop it by.
#[cfg(feature = "test-faults")]
static NEXT_OPENED: Mutex<Option<PausedEntry>> = Mutex::new(None);

#[cfg(feature = "test-faults")]
struct PausedEntry {
    at: PausedAt,
    reached: tokio::sync::oneshot::Sender<()>,
    release: tokio::sync::oneshot::Receiver<()>,
}

#[cfg(feature = "test-faults")]
impl ApplyPause {
    /// Have the node this process opens next stop before the entry that opens
    /// its term counts as applied: it leads by a committed vote, and its
    /// applied state is one entry behind its log. The channels are those of
    /// [`Self::at`].
    pub fn at_term_of_next_opened() -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        Self::arm(&NEXT_OPENED, PausedAt::TermOpening)
    }

    /// That of a state machine being opened.
    fn of_opened() -> Self {
        let armed = NEXT_OPENED.lock().ok().and_then(|mut next| next.take());
        Self(Arc::new(Mutex::new(armed)))
    }

    /// Stop the apply of the first entry at or after `index` that carries
    /// proposals: a change of the members or the start of a leadership may
    /// take `index` itself. The first receiver fires once the apply stopped
    /// there; dropping or sending on the returned sender lets it go on.
    pub fn at(
        &self,
        index: u64,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        Self::arm(&self.0, PausedAt::Proposals(index))
    }

    fn arm(
        slot: &Mutex<Option<PausedEntry>>,
        at: PausedAt,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let (reached, reached_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release) = tokio::sync::oneshot::channel();
        if let Ok(mut slot) = slot.lock() {
            *slot = Some(PausedEntry {
                at,
                reached,
                release,
            });
        }
        (reached_rx, release_tx)
    }

    /// Stops at the entry at `index`, which carries proposals.
    async fn stop_at(&self, index: u64) {
        self.stop_if(|at| matches!(at, PausedAt::Proposals(from) if *from <= index))
            .await;
    }

    /// Stops at an entry that opens a term.
    async fn stop_at_term_opening(&self) {
        self.stop_if(|at| matches!(at, PausedAt::TermOpening)).await;
    }

    async fn stop_if(&self, is_there: impl Fn(&PausedAt) -> bool) {
        let paused = self
            .0
            .lock()
            .ok()
            .and_then(|mut slot| slot.take_if(|paused| is_there(&paused.at)));
        if let Some(paused) = paused {
            // A test that stopped waiting still releases on drop.
            let _ = paused.reached.send(());
            let _ = paused.release.await;
        }
    }
}

impl EngineWorkGuard {
    /// A second guard on the same work, for a clone of whatever holds this one.
    fn another(&self) -> Self {
        self.0
            .running
            .fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        Self(Arc::clone(&self.0))
    }

    fn work(&self) -> EngineWork {
        EngineWork(Arc::clone(&self.0))
    }
}

impl Drop for EngineWorkGuard {
    fn drop(&mut self) {
        if self
            .0
            .running
            .fetch_sub(1, core::sync::atomic::Ordering::SeqCst)
            == 1
        {
            self.0.idle.notify_waiters();
        }
    }
}

/// This node's Raft apply position, locked by the state machine while it
/// applies entries that are ready, so a partition can be copied or replaced
/// at an exact log position with the applies paused.
pub struct RaftApplyGate {
    state: tokio::sync::Mutex<GateState>,
}

struct GateState {
    applies: RaftApplyState,
    /// The last applied entry, whose log id a coverage base carries.
    last: Option<openraft::type_config::alias::LogIdOf<TypeConfig>>,
    /// A snapshot install began and is not over. The gate is let go while it
    /// waits for room, and the trees then stand at no one position.
    installing: bool,
}

/// `input`, with the apply gate in `held` let go while it is not ready: an
/// input waiting between whole entries (a log read, a later chunk) must not
/// hold up a partition copied or replaced meanwhile. A ready input keeps the
/// guard it has.
async fn release_gate_while_pending<F: Future>(
    input: F,
    held: &mut Option<tokio::sync::MutexGuard<'_, GateState>>,
) -> F::Output {
    let mut input = core::pin::pin!(input);
    core::future::poll_fn(|cx| {
        let polled = input.as_mut().poll(cx);
        if polled.is_pending() {
            *held = None;
        }
        polled
    })
    .await
}

impl RaftApplyFence for RaftApplyGate {
    fn with_applies_paused(
        &self,
        work: &mut dyn FnMut(&mut RaftApplyState, &[u8]) -> StorageResult<()>,
    ) -> StorageResult<()> {
        let mut state = self.state.blocking_lock();
        if state.installing {
            return Err(StorageError::CutNotReady {
                reason: "a snapshot install is not finished on this member".to_owned(),
            });
        }
        let payload = match &state.last {
            Some(id) => {
                rmp_serde::to_vec(id).map_err(|e| StorageError::Serialization(e.to_string()))?
            }
            None => Vec::new(),
        };
        work(&mut state.applies, &payload)
    }
}

/// How long a snapshot build sleeps before it persists the store, so a test
/// can shut a node down while one is under way.
#[cfg(test)]
pub(crate) static BUILD_DELAY_MS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

/// Holds snapshot builds where the entry they cover is fixed and nothing is
/// persisted yet, so a test can act while one is under way.
#[cfg(test)]
pub(crate) struct BuildGate {
    /// Whether builds are held, and how many reached the gate.
    state: std::sync::Mutex<(bool, u64)>,
    moved: std::sync::Condvar,
}

#[cfg(test)]
pub(crate) static BUILD_GATE: BuildGate = BuildGate {
    state: std::sync::Mutex::new((false, 0)),
    moved: std::sync::Condvar::new(),
};

#[cfg(test)]
#[allow(clippy::expect_used)]
impl BuildGate {
    /// Hold the builds that reach the gate until the result is dropped. A
    /// test that ends early drops it too, and its runtime waits for no build.
    pub(crate) fn hold(&'static self) -> HeldBuilds {
        self.state.lock().expect("gate").0 = true;
        HeldBuilds(self)
    }

    /// Builds that reached the gate, held there or not.
    pub(crate) fn reached(&self) -> u64 {
        self.state.lock().expect("gate").1
    }

    /// A build reaches the gate, and waits while builds are held.
    pub(crate) fn pass(&self) {
        let mut state = self.state.lock().expect("gate");
        state.1 += 1;
        drop(self.moved.wait_while(state, |(held, _)| *held));
    }
}

/// Holds a flush put off for lack of room before whoever asked for it hears,
/// so a test can act in between.
#[cfg(test)]
pub(crate) static PUT_OFF_GATE: BuildGate = BuildGate {
    state: std::sync::Mutex::new((false, 0)),
    moved: std::sync::Condvar::new(),
};

/// Holds the receive of a leader's snapshot before each tree it rebuilds, as
/// a slow disk would.
#[cfg(test)]
pub(crate) static RECEIVE_GATE: BuildGate = BuildGate {
    state: std::sync::Mutex::new((false, 0)),
    moved: std::sync::Condvar::new(),
};

/// Whether every flush for a log compaction fails as on a broken disk.
#[cfg(test)]
pub(crate) static PERSIST_FAILS: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// How the last flush for a log compaction ended, `None` before any.
#[cfg(test)]
pub(crate) static LAST_PERSISTED: parking_lot::Mutex<Option<String>> =
    parking_lot::Mutex::new(None);

/// Snapshot builds held at a [`BuildGate`]; dropped, it lets them go.
#[cfg(test)]
pub(crate) struct HeldBuilds(&'static BuildGate);

#[cfg(test)]
impl Drop for HeldBuilds {
    fn drop(&mut self) {
        if let Ok(mut state) = self.0.state.lock() {
            state.0 = false;
        }
        self.0.moved.notify_all();
    }
}

/// `membership` as [`KEY_SM_MEMBERSHIP`] holds it, or an
/// [`SnapshotMembership`] as [`KEY_SM_INSTALLED`] does.
fn encode_membership(membership: &impl Serialize) -> Result<Vec<u8>, io::Error> {
    rmp_serde::to_vec(membership).map_err(|e| io::Error::other(format!("encode membership: {e}")))
}

/// What [`KEY_SM_INSTALLED`] records. The deployment's records are the first
/// trees an install replaces, and the member stands at the snapshot only once
/// the last one is: until then a restart finds the membership before it.
#[derive(Debug, Serialize, Deserialize)]
struct SnapshotMembership {
    /// The snapshot holds the entries below this index.
    next: u64,
    /// The snapshot's membership.
    installed: StoredMembership,
    /// The membership applied before the install began.
    before: StoredMembership,
}

impl SnapshotMembership {
    /// Whether a member whose every tree holds the log through `applied` has
    /// the snapshot whole.
    fn reached_by(&self, applied: Option<LogId>) -> bool {
        applied.map_or(0, |id| id.index + 1) >= self.next
    }
}

/// The membership the store stands at with every tree holding the log through
/// `applied`, `None` when it never held one. A record that cannot be read or
/// decoded is an error: taken as absent, the member would forget its group.
fn stored_membership(
    engine: &StorageEngine,
    applied: Option<LogId>,
) -> Result<Option<StoredMembership>, io::Error> {
    // An install removes it, so it is of an entry applied since the last one.
    if let Some(stored) = load_stored(engine, Partition::Deployment, KEY_SM_MEMBERSHIP)? {
        return Ok(Some(stored));
    }
    let recorded: Option<SnapshotMembership> =
        load_stored(engine, Partition::Deployment, KEY_SM_INSTALLED)?;
    Ok(recorded.map(|install| {
        if install.reached_by(applied) {
            install.installed
        } else {
            install.before
        }
    }))
}

/// The voters of the membership the store stands at, and of a snapshot whose
/// install did not finish: the deployment's records are already of that
/// group, whose voters hold what this member lacks.
fn known_voters(engine: &StorageEngine) -> Result<std::collections::BTreeSet<u64>, io::Error> {
    let recorded: Option<SnapshotMembership> =
        load_stored(engine, Partition::Deployment, KEY_SM_INSTALLED)?;
    // Only beside a snapshot's record does the position decide anything.
    let applied = match recorded {
        Some(_) => applied_point(engine)?,
        None => None,
    };
    let unfinished = recorded.filter(|install| !install.reached_by(applied));
    Ok(stored_membership(engine, applied)?
        .iter()
        .chain(unfinished.as_ref().map(|install| &install.installed))
        .flat_map(|stored| stored.membership().voter_ids())
        .collect())
}

/// The consensus state stored at `key` in `partition`, `None` when nothing
/// is. A read or decode failure is an error, never an absent value: the
/// state it holds (a purge point, the applied membership) cannot be guessed.
fn load_stored<T: serde::de::DeserializeOwned>(
    engine: &StorageEngine,
    partition: Partition,
    key: &[u8],
) -> Result<Option<T>, io::Error> {
    let what = String::from_utf8_lossy(key);
    let Some(bytes) = engine
        .get(partition, key)
        .map_err(|e| io::Error::other(format!("read {what}: {e}")))?
    else {
        return Ok(None);
    };
    rmp_serde::from_slice(&bytes)
        .map(Some)
        .map_err(|e| io::Error::other(format!("decode {what}: {e}")))
}

/// How many applied entries accumulate as coverage markers before the state
/// machine folds them into every tree's base. The crate's own tests fold
/// often, so their short workloads cross fold boundaries.
#[cfg(not(test))]
const RAFT_FOLD_EVERY: u64 = 4096;
#[cfg(test)]
const RAFT_FOLD_EVERY: u64 = 5;

/// The last log id a state machine applied, shared with the node running it.
pub type AppliedLogId = Arc<Mutex<Option<openraft::type_config::alias::LogIdOf<TypeConfig>>>>;

impl CoordinodeStateMachine {
    /// The last log id this state machine applied, as it stands whenever it
    /// is read: what the node folds into the trees' bases once the applies
    /// have stopped.
    #[must_use]
    pub fn applied(&self) -> AppliedLogId {
        Arc::clone(&self.last_applied)
    }

    /// Test builds only: where this state machine's applies stop.
    #[cfg(feature = "test-faults")]
    #[must_use]
    pub fn apply_pause(&self) -> ApplyPause {
        self.apply_pause.clone()
    }

    /// Open the state machine over `engine`; see [`Self::with_oracle`] for
    /// the errors.
    pub fn new(engine: Arc<StorageEngine>) -> Result<Self, io::Error> {
        Self::with_oracle(engine, None)
    }

    /// Create with a timestamp oracle for seqno advancement.
    ///
    /// When oracle is set, `apply_proposal()` calls `oracle.advance_to(commit_ts)`
    /// after applying the entry at `commit_ts`, so later allocations are newer.
    ///
    /// The applied position is read from the partition trees' Raft coverage
    /// records, not from a key of its own: each tree flushes on its own
    /// schedule, so the position every tree holds is the lowest of their
    /// bases, and openraft re-delivers from there; a namespace closed for
    /// being idle does not hold it below the purge point.
    ///
    /// # Errors
    ///
    /// A store that applied Raft entries under a release without coverage
    /// records is refused: nothing in it proves which entries each tree
    /// holds. So is one with a tree that may lack entries the log was purged
    /// of. A failed coverage read, an unreadable applied membership or the
    /// first record's flush also fails the open.
    pub fn with_oracle(
        engine: Arc<StorageEngine>,
        oracle: Option<Arc<coordinode_core::txn::timestamp::TimestampOracle>>,
    ) -> Result<Self, io::Error> {
        let coverage = engine
            .raft_coverage()
            .map_err(|e| io::Error::other(format!("read raft coverage: {e}")))?;
        let purged = load_stored(&engine, Partition::Raft, KEY_PURGED)?;
        let resumed = resume_after(&engine, &coverage, purged)?;
        let (last_applied, replay_skip) = match coverage.resume_point() {
            Some(_) => {
                engine
                    .bind_unfolded_trees(&coverage)
                    .map_err(|e| io::Error::other(format!("bind the unfolded trees: {e}")))?;
                (resumed, Some(coverage))
            }
            None if Self::load_log_id(&engine, KEY_SM_APPLIED)?.is_some() => {
                return Err(io::Error::other(
                    "this store applied Raft entries without an apply-coverage record, so \
                     nothing proves which of them each partition holds; it was written by an \
                     earlier release, which this one does not open",
                ));
            }
            None => {
                engine
                    .reset_raft_coverage(0, &[])
                    .map_err(|e| io::Error::other(format!("establish raft coverage: {e}")))?;
                (None, None)
            }
        };
        // The closed bound the trees hold; the entries replayed above the
        // resume point raise it again as they apply.
        engine
            .reload_closure_frontier()
            .map_err(|e| io::Error::other(format!("read the closed bound: {e}")))?;
        if let (Some(oracle), Some(at)) = (&oracle, engine.closure_frontier().checked_sub(1)) {
            oracle.advance_to(coordinode_core::txn::timestamp::Timestamp::from_raw(at));
        }
        let next = last_applied.map_or(0, |id| id.index + 1);
        // A tree that durably holds more than the others (installed from a
        // peer further along, or alone in what it flushed last) is left alone
        // until the applies pass it, as before the restart: a fold short of
        // its base would lower it, and a later restart would apply the
        // entries between a second time. Nor is it replaced with less than it
        // holds: the entries it is skipped for would be lost.
        let mut applies = RaftApplyState::new(next);
        if let Some(held) = &replay_skip {
            for tree in held.trees() {
                let through = held.held_through(tree);
                if through > next {
                    applies.note_held(tree, held.base_of(tree).unwrap_or(0), through);
                }
            }
        }
        // A tree replaced just before a crash may still refuse that bound.
        engine
            .serve_reopened_trees(next)
            .map_err(|e| io::Error::other(format!("serve the replaced trees: {e}")))?;
        // A snapshot a crash left half received installs nowhere.
        crate::snapshot::clear_snapshot_dir(&engine)
            .map_err(|e| io::Error::other(format!("clear the snapshot directory: {e}")))?;
        // The trees may still hold markers below their bases; the first fold
        // removes markers from index 0.
        let folded = 0;
        let skip_until = replay_skip.as_ref().map_or(0, RaftCoverage::skip_until);
        let last_membership = stored_membership(&engine, last_applied)?.unwrap_or_default();

        // Initialize applied watermark from the resume point.
        let initial_index = last_applied.map(|id| id.index).unwrap_or(0);
        let (applied_tx, applied_rx) = tokio::sync::watch::channel(initial_index);

        let gate = Arc::new(RaftApplyGate {
            state: tokio::sync::Mutex::new(GateState {
                applies,
                last: last_applied,
                installing: false,
            }),
        });
        engine.register_raft_fence(Arc::clone(&gate) as Arc<dyn RaftApplyFence>);
        let engine_work = EngineWork::default();
        let group_pairs = coordinode_storage::engine::metadata::group_pair_records(&engine)
            .map_err(|e| io::Error::other(format!("read the group's version pairs: {e}")))?;
        let (group_pair_tx, _) = tokio::sync::watch::channel(Arc::from(group_pairs));
        let deployment = coordinode_storage::engine::metadata::recorded_deployment(&engine)
            .map_err(|e| io::Error::other(format!("read the deployment record: {e}")))?;
        let (deployment_tx, _) = tokio::sync::watch::channel(deployment);
        // Until an entry applies, what the store holds is as of the clock it
        // reopened at.
        let reopened_at = engine.oracle().map_or(0, |o| o.current().as_raw());
        // A member can lead again in the term it applied last, with nothing
        // more to apply first.
        if let Some(applied) = &last_applied {
            engine.note_leadership(crate::closure::leadership(applied.committed_leader_id()));
        }

        Ok(Self {
            engine: crate::engine_hold::EngineHold::new(engine, "state machine"),
            oracle,
            last_applied: Arc::new(Mutex::new(last_applied)),
            last_membership: Mutex::new(last_membership),
            dedup: Mutex::new(HashMap::new()),
            last_dedup_gc: Mutex::new(Instant::now()),
            applied_tx,
            applied_rx,
            group_pair_tx,
            deployment_tx,
            applied_commit_ts: Arc::new(core::sync::atomic::AtomicU64::new(reopened_at)),
            snapshot_builds: Arc::new(core::sync::atomic::AtomicU64::new(0)),
            saved: SavedState::default(),
            replay_skip,
            skip_until,
            folded,
            #[cfg(test)]
            after_proposals: None,
            #[cfg(test)]
            before_install: None,
            #[cfg(feature = "test-faults")]
            apply_pause: ApplyPause::of_opened(),
            gate,
            _hold: engine_work.start(),
            engine_work,
            log_written: None,
            closing: None,
            seat: None,
        })
    }

    /// Hold `stored`, which the store has recorded, as the applied
    /// membership: in memory, then the seat set from it, before the caller
    /// publishes the installation as applied. While it was recorded the
    /// previous seat stood (a member in both memberships is never refused in
    /// between).
    fn hold_membership(&self, stored: StoredMembership) -> Result<(), io::Error> {
        let mut last = self.last_membership.lock().map_err(|e| {
            self.unseat();
            io::Error::other(format!("mutex poisoned: {e}"))
        })?;
        *last = stored;
        if let Some(seat) = &self.seat {
            seat.update(last.membership());
        }
        Ok(())
    }

    /// Leave this member no seat: a failed installation of a membership
    /// grants neither the one it would have nor the one the previous
    /// membership did.
    fn unseat(&self) {
        if let Some(seat) = &self.seat {
            seat.clear();
        }
    }

    /// Keep `seat` set from the membership this state machine installs: now,
    /// from the one it reopened with, and on every membership entry it
    /// applies or snapshot it installs, before that installation is published
    /// as applied.
    pub fn with_seat(mut self, seat: Arc<MembershipSeat>) -> Self {
        if let Ok(stored) = self.last_membership.lock() {
            seat.update(stored.membership());
        }
        self.seat = Some(seat);
        self
    }

    /// Apply an entry only once `log` holds it in its segments.
    pub fn with_log(mut self, log: &RaftLogHandle) -> Self {
        self.log_written = log.written();
        self
    }

    /// Count this state machine and its snapshot work in `work`, the log
    /// store's (see [`LogStore::engine_work`]), so a node waits on one handle
    /// for everything openraft holds the engine through.
    pub fn with_engine_work(mut self, work: EngineWork) -> Self {
        self._hold = work.start();
        self.engine_work = work;
        self
    }

    /// Give up waiting for room to install a snapshot once `closing` says the
    /// node shuts down.
    pub(crate) fn with_closing(mut self, closing: crate::cluster::network::Closing) -> Self {
        self.closing = Some(closing);
        self
    }

    /// Wait until the log has written what it took under a reservation. The
    /// install about to begin grows the files of the same endpoint, and taking
    /// the room of such a write would stop the log, and the member with it.
    /// Entries only reserved are not waited for: the log takes none while a
    /// snapshot is installed. Durability is not waited for either: a write in
    /// its segment needs no more room.
    ///
    /// # Errors
    ///
    /// The log stopped, or the node shuts down.
    async fn log_written_out(&mut self, wait: &crate::snapshot::InstallWait) -> io::Result<()> {
        let room = self.engine.arc().space().log_room();
        let Some(through) = room.and_then(|room| room.unwritten_through()) else {
            return Ok(());
        };
        let Some(written) = &mut self.log_written else {
            return Ok(());
        };
        let reached = async {
            let seen = written.wait_for(|w| w.is_some_and(|w| w >= through)).await;
            seen.map(|w| *w)
        };
        tokio::select! {
            // A log that failed or closed releases its waiters with the
            // highest index, though it wrote nothing.
            seen = reached => match seen {
                Ok(Some(w)) if w != u64::MAX => Ok(()),
                _ => Err(io::Error::other("the log stopped with entries it had not written")),
            },
            () = wait.closed() => Err(crate::cluster::network::shutting_down()),
        }
    }

    /// Install `snapshot`, standing below log position `next`, off the async
    /// runtime, once: it is handed back beside the outcome, which is the
    /// trees it holds past `next`, or the error with the room the attempt
    /// lacked when that is what stopped it. A snapshot without data carries
    /// metadata only and leaves the data as it is. `membership`, the
    /// snapshot's own, is durable once this succeeds, as `next` is.
    ///
    /// # Errors
    ///
    /// The install's task itself did not finish.
    async fn try_install(
        &self,
        snapshot: SnapshotData,
        last_log_index: Option<u64>,
        next: u64,
        payload: Vec<u8>,
        membership: &StoredMembership,
    ) -> io::Result<(SnapshotData, Result<Positions, (io::Error, Option<Lack>)>)> {
        let engine = self.engine.share("snapshot install");
        let work = self.engine_work.start();
        // Where the applies stand: the caller holds them.
        let stood = self
            .last_applied
            .lock()
            .map_err(|e| io::Error::other(format!("mutex poisoned: {e}")))?
            .map(|last| {
                rmp_serde::to_vec(&last)
                    .map(|payload| RaftPosition {
                        next: last.index + 1,
                        payload,
                    })
                    .map_err(|e| io::Error::other(e.to_string()))
            })
            .transpose()?;
        let membership = match &snapshot {
            SnapshotData::Received(_) => encode_membership(&SnapshotMembership {
                next,
                installed: membership.clone(),
                before: self
                    .last_membership
                    .lock()
                    .map_err(|e| io::Error::other(format!("mutex poisoned: {e}")))?
                    .clone(),
            }),
            _ => encode_membership(membership),
        }?;
        #[cfg(test)]
        let before_install = self.before_install.clone();
        tokio::task::spawn_blocking(move || {
            // Locals drop in reverse: the engine before the guard.
            let _work = work;
            let engine = engine;
            #[cfg(test)]
            if let Some(hook) = before_install {
                hook();
            }
            tracing::info!(last_log_index, "installing snapshot");
            // On the thread that installs: it writes the trees and removes
            // what a failure leaves of them.
            let probe = engine.footprints().probe_lack();
            let installed = match &snapshot {
                SnapshotData::Received(received) => crate::snapshot::install_received_unpublished(
                    &engine,
                    received,
                    next,
                    &payload,
                    stood.as_ref(),
                    &membership,
                )
                .map(|()| Positions::of(received)),
                // Recorded first: the flush that makes the position durable
                // covers it.
                SnapshotData::Empty => engine
                    .record_applied(AppliedRecord::Membership(&membership))
                    .and_then(|()| engine.reset_raft_coverage(next, &payload))
                    .map(|()| Positions::default())
                    .map_err(|e| {
                        io::Error::other(format!("rebind raft coverage to snapshot: {e}"))
                    }),
                // openraft installs what a leader sent or this node kept; a
                // pinned store is what this node sends.
                SnapshotData::Pinned { .. } => Err(io::Error::other(
                    "a snapshot pinned for sending cannot be installed over its own store",
                )),
                SnapshotData::Withheld { reason } => Err(io::Error::other(format!(
                    "a snapshot without its data cannot be installed: {reason}"
                ))),
            };
            let installed = installed.map_err(|e| {
                let lack = (e.kind() == io::ErrorKind::StorageFull).then(|| probe.found());
                if matches!(lack, Some(Lack::Disk)) {
                    // Writes stop at once if it is as full as it looked.
                    engine.space().refresh();
                }
                (e, lack)
            });
            (snapshot, installed)
        })
        .await
        .map_err(|e| io::Error::other(format!("snapshot install task: {e}")))
    }

    /// Handle to the snapshot-build counter (increments on every full
    /// snapshot serialization). Cluster orchestration exposes it for
    /// metrics and tests.
    pub fn snapshot_builds_handle(&self) -> Arc<core::sync::atomic::AtomicU64> {
        Arc::clone(&self.snapshot_builds)
    }

    /// Where this state machine's snapshot builder finds what is on disk.
    pub(crate) fn saved_state(&self) -> SavedState {
        self.saved.clone()
    }

    /// What is applied now, for [`AppliedState::persist`] to put on disk
    /// outside the state machine's own work: its last entry, the membership
    /// that goes with it, and the coverage fold that says so in every tree.
    pub(crate) async fn applied_state_to_save(&mut self) -> AppliedState {
        // Mutex poisoning can only happen if another thread panicked
        // while holding the lock. In that case, the entire node is
        // in an unrecoverable state. Panicking here is acceptable.
        #[allow(clippy::unwrap_used)]
        let last_log_id = *self.last_applied.lock().unwrap();
        #[allow(clippy::unwrap_used)]
        let last_membership = self.last_membership.lock().unwrap().clone();

        // Every tree holds the applied entries now, and persisting flushes
        // them together with this fold before openraft may purge the log
        // below it. A store reopened afterwards therefore resumes at or
        // past it, so the purged entries are never needed again.
        let folded = match last_log_id {
            Some(log_id) if log_id.index + 1 > self.folded => {
                let next = log_id.index + 1;
                let gate = self.gate.state.lock().await;
                let fold = rmp_serde::to_vec(&log_id).map(|payload| {
                    self.engine
                        .fold_raft_coverage(self.folded, next, &payload, |part| {
                            gate.applies.floor(part) >= next
                        });
                });
                drop(gate);
                fold.map(|()| self.folded = next)
                    .map_err(|e| format!("encode the snapshot's coverage base: {e}"))
            }
            _ => Ok(()),
        };
        AppliedState {
            state: SnapshotMeta {
                last_log_id,
                last_membership,
            },
            folded,
            engine: self.engine.share("log compaction"),
            work: self.engine_work.start(),
        }
    }

    /// Handle to the snapshot work holding the engine, which a node's
    /// shutdown waits out.
    pub fn engine_work_handle(&self) -> EngineWork {
        self.engine_work.clone()
    }

    /// Subscribe to the applied watermark.
    ///
    /// Returns a `watch::Receiver<u64>` that yields the latest applied
    /// log index whenever a new entry is applied. Use `changed().await`
    /// to wait for updates, or `borrow()` to read the current value.
    ///
    /// Used by:
    /// - Causal reads: wake when the log is applied through a position of
    ///   this history (a log index, never compared with a commit timestamp)
    /// - Snapshot decisions: check entries since last snapshot
    /// - Health monitoring: detect how far behind this node is
    pub fn subscribe_applied(&self) -> tokio::sync::watch::Receiver<u64> {
        self.applied_rx.clone()
    }

    /// Get the current applied log index (non-blocking).
    pub fn applied_index(&self) -> u64 {
        *self.applied_rx.borrow()
    }

    /// Subscribe to the version pairs the group recorded, as applied here.
    pub fn subscribe_group_pair(&self) -> tokio::sync::watch::Receiver<GroupPairs> {
        self.group_pair_tx.subscribe()
    }

    /// Handle to the highest commit timestamp applied here.
    pub fn applied_commit_ts_handle(&self) -> Arc<core::sync::atomic::AtomicU64> {
        Arc::clone(&self.applied_commit_ts)
    }

    /// Subscribe to the deployment's identity, as applied here.
    pub fn subscribe_deployment(
        &self,
    ) -> tokio::sync::watch::Receiver<Option<coordinode_core::group::DeploymentId>> {
        self.deployment_tx.subscribe()
    }

    /// Reread the deployment record after the applied state may have set it.
    fn refresh_deployment(&self) -> Result<(), io::Error> {
        let recorded = coordinode_storage::engine::metadata::recorded_deployment(&self.engine)
            .map_err(|e| io::Error::other(format!("read the deployment record: {e}")))?;
        self.deployment_tx.send_if_modified(|current| {
            let moved = *current != recorded;
            *current = recorded;
            moved
        });
        Ok(())
    }

    /// Reread the group's recorded pair after the applied state moved it.
    fn refresh_group_pair(&self) -> Result<(), io::Error> {
        let pairs = coordinode_storage::engine::metadata::group_pair_records(&self.engine)
            .map_err(|e| io::Error::other(format!("read the group's version pairs: {e}")))?;
        self.group_pair_tx.send_if_modified(|current| {
            let moved = **current != *pairs;
            if moved {
                *current = Arc::from(pairs);
            }
            moved
        });
        Ok(())
    }

    fn load_log_id(
        engine: &StorageEngine,
        key: &[u8],
    ) -> Result<Option<openraft::type_config::alias::LogIdOf<TypeConfig>>, io::Error> {
        debug_assert!(
            key.starts_with(b"raft:"),
            "Raft state machine keys among the deployment's records use the raft: prefix, \
             got {:?}",
            String::from_utf8_lossy(key)
        );
        load_stored(engine, Partition::Deployment, key)
    }

    /// Record every node identity that `previous` binds and `next` no longer
    /// does as retired: a member that left is never admitted again under
    /// it, whatever certificate for it is still about. Decided on applying
    /// the membership entry, so every member records the same retirements
    /// at the same point of the log.
    fn retire_removed<'a>(
        &self,
        previous: impl Iterator<Item = &'a crate::member::MemberNode>,
        next: impl Iterator<Item = &'a crate::member::MemberNode>,
    ) -> Result<(), io::Error> {
        let kept: Vec<&crate::member::MemberIdentity> =
            next.filter_map(|node| node.identity.as_ref()).collect();
        for identity in previous
            .filter_map(|node| node.identity.as_ref())
            .filter(|identity| !kept.contains(identity))
        {
            tracing::info!(%identity, "a member left: its node identity is retired");
            self.engine
                .record_applied(AppliedRecord::RetiredIdentity(&identity.canonical()))
                .map_err(|e| io::Error::other(format!("retire {identity}: {e}")))?;
        }
        Ok(())
    }

    fn save_membership(&self, membership: &StoredMembership) -> Result<(), io::Error> {
        self.engine
            .record_applied(AppliedRecord::Membership(&encode_membership(membership)?))
            .map_err(|e| io::Error::other(e.to_string()))
    }

    /// Apply a single proposal's mutations to storage (native seqno MVCC).
    ///
    /// The whole proposal is applied as one batch at its `commit_ts` seqno.
    /// No versioned key encoding.
    ///
    /// Includes dedup check: if this proposal ID was already applied with
    /// the same size estimate, skip re-application (idempotent Raft replay).
    ///
    /// A partition `applies` says is already past `index` (installed from a
    /// peer further along) is left alone.
    fn apply_proposal_under(
        &self,
        proposal: &RaftProposal,
        index: u64,
        sub: u32,
        applies: &RaftApplyState,
    ) -> Result<Response, io::Error> {
        let proposal_key = proposal.id.as_raw();
        let proposal_size = proposal.size_estimate();
        let bound = decided_by_binding(proposal);

        // Inside the replay window a tree that already holds the proposal is
        // skipped, so a re-delivered merge is never applied twice.
        let replay = self
            .replay_skip
            .as_ref()
            .filter(|_| index < self.skip_until);
        let held = |tree: UnitTree<'_>| {
            applies.skips(tree, index) || replay.is_some_and(|c| c.holds(tree, index, sub))
        };

        // Dedup check: same key + same size = already applied
        if !bound {
            let repeat = {
                let mut dedup = self
                    .dedup
                    .lock()
                    .map_err(|e| io::Error::other(format!("dedup mutex poisoned: {e}")))?;
                // An exact duplicate is skipped; a different size is a
                // different retry payload and is applied again.
                dedup
                    .get_mut(&proposal_key)
                    .filter(|entry| entry.size == proposal_size)
                    .map(|entry| {
                        entry.seen = Instant::now();
                        (entry.refused.clone(), entry.skipped)
                    })
            };
            if let Some((refused, skipped)) = repeat {
                tracing::debug!(
                    proposal_id = proposal_key,
                    "duplicate proposal detected, skipping apply"
                );
                // Marked for readers of the raw log, which would otherwise
                // deliver the proposal again from this entry.
                self.engine
                    .apply_raft_repeat(proposal.commit_ts.as_raw(), index, sub, held)
                    .map_err(|e| io::Error::other(e.to_string()))?;
                return Ok(Response {
                    mutations_applied: 0,
                    refused: refused.into_iter().map(|r| (sub, r)).collect(),
                    skipped: skipped.into_iter().map(|s| (sub, s)).collect(),
                });
            }
        }

        // Apply the whole entry at ONE seqno, its commit_ts: a
        // snapshot at commit_ts sees every mutation of the entry, a snapshot
        // one tick earlier sees none, on the leader and on every follower
        // alike. The engine advances its own generator past commit_ts; the
        // state machine's oracle is advanced too so a follower promoted to
        // leader never allocates a timestamp at or below what it applied.
        //
        // Each touched tree records `(index, sub)` in the same batch as the
        // proposal's effects.
        let applied = self
            .engine
            .apply_raft_unit(
                &proposal.mutations,
                proposal.commit_ts.as_raw(),
                index,
                sub,
                held,
            )
            .map_err(|e| io::Error::other(e.to_string()))?;
        let (count, skipped) = (applied.landed, applied.skipped);
        if let Some(ref oracle) = self.oracle
            && proposal.commit_ts.as_raw() > 0
        {
            oracle.advance_to(proposal.commit_ts);
        }
        // A unit acting for a principal may have applied as a refusal: its
        // proposer is told why, from the mark the apply left.
        let refused = if coordinode_core::txn::proposal::actor_of(&proposal.mutations).is_some() {
            coordinode_storage::engine::access::unit_refusal(
                &self.engine,
                coordinode_core::txn::operation::LogPosition { index, sub },
            )
            .map_err(|e| io::Error::other(e.to_string()))?
            .map(|refusal| refusal.encode())
        } else {
            None
        };

        // Record in dedup map
        if !bound {
            let mut dedup = self
                .dedup
                .lock()
                .map_err(|e| io::Error::other(format!("dedup mutex poisoned: {e}")))?;
            dedup.insert(
                proposal_key,
                DedupEntry {
                    size: proposal_size,
                    seen: Instant::now(),
                    refused: refused.clone(),
                    skipped,
                },
            );
        }

        // Periodic dedup GC (every DEDUP_GC_INTERVAL_SECS)
        self.maybe_gc_dedup();

        Ok(Response {
            mutations_applied: count,
            refused: refused.into_iter().map(|r| (sub, r)).collect(),
            skipped: skipped.into_iter().map(|s| (sub, s)).collect(),
        })
    }

    /// Apply the membership the entry at `log_id` carries, and retire the
    /// members it removes. One the member's records already stand at or past
    /// (they reached the disk ahead of the other trees, and the log applies
    /// again) changes nothing: compared with a later membership, an earlier
    /// one lacks members that did not leave.
    fn apply_membership(
        &self,
        log_id: openraft::type_config::alias::LogIdOf<TypeConfig>,
        membership: &Membership,
    ) -> Result<(), io::Error> {
        let stored: StoredMembership =
            openraft::StoredMembership::new(Some(log_id), membership.clone());
        let previous = self
            .last_membership
            .lock()
            .map_err(|e| io::Error::other(format!("mutex poisoned: {e}")))?
            .clone();
        if previous
            .log_id()
            .is_some_and(|recorded| recorded.index >= log_id.index)
        {
            return Ok(());
        }
        // Before the membership itself: one partition's writes land in order,
        // so a membership that survives a crash has its retirements beside it.
        self.retire_removed(
            previous.membership().nodes().map(|(_, node)| node),
            membership.nodes().map(|(_, node)| node),
        )
        .and_then(|()| self.save_membership(&stored))
        .inspect_err(|_| self.unseat())?;
        self.hold_membership(stored)
    }

    /// Apply the proposals of the entry at `index` in their order, then
    /// publish the deployment records they changed. What the proposals
    /// answered is one response for the entry.
    fn apply_proposals(
        &self,
        request: &Request,
        index: u64,
        applies: &RaftApplyState,
    ) -> Result<Response, io::Error> {
        let mut response = Response::applied(0);
        let mut records_pair = false;
        let mut records_deployment = false;
        for (sub, proposal) in request.proposals.iter().enumerate() {
            let sub = u32::try_from(sub).map_err(|_| {
                io::Error::other(format!("entry {index} carries over 2^32 proposals"))
            })?;
            let applied = self.apply_proposal_under(proposal, index, sub, applies)?;
            response.mutations_applied += applied.mutations_applied;
            response.refused.extend(applied.refused);
            response.skipped.extend(applied.skipped);
            self.applied_commit_ts.fetch_max(
                proposal.commit_ts.as_raw(),
                core::sync::atomic::Ordering::Release,
            );
            records_pair |= proposal.mutations.iter().any(|m| {
                matches!(
                    m,
                    Mutation::Command(MetadataCommand::RecordGroupPair { .. })
                )
            });
            records_deployment |= proposal.mutations.iter().any(|m| {
                matches!(
                    m,
                    Mutation::Command(MetadataCommand::RecordDeployment { .. })
                )
            });
        }
        if records_pair {
            self.refresh_group_pair()?;
        }
        if records_deployment {
            self.refresh_deployment()?;
        }
        Ok(response)
    }

    /// Move this node's apply position, `gate` included, to the entry at
    /// `log_id`, applied in full, and fold the coverage markers into the
    /// trees' bases once enough of them gathered.
    fn note_applied(
        &mut self,
        gate: &mut GateState,
        log_id: openraft::type_config::alias::LogIdOf<TypeConfig>,
    ) -> Result<(), io::Error> {
        *self
            .last_applied
            .lock()
            .map_err(|e| io::Error::other(format!("mutex poisoned: {e}")))? = Some(log_id);
        gate.applies.applied(log_id.index);
        gate.last = Some(log_id);
        let next = log_id.index + 1;
        debug_assert!(self.folded <= next, "fold ahead of the applied entry");
        if next >= self.skip_until {
            self.replay_skip = None;
        }
        if next - self.folded >= RAFT_FOLD_EVERY {
            let payload =
                rmp_serde::to_vec(&log_id).map_err(|e| io::Error::other(e.to_string()))?;
            let applies = &gate.applies;
            in_place(|| {
                self.engine
                    .fold_raft_coverage(self.folded, next, &payload, |part| {
                        applies.floor(part) >= next
                    });
            });
            self.folded = next;
        }
        Ok(())
    }

    /// Record what entry `index` changed in the closed bound and the commit
    /// ceilings of the log, after its proposals: `closed_below` (`0` for
    /// none), every commit stamped below which applied here before it, and
    /// the ceiling its proposals raised.
    ///
    /// The record lands as position `sub` of the entry, with its coverage
    /// marker like a proposal, so a replay skips it where the Schema tree
    /// holds it and a snapshot carries it. The oracle is raised to the bound
    /// less one, so this node, once it leads, stamps nothing at or below a
    /// bound a past leader handed out.
    fn apply_closure(
        &self,
        closed_below: u64,
        index: u64,
        sub: u32,
        applies: &RaftApplyState,
    ) -> Result<(), io::Error> {
        let replay = self
            .replay_skip
            .as_ref()
            .filter(|_| index < self.skip_until);
        let held = |tree: UnitTree<'_>| {
            applies.skips(tree, index) || replay.is_some_and(|c| c.holds(tree, index, sub))
        };
        // Records the deployment tree already holds are not written again, so
        // an entry applied again retires nothing: its removals would not land.
        let records = self
            .engine
            .closure_record(
                closed_below,
                index,
                held(
                    coordinode_storage::engine::scope::TreeId::system(Partition::Deployment).into(),
                ),
            )
            .map_err(|e| io::Error::other(format!("plan the closed bound: {e}")))?;
        if let Some((records, at)) = records {
            self.engine
                .apply_raft_proposal(&records, at, index, sub, held)
                .map_err(|e| io::Error::other(format!("record the closed bound: {e}")))?;
        }
        if let (Some(oracle), Some(at)) = (&self.oracle, closed_below.checked_sub(1)) {
            oracle.advance_to(coordinode_core::txn::timestamp::Timestamp::from_raw(at));
        }
        self.engine
            .raise_closure_frontier(closed_below, index)
            .map_err(|e| io::Error::other(format!("install the closed bound: {e}")))
    }

    /// The log index openraft re-delivers from when this state machine opens:
    /// one past the position every partition tree is known to hold.
    pub fn next_to_apply(&self) -> Result<u64, io::Error> {
        let last = *self
            .last_applied
            .lock()
            .map_err(|_| io::Error::other("last_applied mutex poisoned"))?;
        Ok(last.map_or(0, |id| id.index + 1))
    }

    /// Whether the membership this state machine applied names `node_id`
    /// beside another node: the store of a member of a group.
    pub fn applied_membership_names(&self, node_id: u64) -> Result<bool, io::Error> {
        let stored = self
            .last_membership
            .lock()
            .map_err(|_| io::Error::other("last_membership mutex poisoned"))?;
        Ok(names_beside_another(stored.membership(), node_id))
    }

    /// [`Self::apply_proposal_under`] with no partition installed ahead.
    #[cfg(test)]
    fn apply_proposal(
        &self,
        proposal: &RaftProposal,
        index: u64,
        sub: u32,
    ) -> Result<Response, io::Error> {
        self.apply_proposal_under(proposal, index, sub, &RaftApplyState::default())
    }

    /// Run dedup GC if enough time has passed since last run.
    /// Removes entries older than `DEDUP_MAX_AGE_SECS`.
    fn maybe_gc_dedup(&self) {
        let now = Instant::now();
        let gc_interval = Duration::from_secs(DEDUP_GC_INTERVAL_SECS);
        let max_age = Duration::from_secs(DEDUP_MAX_AGE_SECS);

        // Check if GC is due (non-blocking: skip if lock is contended)
        let should_gc = self
            .last_dedup_gc
            .lock()
            .map(|last| now.duration_since(*last) >= gc_interval)
            .unwrap_or(false);

        if !should_gc {
            return;
        }

        // Update GC timestamp
        if let Ok(mut last) = self.last_dedup_gc.lock() {
            *last = now;
        }

        // Evict old entries
        if let Ok(mut dedup) = self.dedup.lock() {
            let before = dedup.len();
            dedup.retain(|_, entry| now.duration_since(entry.seen) < max_age);
            let evicted = before - dedup.len();
            if evicted > 0 {
                tracing::debug!(evicted, remaining = dedup.len(), "dedup map GC complete");
            }
        }
    }
}

impl RaftStateMachine<TypeConfig> for CoordinodeStateMachine {
    // A snapshot is a file in the engine's snapshot directory, never a
    // buffer: it is as large as the store.
    type SnapshotData = SnapshotData;

    type SnapshotBuilder = CoordinodeSnapshotBuilder;

    async fn applied_state(
        &mut self,
    ) -> Result<
        (
            Option<openraft::type_config::alias::LogIdOf<TypeConfig>>,
            StoredMembership,
        ),
        io::Error,
    > {
        let applied = *self
            .last_applied
            .lock()
            .map_err(|e| io::Error::other(format!("mutex poisoned: {e}")))?;
        let membership = self
            .last_membership
            .lock()
            .map_err(|e| io::Error::other(format!("mutex poisoned: {e}")))?
            .clone();
        Ok((applied, membership))
    }

    async fn apply<Strm>(&mut self, entries: Strm) -> Result<(), io::Error>
    where
        Strm: futures_util::Stream<
                Item = Result<openraft::storage::EntryResponder<TypeConfig>, io::Error>,
            > + Unpin
            + OptionalSend,
    {
        let mut stream = entries;
        // Held while entries are ready, so a partition copied or replaced with
        // the applies paused sees none of them half done; let go only between
        // whole entries, while the next one is not ready yet.
        let owner = Arc::clone(&self.gate);
        let mut held = None;
        while let Some(item) = release_gate_while_pending(stream.next(), &mut held).await {
            let (entry, responder) = item?;
            #[cfg(feature = "stage-timing")]
            coordinode_storage::stage_timing::trace::mark(entry.log_id.index, "committed", 0);
            if let Some(written) = &mut self.log_written {
                let index = entry.log_id.index;
                // Let go only when the entry is not written yet: the runtime's
                // budget can end a wait on a value already there, and that is
                // no reason to give the gate up. A closed sender means the log
                // is gone; nothing waits then.
                let _ = written
                    .wait_for(|w| {
                        let ready = w.is_some_and(|w| w >= index);
                        if !ready {
                            held = None;
                        }
                        ready
                    })
                    .await;
            }
            let gate = match &mut held {
                Some(guard) => guard,
                None => held.insert(owner.state.lock().await),
            };
            // Apply time of one entry: the last stage between a commit and
            // its writer's answer.
            let applying = std::time::Instant::now();
            #[cfg(feature = "stage-timing")]
            coordinode_storage::stage_timing::trace::mark(entry.log_id.index, "apply", 0);

            // Before the entry applies, hence before this member can lead in
            // its term: it leads only once such an entry has applied.
            self.engine.note_leadership(crate::closure::leadership(
                entry.log_id.committed_leader_id(),
            ));

            // Membership changes are applied before normal entries (pure metadata,
            // no tree mutations, no crash-consistency concern with ordering).
            if let Some(ref membership) = entry.get_membership() {
                in_place(|| self.apply_membership(entry.log_id, membership))?;
            }

            // Each proposal lands with its coverage marker in every tree it
            // touches; there is no separate "applied index" key, because a
            // key in one tree says nothing about what another tree flushed.
            // After a crash openraft re-delivers from the lowest covered
            // prefix and the markers keep every tree at exactly-once.
            let index = entry.log_id.index;
            let response = match &entry.payload {
                openraft::entry::EntryPayload::Normal(request) => {
                    // The proposals read the trees they check (unique values,
                    // derived index entries) and write them.
                    let response =
                        in_place(|| self.apply_proposals(request, index, &gate.applies))?;
                    // Applied here: handed over again, such a proposal repeats
                    // its commit, wherever the bound stands by then.
                    self.engine
                        .pending_commits()
                        .mark_applied(request.proposals.iter().map(|p| p.id));
                    let sub = closure_position(request).ok_or_else(|| {
                        io::Error::other(format!("entry {index} carries over 2^32 proposals"))
                    })?;
                    #[cfg(test)]
                    if let Some(hook) = &mut self.after_proposals {
                        hook(index);
                    }
                    #[cfg(feature = "test-faults")]
                    self.apply_pause.stop_at(index).await;
                    in_place(|| {
                        self.apply_closure(request.closed_below, index, sub, &gate.applies)
                    })?;
                    response
                }
                #[cfg(feature = "test-faults")]
                openraft::entry::EntryPayload::Blank => {
                    self.apply_pause.stop_at_term_opening().await;
                    Response::applied(0)
                }
                _ => Response::applied(0),
            };
            // A tree installed ahead of the applies serves again from the
            // entry it stood at.
            if self.engine.has_trees_to_serve(index + 1) {
                in_place(|| self.engine.serve_replaced_trees(index + 1))
                    .map_err(|e| io::Error::other(format!("serve the replaced trees: {e}")))?;
            }

            // Only an entry this process appended as the leader has a writer
            // to answer here. Shown before that writer is answered and before
            // the position is: a read either wakes finds the write in its view.
            if responder.is_some() {
                self.engine.note_led_apply();
            }

            self.note_applied(gate, entry.log_id)?;

            // Broadcast applied watermark (ignore send error — receivers may be dropped)
            let _ = self.applied_tx.send(entry.log_id.index);

            metrics::histogram!("coordinode_raft_apply_entry_seconds")
                .record(applying.elapsed().as_secs_f64());

            #[cfg(feature = "stage-timing")]
            coordinode_storage::stage_timing::trace::mark(entry.log_id.index, "applied", 0);
            // Send response back to the caller
            if let Some(tx) = responder {
                openraft::storage::ApplyResponder::send(tx, response);
            }
        }

        Ok(())
    }

    async fn get_snapshot_builder(&mut self) -> Self::SnapshotBuilder {
        // Taken, not copied: no later build repeats it.
        CoordinodeSnapshotBuilder {
            save: core::mem::take(&mut *self.saved.0.lock()),
            snapshot_builds: Arc::clone(&self.snapshot_builds),
        }
    }

    async fn install_snapshot(
        &mut self,
        meta: &openraft::type_config::alias::SnapshotMetaOf<TypeConfig>,
        snapshot: SnapshotData,
    ) -> Result<(), io::Error> {
        let last_log_index = meta.last_log_id.map(|id| id.index);
        let gate = Arc::clone(&self.gate);

        // Every tree is left holding exactly the snapshot: the entries up to
        // its last log id, nothing above. That position is recorded durably
        // before openraft is told the install finished, together with the
        // installed data it covers.
        let (next, payload) = match meta.last_log_id {
            Some(log_id) => (
                log_id.index + 1,
                rmp_serde::to_vec(&log_id).map_err(|e| io::Error::other(e.to_string()))?,
            ),
            None => (0, Vec::new()),
        };

        // openraft already counts the snapshot as this member's state, so an
        // install that lacks room is waited out and taken again from its
        // start: an error here would end the state machine for good.
        let wait = crate::snapshot::InstallWait::new(
            self.engine.arc(),
            self.engine_work.clone(),
            self.closing.clone(),
        );
        self.log_written_out(&wait).await?;
        let mut snapshot = snapshot;
        let mut failed = 0u32;
        let (mut gate, positions) = loop {
            // No partition copy or replacement runs across the install;
            // after it, every partition stands at the snapshot.
            let mut held = gate.state.lock().await;
            held.installing = true;
            let (tried, installed) = self
                .try_install(
                    snapshot,
                    last_log_index,
                    next,
                    payload.clone(),
                    &meta.last_membership,
                )
                .await?;
            match installed {
                Ok(positions) => break (held, positions),
                Err((e, Some(lack))) if matches!(tried, SnapshotData::Received(_)) => {
                    failed += 1;
                    tracing::warn!(%e, failed, "a snapshot install ran out of room");
                    snapshot = tried;
                    // Waited for without the gate, which refuses whoever
                    // takes it meanwhile rather than holding them up.
                    drop(held);
                    wait.until_over(&lack).await?;
                }
                Err((e, _)) => {
                    self.unseat();
                    return Err(e);
                }
            }
        };

        // The proposals seen so far were applied to the store the snapshot
        // replaced; the entries after it apply again, as on a fresh node.
        self.dedup
            .lock()
            .map_err(|e| io::Error::other(format!("dedup mutex poisoned: {e}")))?
            .clear();
        self.replay_skip = None;
        self.skip_until = 0;
        self.folded = next;
        gate.applies.reset(next);
        // A partition or a table the snapshot holds further along is left
        // alone by the applies until they pass its position.
        for (partition, holds_to) in positions.partitions {
            gate.applies.raise_floor(partition, holds_to);
        }
        for (namespace, table, holds_to) in positions.tables {
            gate.applies.raise_table_floor(namespace, table, holds_to);
        }
        gate.last = meta.last_log_id;
        gate.installing = false;
        self.refresh_group_pair()?;
        self.refresh_deployment()?;
        // The snapshot carries the bound of the entries it holds.
        self.engine
            .reload_closure_frontier()
            .map_err(|e| io::Error::other(format!("read the installed closed bound: {e}")))?;
        if let Some(ref oracle) = self.oracle
            && let Some(at) = self.engine.closure_frontier().checked_sub(1)
        {
            oracle.advance_to(coordinode_core::txn::timestamp::Timestamp::from_raw(at));
        }

        // The install recorded the snapshot's membership with its position.
        // It is held before the entries are published as applied: a waiter
        // woken by the watermark finds the membership that came with them,
        // and whether it seats this member.
        self.hold_membership(meta.last_membership.clone())?;

        *self
            .last_applied
            .lock()
            .map_err(|e| io::Error::other(format!("mutex poisoned: {e}")))? = meta.last_log_id;
        // Views may show the snapshot only now that its position is published.
        self.engine.deployment().publish_install();
        // The snapshot's entries are applied now; waiters on the watermark
        // must not have to wait for a later entry that an idle cluster never
        // sends.
        if let Some(log_id) = meta.last_log_id {
            self.applied_tx.send_if_modified(|applied| {
                let raised = log_id.index > *applied;
                if raised {
                    *applied = log_id.index;
                }
                raised
            });
        }

        // The installed store is the current snapshot from now on:
        // get_current_snapshot() pins it at the applies' position.
        tracing::info!("snapshot install complete");
        Ok(())
    }

    async fn get_current_snapshot(&mut self) -> Result<Option<Snapshot>, io::Error> {
        // The snapshot is the applied store itself, pinned here: openraft
        // asks between two applies, so the pin holds exactly the entries up
        // to `last_applied`. Nothing applied yet means no snapshot.
        let last_applied = *self
            .last_applied
            .lock()
            .map_err(|e| io::Error::other(format!("mutex poisoned: {e}")))?;
        if last_applied.is_none() {
            return Ok(None);
        }
        let meta = SnapshotMeta {
            last_log_id: last_applied,
            last_membership: self
                .last_membership
                .lock()
                .map_err(|e| io::Error::other(format!("mutex poisoned: {e}")))?
                .clone(),
        };
        // The pins hold the store's files until the snapshot is sent or
        // dropped: work a shutdown waits out.
        let work = self.engine_work.start();
        let engine = self.engine.share("snapshot pin");
        let pinned = tokio::task::spawn_blocking(move || engine.pin_store())
            .await
            .map_err(|e| io::Error::other(format!("snapshot pin task: {e}")))?;
        let snapshot = match pinned {
            Ok(transfer) => SnapshotData::Pinned {
                transfer,
                _work: work,
            },
            // The store stands where it says; what it holds cannot be copied
            // for now. An error, or no snapshot, would stop this member.
            Err(StorageError::CutNotReady { reason }) => {
                tracing::warn!(%reason, "no snapshot of this store can be sent yet");
                SnapshotData::Withheld { reason }
            }
            Err(e) => {
                return Err(io::Error::other(format!(
                    "pin the store for a snapshot: {e}"
                )));
            }
        };
        Ok(Some(Snapshot { meta, snapshot }))
    }
}

// ── Snapshot Builder ────────────────────────────────────────────────

/// What a state machine had applied when it was asked, on its way to disk.
pub(crate) struct AppliedState {
    state: SnapshotMeta,
    /// Whether the coverage fold at the last entry was written.
    folded: Result<(), String>,
    engine: crate::engine_hold::EngineHold,
    /// Counts this as work holding the engine. Declared last, so it is
    /// dropped after `engine`.
    work: EngineWorkGuard,
}

/// How [`AppliedState::persist`] ended.
pub(crate) enum Persisted {
    /// It is on disk, or cannot be: what the next builder is to say.
    Ended(Save),
    /// The store has no room for it under its limit; the log still holds it.
    NoRoom,
}

/// What the next snapshot builder gives openraft.
#[derive(Default)]
pub(crate) enum Save {
    /// No entry: nothing was put on disk for it.
    #[default]
    Nothing,
    /// The store holds everything through this entry on disk.
    Done(SnapshotMeta),
    /// Putting it there failed, which stops the member.
    Failed(String),
}

impl AppliedState {
    /// The last entry it holds, `None` before any applied.
    pub(crate) fn last_log_id(&self) -> Option<LogId> {
        self.state.last_log_id
    }

    /// Put it on disk, off the async runtime: every tree is flushed with the
    /// fold that says how far it holds the log.
    pub(crate) async fn persist(self) -> Persisted {
        tracing::info!(
            last_log_index = self.state.last_log_id.map(|id| id.index),
            last_log_term = self
                .state
                .last_log_id
                .map(|id| id.committed_leader_id().term),
            "compacting the log against the applied store"
        );
        if let Err(e) = self.folded {
            return Persisted::Ended(Save::Failed(e));
        }
        let Self {
            state,
            engine,
            work,
            ..
        } = self;
        let persisted = tokio::task::spawn_blocking(move || {
            // Locals drop in reverse: the engine before the guard.
            let _work = work;
            let engine = engine;
            #[cfg(test)]
            {
                BUILD_GATE.pass();
                std::thread::sleep(std::time::Duration::from_millis(
                    BUILD_DELAY_MS.load(core::sync::atomic::Ordering::Relaxed),
                ));
            }
            let started = std::time::Instant::now();
            let persisted = engine.persist();
            #[cfg(test)]
            let persisted = if PERSIST_FAILS.load(core::sync::atomic::Ordering::SeqCst) {
                Err(StorageError::Io("the disk is gone".to_owned()))
            } else {
                persisted
            };
            tracing::debug!(
                persist_ms = started.elapsed().as_secs_f64() * 1e3,
                "persisted the store for a log compaction"
            );
            #[cfg(test)]
            {
                LAST_PERSISTED.lock().replace(format!("{persisted:?}"));
                if persisted.as_ref().is_err_and(StorageError::is_out_of_room) {
                    PUT_OFF_GATE.pass();
                }
            }
            persisted
        })
        .await;
        match persisted {
            Ok(Ok(())) => Persisted::Ended(Save::Done(state)),
            Ok(Err(refused)) if refused.is_out_of_room() => {
                tracing::warn!(%refused, "log compaction put off for lack of room");
                Persisted::NoRoom
            }
            Ok(Err(e)) => Persisted::Ended(Save::Failed(format!(
                "persist the store for a snapshot: {e}"
            ))),
            Err(e) => Persisted::Ended(Save::Failed(format!("snapshot persist task: {e}"))),
        }
    }
}

/// Where what is on disk waits for the snapshot builder that tells openraft.
#[derive(Clone, Default)]
pub(crate) struct SavedState(Arc<parking_lot::Mutex<Save>>);

impl SavedState {
    /// The next builder says `save`.
    pub(crate) fn put(&self, save: Save) {
        *self.0.lock() = save;
    }
}

/// Tells openraft what the store holds on disk, so it may purge the log below
/// that.
///
/// The store itself is the snapshot: everything through the entry named was
/// put on disk before openraft was asked to build,
/// and nothing is copied or serialized. A follower that needs the data gets
/// the store pinned at send time (`get_current_snapshot`).
pub struct CoordinodeSnapshotBuilder {
    save: Save,
    /// Shared build counter from the owning state machine.
    snapshot_builds: Arc<core::sync::atomic::AtomicU64>,
}

impl RaftSnapshotBuilder<TypeConfig> for CoordinodeSnapshotBuilder {
    type SnapshotData = SnapshotData;

    async fn build_snapshot(&mut self) -> Result<Snapshot, io::Error> {
        let meta = match core::mem::take(&mut self.save) {
            Save::Done(state) => {
                self.snapshot_builds
                    .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                state
            }
            // Names no entry: openraft keeps the snapshot it has and the log
            // it still needs.
            Save::Nothing => SnapshotMeta {
                last_log_id: None,
                last_membership: StoredMembership::default(),
            },
            Save::Failed(e) => return Err(io::Error::other(e)),
        };
        Ok(Snapshot {
            meta,
            snapshot: SnapshotData::Empty,
        })
    }
}

// ── Raft Config Defaults ────────────────────────────────────────────

/// Create openraft Config with CoordiNode defaults from architecture spec.
///
/// - Heartbeat: 150ms
/// - Election timeout: 300-600ms
/// - Max payload entries: 300
/// - Snapshot policy: every 10,000 entries
pub fn default_raft_config() -> openraft::Config {
    // Test-only escape hatch. Shared CI runners are CPU-oversubscribed (several
    // workflows per host), which can starve heartbeats and provoke spurious
    // elections — and openraft has a debug-only leadership-transition assertion
    // that such churn can trip. When `COORDINODE_TEST_RAFT_GENEROUS_TIMEOUTS` is
    // set (only by CI / the test harness) use generous election timeouts so the
    // election-timing-sensitive cluster tests stay deterministic under load.
    // Production never sets it and keeps the 300-600ms values; the override only
    // lengthens timeouts, so a stray setting is harmless.
    // Only the election window is widened, not the heartbeat: replication and
    // catch-up timing stay identical (tests with fixed replication waits keep
    // working), while a starved follower tolerates many missed heartbeats before
    // calling a spurious election.
    let (heartbeat_interval, election_timeout_min, election_timeout_max) =
        if std::env::var_os("COORDINODE_TEST_RAFT_GENEROUS_TIMEOUTS").is_some() {
            (150, 1500, 3000)
        } else {
            (150, 300, 600)
        };
    openraft::Config {
        heartbeat_interval,
        election_timeout_min,
        election_timeout_max,
        max_payload_entries: 300,
        snapshot_policy: openraft::SnapshotPolicy::LogsSinceLast(10_000),
        // A member whose disk lost committed entries reopens with a shorter
        // log and stays out of elections until its leader has sent them
        // again; the leader replicates to it from where its log now ends.
        allow_log_reversion: Some(true),
        // A candidate first asks whether it could win, without raising its
        // term; a member cut off from its leader then cannot depose it on
        // return. The question travels as a real request to every peer.
        enable_pre_vote: Some(true),
        ..Default::default()
    }
}

pub mod offline_reset;

mod log_purge;
pub(crate) use log_purge::LogPurge;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
