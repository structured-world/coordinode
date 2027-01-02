//! Maintained exact counts of declared relationship cardinality constraints.
//!
//! A constraint's count changes only with the logical edge effects a commit
//! admits, so the commit is where it is kept: whatever writer staged the
//! effect, the commit sees the pair before and after it and stages the
//! difference with the writes, in the same unit. A writer cannot forget to
//! count, and the count cannot land without the effect or the other way
//! round.
//!
//! The difference is taken against the pair's state at the moment the commit
//! is admitted, not at the attempt's snapshot, and two attempts on one pair
//! are kept apart by a [`ClaimPredicate::PairCounted`] claim on it: both would
//! otherwise see the pair empty, both would count it joining, and one
//! neighbour would be counted twice.
//!
//! A count is evidence only once its descriptor is covered: the
//! [`rebuild`] that reconciles it with the stored edges writes the coverage
//! marker in the same unit as its corrections. Without the marker the count
//! is not read and the bound is decided by enumeration, so a missing count
//! never stands in for zero.

use std::borrow::Cow;

use coordinode_core::budget::{BatchedWork, MemoryCharge, QueryBudget, tree_bytes};
use coordinode_core::graph::cardinality::{
    CardinalityDescriptor, CardinalityMeasure, CardinalityProfile, IdentityShape, IncidentCount,
    IncidentInstance, InstanceKey, PairChange, encode_cardinality_profile_key,
};
use coordinode_core::graph::edge::{
    AdjDirection, PostingList, adj_key_prefix, decode_edge_type_name, edge_type_in_key,
    edge_type_key_len, encode_adj_key_forward, encode_adj_key_reverse, split_adj_key,
    split_discriminated_edgeprop_key, temporal_edgeprop_pair_prefix,
};
use coordinode_core::graph::node::NodeId;
use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope, CountTrend, Direction};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::engine::claims::evaluate::edge_type::{Definition, staged_records};
use crate::engine::claims::evaluate::{
    PaidPosting, committed_posting, count_visited, grown_bytes, make_room, posting,
};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;
use crate::engine::transaction::{AdjOp, Transaction};
use crate::error::{StorageError, StorageResult};

/// The attempt's staged adjacency operands, in the order they were staged.
pub type StagedAdj<'a> = &'a [(Vec<u8>, AdjOp)];

/// The attempt's staged point writes: `Some` written, `None` deleted, in key
/// order within each partition.
pub type StagedPoints<'a> = &'a crate::engine::transaction::WriteBuffer;

/// The changes one commit makes to the kept counts, by the key of each.
pub(crate) type CountChanges = FxHashMap<Vec<u8>, i64>;

/// One ordered pair of a counted type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CountedPair {
    /// The place of its type among [`CommitCounts::types`].
    counted: usize,
    source: NodeId,
    target: NodeId,
}

/// The most a key takes beside the edge type it names, whichever family it is
/// of: its prefix, its separators, two nodes and a revision.
const KEY_FRAME: usize = 64;

/// The most bytes a key naming `edge_type` takes.
fn key_room(edge_type: &str) -> u64 {
    (edge_type_key_len(edge_type) + KEY_FRAME) as u64
}

/// What one commit counts: the counted types it writes, the pairs of those
/// types it changes, the postings it writes whole with the members they held
/// when it planned, and the changes to the counts that follow. All of it
/// grows with the write, is paid for while it is held, and ends with the
/// attempt, landed or refused.
#[derive(Debug)]
pub(crate) struct CommitCounts<'b> {
    /// Each counted type and its profile, in the order of the names.
    types: Vec<(String, CardinalityProfile)>,
    pairs: std::collections::BTreeMap<CountedPair, PairWrites>,
    replaced: Vec<Replaced<'b>>,
    /// Empty until they are [derived](Self::derive_changes).
    changes: CountChanges,
    /// Pays for the nodes of `pairs`.
    nodes: Option<MemoryCharge<'b>>,
    /// Pays for `types`, for the places and the keys of `replaced`, and for
    /// `changes`.
    paid: Option<MemoryCharge<'b>>,
}

/// A posting a commit writes whole or drops.
#[derive(Debug)]
struct Replaced<'b> {
    key: Vec<u8>,
    /// The members it held when the commit planned.
    held: PostingList,
    /// Pays for the members.
    _paid: Option<MemoryCharge<'b>>,
}

/// Whether staged writes may add to something counted and may take from it.
#[derive(Debug, Default, Clone, Copy)]
struct Movement {
    grows: bool,
    shrinks: bool,
}

impl Movement {
    fn trend(self) -> CountTrend {
        CountTrend::of(self.grows, self.shrinks)
    }
}

/// What the staged writes do to one pair.
#[derive(Debug, Default, Clone, Copy)]
struct PairWrites {
    movement: Movement,
    /// Whether the last operand staged on the source's posting for the pair
    /// leaves it adjacent; `None` when none was.
    outgoing: Option<bool>,
    /// The same on the target's posting.
    incoming: Option<bool>,
}

impl<'b> CommitCounts<'b> {
    /// The place of `edge_type` among the counted types.
    fn counted(&self, edge_type: &str) -> Option<usize> {
        self.types
            .binary_search_by(|(name, _)| name.as_str().cmp(edge_type))
            .ok()
    }

    /// Note a staged write of `pair` that may add to it if it `grows` and
    /// take from it if it `shrinks`: all that was noted of the pair so far.
    fn note(
        &mut self,
        pair: CountedPair,
        grows: bool,
        shrinks: bool,
    ) -> StorageResult<&mut PairWrites> {
        if let Some(paid) = &mut self.nodes {
            // The most nodes one pair more can come to, so no lookup is
            // needed to tell whether this one is.
            let most = tree_bytes::<CountedPair, PairWrites>(self.pairs.len() + 1);
            if most > paid.bytes() {
                paid.grow(most - paid.bytes())?;
            }
        }
        let writes = self.pairs.entry(pair).or_default();
        writes.movement.grows |= grows;
        writes.movement.shrinks |= shrinks;
        Ok(writes)
    }

    /// Whether the commit changes nothing that is counted.
    pub(crate) fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// How many [`claims`](Self::claims) there are, and the bytes of the
    /// names they own.
    pub(crate) fn claims_room(&self) -> (usize, usize) {
        let of_pairs = self
            .pairs
            .keys()
            .map(|pair| self.types[pair.counted].0.len());
        // A name in a key is never shorter than the name itself.
        let of_postings = self.replaced.iter().map(|posting| posting.key.len());
        (
            self.pairs.len() + self.replaced.len(),
            of_pairs.chain(of_postings).sum(),
        )
    }

    /// The claims that keep another count of the same pairs out while this
    /// one is decided, and keep the postings it writes whole from changing
    /// under it.
    pub(crate) fn claims(&self, schema_generation: u64) -> impl Iterator<Item = Claim> + '_ {
        let of_pairs = self.pairs.iter().map(move |(pair, writes)| {
            Claim::new(
                ClaimScope::Pair {
                    source: pair.source,
                    target: pair.target,
                    edge_type: self.types[pair.counted].0.clone(),
                },
                ClaimPredicate::PairCounted {
                    trend: writes.movement.trend(),
                },
                schema_generation,
            )
        });
        let of_postings = self.replaced.iter().filter_map(move |posting| {
            let (edge_type, direction, node) = adj_parts(&posting.key)?;
            Some(Claim::new(
                ClaimScope::Incident {
                    node,
                    edge_type: edge_type.into_owned(),
                    direction,
                },
                ClaimPredicate::IncidentSetComplete,
                schema_generation,
            ))
        });
        of_pairs.chain(of_postings)
    }
}

/// The type, side and node of an adjacency key `adj:<type>:out:<node>` or
/// `adj:<type>:in:<node>`. Every staged operand of every commit is read
/// through here, so an ordinary name is borrowed from the key.
pub(crate) fn adj_parts(key: &[u8]) -> Option<(Cow<'_, str>, Direction, NodeId)> {
    let (edge_type, direction, node) = split_adj_key(key)?;
    let direction = match direction {
        AdjDirection::Out => Direction::Outgoing,
        AdjDirection::In => Direction::Incoming,
    };
    Some((edge_type, direction, node))
}

/// The ordered pair an adjacency member of `key` stands for.
fn pair_of(direction: Direction, node: NodeId, member: u64) -> (NodeId, NodeId) {
    match direction {
        Direction::Outgoing => (node, NodeId::from_raw(member)),
        Direction::Incoming => (NodeId::from_raw(member), node),
    }
}

/// Edge type `edge_type`'s profile as committed now; `None` when it
/// declares no constraint. `paid` pays for it before it is decoded; the key
/// it is read by is the caller's to pay.
fn load_profile(
    engine: &StorageEngine,
    edge_type: &str,
    paid: Option<&mut MemoryCharge<'_>>,
) -> StorageResult<Option<CardinalityProfile>> {
    let key = encode_cardinality_profile_key(edge_type);
    // A profile that does not decode would leave its counts unkept while
    // the constraint still stands; it is reported, never skipped.
    let unreadable = |e: rmp_serde::decode::Error| StorageError::UnreadableCatalog {
        kind: "edge type cardinality profile",
        key: crate::error::printable_key(&key),
        detail: e.to_string(),
    };
    engine.with_latest_value(Partition::Schema, &key, |stored| {
        let Some(bytes) = stored else {
            return Ok(None);
        };
        if let Some(paid) = paid {
            paid.grow(CardinalityProfile::decode_bound(bytes).map_err(unreadable)? as u64)?;
        }
        CardinalityProfile::from_msgpack(bytes)
            .map(Some)
            .map_err(unreadable)
    })?
}

/// The adjacency posting at `key` as the attempt leaves it: the committed
/// posting, replaced or dropped by a staged point write, then the staged
/// operands in order. The commit applies them in that order, point writes
/// before operands, so this is the state it produces. `budget` pays for it.
pub(crate) fn post_posting<'b>(
    engine: &StorageEngine,
    key: &[u8],
    staged: StagedAdj<'_>,
    staged_points: StagedPoints<'_>,
    budget: Option<&'b QueryBudget>,
) -> StorageResult<PaidPosting<'b>> {
    let (paid, mut plist) = match staged_points.get(&(Partition::Adj, key.to_vec())) {
        Some(written) => posting(key, written.as_deref(), budget)?,
        None => committed_posting(engine, key, budget)?,
    };
    let mut paid = paid.or_else(|| budget.map(QueryBudget::empty_charge));
    let mut visited = budget.map(BatchedWork::new);
    for (staged_key, op) in staged {
        count_visited(&mut visited)?;
        if staged_key.as_slice() != key {
            continue;
        }
        match (op, &mut paid) {
            (AdjOp::Add(uid), Some(paid)) => {
                plist.insert_charged(*uid, paid)?;
            }
            (AdjOp::Add(uid), None) => {
                plist.insert(*uid);
            }
            (AdjOp::Remove(uid), _) => {
                plist.remove(*uid);
            }
        }
    }
    hand_over(visited)?;
    Ok((paid, plist))
}

/// Hand the rest of what a walk `visited` to its budget as it ends.
fn hand_over(visited: Option<BatchedWork<'_>>) -> StorageResult<()> {
    if let Some(visited) = visited {
        visited.hand_over()?;
    }
    Ok(())
}

/// An edge type a staged write names.
#[derive(Debug)]
pub(crate) struct TouchedType<'k> {
    /// The name as the key holds it.
    in_key: &'k [u8],
    /// The name, its own only when the key has something of it escaped.
    pub(crate) name: Cow<'k, str>,
}

impl AsRef<str> for TouchedType<'_> {
    fn as_ref(&self) -> &str {
        &self.name
    }
}

/// As many types as are looked through one after another.
const FEW_TYPES: usize = 8;

/// The edge types a commit's staged writes touch, each once, in the order
/// first touched.
#[derive(Debug)]
pub(crate) struct TouchedTypes<'k, 'b> {
    pub(crate) list: Vec<TouchedType<'k>>,
    /// Pays for the list and the names it owns, and for one key at a time
    /// naming any of them: what a definition or a profile is looked up by.
    _paid: Option<MemoryCharge<'b>>,
}

/// The edge types the `staged` operands and `staged_points` name, `budget`
/// paying for the list and counting each write looked at. A commit usually
/// writes one or two types, which a short list finds best; past
/// [`FEW_TYPES`] they are found by a set.
pub(crate) fn touched_types<'k, 'b>(
    staged: StagedAdj<'k>,
    staged_points: StagedPoints<'k>,
    budget: Option<&'b QueryBudget>,
) -> StorageResult<TouchedTypes<'k, 'b>> {
    let mut list: Vec<TouchedType<'k>> = Vec::new();
    let mut paid = budget.map(QueryBudget::empty_charge);
    let mut found_paid = budget.map(QueryBudget::empty_charge);
    // The names of `list`, once there are more than a few.
    let mut found: FxHashSet<&'k [u8]> = FxHashSet::default();
    let mut visited = budget.map(BatchedWork::new);
    let mut longest = 0;
    // A record of any shape: a plain relationship's properties are written
    // under a definition as an instance is. The writes of other partitions are
    // not walked past.
    let points = [Partition::Adj, Partition::EdgeProp]
        .into_iter()
        .flat_map(|of| {
            staged_points
                .range((of, Vec::new())..)
                .take_while(move |((part, _), _)| *part == of)
                .map(|((_, key), _)| key)
        });
    for key in staged.iter().map(|(key, _)| key).chain(points) {
        count_visited(&mut visited)?;
        let Some(in_key) = edge_type_in_key(key) else {
            continue;
        };
        let known = if found.is_empty() {
            list.iter().any(|known| known.in_key == in_key)
        } else {
            found.contains(in_key)
        };
        if known {
            continue;
        }
        make_room(&mut list, &mut paid)?;
        if let Some(paid) = &mut paid {
            let lookup = longest.max(in_key.len() + KEY_FRAME);
            paid.grow((in_key.len() + lookup - longest) as u64)?;
            longest = lookup;
        }
        let name = decode_edge_type_name(in_key);
        if let (None | Some(Cow::Borrowed(_)), Some(paid)) = (&name, &mut paid) {
            paid.shrink(in_key.len() as u64);
        }
        let Some(name) = name else {
            continue;
        };
        list.push(TouchedType { in_key, name });
        if list.len() > FEW_TYPES {
            // The first time, all of them; one more after that.
            let unfound = &list[found.len()..];
            if let Some(paid) = &mut found_paid {
                paid.grow(unfound.len() as u64 * grown_bytes::<&[u8]>())?;
            }
            found.extend(unfound.iter().map(|touched| touched.in_key));
        }
    }
    hand_over(visited)?;
    Ok(TouchedTypes { list, _paid: paid })
}

/// Note in `counts` a posting of a counted type written whole (`value`) or
/// dropped (`None`) at `key`: it changes every pair it held and every pair it
/// now holds. A drop only takes; a posting written whole may do either.
/// `budget` pays for what `counts` keeps of it, and each member is one more
/// `visited`.
fn note_posting_write<'b>(
    engine: &StorageEngine,
    counts: &mut CommitCounts<'b>,
    key: &[u8],
    value: Option<&[u8]>,
    visited: &mut Option<BatchedWork<'b>>,
    budget: Option<&'b QueryBudget>,
) -> StorageResult<()> {
    let Some((edge_type, direction, node)) = adj_parts(key) else {
        return Ok(());
    };
    let Some(counted) = counts.counted(&edge_type) else {
        return Ok(());
    };
    let (paid, held) = committed_posting(engine, key, budget)?;
    let (_written_paid, written) = posting(key, value, budget)?;
    let grows = value.is_some();
    for member in held.iter().chain(written.iter()) {
        count_visited(visited)?;
        let (source, target) = pair_of(direction, node, member);
        let pair = CountedPair {
            counted,
            source,
            target,
        };
        counts.note(pair, grows, true)?;
    }
    make_room(&mut counts.replaced, &mut counts.paid)?;
    if let Some(paid) = &mut counts.paid {
        paid.grow(key.len() as u64)?;
    }
    counts.replaced.push(Replaced {
        key: key.to_vec(),
        held,
        _paid: paid,
    });
    Ok(())
}

/// Plan what the commit counts: the pairs of counted types its staged writes
/// touch, `types` being the [`touched_types`] of them. One schema read per
/// type; a commit writing only unconstrained types finds no profile and plans
/// nothing.
///
/// `budget` pays for what the plan holds, and ends a walk over a large write.
pub(crate) fn plan<'b>(
    engine: &StorageEngine,
    types: &TouchedTypes<'_, '_>,
    staged: StagedAdj<'_>,
    staged_points: StagedPoints<'_>,
    budget: Option<&'b QueryBudget>,
) -> StorageResult<CommitCounts<'b>> {
    let mut counts = CommitCounts {
        types: Vec::new(),
        pairs: std::collections::BTreeMap::new(),
        replaced: Vec::new(),
        changes: FxHashMap::default(),
        nodes: budget.map(QueryBudget::empty_charge),
        paid: budget.map(QueryBudget::empty_charge),
    };
    for edge_type in types.list.iter().map(AsRef::as_ref) {
        let Some(profile) = load_profile(engine, edge_type, counts.paid.as_mut())? else {
            continue;
        };
        make_room(&mut counts.types, &mut counts.paid)?;
        if let Some(paid) = &mut counts.paid {
            paid.grow(edge_type.len() as u64)?;
        }
        counts.types.push((edge_type.to_string(), profile));
    }
    if counts.types.is_empty() {
        return Ok(counts);
    }
    counts.types.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));

    let mut visited = budget.map(BatchedWork::new);
    for (key, op) in staged {
        count_visited(&mut visited)?;
        let Some((edge_type, direction, node)) = adj_parts(key) else {
            continue;
        };
        let Some(counted) = counts.counted(&edge_type) else {
            continue;
        };
        let (member, grows) = match op {
            AdjOp::Add(uid) => (*uid, true),
            AdjOp::Remove(uid) => (*uid, false),
        };
        let (source, target) = pair_of(direction, node, member);
        let pair = CountedPair {
            counted,
            source,
            target,
        };
        let writes = counts.note(pair, grows, !grows)?;
        // They apply in the order they were staged: the last one decides.
        match direction {
            Direction::Outgoing => writes.outgoing = Some(grows),
            Direction::Incoming => writes.incoming = Some(grows),
        }
    }
    for ((part, key), value) in staged_points {
        count_visited(&mut visited)?;
        match part {
            Partition::Adj => note_posting_write(
                engine,
                &mut counts,
                key,
                value.as_deref(),
                &mut visited,
                budget,
            )?,
            Partition::EdgeProp => {
                let Some((edge_type, source, target, _)) = split_discriminated_edgeprop_key(key)
                else {
                    continue;
                };
                if let Some(counted) = counts.counted(&edge_type)
                    && counts.types[counted].1.discriminated
                {
                    // An instance written may be new or an upsert; one
                    // deleted may be the pair's last.
                    let pair = CountedPair {
                        counted,
                        source,
                        target,
                    };
                    counts.note(pair, value.is_some(), value.is_none())?;
                }
            }
            _ => {}
        }
    }
    hand_over(visited)?;
    Ok(counts)
}

/// Which way the staged writes can move the counts of the scope of `node`'s
/// `edge_type` edges in `direction`. Read from the kind of each write that
/// can reach the scope: an adjacency addition or a written instance can only
/// add, a removal or a deleted instance can only take, a posting written
/// whole may do either. Whether an instance write is new or an upsert does
/// not matter: neither takes anything away.
pub(crate) fn scope_trend(
    node: NodeId,
    edge_type: &str,
    direction: Direction,
    staged: StagedAdj<'_>,
    staged_points: StagedPoints<'_>,
) -> CountTrend {
    let mut movement = Movement::default();
    for (key, op) in staged {
        let Some((t, side, owner)) = adj_parts(key) else {
            continue;
        };
        let (member, grows) = match op {
            AdjOp::Add(uid) => (*uid, true),
            AdjOp::Remove(uid) => (*uid, false),
        };
        let reaches = t == edge_type
            && if side == direction {
                owner == node
            } else {
                member == node.as_raw()
            };
        if reaches {
            movement.grows |= grows;
            movement.shrinks |= !grows;
        }
    }
    for ((part, key), value) in staged_points {
        match part {
            Partition::Adj => {
                let Some((t, side, owner)) = adj_parts(key) else {
                    continue;
                };
                // The opposite side's posting may hold the node anywhere in
                // it, so a whole write there is taken as reaching the scope.
                if t == edge_type && (side != direction || owner == node) {
                    movement.grows |= value.is_some();
                    movement.shrinks = true;
                }
            }
            Partition::EdgeProp => {
                let Some((t, source, target, _)) = split_discriminated_edgeprop_key(key) else {
                    continue;
                };
                let ours = match direction {
                    Direction::Outgoing => source == node,
                    Direction::Incoming => target == node,
                };
                if t == edge_type && ours {
                    movement.grows |= value.is_some();
                    movement.shrinks |= value.is_none();
                }
            }
            _ => {}
        }
    }
    movement.trend()
}

/// Whether `pair` is adjacent as committed now and as the attempt leaves it.
///
/// The two adjacency postings hold the same membership, written in one unit
/// by every edge writer, so either answers. The one read is the side away
/// from the node the constraint counts: a constrained node is the one that
/// gathers edges, and its posting is the long one, a merge chain a read
/// would have to fold on every commit that touches it. With both directions
/// declared the target's reverse posting is read. The committed posting is
/// read once, and the last of the staged `writes` decides what is left, as
/// the commit applies them. `budget` pays for each posting while it is read.
fn pair_membership(
    engine: &StorageEngine,
    (edge_type, profile): (&str, &CardinalityProfile),
    pair: CountedPair,
    writes: PairWrites,
    staged_points: StagedPoints<'_>,
    budget: Option<&QueryBudget>,
) -> StorageResult<(bool, bool)> {
    let counts_target_only = profile
        .descriptors
        .iter()
        .all(|d| d.direction == Direction::Incoming);
    let (key, member, last) = if counts_target_only {
        let key = encode_adj_key_forward(edge_type, pair.source);
        (key, pair.target.as_raw(), writes.outgoing)
    } else {
        let key = encode_adj_key_reverse(edge_type, pair.target);
        (key, pair.source.as_raw(), writes.incoming)
    };
    let (paid, committed) = committed_posting(engine, &key, budget)?;
    let before = committed.contains(member);
    drop((committed, paid));
    if let Some(after) = last {
        return Ok((before, after));
    }
    let at = (Partition::Adj, key);
    let after = match staged_points.get(&at) {
        Some(written) => {
            let (_paid, written) = posting(&at.1, written.as_deref(), budget)?;
            written.contains(member)
        }
        None => before,
    };
    Ok((before, after))
}

/// How many instances the discriminated pair whose entries stand under
/// `prefix` has, committed now and as the attempt leaves it. The stored
/// entries and the staged ones are in the order of their keys, so they are
/// walked beside each other and nothing of them is kept; each is one more
/// `visited`.
fn pair_entries(
    engine: &StorageEngine,
    prefix: &[u8],
    staged_points: StagedPoints<'_>,
    visited: &mut Option<BatchedWork<'_>>,
) -> StorageResult<PairChange> {
    let mut change = PairChange::default();
    let mut written = staged_records(staged_points, prefix).peekable();
    for guard in engine.prefix_scan(Partition::EdgeProp, prefix)? {
        count_visited(visited)?;
        // A row that cannot be read is not a row that is absent.
        let key = guard.key()?;
        while let Some((_, value)) = written.next_if(|(staged, _)| *staged < &*key) {
            count_visited(visited)?;
            change.note(false, value.is_some());
        }
        let kept = match written.next_if(|(staged, _)| *staged == &*key) {
            Some((_, value)) => value.is_some(),
            None => true,
        };
        change.note(true, kept);
    }
    for (_, value) in written {
        count_visited(visited)?;
        change.note(false, value.is_some());
    }
    Ok(change)
}

/// The most keys naming one edge type that are held at once while a pair of it
/// is counted: the prefix its instances stand under, the copy the staged ones
/// are looked up from, and the key of a count.
const PAIR_KEYS: u64 = 3;

impl<'b> CommitCounts<'b> {
    /// Derive the changes to the counts from the pairs' state now. Called once
    /// the commit's claims are reserved, so no other count of these pairs can
    /// land in between; `Err` carries why a pair cannot be counted, and the
    /// commit is refused for it. `budget` ends a count of many instances and
    /// pays for what it makes, before it is made.
    pub(crate) fn derive_changes(
        &mut self,
        engine: &StorageEngine,
        staged_points: StagedPoints<'_>,
        budget: Option<&'b QueryBudget>,
    ) -> StorageResult<Result<(), String>> {
        /// What each change takes in the table of them beside its key.
        const SLOT: u64 = grown_bytes::<(Vec<u8>, i64)>();

        for replaced in &self.replaced {
            let (_paid, now) = committed_posting(engine, &replaced.key, budget)?;
            if now.as_slice() != replaced.held.as_slice() {
                return Ok(Err(format!(
                    "the adjacency {} changed while this commit was dropping it",
                    crate::error::printable_key(&replaced.key)
                )));
            }
        }

        // The keys of every pair are made in this one after another.
        let longest = self.types.iter().map(|(name, _)| key_room(name)).max();
        let _keys = paid(budget, PAIR_KEYS * longest.unwrap_or(0))?;
        let mut key = Vec::new();
        let mut visited = budget.map(BatchedWork::new);
        for (&pair, &writes) in &self.pairs {
            count_visited(&mut visited)?;
            let (edge_type, profile) = &self.types[pair.counted];
            let (before, after) = pair_membership(
                engine,
                (edge_type, profile),
                pair,
                writes,
                staged_points,
                budget,
            )?;
            let change = if profile.discriminated {
                let prefix = temporal_edgeprop_pair_prefix(edge_type, pair.source, pair.target);
                pair_entries(engine, &prefix, staged_points, &mut visited)?
            } else {
                // The pair's adjacency is its one instance.
                let mut change = PairChange::default();
                change.note(before, after);
                change
            };
            // An adjacent pair with no instance, or instances with no
            // adjacency, is evidence missing: no count is derived from it.
            if before != (change.before > 0) || after != (change.after > 0) {
                return Ok(Err(format!(
                    "the {edge_type} pair {} -> {} has adjacency and instances that disagree, so \
                     its count cannot be derived",
                    pair.source.as_raw(),
                    pair.target.as_raw()
                )));
            }
            for descriptor in &profile.descriptors {
                let delta = change.delta(descriptor.measure);
                if delta == 0 {
                    continue;
                }
                let node = match descriptor.direction {
                    Direction::Outgoing => pair.source,
                    Direction::Incoming => pair.target,
                };
                key.clear();
                // Exactly, once for the longest name of the commit: a buffer
                // that doubled would take more than is paid for.
                key.reserve_exact(edge_type_key_len(edge_type) + KEY_FRAME);
                descriptor.write_counter_key(node, &mut key);
                let Some(changed) = self.changes.get_mut(&key) else {
                    if let Some(paid) = &mut self.paid {
                        paid.grow(SLOT + key.len() as u64)?;
                    }
                    self.changes.insert(key.clone(), delta);
                    continue;
                };
                let Some(sum) = changed.checked_add(delta) else {
                    return Ok(Err(format!(
                        "the change to the {edge_type} count of node {} leaves the counter's range",
                        node.as_raw()
                    )));
                };
                *changed = sum;
            }
        }
        hand_over(visited)?;
        Ok(Ok(()))
    }

    /// The changes derived so far.
    pub(crate) fn changes(&self) -> &CountChanges {
        &self.changes
    }

    /// The changes, for the unit that carries them; this goes on paying for
    /// them.
    pub(crate) fn take_changes(&mut self) -> CountChanges {
        std::mem::take(&mut self.changes)
    }
}

/// `bytes` reserved from `budget`, given back when the charge is dropped.
fn paid(budget: Option<&QueryBudget>, bytes: u64) -> StorageResult<Option<MemoryCharge<'_>>> {
    Ok(budget.map(|budget| budget.reserve(bytes)).transpose()?)
}

/// The descriptor kept for `edge_type` over `direction` and `measure`, once
/// its counts are covered, `paid` paying for the profile it is read from.
fn covered_descriptor(
    engine: &StorageEngine,
    edge_type: &str,
    direction: Direction,
    measure: CardinalityMeasure,
    paid: Option<&mut MemoryCharge<'_>>,
) -> StorageResult<Option<CardinalityDescriptor>> {
    let Some(profile) = load_profile(engine, edge_type, paid)? else {
        return Ok(None);
    };
    let Some(descriptor) = profile
        .descriptors
        .into_iter()
        .find(|d| d.direction == direction && d.measure == measure)
    else {
        return Ok(None);
    };
    if engine
        .get(Partition::Schema, &descriptor.coverage_key())?
        .is_none()
    {
        return Ok(None);
    }
    Ok(Some(descriptor))
}

/// The change the attempt stages to the covered count of `measure` over the
/// scope of `node`; `None` when no covered count is kept for the scope.
/// `budget` pays for the profile and the keys while they are read.
pub(crate) fn kept_change(
    engine: &StorageEngine,
    node: NodeId,
    edge_type: &str,
    direction: Direction,
    measure: CardinalityMeasure,
    staged_counts: &FxHashMap<Vec<u8>, i64>,
    budget: Option<&QueryBudget>,
) -> StorageResult<Option<i64>> {
    let mut paid = paid(budget, key_room(edge_type))?;
    let found = covered_descriptor(engine, edge_type, direction, measure, paid.as_mut())?;
    let Some(descriptor) = found else {
        return Ok(None);
    };
    Ok(Some(
        staged_counts
            .get(&descriptor.counter_key(node))
            .copied()
            .unwrap_or(0),
    ))
}

/// The kept count of `measure` over the scope of `node`, in the post-state
/// the attempt leaves: the committed count plus the change it stages.
/// `Ok(None)` when no covered count is kept for the scope, and the caller
/// enumerates instead. A count below zero, or one the staged change carries
/// out of range, is `Err`: it is corruption, never a count. `budget` pays for
/// the profile and the keys while they are read.
pub(crate) fn kept_count(
    engine: &StorageEngine,
    node: NodeId,
    edge_type: &str,
    direction: Direction,
    measure: CardinalityMeasure,
    staged_counts: &FxHashMap<Vec<u8>, i64>,
    budget: Option<&QueryBudget>,
) -> StorageResult<Option<Result<u64, String>>> {
    let mut paid = paid(budget, key_room(edge_type))?;
    let found = covered_descriptor(engine, edge_type, direction, measure, paid.as_mut())?;
    let Some(descriptor) = found else {
        return Ok(None);
    };
    let key = descriptor.counter_key(node);
    let committed = match engine.get(Partition::Counter, &key)? {
        Some(bytes) => crate::engine::merge::decode_counter(&bytes).map_err(|_| {
            StorageError::Serialization(format!(
                "cardinality count {}: holds {} bytes, expected 8",
                crate::error::printable_key(&key),
                bytes.len()
            ))
        })?,
        // Covered, so an absent count is a proved zero: the rebuild wrote
        // every non-zero one and every change since went through here.
        None => 0,
    };
    let staged = staged_counts.get(&key).copied().unwrap_or(0);
    Ok(Some(match committed.checked_add(staged) {
        Some(value) => u64::try_from(value).map_err(|_| {
            format!(
                "the {edge_type} count of node {} is {value}, below zero",
                node.as_raw()
            )
        }),
        None => Err(format!(
            "the {edge_type} count of node {} leaves the counter's range",
            node.as_raw()
        )),
    }))
}

/// Both measures of one incident scope over the post-state the attempt
/// leaves, by enumeration: neighbours from the adjacency, instances from it
/// for a single-edge type and from the pair entries for a discriminated one.
/// `None` when the scope cannot be counted exactly here: a temporal type,
/// whose bound holds over valid time, or a discriminated pair that is
/// adjacent with no identity behind it, which is evidence missing. `budget`
/// pays for the neighbours and the definition, and ends a count of many
/// instances.
pub(crate) fn enumerated_count(
    engine: &StorageEngine,
    node: NodeId,
    edge_type: &str,
    direction: Direction,
    staged: StagedAdj<'_>,
    staged_points: StagedPoints<'_>,
    budget: Option<&QueryBudget>,
) -> StorageResult<Option<IncidentCount>> {
    // The scope's key, held to the end, beside those of a pair.
    let _keys = paid(budget, (1 + PAIR_KEYS) * key_room(edge_type))?;
    let key = match direction {
        Direction::Outgoing => encode_adj_key_forward(edge_type, node),
        Direction::Incoming => encode_adj_key_reverse(edge_type, node),
    };
    let (_paid, neighbours) = post_posting(engine, &key, staged, staged_points, budget)?;
    let definition = Definition::of(engine, None, edge_type, budget)?;
    let shape = IdentityShape::of(definition.as_ref().map(|d| &d.schema));
    let neighbouring = neighbours.len() as u64;
    let instances = match shape {
        IdentityShape::Temporal if neighbours.is_empty() => 0,
        IdentityShape::Temporal => return Ok(None),
        IdentityShape::Single => neighbouring,
        IdentityShape::Discriminated => {
            let mut visited = budget.map(BatchedWork::new);
            let mut instances = 0;
            for neighbour in neighbours.iter() {
                count_visited(&mut visited)?;
                let (source, target) = pair_of(direction, node, neighbour);
                let prefix = temporal_edgeprop_pair_prefix(edge_type, source, target);
                let entries = pair_entries(engine, &prefix, staged_points, &mut visited)?;
                if entries.after == 0 {
                    return Ok(None);
                }
                instances += entries.after;
            }
            hand_over(visited)?;
            instances
        }
    };
    Ok(Some(IncidentCount {
        instances,
        neighbours: neighbouring,
    }))
}

/// Decode the definition of an edge type stored at `key`.
pub(crate) fn decode_edge_type(
    key: &[u8],
    body: &[u8],
) -> StorageResult<coordinode_core::schema::definition::EdgeTypeSchema> {
    coordinode_core::schema::definition::EdgeTypeSchema::from_msgpack(body)
        .map_err(|e| unreadable_edge_type(key, e.to_string()))
}

fn unreadable_edge_type(key: &[u8], detail: String) -> StorageError {
    StorageError::UnreadableCatalog {
        kind: "edge type",
        key: crate::error::printable_key(key),
        detail,
    }
}

/// What `decode` makes of the key and the body of `edge_type`'s definition:
/// the committed one or, given the attempt's `staged` writes, the one it
/// leaves. `None` for a type with none.
pub(crate) fn read_edge_type<T>(
    engine: &StorageEngine,
    staged: Option<StagedPoints<'_>>,
    edge_type: &str,
    decode: impl FnOnce(&[u8], &[u8]) -> StorageResult<T>,
) -> StorageResult<Option<T>> {
    use coordinode_core::schema::definition::{
        encode_edge_type_current_revision_key, encode_edge_type_schema_key,
    };

    let pointer_key = encode_edge_type_current_revision_key(edge_type);
    let revision = read_schema_record(engine, staged, pointer_key, |key, pointer| {
        let revision = pointer.try_into().map_err(|_| {
            unreadable_edge_type(
                key,
                format!("the pointer is {} bytes, not 8", pointer.len()),
            )
        })?;
        Ok(u64::from_be_bytes(revision))
    })?;
    let Some(revision) = revision else {
        return Ok(None);
    };
    let body_key = encode_edge_type_schema_key(edge_type, revision);
    match read_schema_record(engine, staged, body_key, decode)? {
        Some(read) => Ok(Some(read)),
        None => Err(unreadable_edge_type(
            &encode_edge_type_current_revision_key(edge_type),
            format!("it points at revision {revision}, which is not stored"),
        )),
    }
}

/// What `read` makes of the Schema record at `key`, the attempt's own
/// `staged` write of it over the stored one; `None` when it is not there.
fn read_schema_record<T>(
    engine: &StorageEngine,
    staged: Option<StagedPoints<'_>>,
    key: Vec<u8>,
    read: impl FnOnce(&[u8], &[u8]) -> StorageResult<T>,
) -> StorageResult<Option<T>> {
    let at = (Partition::Schema, key);
    if let Some(written) = staged.and_then(|staged| staged.get(&at)) {
        return written
            .as_deref()
            .map(|value| read(&at.1, value))
            .transpose();
    }
    engine
        .get(Partition::Schema, &at.1)?
        .map(|value| read(&at.1, &value))
        .transpose()
}

/// What a [`rebuild`] reconciled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rebuilt {
    /// Scopes whose count is not zero.
    pub scopes: u64,
    /// Scopes whose kept count differed from the stored edges and was
    /// corrected.
    pub corrected: u64,
}

/// Reconcile `descriptor`'s counts with the stored edges and cover them, in
/// `txn`'s commit.
///
/// Every scope's exact count and its kept count are read at one complete
/// snapshot, and the difference is staged as a change to the count. Commits
/// landing after the snapshot add their own changes, which the counts are
/// merged with, so the result is exact whatever order the two land in. The
/// coverage marker is written in the same unit, conditioned on its absence,
/// so two rebuilds of one descriptor cannot both correct it.
///
/// Precondition: the descriptor is committed, and every transaction open
/// when it landed has finished
/// ([`StorageEngine::await_transactions_through`](crate::engine::core::StorageEngine::await_transactions_through)).
/// A commit that read the
/// profile before the descriptor existed stages no change; one that lands
/// after the snapshot without its change would be missed by the
/// correction.
///
/// # Errors
///
/// A stored posting, entry or count does not decode; a discriminated pair is
/// adjacent with no instance, whose count cannot be built; a correction
/// leaves the counter's range; or the reads fail.
pub fn rebuild(
    txn: &mut Transaction<'_>,
    descriptor: &CardinalityDescriptor,
) -> StorageResult<Rebuilt> {
    let engine = txn.engine();
    let profile = load_profile(engine, &descriptor.edge_type, None)?;
    let discriminated = match &profile {
        Some(profile) if profile.descriptors.contains(descriptor) => profile.discriminated,
        _ => {
            return Err(StorageError::InvalidConfig(format!(
                "edge type '{}' does not declare this cardinality constraint",
                descriptor.edge_type
            )));
        }
    };
    let (snapshot, _pin) = engine.pin_latest_snapshot();

    let side = match descriptor.direction {
        Direction::Outgoing => AdjDirection::Out,
        Direction::Incoming => AdjDirection::In,
    };
    let prefix = adj_key_prefix(&descriptor.edge_type, side);

    let mut exact: FxHashMap<NodeId, u64> = FxHashMap::default();
    for guard in engine.snapshot_prefix_iter(&snapshot, Partition::Adj, &prefix)? {
        let (key, value) = guard.into_inner()?;
        let Some((_, direction, node)) = adj_parts(&key) else {
            return Err(StorageError::Serialization(format!(
                "{} is not an adjacency key",
                crate::error::printable_key(&key)
            )));
        };
        let (_, members) = posting(&key, Some(&value), None)?;
        let mut found = Vec::with_capacity(members.len());
        for raw in members.as_slice() {
            let neighbour = NodeId::from_raw(*raw);
            if !discriminated {
                found.push(IncidentInstance {
                    neighbour,
                    key: InstanceKey::new(),
                });
                continue;
            }
            let (source, target) = pair_of(direction, node, *raw);
            let entry_prefix = temporal_edgeprop_pair_prefix(&descriptor.edge_type, source, target);
            let before = found.len();
            for entry in
                engine.snapshot_prefix_iter(&snapshot, Partition::EdgeProp, &entry_prefix)?
            {
                let entry_key = entry.key()?;
                found.push(IncidentInstance {
                    neighbour,
                    key: entry_key[entry_prefix.len()..].to_vec(),
                });
            }
            if found.len() == before {
                return Err(StorageError::Serialization(format!(
                    "the {} pair {} -> {} is adjacent with no instance, so its count \
                     cannot be built",
                    descriptor.edge_type,
                    source.as_raw(),
                    target.as_raw()
                )));
            }
        }
        let count = IncidentCount::of_set(found).of(descriptor.measure);
        if count > 0 {
            exact.insert(node, count);
        }
    }

    let mut kept: FxHashMap<NodeId, i64> = FxHashMap::default();
    let counter_prefix = descriptor.counter_prefix();
    for guard in engine.snapshot_prefix_iter(&snapshot, Partition::Counter, &counter_prefix)? {
        let (key, value) = guard.into_inner()?;
        let node = descriptor.counter_node(&key).ok_or_else(|| {
            StorageError::Serialization(format!(
                "{} is not a cardinality count key",
                crate::error::printable_key(&key)
            ))
        })?;
        let value = crate::engine::merge::decode_counter(&value).map_err(|_| {
            StorageError::Serialization(format!(
                "cardinality count {}: holds {} bytes, expected 8",
                crate::error::printable_key(&key),
                value.len()
            ))
        })?;
        kept.insert(node, value);
    }

    let mut rebuilt = Rebuilt {
        scopes: exact.len() as u64,
        corrected: 0,
    };
    let mut nodes: Vec<NodeId> = exact.keys().chain(kept.keys()).copied().collect();
    nodes.sort_unstable();
    nodes.dedup();
    for node in nodes {
        let want = i64::try_from(exact.get(&node).copied().unwrap_or(0)).map_err(|_| {
            StorageError::Serialization(format!(
                "the {} count of node {} does not fit a counter",
                descriptor.edge_type,
                node.as_raw()
            ))
        })?;
        let have = kept.get(&node).copied().unwrap_or(0);
        let correction = want.checked_sub(have).ok_or_else(|| {
            StorageError::Serialization(format!(
                "the {} count of node {} cannot be corrected within the counter's range",
                descriptor.edge_type,
                node.as_raw()
            ))
        })?;
        if correction != 0 {
            txn.push_counter_delta(&descriptor.counter_key(node), correction);
            rebuilt.corrected += 1;
        }
    }
    let marker = descriptor.coverage_key();
    txn.expect_condition(Partition::Schema, &marker, None)?;
    txn.put(Partition::Schema, &marker, b"")?;
    Ok(rebuilt)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests;
