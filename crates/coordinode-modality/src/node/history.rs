//! Writing and resolving the canonical history of temporal nodes in its
//! physical form ([`coordinode_core::graph::node_history`]).
//!
//! A commit writes the states it asserts of one node into blocks of its own,
//! keyed by its commit timestamp, and one directory entry per assertion
//! naming the block entry. The directory entry's key carries the commit, so
//! a reader finds a block of the commit's own generation from the entry's
//! key alone.

use std::collections::BTreeMap;

use coordinode_core::budget::{BatchedWork, MemoryCharge, QueryBudget};
use coordinode_core::graph::node::{NodeId, NodeRecord, VersionBounds, encode_node_history_prefix};
use coordinode_core::graph::node_history::{
    BlockBuilder, BlockError, BlockLimits, DirectoryValue, EntryState, Generation, HistoryBlock,
    HistoryLayout, block_key, block_key_prefix, block_part_prefix, time_index_prefix,
    time_record_key, time_record_prefix,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;

use crate::error::{StoreError, StoreResult};

/// The state one assertion states: a whole state with its bounds, or the
/// removal of the version.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Asserted {
    /// The version's whole state.
    State(VersionBounds, NodeRecord),
    /// The version is removed.
    Removed,
}

/// [`Asserted`] of a state someone else holds.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Assertion<'r> {
    /// The version's whole state.
    State(VersionBounds, &'r NodeRecord),
    /// The version is removed.
    Removed,
}

impl Asserted {
    fn borrowed(&self) -> Assertion<'_> {
        match self {
            Self::State(bounds, record) => Assertion::State(*bounds, record),
            Self::Removed => Assertion::Removed,
        }
    }
}

fn block_failure(e: BlockError) -> StoreError {
    StoreError::Decode {
        kind: "node history",
        message: e.to_string(),
    }
}

/// What the first entry of a tree of `T` takes: a node with room for eleven.
const fn first_in_tree<T>() -> u64 {
    (12 * core::mem::size_of::<T>() + 16) as u64
}

/// What each state a node's blocks are rebuilt from takes in the lists that
/// name it, whatever it holds: a tree node is five elevenths full at least,
/// beside the nodes above it, a list at most twice what it holds.
const LISTED: u64 = 3
    * (core::mem::size_of::<(i64, Asserted)>()
        + core::mem::size_of::<(i64, Assertion<'_>)>()
        + core::mem::size_of::<(i64, DirectoryValue)>()) as u64;

/// What the lists of the states a node's blocks are rebuilt from take beside
/// [`LISTED`]: the first node of the tree of those staged, and of the one
/// they stand in with the state being staged.
const FIRST_STAGED: u64 = first_in_tree::<(i64, Asserted)>();
const FIRST_REBUILT: u64 = first_in_tree::<(i64, Assertion<'_>)>()
    + (core::mem::size_of::<(i64, DirectoryValue)>() + core::mem::size_of::<BlockBuilder<'_>>())
        as u64;
/// What a block builder takes in the list of a commit's blocks, which doubles.
const PART: u64 = 4 * core::mem::size_of::<BlockBuilder<'_>>() as u64;

/// The block in `bytes`, and the payment on `budget` for the list of its
/// entries, made before the list is.
fn parse<'a, 'b>(
    bytes: &'a [u8],
    budget: &'b QueryBudget,
) -> StoreResult<(HistoryBlock<'a>, MemoryCharge<'b>)> {
    let parsing = budget.reserve(HistoryBlock::decode_takes(bytes) as u64)?;
    Ok((HistoryBlock::decode(bytes).map_err(block_failure)?, parsing))
}

/// Units of work reading, copying or encoding `bytes` counts beside the
/// assertion they are of: a large state is as much work as many small ones.
fn volume(bytes: u64) -> u64 {
    bytes >> 10
}

/// The state `entry` of `block` states. `held` pays, before it is decoded,
/// for what it holds past its own struct.
fn decode_state(
    block: &HistoryBlock<'_>,
    entry: u16,
    held: Option<&mut MemoryCharge<'_>>,
) -> StoreResult<Asserted> {
    let decode = || -> StoreResult<Asserted> {
        Ok(
            match block
                .state(entry, BlockLimits::DEFAULT)
                .map_err(block_failure)?
            {
                EntryState::State { bounds, record } => Asserted::State(bounds, record),
                EntryState::Removed => Asserted::Removed,
            },
        )
    };
    let Some(held) = held else {
        return decode();
    };
    let bound = block
        .state_bound(entry, BlockLimits::DEFAULT)
        .map_err(block_failure)? as u64;
    held.grow(bound)?;
    let state = decode()?;
    let kept = match &state {
        Asserted::State(_, record) => {
            record.held_bytes() - core::mem::size_of::<NodeRecord>() as u64
        }
        Asserted::Removed => 0,
    };
    let over = bound.checked_sub(kept).ok_or_else(|| {
        StoreError::Invariant(format!(
            "a node state holds more than its bound of {bound} bytes"
        ))
    })?;
    held.shrink(over);
    Ok(state)
}

/// What encoding `state` takes besides its bytes, reserved on `budget`.
fn sorting<'b>(
    budget: Option<&'b QueryBudget>,
    state: Assertion<'_>,
) -> StoreResult<Option<MemoryCharge<'b>>> {
    let (Some(budget), Assertion::State(_, record)) = (budget, state) else {
        return Ok(None);
    };
    match record.sorting_bytes() {
        0 => Ok(None),
        bytes => Ok(Some(budget.reserve(bytes as u64)?)),
    }
}

/// The states `txn` already asserts of `node_id` but the one starting at
/// `replaced`, by valid start, read back from the blocks it staged; `held`
/// pays for each before it is.
fn staged_states(
    txn: &Transaction,
    shard_id: u16,
    node_id: NodeId,
    replaced: i64,
    mut held: Option<&mut MemoryCharge<'_>>,
) -> StoreResult<BTreeMap<i64, Asserted>> {
    let mut states = BTreeMap::new();
    let prefix = block_key_prefix(shard_id, node_id);
    for (_, bytes) in txn.staged_stamped(Partition::NodeHistory, &prefix) {
        let (block, _parsing) = match held.as_deref() {
            Some(held) => {
                let (block, parsing) = parse(bytes, held.budget())?;
                (block, Some(parsing))
            }
            None => (HistoryBlock::decode(bytes).map_err(block_failure)?, None),
        };
        for entry in 0..block.len() {
            let entry = u16::try_from(entry).map_err(|_| block_failure(BlockError::Full))?;
            let valid_from = block.valid_from(entry).map_err(block_failure)?;
            if valid_from == replaced {
                continue;
            }
            if let Some(held) = held.as_deref_mut() {
                let first = if states.is_empty() { FIRST_STAGED } else { 0 };
                held.grow(LISTED + first)?;
            }
            states.insert(
                valid_from,
                decode_state(&block, entry, held.as_deref_mut())?,
            );
        }
    }
    Ok(states)
}

/// One assertion on its own: a block holding it as its only entry, a whole
/// state with no base, so it reconstructs from its own bytes.
fn alone(valid_from: i64, state: Assertion<'_>) -> StoreResult<BlockBuilder<'_>> {
    let mut builder = BlockBuilder::new(BlockLimits::DEFAULT);
    match state {
        Assertion::State(bounds, record) => builder.push_anchor(valid_from, None, record, bounds),
        Assertion::Removed => builder.push_removed(valid_from, None),
    }
    .map_err(block_failure)?;
    Ok(builder)
}

/// Add `state` of the version starting at `valid_from` to a block.
fn push<'r>(
    builder: &mut BlockBuilder<'r>,
    valid_from: i64,
    state: Assertion<'r>,
) -> Result<(), BlockError> {
    match state {
        Assertion::State(bounds, record) => builder.push_state(valid_from, None, record, bounds),
        Assertion::Removed => builder.push_removed(valid_from, None),
    }
}

/// Stage `block` under `prefix` and the commit's timestamp, paid for before
/// it is encoded.
fn put_block(txn: &mut Transaction, prefix: &[u8], block: &BlockBuilder<'_>) -> StoreResult<()> {
    txn.put_stamped_encoded(Partition::NodeHistory, prefix, block.bytes(), |_| {
        block.encode().map_err(block_failure)
    })
}

/// Stage in `txn` that it asserts `state` of the version of `node_id`
/// starting at `valid_from`, in the history layout `layout` of the node's
/// type. One commit asserts one state per version, the last one staged.
///
/// - `entity` and `both`: the states it asserts of the node so far, this one
///   replacing an earlier one at the same start, rewritten into the blocks of
///   its own commit, with a directory entry per assertion naming its entry;
///   `both` adds a time-ordered index entry per assertion.
/// - `time`: the assertion as an independent record under its time-ordered
///   key, and a directory entry saying so.
pub(crate) fn stage(
    txn: &mut Transaction,
    shard_id: u16,
    node_id: NodeId,
    valid_from: i64,
    state: Assertion<'_>,
    layout: HistoryLayout,
) -> StoreResult<()> {
    if layout.uses_blocks() {
        stage_in_blocks(txn, shard_id, node_id, valid_from, state)?;
        if layout == HistoryLayout::Both {
            txn.put_stamped(
                Partition::NodeHistory,
                &time_index_prefix(shard_id, valid_from, node_id),
                &[],
            )?;
        }
    } else {
        let budget = txn.write_budget();
        let _sorting = sorting(budget.as_deref(), state)?;
        put_block(
            txn,
            &time_record_prefix(shard_id, valid_from, node_id),
            &alone(valid_from, state)?,
        )?;
        txn.put_stamped(
            Partition::NodeHistory,
            &encode_node_history_prefix(shard_id, node_id, valid_from),
            &DirectoryValue::Time.encode(),
        )?;
    }
    // The commit is a new revision of the node's timeline: every copy built
    // from an older one is stale from it on, on every member applying it.
    txn.put_stamped(
        Partition::NodeHistory,
        &coordinode_core::graph::node_history::revision_prefix(shard_id, node_id),
        &[],
    )?;
    Ok(())
}

/// Stage in `txn` moving every assertion of `node_id`'s history that is not
/// in `target` to it, as `txn`'s snapshot holds the history. Returns how many
/// assertions it moved; none when the history is in `target` already.
///
/// A move changes where states live, never what the history asserts: each
/// assertion keeps its key, commit and state, no revision of the timeline is
/// marked, and copies of the node's state stay valid. Blocks are rebuilt per
/// asserting commit, as that commit would have written them (its own
/// generation), so a move needs no generation of its own and repeats to the
/// same bytes. Blocks, records and index entries no assertion names any more
/// are removed; a snapshot older than the move still reads them, as its own
/// directory entries name them.
///
/// The history is held whole while it moves, paid for on the budget that
/// pays for what `txn` stages, and given back when the move is staged. What
/// is done with it counts as work of that budget too, so a move of a long
/// history stops soon after it is cancelled, at any point of it.
///
/// # Errors
///
/// A storage failure, the budget's refusal, a history that does not decode,
/// or `txn` without a snapshot to read the history at.
pub(crate) fn relayout(
    txn: &mut Transaction,
    shard_id: u16,
    node_id: NodeId,
    target: HistoryLayout,
) -> StoreResult<usize> {
    // A caller that set no limit has none.
    let budget = txn
        .write_budget()
        .unwrap_or_else(|| std::sync::Arc::new(QueryBudget::new(u64::MAX)));
    let budget = &*budget;
    let mut charge = budget.empty_charge();
    let mut work = BatchedWork::new(budget);
    let held = read_held(txn, shard_id, node_id, &mut work, &mut charge)?;
    let mut relayout = Relayout {
        budget,
        work,
        shard_id,
        node_id,
        target,
        moved: std::collections::BTreeSet::new(),
        kept_blocks: std::collections::BTreeSet::new(),
    };
    if target.uses_blocks() {
        // Per asserting commit, its assertions in valid start order.
        let mut by_commit: BTreeMap<u64, Vec<&Held>> = BTreeMap::new();
        for h in &held {
            relayout.work.add(1)?;
            by_commit.entry(h.commit).or_default().push(h);
        }
        for (commit, assertions) in by_commit {
            relayout.rebuild_commit(txn, commit, &assertions)?;
        }
    } else {
        relayout.write_time_records(txn, &held)?;
    }
    relayout.drop_unnamed(txn, &held)?;
    let Relayout { work, moved, .. } = relayout;
    work.finish()?;
    Ok(moved.len())
}

/// An assertion of a node's history, as a relayout reads it: its key, its
/// directory value and its state.
struct Held {
    valid_from: i64,
    commit: u64,
    value: DirectoryValue,
    state: Asserted,
}

/// What an assertion takes in the lists of a relayout, whatever its state
/// holds: a tree node is half full at least, a list doubles beside the one it
/// replaces.
const MOVED: u64 = 4
    * (core::mem::size_of::<Held>()
        + core::mem::size_of::<(u64, Vec<&Held>)>()
        + 4 * core::mem::size_of::<&Held>()
        + core::mem::size_of::<(i64, u64)>()
        + core::mem::size_of::<(u16, u64)>()
        + core::mem::size_of::<(i64, u16, u16)>()) as u64;

/// What the lists of a relayout take beside [`MOVED`]: the first node of each
/// tree of theirs.
const FIRST_MOVED: u64 = first_in_tree::<(u64, Vec<&Held>)>()
    + first_in_tree::<(i64, u64)>()
    + first_in_tree::<(u16, u64)>();

/// A history that does not decode.
fn undecodable_history(message: &str) -> StoreError {
    StoreError::Decode {
        kind: "node history",
        message: message.to_owned(),
    }
}

/// Every assertion of `node_id`'s history at `txn`'s snapshot, with its
/// directory value and its state, `charge` paying for each before it is read.
fn read_held(
    txn: &Transaction,
    shard_id: u16,
    node_id: NodeId,
    work: &mut BatchedWork<'_>,
    charge: &mut MemoryCharge<'_>,
) -> StoreResult<Vec<Held>> {
    let budget = work.budget();
    let Some(view) = txn.snapshot() else {
        return Err(StoreError::Invariant(
            "a history relayout reads the history at no snapshot".into(),
        ));
    };
    let mut reader = BlockReader::new(txn.engine(), view, budget);
    let mut held = Vec::new();
    txn.prefix_for_each(
        Partition::NodeHistory,
        &coordinode_core::graph::node::node_history_id_prefix(shard_id, node_id),
        budget,
        |key, value| -> StoreResult<()> {
            let id = coordinode_core::graph::node::decode_node_history_key(key)
                .filter(|id| id.shard_id == shard_id && id.node_id == node_id)
                .ok_or_else(|| {
                    undecodable_history("a key under a history names no assertion of it")
                })?;
            let first = if held.is_empty() { FIRST_MOVED } else { 0 };
            charge.grow(MOVED + first)?;
            let before = charge.bytes();
            let state =
                reader.resolve(shard_id, node_id, id.valid_from, id.commit, value, charge)?;
            work.add(volume(charge.bytes() - before))?;
            let value =
                DirectoryValue::decode(value).map_err(|e| undecodable_history(&e.to_string()))?;
            held.push(Held {
                valid_from: id.valid_from,
                commit: id.commit,
                value,
                state,
            });
            Ok(())
        },
    )?;
    Ok(held)
}

/// The blocks of one commit, filled.
struct FilledBlocks<'h> {
    /// The parts, in order.
    parts: Vec<BlockBuilder<'h>>,
    /// Where each assertion landed: its valid start, part and entry.
    directory: Vec<(i64, u16, u16)>,
}

/// One relayout of a node's history into `target`.
struct Relayout<'b> {
    /// Pays for what the relayout holds.
    budget: &'b QueryBudget,
    /// Counts what it does with the history once read, as work of `budget`.
    work: BatchedWork<'b>,
    shard_id: u16,
    node_id: NodeId,
    target: HistoryLayout,
    /// The assertions, by valid start and commit, whose placement changed.
    moved: std::collections::BTreeSet<(i64, u64)>,
    /// The blocks every assertion names once moved, to keep.
    kept_blocks: std::collections::BTreeSet<(u16, u64)>,
}

impl Relayout<'_> {
    /// Whether an assertion whose directory value is `value` already lives
    /// where the target keeps states.
    fn placed(&self, value: &DirectoryValue) -> bool {
        matches!(
            (self.target.uses_blocks(), value),
            (
                true,
                DirectoryValue::Block {
                    generation: Generation::Own,
                    ..
                },
            ) | (false, DirectoryValue::Time)
        )
    }

    /// Rebuild the blocks of `commit` from its `assertions`, as that commit
    /// would have written them, unless every one of them is in its own
    /// generation's blocks already.
    fn rebuild_commit(
        &mut self,
        txn: &mut Transaction,
        commit: u64,
        assertions: &[&Held],
    ) -> StoreResult<()> {
        if assertions.iter().all(|h| self.placed(&h.value)) {
            for h in assertions {
                self.work.add(1)?;
                if let DirectoryValue::Block { part, .. } = h.value {
                    self.kept_blocks.insert((part, commit));
                }
            }
            return Ok(());
        }
        let mut filling = self.budget.empty_charge();
        let FilledBlocks { parts, directory } = self.fill_blocks(assertions, &mut filling)?;
        for (part, builder) in parts.iter().enumerate() {
            let part = u16::try_from(part).map_err(|_| block_failure(BlockError::Full))?;
            self.work.add(1 + volume(builder.bytes() as u64))?;
            txn.put_encoded(
                Partition::NodeHistory,
                &block_key(self.shard_id, self.node_id, part, commit),
                builder.bytes(),
                |_| builder.encode().map_err(block_failure),
            )?;
            self.kept_blocks.insert((part, commit));
        }
        for (valid_from, part, entry) in directory {
            self.work.add(1)?;
            let mut key = encode_node_history_prefix(self.shard_id, self.node_id, valid_from);
            key.extend_from_slice(&commit.to_be_bytes());
            txn.put(
                Partition::NodeHistory,
                &key,
                &DirectoryValue::Block {
                    generation: Generation::Own,
                    part,
                    entry,
                }
                .encode(),
            )?;
        }
        Ok(())
    }

    /// Fill blocks with `assertions` of one commit in their order, a new
    /// part when one is full, marking as moved each assertion not placed
    /// already. `filling` pays for what the blocks hold until they are
    /// encoded.
    fn fill_blocks<'h>(
        &mut self,
        assertions: &[&'h Held],
        filling: &mut MemoryCharge<'_>,
    ) -> StoreResult<FilledBlocks<'h>> {
        filling.grow(PART)?;
        let mut parts: Vec<BlockBuilder<'h>> = vec![BlockBuilder::new(BlockLimits::DEFAULT)];
        let mut directory = Vec::with_capacity(assertions.len());
        for h in assertions {
            self.work.add(1)?;
            let state = h.state.borrowed();
            let last = parts.len() - 1;
            let record = match state {
                Assertion::State(_, record) => Some(record),
                Assertion::Removed => None,
            };
            filling.grow(parts[last].push_takes(record) as u64)?;
            match push(&mut parts[last], h.valid_from, state) {
                Err(BlockError::Full) if !parts[last].is_empty() => {
                    filling.grow(PART + parts[last].push_takes(record) as u64)?;
                    parts.push(BlockBuilder::new(BlockLimits::DEFAULT));
                    let last = parts.len() - 1;
                    push(&mut parts[last], h.valid_from, state).map_err(block_failure)?;
                }
                other => other.map_err(block_failure)?,
            }
            let last = parts.len() - 1;
            let part = u16::try_from(last).map_err(|_| block_failure(BlockError::Full))?;
            let entry = u16::try_from(parts[last].len() - 1)
                .map_err(|_| block_failure(BlockError::Full))?;
            directory.push((h.valid_from, part, entry));
            if !self.placed(&h.value) {
                self.moved.insert((h.valid_from, h.commit));
            }
        }
        Ok(FilledBlocks { parts, directory })
    }

    /// Give every assertion of `held` not in a time record one.
    fn write_time_records(&mut self, txn: &mut Transaction, held: &[Held]) -> StoreResult<()> {
        let (shard_id, node_id) = (self.shard_id, self.node_id);
        for h in held {
            self.work.add(1)?;
            if self.placed(&h.value) {
                continue;
            }
            let _sorting = sorting(Some(self.budget), h.state.borrowed())?;
            let block = alone(h.valid_from, h.state.borrowed())?;
            self.work.add(volume(block.bytes() as u64))?;
            txn.put_encoded(
                Partition::NodeHistory,
                &time_record_key(shard_id, h.valid_from, node_id, h.commit),
                block.bytes(),
                |_| block.encode().map_err(block_failure),
            )?;
            let mut key = encode_node_history_prefix(shard_id, node_id, h.valid_from);
            key.extend_from_slice(&h.commit.to_be_bytes());
            txn.put(Partition::NodeHistory, &key, &DirectoryValue::Time.encode())?;
            self.moved.insert((h.valid_from, h.commit));
        }
        Ok(())
    }

    /// Remove what no assertion names any more: blocks off `kept_blocks`, and
    /// the time records of assertions now in blocks; and bring the
    /// time-ordered index of `held` to the target, which holds every
    /// assertion in `both` and none otherwise.
    fn drop_unnamed(&mut self, txn: &mut Transaction, held: &[Held]) -> StoreResult<()> {
        let (shard_id, node_id) = (self.shard_id, self.node_id);
        let mut listed = self.budget.empty_charge();
        let mut unnamed: Vec<Vec<u8>> = Vec::new();
        txn.prefix_for_each(
            Partition::NodeHistory,
            &block_key_prefix(shard_id, node_id),
            self.budget,
            |key, _| -> StoreResult<()> {
                let (_, _, part, generation) =
                    coordinode_core::graph::node_history::decode_block_key(key).ok_or_else(
                        || undecodable_history("a key under a node's blocks names no block"),
                    )?;
                if !self.kept_blocks.contains(&(part, generation)) {
                    // The list doubles beside the one it replaces.
                    listed.grow((4 * core::mem::size_of::<Vec<u8>>() + key.len()) as u64)?;
                    unnamed.push(key.to_vec());
                }
                Ok(())
            },
        )?;
        for key in unnamed {
            self.work.add(1)?;
            txn.delete(Partition::NodeHistory, &key)?;
        }
        for h in held {
            self.work.add(1)?;
            if self.target.uses_blocks() && matches!(h.value, DirectoryValue::Time) {
                let record = time_record_key(shard_id, h.valid_from, node_id, h.commit);
                txn.delete(Partition::NodeHistory, &record)?;
            }
            let index = coordinode_core::graph::node_history::time_index_key(
                shard_id,
                h.valid_from,
                node_id,
                h.commit,
            );
            let indexed = txn
                .read_untracked(Partition::NodeHistory, &index)?
                .is_some();
            match (self.target == HistoryLayout::Both, indexed) {
                (true, false) => {
                    txn.put(Partition::NodeHistory, &index, &[])?;
                    self.moved.insert((h.valid_from, h.commit));
                }
                (false, true) => {
                    txn.delete(Partition::NodeHistory, &index)?;
                    self.moved.insert((h.valid_from, h.commit));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// [`stage`] for the layouts that keep states in blocks.
fn stage_in_blocks(
    txn: &mut Transaction,
    shard_id: u16,
    node_id: NodeId,
    valid_from: i64,
    state: Assertion<'_>,
) -> StoreResult<()> {
    // The states of earlier stagings and what refers to them are held beside
    // what the transaction stages, on the budget that pays for that.
    let budget = txn.write_budget();
    let mut held = budget.as_deref().map(|budget| budget.empty_charge());
    let earlier = staged_states(txn, shard_id, node_id, valid_from, held.as_mut())?;
    if let Some(held) = &mut held {
        held.grow(LISTED + FIRST_REBUILT)?;
    }
    let mut states: BTreeMap<i64, Assertion<'_>> = earlier
        .iter()
        .map(|(start, state)| (*start, state.borrowed()))
        .collect();
    states.insert(valid_from, state);
    let old_parts = txn
        .staged_stamped(Partition::NodeHistory, &block_key_prefix(shard_id, node_id))
        .count();

    // The blocks, filled in valid start order, a new part when one is full.
    let mut parts: Vec<BlockBuilder<'_>> = vec![BlockBuilder::new(BlockLimits::DEFAULT)];
    let mut directory: Vec<(i64, DirectoryValue)> = Vec::with_capacity(states.len());
    for (start, asserted) in &states {
        let last = parts.len() - 1;
        let builder = &mut parts[last];
        if let Some(held) = &mut held {
            let record = match asserted {
                Assertion::State(_, record) => Some(*record),
                Assertion::Removed => None,
            };
            held.grow(builder.push_takes(record) as u64)?;
        }
        let pushed = match push(builder, *start, *asserted) {
            Err(BlockError::Full) if !builder.is_empty() => {
                if let Some(held) = &mut held {
                    let record = match asserted {
                        Assertion::State(_, record) => Some(*record),
                        Assertion::Removed => None,
                    };
                    held.grow(PART + builder.push_takes(record) as u64)?;
                }
                parts.push(BlockBuilder::new(BlockLimits::DEFAULT));
                let last = parts.len() - 1;
                push(&mut parts[last], *start, *asserted)
            }
            other => other,
        };
        pushed.map_err(block_failure)?;
        let last = parts.len() - 1;
        directory.push((
            *start,
            DirectoryValue::Block {
                generation: Generation::Own,
                part: u16::try_from(last).map_err(|_| block_failure(BlockError::Full))?,
                entry: u16::try_from(parts[last].len() - 1)
                    .map_err(|_| block_failure(BlockError::Full))?,
            },
        ));
    }
    for (part, builder) in parts.iter().enumerate() {
        let part = u16::try_from(part).map_err(|_| block_failure(BlockError::Full))?;
        put_block(txn, &block_part_prefix(shard_id, node_id, part), builder)?;
    }
    // Parts an earlier staging needed and this one does not.
    for part in parts.len()..old_parts {
        let part = u16::try_from(part).map_err(|_| block_failure(BlockError::Full))?;
        txn.unstage_stamped(
            Partition::NodeHistory,
            &block_part_prefix(shard_id, node_id, part),
        );
    }
    for (start, value) in directory {
        txn.put_stamped(
            Partition::NodeHistory,
            &encode_node_history_prefix(shard_id, node_id, start),
            &value.encode(),
        )?;
    }
    Ok(())
}

/// Reads the blocks directory entries name, at the view `view`, keeping
/// each for the reader's life so a block several entries name is read once,
/// its bytes and its place charged to the budget for as long as it is kept.
/// What reading an entry takes beside them is charged while it is read.
pub(crate) struct BlockReader<'e, 'b> {
    engine: &'e StorageEngine,
    view: lsm_tree::SeqNo,
    held: BTreeMap<BlockSlot, bytes::Bytes>,
    charge: coordinode_core::budget::MemoryCharge<'b>,
}

/// The shard, node, part and generation of a block.
type BlockSlot = (u16, NodeId, u16, u64);

/// What a block kept takes in the tree of them beside its bytes.
const KEPT_BLOCK: u64 = 3 * core::mem::size_of::<(BlockSlot, bytes::Bytes)>() as u64;
const FIRST_KEPT_BLOCK: u64 = first_in_tree::<(BlockSlot, bytes::Bytes)>();

impl<'e, 'b> BlockReader<'e, 'b> {
    pub(crate) fn new(
        engine: &'e StorageEngine,
        view: lsm_tree::SeqNo,
        budget: &'b coordinode_core::budget::QueryBudget,
    ) -> Self {
        Self {
            engine,
            view,
            held: BTreeMap::new(),
            charge: budget.empty_charge(),
        }
    }

    /// The state the directory entry of the assertion by `commit` of the
    /// version of `node_id` at `valid_from` names, `value` as stored. `state`
    /// pays, before it is decoded, for what it holds past its own struct.
    ///
    /// # Errors
    ///
    /// A storage failure; the budget's refusal; a directory value, block or
    /// entry that does not decode or names a block that is not there, or an
    /// entry stating another version.
    pub(crate) fn resolve(
        &mut self,
        shard_id: u16,
        node_id: NodeId,
        valid_from: i64,
        commit: u64,
        value: &[u8],
        state: &mut MemoryCharge<'_>,
    ) -> StoreResult<Asserted> {
        let undecodable = |message: &str| StoreError::Decode {
            kind: "node history",
            message: message.to_owned(),
        };
        let (generation, part, entry) =
            match DirectoryValue::decode(value).map_err(|e| undecodable(&e.to_string()))? {
                DirectoryValue::Block {
                    generation,
                    part,
                    entry,
                } => (
                    match generation {
                        Generation::Own => commit,
                        Generation::Of(generation) => generation,
                    },
                    part,
                    entry,
                ),
                DirectoryValue::Time => {
                    return self.resolve_time_record(shard_id, node_id, valid_from, commit, state);
                }
            };
        let slot = (shard_id, node_id, part, generation);
        if !self.held.contains_key(&slot) {
            // Copied only once it is paid for.
            let (held, charge) = (&mut self.held, &mut self.charge);
            self.engine.with_snapshot_value(
                &self.view,
                Partition::NodeHistory,
                &block_key(shard_id, node_id, part, generation),
                |stored| -> StoreResult<()> {
                    let stored = stored.ok_or_else(|| {
                        undecodable("a directory entry names a block that is not there")
                    })?;
                    let first = if held.is_empty() { FIRST_KEPT_BLOCK } else { 0 };
                    charge.grow(stored.len() as u64 + KEPT_BLOCK + first)?;
                    held.insert(slot, bytes::Bytes::copy_from_slice(stored));
                    Ok(())
                },
            )??;
        }
        let (block, _parsing) = parse(&self.held[&slot], self.charge.budget())?;
        if block.valid_from(entry).map_err(block_failure)? != valid_from {
            return Err(undecodable(
                "a directory entry names a block entry of another version",
            ));
        }
        if let Some(stated) = block.commit(entry).map_err(block_failure)?
            && stated != commit
        {
            return Err(undecodable(
                "a directory entry names a block entry of another assertion",
            ));
        }
        decode_state(&block, entry, Some(state))
    }

    /// The state of the assertion by `commit` of the version of `node_id` at
    /// `valid_from` from its independent record (the `time` layout), decoded
    /// from where it is read: no other assertion shares its bytes.
    fn resolve_time_record(
        &self,
        shard_id: u16,
        node_id: NodeId,
        valid_from: i64,
        commit: u64,
        state: &mut MemoryCharge<'_>,
    ) -> StoreResult<Asserted> {
        let undecodable = |message: &str| StoreError::Decode {
            kind: "node history",
            message: message.to_owned(),
        };
        self.engine.with_snapshot_value(
            &self.view,
            Partition::NodeHistory,
            &time_record_key(shard_id, valid_from, node_id, commit),
            |stored| {
                let stored = stored.ok_or_else(|| {
                    undecodable("a directory entry names a time record that is not there")
                })?;
                let (block, _parsing) = parse(stored, self.charge.budget())?;
                if block.len() != 1 || block.valid_from(0).map_err(block_failure)? != valid_from {
                    return Err(undecodable(
                        "a time record holds another version, or more than one",
                    ));
                }
                decode_state(&block, 0, Some(state))
            },
        )?
    }
}
