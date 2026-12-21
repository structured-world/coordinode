//! Writing and resolving the canonical history of temporal nodes in its
//! physical form ([`coordinode_core::graph::node_history`]).
//!
//! A commit writes the states it asserts of one node into blocks of its own,
//! keyed by its commit timestamp, and one directory entry per assertion
//! naming the block entry. The directory entry's key carries the commit, so
//! a reader finds a block of the commit's own generation from the entry's
//! key alone.

use std::collections::BTreeMap;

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

fn block_failure(e: BlockError) -> StoreError {
    StoreError::Decode {
        kind: "node history",
        message: e.to_string(),
    }
}

/// The states `txn` already asserts of `node_id`, by valid start, read back
/// from the blocks it staged.
fn staged_states(
    txn: &Transaction,
    shard_id: u16,
    node_id: NodeId,
) -> StoreResult<BTreeMap<i64, Asserted>> {
    let mut states = BTreeMap::new();
    let prefix = block_key_prefix(shard_id, node_id);
    for (_, bytes) in txn.staged_stamped(Partition::NodeHistory, &prefix) {
        let block = HistoryBlock::decode(bytes).map_err(block_failure)?;
        for entry in 0..block.len() {
            let entry = u16::try_from(entry).map_err(|_| block_failure(BlockError::Full))?;
            let valid_from = block.valid_from(entry).map_err(block_failure)?;
            let state = match block
                .state(entry, BlockLimits::DEFAULT)
                .map_err(block_failure)?
            {
                EntryState::State { bounds, record } => Asserted::State(bounds, record),
                EntryState::Removed => Asserted::Removed,
            };
            states.insert(valid_from, state);
        }
    }
    Ok(states)
}

/// One assertion encoded on its own: a block holding it as its only entry,
/// a whole state with no base, so it reconstructs from its own bytes.
fn encode_alone(valid_from: i64, state: &Asserted) -> StoreResult<Vec<u8>> {
    let mut builder = BlockBuilder::new(BlockLimits::DEFAULT);
    match state {
        Asserted::State(bounds, record) => builder.push_anchor(valid_from, None, record, *bounds),
        Asserted::Removed => builder.push_removed(valid_from, None),
    }
    .map_err(block_failure)?;
    builder.encode().map_err(block_failure)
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
    state: Asserted,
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
        txn.put_stamped(
            Partition::NodeHistory,
            &time_record_prefix(shard_id, valid_from, node_id),
            &encode_alone(valid_from, &state)?,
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
/// # Errors
///
/// A storage failure, a history that does not decode, or `txn` without a
/// snapshot to read the history at.
pub(crate) fn relayout(
    txn: &mut Transaction,
    shard_id: u16,
    node_id: NodeId,
    target: HistoryLayout,
) -> StoreResult<usize> {
    let held = read_held(txn, shard_id, node_id)?;
    let mut relayout = Relayout {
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
            by_commit.entry(h.commit).or_default().push(h);
        }
        for (commit, assertions) in by_commit {
            relayout.rebuild_commit(txn, commit, &assertions)?;
        }
    } else {
        relayout.write_time_records(txn, &held)?;
    }
    relayout.drop_unnamed(txn, &held)?;
    Ok(relayout.moved.len())
}

/// An assertion of a node's history, as a relayout reads it: its key, its
/// directory value and its state.
struct Held {
    valid_from: i64,
    commit: u64,
    value: DirectoryValue,
    state: Asserted,
}

/// A history that does not decode.
fn undecodable_history(message: &str) -> StoreError {
    StoreError::Decode {
        kind: "node history",
        message: message.to_owned(),
    }
}

/// Every assertion of `node_id`'s history at `txn`'s snapshot, with its
/// directory value and its state.
fn read_held(txn: &mut Transaction, shard_id: u16, node_id: NodeId) -> StoreResult<Vec<Held>> {
    let Some(view) = txn.snapshot() else {
        return Err(StoreError::Invariant(
            "a history relayout reads the history at no snapshot".into(),
        ));
    };
    let rows = txn.prefix_scan(
        Partition::NodeHistory,
        &coordinode_core::graph::node::node_history_id_prefix(shard_id, node_id),
    )?;
    let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
    let mut reader = BlockReader::new(txn.engine(), view, &budget);
    let mut held = Vec::with_capacity(rows.len());
    for (key, value) in rows {
        let id = coordinode_core::graph::node::decode_node_history_key(&key)
            .filter(|id| id.shard_id == shard_id && id.node_id == node_id)
            .ok_or_else(|| undecodable_history("a key under a history names no assertion of it"))?;
        let state = reader.resolve(shard_id, node_id, id.valid_from, id.commit, &value)?;
        let value =
            DirectoryValue::decode(&value).map_err(|e| undecodable_history(&e.to_string()))?;
        held.push(Held {
            valid_from: id.valid_from,
            commit: id.commit,
            value,
            state,
        });
    }
    Ok(held)
}

/// The blocks of one commit, filled.
struct FilledBlocks {
    /// The parts, in order.
    parts: Vec<BlockBuilder>,
    /// Where each assertion landed: its valid start, part and entry.
    directory: Vec<(i64, u16, u16)>,
}

/// One relayout of a node's history into `target`.
struct Relayout {
    shard_id: u16,
    node_id: NodeId,
    target: HistoryLayout,
    /// The assertions, by valid start and commit, whose placement changed.
    moved: std::collections::BTreeSet<(i64, u64)>,
    /// The blocks every assertion names once moved, to keep.
    kept_blocks: std::collections::BTreeSet<(u16, u64)>,
}

impl Relayout {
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
                if let DirectoryValue::Block { part, .. } = h.value {
                    self.kept_blocks.insert((part, commit));
                }
            }
            return Ok(());
        }
        let FilledBlocks { parts, directory } = self.fill_blocks(assertions)?;
        for (part, builder) in parts.iter().enumerate() {
            let part = u16::try_from(part).map_err(|_| block_failure(BlockError::Full))?;
            txn.put(
                Partition::NodeHistory,
                &block_key(self.shard_id, self.node_id, part, commit),
                &builder.encode().map_err(block_failure)?,
            )?;
            self.kept_blocks.insert((part, commit));
        }
        for (valid_from, part, entry) in directory {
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
    /// already.
    fn fill_blocks(&mut self, assertions: &[&Held]) -> StoreResult<FilledBlocks> {
        let mut parts: Vec<BlockBuilder> = vec![BlockBuilder::new(BlockLimits::DEFAULT)];
        let mut directory = Vec::with_capacity(assertions.len());
        for h in assertions {
            let push = |builder: &mut BlockBuilder| match &h.state {
                Asserted::State(bounds, record) => {
                    builder.push_state(h.valid_from, None, record, *bounds)
                }
                Asserted::Removed => builder.push_removed(h.valid_from, None),
            };
            let last = parts.len() - 1;
            match push(&mut parts[last]) {
                Err(BlockError::Full) if !parts[last].is_empty() => {
                    parts.push(BlockBuilder::new(BlockLimits::DEFAULT));
                    let last = parts.len() - 1;
                    push(&mut parts[last]).map_err(block_failure)?;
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
            if self.placed(&h.value) {
                continue;
            }
            txn.put(
                Partition::NodeHistory,
                &time_record_key(shard_id, h.valid_from, node_id, h.commit),
                &encode_alone(h.valid_from, &h.state)?,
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
        for (key, _) in
            txn.prefix_scan(Partition::NodeHistory, &block_key_prefix(shard_id, node_id))?
        {
            let (_, _, part, generation) =
                coordinode_core::graph::node_history::decode_block_key(&key).ok_or_else(|| {
                    undecodable_history("a key under a node's blocks names no block")
                })?;
            if !self.kept_blocks.contains(&(part, generation)) {
                txn.delete(Partition::NodeHistory, &key)?;
            }
        }
        for h in held {
            let record = time_record_key(shard_id, h.valid_from, node_id, h.commit);
            if self.target.uses_blocks()
                && txn
                    .read_untracked(Partition::NodeHistory, &record)?
                    .is_some()
            {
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
    state: Asserted,
) -> StoreResult<()> {
    let mut states = staged_states(txn, shard_id, node_id)?;
    states.insert(valid_from, state);
    let old_parts = txn
        .staged_stamped(Partition::NodeHistory, &block_key_prefix(shard_id, node_id))
        .count();

    // The blocks, filled in valid start order, a new part when one is full.
    let mut parts: Vec<BlockBuilder> = vec![BlockBuilder::new(BlockLimits::DEFAULT)];
    let mut directory: Vec<(i64, DirectoryValue)> = Vec::with_capacity(states.len());
    for (start, asserted) in &states {
        let push = |builder: &mut BlockBuilder| match asserted {
            Asserted::State(bounds, record) => builder.push_state(*start, None, record, *bounds),
            Asserted::Removed => builder.push_removed(*start, None),
        };
        let last = parts.len() - 1;
        let builder = &mut parts[last];
        let pushed = match push(builder) {
            Err(BlockError::Full) if !builder.is_empty() => {
                parts.push(BlockBuilder::new(BlockLimits::DEFAULT));
                let last = parts.len() - 1;
                push(&mut parts[last])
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
        txn.put_stamped(
            Partition::NodeHistory,
            &block_part_prefix(shard_id, node_id, part),
            &builder.encode().map_err(block_failure)?,
        )?;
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
/// its bytes charged to the budget for as long as it is kept.
pub(crate) struct BlockReader<'e, 'b> {
    engine: &'e StorageEngine,
    view: lsm_tree::SeqNo,
    held: BTreeMap<(u16, NodeId, u16, u64), bytes::Bytes>,
    charge: coordinode_core::budget::MemoryCharge<'b>,
}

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
    /// version of `node_id` at `valid_from` names, `value` as stored.
    ///
    /// # Errors
    ///
    /// A storage failure; a directory value, block or entry that does not
    /// decode or names a block that is not there, or an entry stating
    /// another version.
    pub(crate) fn resolve(
        &mut self,
        shard_id: u16,
        node_id: NodeId,
        valid_from: i64,
        commit: u64,
        value: &[u8],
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
                    return self.resolve_time_record(shard_id, node_id, valid_from, commit);
                }
            };
        let slot = (shard_id, node_id, part, generation);
        if !self.held.contains_key(&slot) {
            let bytes = self
                .engine
                .snapshot_get(
                    &self.view,
                    Partition::NodeHistory,
                    &block_key(shard_id, node_id, part, generation),
                )?
                .ok_or_else(|| undecodable("a directory entry names a block that is not there"))?;
            self.charge.grow(bytes.len() as u64)?;
            self.held.insert(slot, bytes);
        }
        let bytes = &self.held[&slot];
        let block = HistoryBlock::decode(bytes).map_err(block_failure)?;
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
        Ok(
            match block
                .state(entry, BlockLimits::DEFAULT)
                .map_err(block_failure)?
            {
                EntryState::State { bounds, record } => Asserted::State(bounds, record),
                EntryState::Removed => Asserted::Removed,
            },
        )
    }

    /// The state of the assertion by `commit` of the version of `node_id` at
    /// `valid_from` from its independent record (the `time` layout). Read
    /// and decoded on its own: no other assertion shares its bytes.
    fn resolve_time_record(
        &mut self,
        shard_id: u16,
        node_id: NodeId,
        valid_from: i64,
        commit: u64,
    ) -> StoreResult<Asserted> {
        let undecodable = |message: &str| StoreError::Decode {
            kind: "node history",
            message: message.to_owned(),
        };
        let bytes = self
            .engine
            .snapshot_get(
                &self.view,
                Partition::NodeHistory,
                &time_record_key(shard_id, valid_from, node_id, commit),
            )?
            .ok_or_else(|| {
                undecodable("a directory entry names a time record that is not there")
            })?;
        self.charge.grow(bytes.len() as u64)?;
        let block = HistoryBlock::decode(&bytes).map_err(block_failure)?;
        if block.len() != 1 || block.valid_from(0).map_err(block_failure)? != valid_from {
            return Err(undecodable(
                "a time record holds another version, or more than one",
            ));
        }
        let state = match block
            .state(0, BlockLimits::DEFAULT)
            .map_err(block_failure)?
        {
            EntryState::State { bounds, record } => Asserted::State(bounds, record),
            EntryState::Removed => Asserted::Removed,
        };
        // The record is not kept: the charge for its bytes goes with them.
        self.charge.shrink(bytes.len() as u64);
        Ok(state)
    }
}
