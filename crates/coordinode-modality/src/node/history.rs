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
