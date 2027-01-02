//! The physical form of the canonical history of temporal nodes.
//!
//! The directory of a temporal node maps each assertion, keyed by the node,
//! the valid start of the state it states and the commit that asserted it
//! ([`super::node::encode_node_history_prefix`]), to where the state lives:
//!
//! - in the `entity` and `both` layouts, an entry of a self-contained history
//!   block of that node ([`HistoryBlock`]). A block holds whole states
//!   (anchors) and changes between whole states (deltas) whose base is an
//!   earlier entry of the same block, so every entry reconstructs from the
//!   block's own bytes in a bounded number of steps;
//! - in the `time` layout, an independent full record under a key ordered by
//!   valid start ([`time_record_key`]), so a valid-time range of the label is
//!   one contiguous key range.
//!
//! The `both` layout adds a time-ordered index ([`time_index_key`]) whose
//! entries point back at the directory; the values stay in blocks.
//!
//! A block is immutable once published: a rewrite publishes a new generation
//! and moves the directory entries to it in one commit.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::doc_delta::EncodedLen;
use super::edge::{decode_valid_from_sortable, encode_valid_from_sortable};
use super::node::{
    DECODED_ENTRY, NodeId, NodeRecord, PropertyValue, VersionBounds, skip_property_value,
};
use crate::schema::label_id::LabelId;

/// How the history of a temporal label is laid out
/// ([`super::node`] keeps the directory in every layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum HistoryLayout {
    /// States in delta-encoded blocks per node: one node's history is one
    /// contiguous range.
    #[default]
    Entity,
    /// Independent full records ordered by valid start: a valid-time range
    /// of the label is one contiguous range.
    Time,
    /// `Entity` plus an index ordered by valid start.
    Both,
}

impl HistoryLayout {
    /// The name the schema statement uses.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Entity => "entity",
            Self::Time => "time",
            Self::Both => "both",
        }
    }

    /// The layout named `name`, or `None` for any other name.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "entity" => Some(Self::Entity),
            "time" => Some(Self::Time),
            "both" => Some(Self::Both),
            _ => None,
        }
    }

    /// Whether states live in history blocks.
    pub const fn uses_blocks(self) -> bool {
        matches!(self, Self::Entity | Self::Both)
    }
}

/// The bounds a history block keeps within: what one reconstruction may
/// read and decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockLimits {
    /// Entries one block holds at most.
    pub max_entries: u16,
    /// Deltas one reconstruction applies at most.
    pub max_chain: u8,
    /// Encoded bytes one block holds at most.
    pub max_bytes: u32,
}

impl BlockLimits {
    /// The bounds new blocks are built within and old ones read within.
    pub const DEFAULT: Self = Self {
        max_entries: 64,
        max_chain: 16,
        max_bytes: 1 << 20,
    };
}

/// A block that cannot be built or read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BlockError {
    /// The entry would take the block past its bounds: start another.
    #[error("the history block is full")]
    Full,
    /// Reconstructing the entry applies more deltas than allowed.
    #[error("a history entry's chain of deltas is longer than allowed")]
    ChainTooLong,
    /// The bytes are no block this engine wrote.
    #[error("a history block does not decode: {0}")]
    Malformed(&'static str),
    /// A state could not be encoded or decoded as a node record.
    #[error("a history state does not encode: {0}")]
    Record(String),
}

/// Encoding version of a block.
const BLOCK_VERSION: u8 = 1;
/// Entry kinds, in bits 1-2 of the entry flags.
const KIND_REMOVED: u8 = 0;
const KIND_ANCHOR: u8 = 1;
const KIND_DELTA: u8 = 2;
/// Flag: an explicit asserting commit follows the flags.
const ENTRY_COMMIT: u8 = 1;
/// Shift of the entry kind in the flags.
const KIND_SHIFT: u8 = 1;
/// Flag: the state is a deletion.
const ENTRY_DELETED: u8 = 1 << 3;
/// Flag: a valid end follows.
const ENTRY_ENDS: u8 = 1 << 4;
/// Bytes of an entry besides its payload, at most: valid start, flags,
/// commit, base, valid end and payload length.
const ENTRY_OVERHEAD: usize = 8 + 1 + 8 + 2 + 8 + 4;
/// Bytes of the block header: version and entry count.
const BLOCK_HEADER: usize = 1 + 2;

/// How an entry stores its state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    /// The assertion removed the version: no state.
    Removed,
    /// The whole state.
    Anchor,
    /// A change from the state of the earlier entry `base`.
    Delta {
        /// The entry the change applies to.
        base: u16,
    },
}

/// One entry as it lies in the block.
#[derive(Debug, Clone, Copy)]
struct RawEntry<'a> {
    valid_from: i64,
    commit: Option<u64>,
    kind: EntryKind,
    bounds: VersionBounds,
    payload: &'a [u8],
}

/// The state an entry reconstructs to.
#[derive(Debug, Clone, PartialEq)]
pub enum EntryState {
    /// A whole state with its valid end and deletion flag.
    State {
        /// The bounds the assertion states.
        bounds: VersionBounds,
        /// The state.
        record: NodeRecord,
    },
    /// The assertion removed the version.
    Removed,
}

/// A decoded history block, borrowing its bytes.
#[derive(Debug, Clone)]
pub struct HistoryBlock<'a> {
    entries: Vec<RawEntry<'a>>,
}

fn take<'a>(bytes: &mut &'a [u8], len: usize) -> Result<&'a [u8], BlockError> {
    if bytes.len() < len {
        return Err(BlockError::Malformed("cut short"));
    }
    let (head, rest) = bytes.split_at(len);
    *bytes = rest;
    Ok(head)
}

fn take_array<const N: usize>(bytes: &mut &[u8]) -> Result<[u8; N], BlockError> {
    let head = take(bytes, N)?;
    head.try_into()
        .map_err(|_| BlockError::Malformed("cut short"))
}

/// The least bytes an entry takes encoded: its valid start and its flags.
const LEAST_ENTRY: usize = 9;

/// How many entries a block encoded in `bytes` lists: as many as its header
/// says, and never more than its bytes could hold.
fn listed_entries(bytes: &[u8]) -> usize {
    let Some((&[_, high, low], entries)) = bytes.split_first_chunk::<BLOCK_HEADER>() else {
        return 0;
    };
    usize::from(u16::from_be_bytes([high, low])).min(entries.len() / LEAST_ENTRY)
}

impl<'a> HistoryBlock<'a> {
    /// The bytes [`Self::decode`] of `bytes` allocates, for as long as the
    /// block is held: the list of its entries.
    pub fn decode_takes(bytes: &[u8]) -> usize {
        listed_entries(bytes) * core::mem::size_of::<RawEntry<'_>>()
    }

    /// The block encoded in `bytes`.
    ///
    /// # Errors
    ///
    /// [`BlockError::Malformed`]: an unknown version, kind or flag, an entry
    /// cut short, trailing bytes, or a delta whose base is not an earlier
    /// entry.
    pub fn decode(bytes: &'a [u8]) -> Result<Self, BlockError> {
        let mut rest = bytes;
        let [version] = take_array::<1>(&mut rest)?;
        if version != BLOCK_VERSION {
            return Err(BlockError::Malformed("unknown version"));
        }
        let count = u16::from_be_bytes(take_array::<2>(&mut rest)?);
        let mut entries = Vec::with_capacity(listed_entries(bytes));
        for index in 0..count {
            let valid_from = decode_valid_from_sortable(take_array::<8>(&mut rest)?);
            let [flags] = take_array::<1>(&mut rest)?;
            if flags & !(ENTRY_COMMIT | (0b11 << KIND_SHIFT) | ENTRY_DELETED | ENTRY_ENDS) != 0 {
                return Err(BlockError::Malformed("unknown flag"));
            }
            let commit = if flags & ENTRY_COMMIT != 0 {
                Some(u64::from_be_bytes(take_array::<8>(&mut rest)?))
            } else {
                None
            };
            let kind = match (flags >> KIND_SHIFT) & 0b11 {
                KIND_REMOVED => EntryKind::Removed,
                KIND_ANCHOR => EntryKind::Anchor,
                KIND_DELTA => {
                    let base = u16::from_be_bytes(take_array::<2>(&mut rest)?);
                    if base >= index {
                        return Err(BlockError::Malformed("a delta's base is not earlier"));
                    }
                    EntryKind::Delta { base }
                }
                _ => return Err(BlockError::Malformed("unknown entry kind")),
            };
            if matches!(kind, EntryKind::Removed) && flags & (ENTRY_DELETED | ENTRY_ENDS) != 0 {
                return Err(BlockError::Malformed("a removal carries bounds"));
            }
            let valid_to = if flags & ENTRY_ENDS != 0 {
                Some(i64::from_be_bytes(take_array::<8>(&mut rest)?))
            } else {
                None
            };
            let payload = if matches!(kind, EntryKind::Removed) {
                &[][..]
            } else {
                let len = u32::from_be_bytes(take_array::<4>(&mut rest)?);
                take(&mut rest, len as usize)?
            };
            entries.push(RawEntry {
                valid_from,
                commit,
                kind,
                bounds: VersionBounds {
                    valid_to,
                    deleted: flags & ENTRY_DELETED != 0,
                },
                payload,
            });
        }
        if !rest.is_empty() {
            return Err(BlockError::Malformed("trailing bytes"));
        }
        Ok(Self { entries })
    }

    /// How many entries the block holds.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the block holds no entry.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn entry(&self, entry: u16) -> Result<&RawEntry<'a>, BlockError> {
        self.entries
            .get(usize::from(entry))
            .ok_or(BlockError::Malformed("no such entry"))
    }

    /// The valid start of the state `entry` states.
    ///
    /// # Errors
    ///
    /// [`BlockError::Malformed`] for an entry the block does not hold.
    pub fn valid_from(&self, entry: u16) -> Result<i64, BlockError> {
        Ok(self.entry(entry)?.valid_from)
    }

    /// The commit that asserted `entry`, or `None` for the block's own.
    ///
    /// # Errors
    ///
    /// [`BlockError::Malformed`] for an entry the block does not hold.
    pub fn commit(&self, entry: u16) -> Result<Option<u64>, BlockError> {
        Ok(self.entry(entry)?.commit)
    }

    /// How `entry` stores its state.
    ///
    /// # Errors
    ///
    /// [`BlockError::Malformed`] for an entry the block does not hold.
    pub fn kind(&self, entry: u16) -> Result<EntryKind, BlockError> {
        Ok(self.entry(entry)?.kind)
    }

    /// How many deltas reconstructing `entry` applies.
    ///
    /// # Errors
    ///
    /// [`BlockError::Malformed`] for an entry the block does not hold, or a
    /// chain reaching a removal.
    pub fn chain_len(&self, entry: u16) -> Result<usize, BlockError> {
        let mut at = entry;
        let mut len = 0;
        loop {
            match self.entry(at)?.kind {
                EntryKind::Anchor | EntryKind::Removed if len == 0 => return Ok(0),
                EntryKind::Anchor => return Ok(len),
                EntryKind::Removed => {
                    return Err(BlockError::Malformed("a delta's base is removed"));
                }
                EntryKind::Delta { base } => {
                    len += 1;
                    at = base;
                }
            }
        }
    }

    /// The state `entry` reconstructs to from the block's own bytes.
    ///
    /// # Errors
    ///
    /// [`BlockError::ChainTooLong`] past `limits.max_chain` deltas;
    /// [`BlockError::Malformed`] or [`BlockError::Record`] for bytes that
    /// do not decode.
    pub fn state(&self, entry: u16, limits: BlockLimits) -> Result<EntryState, BlockError> {
        let target = self.entry(entry)?;
        if matches!(target.kind, EntryKind::Removed) {
            return Ok(EntryState::Removed);
        }
        let (anchor, chain) = self.chain(entry, limits)?;
        let mut record = NodeRecord::from_msgpack(anchor.payload)
            .map_err(|e| BlockError::Record(e.to_string()))?;
        for at in chain.iter().rev() {
            let delta = RecordDelta::decode(self.entry(*at)?.payload)?;
            record = delta.apply(record);
        }
        Ok(EntryState::State {
            bounds: target.bounds,
            record,
        })
    }

    /// An upper bound of the heap bytes [`Self::state`] takes, read from
    /// markers and lengths alone: what a reader holding to a memory budget
    /// reserves before it. Nothing for a removal.
    ///
    /// # Errors
    ///
    /// As [`Self::state`].
    pub fn state_bound(&self, entry: u16, limits: BlockLimits) -> Result<usize, BlockError> {
        if matches!(self.entry(entry)?.kind, EntryKind::Removed) {
            return Ok(0);
        }
        let (anchor, chain) = self.chain(entry, limits)?;
        let mut bound = NodeRecord::decode_bound(anchor.payload)
            .map_err(|e| BlockError::Record(e.to_string()))?;
        for at in &chain {
            bound += RecordDelta::decode_bound(self.entry(*at)?.payload)?;
        }
        Ok(bound)
    }

    /// The whole state `entry` is reconstructed from, and the deltas from it
    /// up to `entry`, newest first.
    fn chain(
        &self,
        entry: u16,
        limits: BlockLimits,
    ) -> Result<(&RawEntry<'a>, smallvec::SmallVec<[u16; 16]>), BlockError> {
        let mut chain = smallvec::SmallVec::new();
        let mut at = entry;
        loop {
            let raw = self.entry(at)?;
            match raw.kind {
                EntryKind::Anchor => return Ok((raw, chain)),
                EntryKind::Removed => {
                    return Err(BlockError::Malformed("a delta's base is removed"));
                }
                EntryKind::Delta { base } => {
                    if chain.len() >= usize::from(limits.max_chain) {
                        return Err(BlockError::ChainTooLong);
                    }
                    chain.push(at);
                    at = base;
                }
            }
        }
    }
}

/// What an entry being built stores, encoded only into the block.
#[derive(Debug)]
enum Payload<'r> {
    Nothing,
    Whole(&'r NodeRecord),
    Change(RecordChange<'r>),
}

/// One entry being built.
#[derive(Debug)]
struct PendingEntry<'r> {
    valid_from: i64,
    commit: Option<u64>,
    kind: EntryKind,
    bounds: VersionBounds,
    payload: Payload<'r>,
    /// How many bytes `payload` takes encoded.
    len: usize,
}

/// Builds a history block within [`BlockLimits`] of states it borrows: they
/// are encoded once, into the block itself ([`Self::encode`]).
#[derive(Debug)]
pub struct BlockBuilder<'r> {
    limits: BlockLimits,
    entries: Vec<PendingEntry<'r>>,
    bytes: usize,
    /// The last whole state pushed, its entry and its chain length: what
    /// the next state is stored as a change from.
    last: Option<(u16, usize, &'r NodeRecord)>,
}

impl<'r> BlockBuilder<'r> {
    /// An empty block built within `limits`.
    pub fn new(limits: BlockLimits) -> Self {
        Self {
            limits,
            entries: Vec::new(),
            bytes: BLOCK_HEADER,
            last: None,
        }
    }

    /// How many entries the block holds so far.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the block holds no entry yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn admit(&self, payload: usize) -> Result<u16, BlockError> {
        let index = u16::try_from(self.entries.len()).map_err(|_| BlockError::Full)?;
        if index >= self.limits.max_entries {
            return Err(BlockError::Full);
        }
        let grown = self
            .bytes
            .checked_add(ENTRY_OVERHEAD)
            .and_then(|b| b.checked_add(payload))
            .ok_or(BlockError::Full)?;
        // A block's first entry fits whatever its size: a block holding one
        // whole state is bounded by that state, and a state larger than a
        // block still needs a home.
        if index > 0 && grown > self.limits.max_bytes as usize {
            return Err(BlockError::Full);
        }
        u32::try_from(payload).map_err(|_| BlockError::Full)?;
        Ok(index)
    }

    fn push(&mut self, entry: PendingEntry<'r>) {
        self.bytes += ENTRY_OVERHEAD + entry.len;
        self.entries.push(entry);
    }

    /// The most bytes [`Self::encode`] makes, and all it allocates for them.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The most bytes a push of `record`, or of a removal without one, and its
    /// encoding take beside the block: its place among the entries, and lists
    /// of its properties and of those of the state before it, by reference.
    pub fn push_takes(&self, record: Option<&NodeRecord>) -> usize {
        // The entries double too, from four at least.
        const ENTRY: usize = 4 * core::mem::size_of::<PendingEntry<'_>>();
        let Some(record) = record else {
            return ENTRY;
        };
        // A list that doubles, its last growth beside the one it replaces,
        // and the one its entries are sorted in to be encoded.
        const EACH: usize = 4 * core::mem::size_of::<(&str, &PropertyValue)>();
        let of = |record: &NodeRecord| {
            record.props.len() + record.extra.as_ref().map_or(0, HashMap::len)
        };
        let before = self.last.as_ref().map_or(0, |(_, _, record)| of(record));
        ENTRY + (of(record) + before) * EACH
    }

    /// Add `record` whole, asserted by `commit` (`None`: the block's own).
    ///
    /// # Errors
    ///
    /// [`BlockError::Full`] when it does not fit; the block is unchanged.
    pub fn push_anchor(
        &mut self,
        valid_from: i64,
        commit: Option<u64>,
        record: &'r NodeRecord,
        bounds: VersionBounds,
    ) -> Result<(), BlockError> {
        let len = record
            .encoded_len()
            .map_err(|e| BlockError::Record(e.to_string()))?;
        self.push_whole(valid_from, commit, record, len, bounds)
    }

    fn push_whole(
        &mut self,
        valid_from: i64,
        commit: Option<u64>,
        record: &'r NodeRecord,
        len: usize,
        bounds: VersionBounds,
    ) -> Result<(), BlockError> {
        let index = self.admit(len)?;
        self.push(PendingEntry {
            valid_from,
            commit,
            kind: EntryKind::Anchor,
            bounds,
            payload: Payload::Whole(record),
            len,
        });
        self.last = Some((index, 0, record));
        Ok(())
    }

    /// Add `record`, as a change from the last state pushed when that is
    /// smaller and keeps the chain within its bound, whole otherwise.
    ///
    /// # Errors
    ///
    /// [`BlockError::Full`] when it does not fit; the block is unchanged.
    pub fn push_state(
        &mut self,
        valid_from: i64,
        commit: Option<u64>,
        record: &'r NodeRecord,
        bounds: VersionBounds,
    ) -> Result<(), BlockError> {
        let whole = record
            .encoded_len()
            .map_err(|e| BlockError::Record(e.to_string()))?;
        if let Some((base, chain, base_record)) = self.last
            && chain < usize::from(self.limits.max_chain)
        {
            let change = RecordChange::between(base_record, record);
            let len = change.encoded_len()?;
            if len < whole {
                let index = self.admit(len)?;
                self.push(PendingEntry {
                    valid_from,
                    commit,
                    kind: EntryKind::Delta { base },
                    bounds,
                    payload: Payload::Change(change),
                    len,
                });
                self.last = Some((index, chain + 1, record));
                return Ok(());
            }
        }
        self.push_whole(valid_from, commit, record, whole, bounds)
    }

    /// Add an assertion removing the version at `valid_from`.
    ///
    /// # Errors
    ///
    /// [`BlockError::Full`] when it does not fit; the block is unchanged.
    pub fn push_removed(&mut self, valid_from: i64, commit: Option<u64>) -> Result<(), BlockError> {
        self.admit(0)?;
        self.push(PendingEntry {
            valid_from,
            commit,
            kind: EntryKind::Removed,
            bounds: VersionBounds::default(),
            payload: Payload::Nothing,
            len: 0,
        });
        Ok(())
    }

    /// The block as stored.
    ///
    /// # Errors
    ///
    /// [`BlockError::Full`] for more entries than a block can count, and
    /// [`BlockError::Record`] for a state that does not encode.
    pub fn encode(&self) -> Result<Vec<u8>, BlockError> {
        let count = u16::try_from(self.entries.len()).map_err(|_| BlockError::Full)?;
        let mut out = Vec::with_capacity(self.bytes);
        out.push(BLOCK_VERSION);
        out.extend_from_slice(&count.to_be_bytes());
        for entry in &self.entries {
            out.extend_from_slice(&encode_valid_from_sortable(entry.valid_from));
            let kind = match entry.kind {
                EntryKind::Removed => KIND_REMOVED,
                EntryKind::Anchor => KIND_ANCHOR,
                EntryKind::Delta { .. } => KIND_DELTA,
            };
            let mut flags = kind << KIND_SHIFT;
            if entry.commit.is_some() {
                flags |= ENTRY_COMMIT;
            }
            if entry.bounds.deleted {
                flags |= ENTRY_DELETED;
            }
            if entry.bounds.valid_to.is_some() {
                flags |= ENTRY_ENDS;
            }
            out.push(flags);
            if let Some(commit) = entry.commit {
                out.extend_from_slice(&commit.to_be_bytes());
            }
            if let EntryKind::Delta { base } = entry.kind {
                out.extend_from_slice(&base.to_be_bytes());
            }
            if let Some(end) = entry.bounds.valid_to {
                out.extend_from_slice(&end.to_be_bytes());
            }
            if matches!(entry.payload, Payload::Nothing) {
                continue;
            }
            let len = u32::try_from(entry.len).map_err(|_| BlockError::Full)?;
            out.extend_from_slice(&len.to_be_bytes());
            let from = out.len();
            match &entry.payload {
                Payload::Nothing => Ok(()),
                Payload::Whole(record) => rmp_serde::encode::write(&mut out, record),
                Payload::Change(change) => rmp_serde::encode::write(&mut out, change),
            }
            .map_err(|e| BlockError::Record(e.to_string()))?;
            debug_assert_eq!(out.len() - from, entry.len, "a state encodes as measured");
        }
        Ok(out)
    }
}

/// The change from one whole node state to another, borrowing both: what a
/// delta entry stores, read back as a [`RecordDelta`], field for field.
#[derive(Debug, Serialize)]
struct RecordChange<'r> {
    labels: Option<&'r [LabelId]>,
    set: Vec<(u32, &'r PropertyValue)>,
    removed: Vec<u32>,
    extra_set: Vec<(&'r str, &'r PropertyValue)>,
    extra_removed: Vec<&'r str>,
    extra_none: bool,
}

/// The change from one whole node state to another, as a delta entry stored
/// it. Applied to the first state it gives the second exactly.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
pub struct RecordDelta {
    /// The labels of the second state, when they differ.
    labels: Option<Vec<LabelId>>,
    /// Properties the second state sets or changes, in field id order.
    set: Vec<(u32, PropertyValue)>,
    /// Properties only the first state has, in field id order.
    removed: Vec<u32>,
    /// Undeclared properties the second state sets or changes, by name.
    extra_set: Vec<(String, PropertyValue)>,
    /// Undeclared properties only the first state has, by name.
    extra_removed: Vec<String>,
    /// The second state has no map of undeclared properties at all.
    extra_none: bool,
}

impl<'r> RecordChange<'r> {
    /// The change from `from` to `to`.
    fn between(from: &'r NodeRecord, to: &'r NodeRecord) -> Self {
        let labels = (from.labels != to.labels).then_some(&to.labels[..]);
        let mut set: Vec<(u32, &PropertyValue)> = to
            .props
            .iter()
            .filter(|(field, value)| from.props.get(field) != Some(value))
            .map(|(field, value)| (*field, value))
            .collect();
        set.sort_unstable_by_key(|(field, _)| *field);
        let mut removed: Vec<u32> = from
            .props
            .keys()
            .filter(|field| !to.props.contains_key(field))
            .copied()
            .collect();
        removed.sort_unstable();
        let (from_extra, to_extra) = (from.extra.as_ref(), to.extra.as_ref());
        let mut extra_set: Vec<(&str, &PropertyValue)> = to_extra
            .into_iter()
            .flatten()
            .filter(|(name, value)| from_extra.and_then(|held| held.get(*name)) != Some(value))
            .map(|(name, value)| (name.as_str(), value))
            .collect();
        extra_set.sort_unstable_by_key(|(name, _)| *name);
        let mut extra_removed: Vec<&str> = from_extra
            .into_iter()
            .flat_map(HashMap::keys)
            .filter(|name| to_extra.is_none_or(|held| !held.contains_key(*name)))
            .map(String::as_str)
            .collect();
        extra_removed.sort_unstable();
        Self {
            labels,
            set,
            removed,
            extra_set,
            extra_removed,
            extra_none: to.extra.is_none(),
        }
    }

    /// How many bytes the change takes encoded.
    fn encoded_len(&self) -> Result<usize, BlockError> {
        let mut told = EncodedLen(0);
        rmp_serde::encode::write(&mut told, self).map_err(|e| BlockError::Record(e.to_string()))?;
        Ok(told.0)
    }
}

impl RecordDelta {
    /// `record` with the change applied.
    pub fn apply(self, mut record: NodeRecord) -> NodeRecord {
        if let Some(labels) = self.labels {
            record.labels = labels;
        }
        for field in &self.removed {
            record.remove(*field);
        }
        for (field, value) in self.set {
            record.props.insert(field, value);
        }
        if self.extra_none {
            record.extra = None;
        } else {
            let extra = record.extra.get_or_insert_with(HashMap::new);
            for name in &self.extra_removed {
                super::node::remove_entry(extra, name);
            }
            for (name, value) in self.extra_set {
                extra.insert(name, value);
            }
        }
        record
    }

    /// An upper bound of the heap bytes decoding `bytes` and applying the
    /// change take beside the record it is applied to.
    ///
    /// # Errors
    ///
    /// As [`Self::decode`].
    fn decode_bound(bytes: &[u8]) -> Result<usize, BlockError> {
        /// Its lists by their place among its fields: those whose entries
        /// join a map of the record.
        const JOINING: [u32; 2] = [1, 3];
        let malformed = |e: String| BlockError::Record(format!("a change: {e}"));
        let mut rest = bytes;
        let fields =
            rmp::decode::read_array_len(&mut rest).map_err(|e| malformed(e.to_string()))?;
        let mut bound = 0;
        for field in 0..fields {
            if JOINING.contains(&field) {
                let entries = rmp::decode::read_array_len(&mut &*rest)
                    .map_err(|e| malformed(e.to_string()))? as usize;
                // Checked against the bytes left by the walk below, before
                // the product is taken.
                bound += skip_property_value(&mut rest).map_err(malformed)?;
                bound += 2 * entries * DECODED_ENTRY;
            } else {
                bound += skip_property_value(&mut rest).map_err(malformed)?;
            }
        }
        Ok(bound)
    }

    /// A change as a delta entry stored it.
    ///
    /// # Errors
    ///
    /// [`BlockError::Record`] for bytes that are no encoded change.
    pub fn decode(bytes: &[u8]) -> Result<Self, BlockError> {
        rmp_serde::from_slice(bytes).map_err(|e| BlockError::Record(e.to_string()))
    }
}

/// Which block generation a directory entry's state lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Generation {
    /// The block of the commit that asserted the entry, named by the commit
    /// in the entry's own key.
    Own,
    /// The block of the given generation.
    Of(u64),
}

/// Where the state of one assertion lives, as its directory entry says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectoryValue {
    /// An entry of a history block of the node.
    Block {
        /// The generation of the block.
        generation: Generation,
        /// Which of the generation's blocks: one commit writing more of a
        /// node than one block holds writes several.
        part: u16,
        /// The entry in it.
        entry: u16,
    },
    /// A full record under the time-ordered key of the assertion.
    Time,
}

/// Directory value tags. The tags 0 and 1 are the full assertions of the
/// released format, which the migration rewrites and this engine does not
/// read.
const DIR_BLOCK_OWN: u8 = 0x10;
const DIR_BLOCK_OF: u8 = 0x11;
const DIR_TIME: u8 = 0x12;

/// Bytes that are no directory value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a node history directory entry does not decode")]
pub struct UnknownDirectoryValue;

impl DirectoryValue {
    /// The value as stored.
    pub fn encode(&self) -> Vec<u8> {
        match *self {
            Self::Block {
                generation: Generation::Own,
                part,
                entry,
            } => {
                let mut out = Vec::with_capacity(1 + 2 + 2);
                out.push(DIR_BLOCK_OWN);
                out.extend_from_slice(&part.to_be_bytes());
                out.extend_from_slice(&entry.to_be_bytes());
                out
            }
            Self::Block {
                generation: Generation::Of(generation),
                part,
                entry,
            } => {
                let mut out = Vec::with_capacity(1 + 8 + 2 + 2);
                out.push(DIR_BLOCK_OF);
                out.extend_from_slice(&generation.to_be_bytes());
                out.extend_from_slice(&part.to_be_bytes());
                out.extend_from_slice(&entry.to_be_bytes());
                out
            }
            Self::Time => vec![DIR_TIME],
        }
    }

    /// A stored value.
    ///
    /// # Errors
    ///
    /// [`UnknownDirectoryValue`] for any other bytes, the released full
    /// assertions included.
    pub fn decode(bytes: &[u8]) -> Result<Self, UnknownDirectoryValue> {
        match bytes {
            [DIR_BLOCK_OWN, p0, p1, e0, e1] => Ok(Self::Block {
                generation: Generation::Own,
                part: u16::from_be_bytes([*p0, *p1]),
                entry: u16::from_be_bytes([*e0, *e1]),
            }),
            [DIR_BLOCK_OF, g @ .., p0, p1, e0, e1] if g.len() == 8 => Ok(Self::Block {
                generation: Generation::Of(u64::from_be_bytes(
                    g.try_into().map_err(|_| UnknownDirectoryValue)?,
                )),
                part: u16::from_be_bytes([*p0, *p1]),
                entry: u16::from_be_bytes([*e0, *e1]),
            }),
            [DIR_TIME] => Ok(Self::Time),
            _ => Err(UnknownDirectoryValue),
        }
    }
}

/// A row in the layout of temporal nodes that releases before 0.14 wrote
/// and this build does not read: what a store holding one is refused for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTimelineRow {
    /// A version of a temporal node kept beside nodes' own records, in the
    /// node partition, instead of in its timeline.
    VersionBesideNodes,
    /// An entry under the history's prefix that is not an assertion this
    /// build's directory holds: a full record of the earlier layout, or a
    /// key naming no assertion.
    AssertionOutsideDirectory,
}

impl std::fmt::Display for PreTimelineRow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::VersionBesideNodes => "a temporal node version kept beside node records",
            Self::AssertionOutsideDirectory => "a history assertion that is not a directory entry",
        })
    }
}

/// Whether writing `key` into the node partition puts a row of the earlier
/// temporal layout there: a version key, which this build keeps in the node
/// history partition only. A node's ordinary key, a copy of a node included,
/// is never one.
#[must_use]
pub fn pre_timeline_node_row(key: &[u8]) -> Option<PreTimelineRow> {
    super::node::decode_temporal_node_key(key).map(|_| PreTimelineRow::VersionBesideNodes)
}

/// Whether `payload` written at `key` of the node history partition is a
/// row of the earlier temporal layout. Only the history's own prefix is
/// judged: blocks, time records, their index and the versions live under
/// other prefixes. `payload` is the value as written, without the revision a
/// stored record carries.
#[must_use]
pub fn pre_timeline_history_row(key: &[u8], payload: &[u8]) -> Option<PreTimelineRow> {
    if !key.starts_with(super::node::NODE_HISTORY_PREFIX) {
        return None;
    }
    if super::node::decode_node_history_key(key).is_some()
        && DirectoryValue::decode(payload).is_ok()
    {
        return None;
    }
    Some(PreTimelineRow::AssertionOutsideDirectory)
}

/// Prefix of the history blocks of temporal nodes.
pub const BLOCK_PREFIX: &[u8] = b"nhblk:";
/// Prefix of the time-ordered full records of the `time` layout.
pub const TIME_RECORD_PREFIX: &[u8] = b"nhtim:";
/// Prefix of the time-ordered index of the `both` layout.
pub const TIME_INDEX_PREFIX: &[u8] = b"nhtix:";

/// Bytes of a block key: the prefix, shard (2), `:`, node (8), `:`, part
/// (2) and generation (8).
const BLOCK_KEY_LEN: usize = BLOCK_PREFIX.len() + 2 + 1 + 8 + 1 + 2 + 8;

/// Prefix of every history block of one node: `nhblk:<shard>:<node>:`.
pub fn block_key_prefix(shard_id: u16, node_id: NodeId) -> Vec<u8> {
    let mut key = Vec::with_capacity(BLOCK_KEY_LEN);
    key.extend_from_slice(BLOCK_PREFIX);
    key.extend_from_slice(&shard_id.to_be_bytes());
    key.push(b':');
    key.extend_from_slice(&node_id.as_raw().to_be_bytes());
    key.push(b':');
    key
}

/// The key of block `part` of a node without the generation, which a
/// commit appends to a block of its own.
pub fn block_part_prefix(shard_id: u16, node_id: NodeId, part: u16) -> Vec<u8> {
    let mut key = block_key_prefix(shard_id, node_id);
    key.extend_from_slice(&part.to_be_bytes());
    key
}

/// The key of block `part` of generation `generation` of a node.
pub fn block_key(shard_id: u16, node_id: NodeId, part: u16, generation: u64) -> Vec<u8> {
    let mut key = block_part_prefix(shard_id, node_id, part);
    key.extend_from_slice(&generation.to_be_bytes());
    key
}

/// The `(shard, node, part, generation)` of a block key; `None` for any
/// other key.
pub fn decode_block_key(key: &[u8]) -> Option<(u16, NodeId, u16, u64)> {
    let p = BLOCK_PREFIX.len();
    if key.len() != BLOCK_KEY_LEN
        || &key[..p] != BLOCK_PREFIX
        || key[p + 2] != b':'
        || key[p + 11] != b':'
    {
        return None;
    }
    Some((
        u16::from_be_bytes(key[p..p + 2].try_into().ok()?),
        NodeId::from_raw(u64::from_be_bytes(key[p + 3..p + 11].try_into().ok()?)),
        u16::from_be_bytes(key[p + 12..p + 14].try_into().ok()?),
        u64::from_be_bytes(key[p + 14..p + 22].try_into().ok()?),
    ))
}

/// A time-ordered key without its commit: `<prefix><shard>:<valid_from>:<node>:`.
fn time_prefix(prefix: &[u8], shard_id: u16, valid_from: i64, node_id: NodeId) -> Vec<u8> {
    let mut key = Vec::with_capacity(prefix.len() + 2 + 1 + 8 + 1 + 8 + 1 + 8);
    key.extend_from_slice(prefix);
    key.extend_from_slice(&shard_id.to_be_bytes());
    key.push(b':');
    key.extend_from_slice(&encode_valid_from_sortable(valid_from));
    key.push(b':');
    key.extend_from_slice(&node_id.as_raw().to_be_bytes());
    key.push(b':');
    key
}

fn decode_time_key(prefix: &[u8], key: &[u8]) -> Option<(u16, i64, NodeId, u64)> {
    let p = prefix.len();
    if key.len() != p + 2 + 1 + 8 + 1 + 8 + 1 + 8
        || &key[..p] != prefix
        || key[p + 2] != b':'
        || key[p + 11] != b':'
        || key[p + 20] != b':'
    {
        return None;
    }
    Some((
        u16::from_be_bytes(key[p..p + 2].try_into().ok()?),
        decode_valid_from_sortable(key[p + 3..p + 11].try_into().ok()?),
        NodeId::from_raw(u64::from_be_bytes(key[p + 12..p + 20].try_into().ok()?)),
        u64::from_be_bytes(key[p + 21..p + 29].try_into().ok()?),
    ))
}

/// The time-ordered record key of an assertion without its commit, which
/// the commit appends.
pub fn time_record_prefix(shard_id: u16, valid_from: i64, node_id: NodeId) -> Vec<u8> {
    time_prefix(TIME_RECORD_PREFIX, shard_id, valid_from, node_id)
}

/// The time-ordered record key of an assertion.
pub fn time_record_key(shard_id: u16, valid_from: i64, node_id: NodeId, commit: u64) -> Vec<u8> {
    let mut key = time_record_prefix(shard_id, valid_from, node_id);
    key.extend_from_slice(&commit.to_be_bytes());
    key
}

/// The `(shard, valid_from, node, commit)` of a time record key.
pub fn decode_time_record_key(key: &[u8]) -> Option<(u16, i64, NodeId, u64)> {
    decode_time_key(TIME_RECORD_PREFIX, key)
}

/// The time index key of an assertion without its commit.
pub fn time_index_prefix(shard_id: u16, valid_from: i64, node_id: NodeId) -> Vec<u8> {
    time_prefix(TIME_INDEX_PREFIX, shard_id, valid_from, node_id)
}

/// The time index key of an assertion.
pub fn time_index_key(shard_id: u16, valid_from: i64, node_id: NodeId, commit: u64) -> Vec<u8> {
    let mut key = time_index_prefix(shard_id, valid_from, node_id);
    key.extend_from_slice(&commit.to_be_bytes());
    key
}

/// The `(shard, valid_from, node, commit)` of a time index key.
pub fn decode_time_index_key(key: &[u8]) -> Option<(u16, i64, NodeId, u64)> {
    decode_time_key(TIME_INDEX_PREFIX, key)
}

/// Prefix of the timeline revisions of temporal nodes: one empty record per
/// commit that changed a node's timeline, keyed by that commit, so the
/// newest revision of a node is the last key under its prefix.
pub const REVISION_PREFIX: &[u8] = b"nhrev:";

/// Bytes of a revision key: the prefix, shard (2), `:`, node (8), `:` and
/// the commit (8).
const REVISION_KEY_LEN: usize = REVISION_PREFIX.len() + 2 + 1 + 8 + 1 + 8;

/// Prefix of every timeline revision of one node, the commit excluded,
/// which the commit appends: `nhrev:<shard>:<node>:`.
pub fn revision_prefix(shard_id: u16, node_id: NodeId) -> Vec<u8> {
    let mut key = Vec::with_capacity(REVISION_KEY_LEN);
    key.extend_from_slice(REVISION_PREFIX);
    key.extend_from_slice(&shard_id.to_be_bytes());
    key.push(b':');
    key.extend_from_slice(&node_id.as_raw().to_be_bytes());
    key.push(b':');
    key
}

/// The `(shard, node, commit)` of a revision key; `None` for any other key.
pub fn decode_revision_key(key: &[u8]) -> Option<(u16, NodeId, u64)> {
    let p = REVISION_PREFIX.len();
    if key.len() != REVISION_KEY_LEN
        || &key[..p] != REVISION_PREFIX
        || key[p + 2] != b':'
        || key[p + 11] != b':'
    {
        return None;
    }
    Some((
        u16::from_be_bytes(key[p..p + 2].try_into().ok()?),
        NodeId::from_raw(u64::from_be_bytes(key[p + 3..p + 11].try_into().ok()?)),
        u64::from_be_bytes(key[p + 12..p + 20].try_into().ok()?),
    ))
}

/// First byte of a node copy: one MessagePack never begins with, so no
/// node record can be taken for a copy or a copy for a record.
pub const NODE_COPY_TAG: u8 = 0xC1;
/// Encoding version of [`NodeCopy`].
const NODE_COPY_VERSION: u8 = 1;

/// Whether `value`, stored under a node key, is a copy of a temporal node's
/// state rather than an ordinary node's record: its tag and a header that
/// reads. A value with the tag whose header does not read is no copy but a
/// damaged value, which every reader refuses as it refuses any record that
/// does not decode, rather than passing it over as a copy.
#[must_use]
pub fn is_node_copy(value: &[u8]) -> bool {
    value.first() == Some(&NODE_COPY_TAG) && NodeCopyHeader::read(value).is_ok()
}

/// A verified full copy of one state of a temporal node, kept under the
/// node's own key as an access path in front of its timeline. It is
/// evidence, not authority: it serves a read only over the valid time it
/// covers and while no timeline revision newer than the one it was built
/// from exists.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeCopy {
    /// Where the copied state starts; `None` from the beginning of time.
    pub from: Option<i64>,
    /// Where it ends, exclusive; `None` for good.
    pub until: Option<i64>,
    /// The version the state is read from, by its valid start.
    pub base: i64,
    /// The newest timeline revision of the node when the copy was built:
    /// a newer one makes the copy stale.
    pub revision: u64,
    /// The state, MessagePack-encoded as a node record.
    pub record: Vec<u8>,
}

/// Bytes that are no encoded [`NodeCopy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a node copy does not decode")]
pub struct UnknownNodeCopy;

/// The fixed part of a copy before its record: where its state starts and
/// ends, its base and the revision it was built from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeCopyHeader {
    /// Where the copied state starts; `None` from the beginning of time.
    pub from: Option<i64>,
    /// Where it ends, exclusive; `None` for good.
    pub until: Option<i64>,
    /// The version the state is read from, by its valid start.
    pub base: i64,
    /// The newest timeline revision of the node when the copy was built.
    pub revision: u64,
}

impl NodeCopyHeader {
    /// Whether the copy holds the state valid at `at`.
    #[must_use]
    pub fn covers(&self, at: i64) -> bool {
        self.from.is_none_or(|from| from <= at) && self.until.is_none_or(|until| at < until)
    }

    /// Write the header as stored into `out`.
    fn write(&self, out: &mut Vec<u8>) {
        out.push(NODE_COPY_TAG);
        out.push(NODE_COPY_VERSION);
        let flags = u8::from(self.from.is_some()) | (u8::from(self.until.is_some()) << 1);
        out.push(flags);
        if let Some(from) = self.from {
            out.extend_from_slice(&from.to_be_bytes());
        }
        if let Some(until) = self.until {
            out.extend_from_slice(&until.to_be_bytes());
        }
        out.extend_from_slice(&self.base.to_be_bytes());
        out.extend_from_slice(&self.revision.to_be_bytes());
    }

    /// The header of an encoded copy and the record bytes after it, read in
    /// place.
    ///
    /// # Errors
    ///
    /// The bytes are no copy of this encoding.
    pub fn read(bytes: &[u8]) -> Result<(Self, &[u8]), UnknownNodeCopy> {
        let [NODE_COPY_TAG, NODE_COPY_VERSION, flags, rest @ ..] = bytes else {
            return Err(UnknownNodeCopy);
        };
        if flags & !0b11 != 0 {
            return Err(UnknownNodeCopy);
        }
        let mut rest = rest;
        let mut take = || -> Result<i64, UnknownNodeCopy> {
            let (head, tail) = rest.split_first_chunk::<8>().ok_or(UnknownNodeCopy)?;
            rest = tail;
            Ok(i64::from_be_bytes(*head))
        };
        let from = if flags & 1 != 0 { Some(take()?) } else { None };
        let until = if flags & 2 != 0 { Some(take()?) } else { None };
        let base = take()?;
        let revision = take()?.cast_unsigned();
        Ok((
            Self {
                from,
                until,
                base,
                revision,
            },
            rest,
        ))
    }

    /// The copy of `record` under this header, encoded straight into one
    /// buffer of at most `limit` bytes; each growth of the buffer is first
    /// granted by `reserve`, given the bytes it adds. `None` when the copy
    /// would pass `limit` or `reserve` refuses a growth: nothing more is
    /// encoded then.
    ///
    /// # Errors
    ///
    /// The record does not encode.
    pub fn encode_bounded(
        &self,
        record: &NodeRecord,
        limit: usize,
        reserve: &mut dyn FnMut(u64) -> bool,
    ) -> Result<Option<Vec<u8>>, rmp_serde::encode::Error> {
        /// A writer into one buffer that stops at its limit and at a growth
        /// its reservation refuses.
        struct Bounded<'a> {
            out: Vec<u8>,
            limit: usize,
            reserve: &'a mut dyn FnMut(u64) -> bool,
            stopped: bool,
        }
        impl std::io::Write for Bounded<'_> {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                let needed = self.out.len() + bytes.len();
                if needed > self.limit {
                    self.stopped = true;
                    return Err(std::io::ErrorKind::OutOfMemory.into());
                }
                if needed > self.out.capacity() {
                    // Doubling, within the limit: what the buffer would
                    // reach is reserved before it is allocated.
                    let grown = needed.max(self.out.capacity() * 2).min(self.limit);
                    if !(self.reserve)((grown - self.out.capacity()) as u64) {
                        self.stopped = true;
                        return Err(std::io::ErrorKind::OutOfMemory.into());
                    }
                    self.out.reserve_exact(grown - self.out.len());
                }
                self.out.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        const HEADER_MAX: usize = 3 + 8 + 8 + 8 + 8;
        if limit < HEADER_MAX || !reserve(HEADER_MAX as u64) {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(HEADER_MAX);
        self.write(&mut out);
        let mut writer = Bounded {
            out,
            limit,
            reserve,
            stopped: false,
        };
        match rmp_serde::encode::write(&mut writer, record) {
            Ok(()) => Ok(Some(writer.out)),
            Err(_) if writer.stopped => Ok(None),
            Err(e) => Err(e),
        }
    }
}

impl NodeCopy {
    /// The copy as stored.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 + 1 + 16 + 8 + 8 + self.record.len());
        self.header().write(&mut out);
        out.extend_from_slice(&self.record);
        out
    }

    /// The copy's fixed part.
    #[must_use]
    pub fn header(&self) -> NodeCopyHeader {
        NodeCopyHeader {
            from: self.from,
            until: self.until,
            base: self.base,
            revision: self.revision,
        }
    }

    /// An encoded copy.
    ///
    /// # Errors
    ///
    /// The bytes are no copy of this encoding.
    pub fn decode(bytes: &[u8]) -> Result<Self, UnknownNodeCopy> {
        let (header, record) = NodeCopyHeader::read(bytes)?;
        Ok(Self {
            from: header.from,
            until: header.until,
            base: header.base,
            revision: header.revision,
            record: record.to_vec(),
        })
    }
}

#[cfg(test)]
mod tests;
