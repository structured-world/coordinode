//! What the trees of a closed namespace hold of the store's own journal.
//!
//! A purge of the journal writes the bound it purges below into every tree
//! that is open. The trees of a closed namespace stay closed: their own
//! records end where the namespace was last written, and once the entries past
//! that are purged nothing in those trees tells a namespace that was idle from
//! one that lost a tree. The deployment's records tree tells it. It keeps, per
//! closed namespace, exactly which entries each of its trees and tables held
//! when it closed, and in the payload of its own base the bound of the last
//! purge ([`PurgeProof::below`]): every entry below that bound had been applied and
//! was in the tables of every tree it wrote to.
//!
//! So a tree that lacks purged entries is whole when the bound covers them and
//! the tree still holds everything recorded for it. A tree that is lost, or
//! that is an earlier copy of itself, does not. Neither the highest entry nor
//! the number of them would tell: entries finish applying out of order.
//!
//! A namespace never used has an empty record, written ahead of the effects
//! that create it. The first purge that finds a namespace open ends its record
//! as a closed one: its trees then carry the bound themselves, durably, and
//! lack nothing the record could stand in for. Its columnar tables do not: a
//! purge writes nothing to a table no entry reached, so a table that ends
//! before the bound may be whole or may be the files of an earlier table of
//! its name. For a namespace with tables the purge therefore leaves a record
//! of what each of them holds, written only when that changed; without tables
//! the record goes, and so it does when the namespace is dropped.

use std::collections::{BTreeMap, BTreeSet};

use coordinode_core::namespace::{
    NAMESPACE_ALLOCATOR_KEY, NamespaceRecord, NamespaceState, decode_namespace_record_key,
};
use lsm_tree::{AbstractTree, AnyTree, Guard, SeqNo};
use serde::{Deserialize, Serialize};

use crate::engine::coverage::TreeCoverage;
use crate::engine::local_journal::recorded_bound;
use crate::engine::partition::Partition;
use crate::engine::scope::NamespaceId;
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::{OplogEntry, OplogOp};
use crate::placement::partition_wire_tag;

/// What every record's key starts with, beside the journal base of the
/// records tree and past its markers' range; the namespace's id follows.
const PREFIX: [u8; 4] = [0x00, b'c', b'j', b's'];

/// The key of `namespace`'s record.
pub(crate) fn key(namespace: NamespaceId) -> [u8; 12] {
    let mut key = [0u8; 12];
    key[..4].copy_from_slice(&PREFIX);
    key[4..].copy_from_slice(&namespace.as_raw().to_be_bytes());
    key
}

/// The namespace whose record is stored at `key`; `None` for any other key.
pub(crate) fn namespace_of(key: &[u8]) -> Option<NamespaceId> {
    let id = key.strip_prefix(&PREFIX)?;
    Some(NamespaceId::from_raw(u64::from_be_bytes(
        id.try_into().ok()?,
    )))
}

/// The journal entries one tree held: every one below `base`, and `marks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Held {
    base: u64,
    marks: Vec<u64>,
}

impl Held {
    /// What `tree` says it holds; `None` when that is nothing.
    fn of(tree: &TreeCoverage) -> Option<Self> {
        let held = Self {
            base: tree.base().map_or(0, |(base, _)| base),
            marks: tree.marked_indices().collect(),
        };
        (held.base > 0 || !held.marks.is_empty()).then_some(held)
    }

    /// These entries without the ones from `end` on.
    #[cfg(feature = "columnar")]
    fn below(mut self, end: u64) -> Self {
        self.base = self.base.min(end);
        self.marks.retain(|&index| index < end);
        self
    }

    /// Whether `tree` holds every one of these entries below `end`.
    fn within(&self, tree: &TreeCoverage, end: u64) -> bool {
        let from = tree.base().map_or(0, |(base, _)| base);
        (from..self.base.min(end)).all(|index| tree.contains(index, 0))
            && self
                .marks
                .iter()
                .all(|&index| index >= end || tree.contains(index, 0))
    }
}

/// What the trees and tables of one namespace held when it closed, or its
/// tables alone when a purge found it open. A tree or table it does not name
/// held nothing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct HeldSet {
    /// By the partition's wire tag; `None` where the trees speak for
    /// themselves, and nothing here stands in for an entry one lacks.
    trees: Option<Vec<(u8, Held)>>,
    /// By the columnar table's id.
    tables: Vec<(String, Held)>,
}

impl HeldSet {
    /// The record of a closed namespace, of which nothing is noted yet: as it
    /// is, that of one never used.
    pub(crate) fn of_closed() -> Self {
        Self {
            trees: Some(Vec::new()),
            tables: Vec::new(),
        }
    }

    /// The record of the tables of an open namespace whose trees carry the
    /// bound of the purge themselves.
    #[cfg(feature = "columnar")]
    pub(crate) fn of_open_tables() -> Self {
        Self {
            trees: None,
            tables: Vec::new(),
        }
    }

    /// Note what the closed namespace's `part` tree holds.
    pub(crate) fn add_tree(&mut self, part: Partition, tree: &TreeCoverage) {
        if let (Some(trees), Some(held)) = (&mut self.trees, Held::of(tree)) {
            trees.push((partition_wire_tag(part), held));
        }
    }

    /// Note what the namespace's table `id` holds of the entries below `end`.
    #[cfg(feature = "columnar")]
    pub(crate) fn add_table(&mut self, id: String, tree: &TreeCoverage, end: u64) {
        if let Some(held) = Held::of(tree) {
            self.tables.push((id, held.below(end)));
        }
    }

    /// This record without what it says of the trees, encoded; `None` when it
    /// names no table. For a build that opens no table: a purge that found the
    /// namespace open ends what was recorded of its trees alone.
    ///
    /// # Errors
    ///
    /// The encoding fails.
    #[cfg(not(feature = "columnar"))]
    pub(crate) fn tables_alone(self) -> StorageResult<Option<Vec<u8>>> {
        if self.tables.is_empty() {
            return Ok(None);
        }
        Self {
            trees: None,
            tables: self.tables,
        }
        .encode()
        .map(Some)
    }

    /// Take over what `earlier`, the namespace's record until now, says of
    /// its tables.
    #[cfg(not(feature = "columnar"))]
    pub(crate) fn keep_tables_of(&mut self, earlier: Self) {
        self.tables = earlier.tables;
    }

    /// Whether the namespace's `part` tree, which holds `tree`, still has
    /// every entry below `end` it had when the namespace closed. Never for
    /// one a purge found open since.
    pub(crate) fn kept_by(&self, part: Partition, tree: &TreeCoverage, end: u64) -> bool {
        let tag = partition_wire_tag(part);
        self.trees.as_ref().is_some_and(|trees| {
            trees
                .iter()
                .filter(|(of, _)| *of == tag)
                .all(|(_, held)| held.within(tree, end))
        })
    }

    /// Whether the namespace's table `id`, which holds `tree`, still has
    /// every entry below `end` it had when this was recorded.
    #[cfg(feature = "columnar")]
    pub(crate) fn kept_by_table(&self, id: &str, tree: &TreeCoverage, end: u64) -> bool {
        self.tables
            .iter()
            .filter(|(of, _)| of == id)
            .all(|(_, held)| held.within(tree, end))
    }

    /// The ids of the tables this was recorded of.
    #[cfg(feature = "columnar")]
    pub(crate) fn table_ids(&self) -> impl Iterator<Item = &str> {
        self.tables.iter().map(|(id, _)| id.as_str())
    }

    /// The record's value.
    ///
    /// # Errors
    ///
    /// The encoding fails.
    pub(crate) fn encode(&self) -> StorageResult<Vec<u8>> {
        rmp_serde::to_vec(self).map_err(|e| {
            StorageError::Serialization(format!("encode what a closed namespace held: {e}"))
        })
    }

    /// Whether this may stand in for an entry a tree lacks: it was recorded
    /// at a close.
    pub(crate) fn speaks_for_trees(&self) -> bool {
        self.trees.is_some()
    }

    /// The record stored as `value`.
    ///
    /// # Errors
    ///
    /// It does not decode.
    pub(crate) fn decode(value: &[u8]) -> StorageResult<Self> {
        rmp_serde::from_slice(value).map_err(|e| {
            StorageError::Serialization(format!("decode what a closed namespace held: {e}"))
        })
    }
}

/// Whether `records`, the deployment's records tree, has a record of
/// `namespace`.
///
/// # Errors
///
/// The read fails.
pub(crate) fn recorded(records: &AnyTree, namespace: NamespaceId) -> StorageResult<bool> {
    Ok(records.contains_key(key(namespace), SeqNo::MAX)?)
}

/// Whether `records`, the deployment's records tree, says that no entry has
/// reached `namespace`: its trees and tables hold nothing.
///
/// # Errors
///
/// The read fails, or the record does not decode.
pub(crate) fn never_used(records: &AnyTree, namespace: NamespaceId) -> StorageResult<bool> {
    let Some(value) = records.get(key(namespace), SeqNo::MAX)? else {
        return Ok(false);
    };
    Ok(HeldSet::decode(&value)? == HeldSet::of_closed())
}

/// Every record in `records`, the deployment's records tree, as stored.
///
/// # Errors
///
/// The read fails.
pub(crate) fn rows(records: &AnyTree) -> StorageResult<Vec<(Vec<u8>, Vec<u8>)>> {
    records
        .prefix(PREFIX, SeqNo::MAX, None)
        .map(|guard| {
            let (key, value) = guard.into_inner()?;
            Ok((key.to_vec(), value.to_vec()))
        })
        .collect()
}

/// The namespace a unit that puts `puts` into the deployment's records
/// creates. A creation hands an id out beside the record it writes; a change
/// of a namespace's settings writes the same record alone and says nothing of
/// when its trees began.
pub(crate) fn created_by<'a>(
    puts: impl Iterator<Item = (&'a [u8], &'a [u8])> + Clone,
) -> Option<NamespaceId> {
    let created = puts.clone().find_map(|(key, value)| {
        let id = decode_namespace_record_key(key)?;
        let record = NamespaceRecord::decode(value)?;
        (record.state == NamespaceState::Live).then_some(id)
    })?;
    puts.map(|(key, _)| key)
        .any(|key| key == NAMESPACE_ALLOCATOR_KEY)
        .then_some(created)
}

/// What the entries a journal still holds say of the beginning and the end
/// of its namespaces.
#[derive(Debug, Default)]
pub(crate) struct Lifetimes {
    /// The entry that created each namespace: no entry before it wrote to
    /// the namespace's trees.
    pub(crate) created: BTreeMap<NamespaceId, u64>,
    /// The namespaces dropped: nothing of them is read again.
    pub(crate) dropped: BTreeSet<NamespaceId>,
}

impl Lifetimes {
    /// Add what `entries` say.
    ///
    /// # Errors
    ///
    /// An entry does not decode.
    pub(crate) fn note(&mut self, entries: &[OplogEntry]) -> StorageResult<()> {
        let records = partition_wire_tag(Partition::Deployment);
        for entry in entries {
            let ops = crate::oplog::convert::expand_units(&entry.ops)?;
            let puts = ops.iter().filter_map(|op| match op {
                OplogOp::Insert {
                    partition,
                    key,
                    value,
                } if *partition == records => Some((key.as_slice(), value.as_slice())),
                _ => None,
            });
            if let Some(namespace) = created_by(puts.clone()) {
                self.created.insert(namespace, entry.index);
            }
            self.dropped.extend(puts.filter_map(|(key, value)| {
                let id = decode_namespace_record_key(key)?;
                let record = NamespaceRecord::decode(value)?;
                (record.state == NamespaceState::Dropping).then_some(id)
            }));
        }
        Ok(())
    }
}

/// What the deployment's records say of the journal's purged beginning.
#[derive(Debug, Default)]
pub(crate) struct PurgeProof {
    /// Every entry below it had been applied, and was in the tables of every
    /// tree it wrote to.
    pub(crate) below: u64,
    /// The record of each namespace that has one.
    pub(crate) sets: BTreeMap<NamespaceId, HeldSet>,
}

impl PurgeProof {
    /// Read from `records`, whose own journal coverage is `own`.
    ///
    /// # Errors
    ///
    /// The bound or a record does not decode, or the read fails.
    pub(crate) fn read(records: &AnyTree, own: &TreeCoverage) -> StorageResult<Self> {
        let sets = rows(records)?
            .iter()
            .map(|(key, value)| {
                let namespace = namespace_of(key).ok_or_else(|| {
                    StorageError::Serialization(format!(
                        "the key of a closed namespace's record holds {} bytes, expected 12",
                        key.len()
                    ))
                })?;
                Ok((namespace, HeldSet::decode(value)?))
            })
            .collect::<StorageResult<_>>()?;
        Ok(Self {
            below: recorded_bound(own.base())?,
            sets,
        })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
