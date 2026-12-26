//! Whether every `IMPLIES` a store declares is also recorded under the label
//! it implies. This release judges a change of a label by the types recorded
//! as implying it, and takes a label with no such record for one nothing
//! implies. A store written before those records existed declares
//! implications without them, so served as it is it would accept a definition
//! its implying types contradict. Its format number is the same, so the store
//! is read once and the marker then records that the two agree
//! ([`super::IMPLICATIONS_LINE`]).
//!
//! A definition without its record refuses the store. The record is not
//! derived here: nothing of a store is rewritten by an open.
//!
//! The search reads and never writes, over what
//! [`super::timeline`] reads: the schema tree of every namespace the open
//! would open, and every entry the retained logs still hold, covered or not.
//! One entry cannot be judged alone, because a definition changed without
//! touching its implications writes no record of them again, so an entry is
//! judged over the trees and the entries before it.

use std::collections::BTreeMap;
use std::path::Path;

use coordinode_core::schema::definition::{
    LABEL_CURRENT_REVISION_KEY_PREFIX, LABEL_SCHEMA_KEY_PREFIX, LabelSchema,
    encode_label_current_revision_key, encode_label_schema_key,
};
use coordinode_core::schema::label_id::{
    IMPLIED_BY_KEY_PREFIX, LabelBinding, LabelId, decode_implied_by_key, implied_by_key,
};
use coordinode_core::txn::proposal::Mutation;

use crate::engine::config::StorageConfig;
use crate::engine::partition::Partition;
use crate::engine::scope::{NamespaceId, TreeId};
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::OplogOp;

/// A type that implies a label which has no record of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnrecordedImplication {
    /// The type declaring the implication.
    pub label: String,
    /// The label it implies.
    pub implied: String,
}

/// An [`UnrecordedImplication`] and where it was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnrecordedFinding {
    /// The implication.
    pub implication: UnrecordedImplication,
    /// Where it lies: the schema tree of a namespace, an entry of a log.
    pub place: String,
}

impl UnrecordedFinding {
    /// The refusal of the store at `path` for this implication.
    #[must_use]
    pub fn refusal(self, path: &Path) -> StorageError {
        StorageError::ImplicationUnrecorded {
            path: path.display().to_string(),
            place: self.place,
            label: self.implication.label,
            implied: self.implication.implied,
        }
    }
}

/// What one schema record says of implications.
#[derive(Debug)]
enum Fact {
    /// The identity and revision a label's name is bound to.
    Binding(LabelBinding),
    /// The labels one revision of a definition implies, in force or as its
    /// candidate.
    Implies(Vec<String>),
    /// A type is recorded as implying a label; the key names both.
    Recorded,
}

/// The implications of one namespace's catalog and their records, gathered
/// record by record in any order from a tree, a log or an image.
#[derive(Debug, Default)]
pub struct DeclaredImplications {
    facts: BTreeMap<Vec<u8>, Fact>,
}

/// Bytes of the map one fact accounts for, its node at least a third full
/// and the nodes above it included.
const SLOT: usize = 3 * core::mem::size_of::<(Vec<u8>, Fact)>();

/// Bytes of one whole node of the map, which the first fact allocates: its
/// eleven slots and its header.
const NODE: usize = 12 * core::mem::size_of::<(Vec<u8>, Fact)>();

impl DeclaredImplications {
    /// The most heap bytes [`Self::put`] holds at once for the schema record
    /// `payload` at `key`, what it keeps included; `None` for a record it
    /// passes over.
    ///
    /// # Errors
    ///
    /// `payload` is not the definition its key says it is.
    pub fn bytes_to_put(key: &[u8], payload: &[u8]) -> StorageResult<Option<u64>> {
        let lists = if is_definition_key(key) {
            // Read for the definition in force and for its candidate, and
            // joined in one list of both.
            3 * LabelSchema::implication_facts_bound(payload).map_err(|e| undecodable(key, &e))?
        } else if key.starts_with(LABEL_CURRENT_REVISION_KEY_PREFIX)
            || key.starts_with(IMPLIED_BY_KEY_PREFIX)
        {
            0
        } else {
            return Ok(None);
        };
        Ok(Some((NODE + SLOT + key.len() + lists) as u64))
    }

    /// Take the schema record `payload` at `key`, in place of what stood
    /// there, and return the heap bytes kept for it. `payload` is the value
    /// without the revision a stored record carries. Nothing is kept of a
    /// record that says nothing of implications, nor of a definition that
    /// implies nothing.
    ///
    /// # Errors
    ///
    /// `payload` is not what its key says it is.
    pub fn put(&mut self, key: &[u8], payload: &[u8]) -> StorageResult<u64> {
        let mut lists = 0;
        let fact = if key.starts_with(LABEL_CURRENT_REVISION_KEY_PREFIX) {
            Fact::Binding(
                LabelBinding::decode(payload)
                    .ok_or_else(|| undecodable(key, &"not a name binding"))?,
            )
        } else if is_definition_key(key) {
            let read = |candidate| {
                LabelSchema::implication_facts_from_msgpack(payload, candidate)
                    .map(|facts| facts.implies)
                    .map_err(|e| undecodable(key, &e))
            };
            let mut implies = read(false)?;
            implies.append(&mut read(true)?);
            implies.sort_unstable();
            implies.dedup();
            if implies.is_empty() {
                self.remove(key);
                return Ok(0);
            }
            implies.shrink_to_fit();
            lists = implies.capacity() * core::mem::size_of::<String>()
                + implies.iter().map(String::capacity).sum::<usize>();
            Fact::Implies(implies)
        } else if key.starts_with(IMPLIED_BY_KEY_PREFIX) {
            decode_implied_by_key(key)
                .ok_or_else(|| undecodable(key, &"the key names no two labels"))?;
            Fact::Recorded
        } else {
            return Ok(0);
        };
        let node = if self.facts.is_empty() { NODE } else { 0 };
        self.facts.insert(key.to_vec(), fact);
        Ok((node + SLOT + key.len() + lists) as u64)
    }

    /// Take away the record at `key`.
    fn remove(&mut self, key: &[u8]) {
        self.facts.remove(key);
    }

    /// Take away the records in `[start, end)`.
    fn remove_range(&mut self, start: &[u8], end: &[u8]) {
        self.facts
            .retain(|key, _| key.as_slice() < start || key.as_slice() >= end);
    }

    /// The first implication declared by a label's current definition that is
    /// not recorded under the label it implies; `None` when every one is.
    #[must_use]
    pub fn unrecorded(&self) -> Option<UnrecordedImplication> {
        self.facts
            .range(LABEL_CURRENT_REVISION_KEY_PREFIX.to_vec()..)
            .take_while(|(key, _)| key.starts_with(LABEL_CURRENT_REVISION_KEY_PREFIX))
            .find_map(|(key, _)| self.unrecorded_of(key))
    }

    /// [`Self::unrecorded`] for the one label whose name binding is at `key`.
    fn unrecorded_of(&self, key: &[u8]) -> Option<UnrecordedImplication> {
        let binding = self.binding(key)?;
        let revision = binding.declared_revision();
        if revision == 0 {
            return None;
        }
        let Fact::Implies(implies) = self
            .facts
            .get(&encode_label_schema_key(binding.id, revision))?
        else {
            return None;
        };
        let implied = implies
            .iter()
            .find(|implied| !self.is_recorded(implied, binding.id))?;
        let name = key.strip_prefix(LABEL_CURRENT_REVISION_KEY_PREFIX)?;
        Some(UnrecordedImplication {
            label: String::from_utf8_lossy(name).into_owned(),
            implied: implied.clone(),
        })
    }

    /// Whether `child` is recorded under the identity `implied` has now.
    fn is_recorded(&self, implied: &str, child: LabelId) -> bool {
        self.binding(&encode_label_current_revision_key(implied))
            .and_then(|binding| binding.live_id())
            .is_some_and(|parent| {
                self.facts
                    .contains_key(implied_by_key(parent, child).as_slice())
            })
    }

    fn binding(&self, key: &[u8]) -> Option<LabelBinding> {
        match self.facts.get(key)? {
            Fact::Binding(binding) => Some(*binding),
            _ => None,
        }
    }
}

/// Whether `key` is where a revision of a label's definition is stored: only
/// the key an identity and a revision encode to, the one a binding reaches.
fn is_definition_key(key: &[u8]) -> bool {
    key.strip_prefix(LABEL_SCHEMA_KEY_PREFIX)
        .and_then(|rest| std::str::from_utf8(rest).ok())
        .and_then(|rest| rest.split_once(':'))
        .and_then(|(id, revision)| {
            Some((
                LabelId::new(id.parse().ok()?)?,
                revision.parse::<u64>().ok()?,
            ))
        })
        .is_some_and(|(id, revision)| encode_label_schema_key(id, revision) == key)
}

fn undecodable(key: &[u8], why: &dyn std::fmt::Display) -> StorageError {
    StorageError::Serialization(format!(
        "the schema record {}: {why}",
        String::from_utf8_lossy(key)
    ))
}

/// The first implication the store `config` names declares without its
/// record, or `None` when every one has it: the schema tree of every
/// namespace the store's open would open and every entry its retained log
/// holds have been read. Nothing of the store is changed.
///
/// # Errors
///
/// A tree or a log segment cannot be opened or read, a schema record does
/// not decode, or the store's routing names an endpoint `config` lacks.
pub fn find_unrecorded_implication(
    config: &StorageConfig,
) -> StorageResult<Option<UnrecordedFinding>> {
    let mut catalogs = read_trees(config)?;
    for (namespace, catalog) in &catalogs {
        if let Some(implication) = catalog.unrecorded() {
            return Ok(Some(UnrecordedFinding {
                implication,
                place: format!("the schema tree of namespace {namespace}"),
            }));
        }
    }
    for (shard, dirs) in super::timeline::shard_logs(config)? {
        let mut found = None;
        crate::oplog::manager::visit_retained_entries(&dirs, shard, |entry| {
            found = apply_entry(&mut catalogs, &entry.ops)?.map(|found| (entry.index, found));
            Ok(found.is_none())
        })?;
        if let Some((index, implication)) = found {
            return Ok(Some(UnrecordedFinding {
                implication,
                place: format!("entry {index} of log shard {shard}"),
            }));
        }
    }
    // An entry is judged by the labels it publishes. One that takes a record
    // or an implied label away from a type it does not publish shows here.
    Ok(catalogs.iter().find_map(|(namespace, catalog)| {
        catalog.unrecorded().map(|implication| UnrecordedFinding {
            implication,
            place: format!("the retained log of namespace {namespace}"),
        })
    }))
}

/// What the schema tree of every namespace the store's open would open says
/// of implications, as its latest visible state.
fn read_trees(
    config: &StorageConfig,
) -> StorageResult<BTreeMap<NamespaceId, DeclaredImplications>> {
    use lsm_tree::{AbstractTree as _, Guard as _};
    let view = crate::engine::rebuild::inspecting(config);
    let records = super::timeline::deployment_records(&view)?;
    let routing = super::timeline::routing(&records, config, Partition::Schema)?;
    let mut catalogs = BTreeMap::new();
    for namespace in super::timeline::namespaces(config, &records)? {
        let tree = view
            .tree_config_at(
                Partition::Schema,
                &TreeId::namespace(namespace, Partition::Schema).dir(),
                super::timeline::fresh_seqno(),
                Some(&routing),
            )
            .open()?;
        let mut catalog = DeclaredImplications::default();
        for prefix in [
            LABEL_CURRENT_REVISION_KEY_PREFIX,
            LABEL_SCHEMA_KEY_PREFIX,
            IMPLIED_BY_KEY_PREFIX,
        ] {
            for guard in tree.prefix(prefix, lsm_tree::SeqNo::MAX, None) {
                let (key, value) = guard.into_inner()?;
                let payload = if crate::engine::revision::stamped(Partition::Schema, &key) {
                    crate::engine::revision::payload_of(&value)?
                } else {
                    &value
                };
                catalog.put(&key, payload)?;
            }
        }
        catalogs.insert(namespace, catalog);
    }
    Ok(catalogs)
}

/// Take one log entry's schema writes into `catalogs`, unit by unit, and
/// return the first implication a unit publishes without its record. A unit
/// is judged whether or not its apply took it: the log hands it to its
/// readers either way. The entry's own writes, outside any unit frame, are
/// one unit.
///
/// A name a registration command binds is not followed: the log holds no
/// identity for it. Such a command lies in the log of a store that was
/// served, and one served without the marker's line kept no records, so
/// whatever implies that name is without its record.
fn apply_entry(
    catalogs: &mut BTreeMap<NamespaceId, DeclaredImplications>,
    ops: &[OplogOp],
) -> StorageResult<Option<UnrecordedImplication>> {
    let mut own = Unit::new(catalogs);
    for op in ops {
        let part = |tag: u8| crate::placement::partition_from_wire_tag(tag);
        match op {
            OplogOp::Namespace { id } => own.namespace = Some(NamespaceId::from_raw(*id)),
            OplogOp::Insert {
                partition,
                key,
                value,
            } => own.put(part(*partition), key, value)?,
            OplogOp::Delete { partition, key } => own.remove(part(*partition), key)?,
            OplogOp::RemoveRange {
                partition,
                start,
                end,
            } => own.remove_range(part(*partition), start, end)?,
            _ => {}
        }
    }
    if let Some(found) = own.unrecorded() {
        return Ok(Some(found));
    }
    for op in ops {
        let OplogOp::Unit { frame } = op else {
            continue;
        };
        let (proposal, _) = coordinode_core::txn::frame::decode_proposal_rows(
            frame,
            &coordinode_core::txn::frame::DecodeLimits::DEFAULT,
        )?;
        let mut unit = Unit::new(catalogs);
        for mutation in &proposal.mutations {
            match mutation {
                Mutation::Namespace(namespace) => unit.namespace = Some(*namespace),
                Mutation::Put {
                    partition,
                    key,
                    value,
                } => unit.put(Some(Partition::from(*partition)), key, value)?,
                Mutation::Delete { partition, key } => {
                    unit.remove(Some(Partition::from(*partition)), key)?;
                }
                Mutation::RemoveRange {
                    partition,
                    start,
                    end,
                } => unit.remove_range(Some(Partition::from(*partition)), start, end)?,
                _ => {}
            }
        }
        if let Some(found) = unit.unrecorded() {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// The schema writes of one unit, as they are taken into the catalogs.
struct Unit<'c> {
    catalogs: &'c mut BTreeMap<NamespaceId, DeclaredImplications>,
    /// The namespace the writes after its marker belong to.
    namespace: Option<NamespaceId>,
    /// The name bindings the unit writes.
    published: Vec<(NamespaceId, Vec<u8>)>,
}

impl<'c> Unit<'c> {
    fn new(catalogs: &'c mut BTreeMap<NamespaceId, DeclaredImplications>) -> Self {
        Self {
            catalogs,
            namespace: None,
            published: Vec::new(),
        }
    }

    /// The namespace and catalog a write to `part` changes; `None` for a
    /// write outside the schema.
    fn catalog(
        &mut self,
        part: Option<Partition>,
    ) -> StorageResult<Option<(NamespaceId, &mut DeclaredImplications)>> {
        if part != Some(Partition::Schema) {
            return Ok(None);
        }
        let namespace = self.namespace.ok_or_else(|| {
            StorageError::Serialization("a log entry writes the schema of no namespace".into())
        })?;
        Ok(Some((
            namespace,
            self.catalogs.entry(namespace).or_default(),
        )))
    }

    fn put(&mut self, part: Option<Partition>, key: &[u8], payload: &[u8]) -> StorageResult<()> {
        if let Some((namespace, catalog)) = self.catalog(part)? {
            catalog.put(key, payload)?;
            if key.starts_with(LABEL_CURRENT_REVISION_KEY_PREFIX) {
                self.published.push((namespace, key.to_vec()));
            }
        }
        Ok(())
    }

    fn remove(&mut self, part: Option<Partition>, key: &[u8]) -> StorageResult<()> {
        if let Some((_, catalog)) = self.catalog(part)? {
            catalog.remove(key);
        }
        Ok(())
    }

    fn remove_range(
        &mut self,
        part: Option<Partition>,
        start: &[u8],
        end: &[u8],
    ) -> StorageResult<()> {
        if let Some((_, catalog)) = self.catalog(part)? {
            catalog.remove_range(start, end);
        }
        Ok(())
    }

    /// The first implication of a label the unit publishes that is not
    /// recorded once the whole unit is taken.
    fn unrecorded(&self) -> Option<UnrecordedImplication> {
        self.published
            .iter()
            .find_map(|(namespace, key)| self.catalogs.get(namespace)?.unrecorded_of(key))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
