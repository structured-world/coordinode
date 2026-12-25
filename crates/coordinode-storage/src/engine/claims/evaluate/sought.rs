//! Whether a node a find-or-create did not find was committed past its view.

use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{
    NodeId, NodeRecord, decode_written_node, encode_node_key, encode_temporal_node_key,
};
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::LabelSchema;
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::txn::sought::{SoughtEntries, SoughtNode, SoughtProperty};
use rustc_hash::FxHashMap;

use super::{Closures, StagedPoints, current_binding, decoded_node, is_node_copy, label_body};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;
use crate::error::StorageResult;

/// A node committed since the attempt's view that it looked for and did not
/// find.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnseenNode {
    /// The node.
    pub node: NodeId,
    /// The commit that last wrote it: a view holding this commit finds it.
    pub commit_ts: u64,
}

/// The latest committed of the nodes matching any pattern of `sought` that
/// was written at or past `unseen_from`, the first commit the attempt's
/// `view` may not hold; `None` when every one of them is as absent as the
/// attempt found it.
///
/// A pattern an index answered is looked up in that index's entries as they
/// stand; the others are decided together from the node rows written since.
/// Nodes written before are not judged: the attempt's lookup did.
pub fn committed_since(
    engine: &StorageEngine,
    sought: &[SoughtNode],
    (view, unseen_from): (lsm_tree::SeqNo, lsm_tree::SeqNo),
    staged_points: StagedPoints<'_>,
) -> StorageResult<Option<UnseenNode>> {
    // The ordinary case: no node was written since.
    let mut written = false;
    for part in super::NODE_ROW_PARTITIONS {
        written |= engine.may_have_changed_since(part, unseen_from)?;
    }
    if !written {
        return Ok(None);
    }
    let mut search = Search {
        engine,
        view,
        unseen_from,
        closures: Closures::new(engine, staged_points),
        types: FxHashMap::default(),
        dictionary: None,
        latest: None,
    };
    let mut by_row: Vec<&SoughtNode> = Vec::new();
    for pattern in sought {
        let answered = match pattern.entries() {
            Some(entries) => search.by_entries(pattern, entries)?,
            None => false,
        };
        if !answered {
            by_row.push(pattern);
        }
    }
    if !by_row.is_empty() {
        search.by_written_rows(&by_row)?;
    }
    Ok(search.latest)
}

/// The patterns naming the same properties, by the key of the values each
/// one wants: a row is looked up in it once, however many there are.
struct SameProperties<'s> {
    properties: Vec<(&'s str, Option<u32>)>,
    wanted: FxHashMap<&'s [u8], Vec<&'s SoughtNode>>,
}

struct Search<'e> {
    engine: &'e StorageEngine,
    view: lsm_tree::SeqNo,
    unseen_from: lsm_tree::SeqNo,
    closures: Closures<'e>,
    /// The definition of each type met; `None` for one without.
    types: FxHashMap<LabelId, Option<LabelSchema>>,
    /// Loaded once a property is met whose id the statement did not know.
    dictionary: Option<FieldInterner>,
    latest: Option<UnseenNode>,
}

impl Search<'_> {
    /// Look `pattern` up by its index `entries`. `false` when they prove
    /// nothing: the index changed since the attempt's view, so entries it
    /// was answered from may be gone.
    fn by_entries(&mut self, pattern: &SoughtNode, entries: &SoughtEntries) -> StorageResult<bool> {
        use coordinode_core::index::encoding::{decode_entry, entry_value_prefix};

        // A common value has many entries: each is judged as it is read.
        let mut named: Option<UnseenNode> = None;
        for &generation in &entries.generations {
            let prefix = entry_value_prefix(generation, &entries.tuple);
            for guard in self.engine.prefix_scan(Partition::Idx, &prefix)? {
                let (key, _) = guard.into_inner()?;
                let Some((owner, valid_from)) = decode_entry(generation, &key) else {
                    continue;
                };
                let node = NodeId::from_raw(owner);
                let (part, key) = match valid_from {
                    None => (Partition::Node, encode_node_key(entries.shard_id, node)),
                    Some(from) => (
                        Partition::NodeHistory,
                        encode_temporal_node_key(entries.shard_id, node, from),
                    ),
                };
                // An entry the attempt's view held names a node it judged.
                if self
                    .engine
                    .written_since_snapshot(part, &key, self.unseen_from)?
                    && let Some((record, commit_ts)) = self.row(part, &key)?
                    && self.is_unseen(pattern, (part, &key), &record)?
                {
                    named = later(named, UnseenNode { node, commit_ts });
                }
            }
        }
        // After the read: a definition unchanged by now was unchanged while
        // its entries were read.
        if self.engine.written_since_snapshot(
            Partition::Schema,
            &entries.definition,
            self.unseen_from,
        )? {
            return Ok(false);
        }
        if let Some(named) = named {
            self.latest = later(self.latest, named);
        }
        Ok(true)
    }

    /// Look all of `patterns` up in the node rows written since the view.
    fn by_written_rows(&mut self, patterns: &[&SoughtNode]) -> StorageResult<()> {
        let mut groups: Option<Vec<SameProperties<'_>>> = None;
        let mut key_of_row = Vec::new();
        for part in super::NODE_ROW_PARTITIONS {
            for key in self.engine.changed_keys_since(part, self.unseen_from)? {
                if Partition::of_node_row(&key) != part {
                    continue;
                }
                let Some((_, node)) = decode_written_node(&key) else {
                    continue;
                };
                let Some((record, commit_ts)) = self.row(part, &key)? else {
                    continue;
                };
                // Built once a row is there to look up.
                let groups = match &mut groups {
                    Some(groups) => groups,
                    None => groups.insert(self.grouped(patterns)?),
                };
                for group in groups.iter() {
                    key_of_row.clear();
                    let whole = group.properties.iter().all(|&(name, field)| {
                        held(&record, name, field)
                            .inspect(|value| SoughtNode::append_value_key(value, &mut key_of_row))
                            .is_some()
                    });
                    if !whole {
                        continue;
                    }
                    for pattern in group
                        .wanted
                        .get(key_of_row.as_slice())
                        .into_iter()
                        .flatten()
                    {
                        if self.is_unseen(pattern, (part, &key), &record)? {
                            self.latest = later(self.latest, UnseenNode { node, commit_ts });
                            break;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn grouped<'s>(
        &mut self,
        patterns: &[&'s SoughtNode],
    ) -> StorageResult<Vec<SameProperties<'s>>> {
        let mut at: FxHashMap<Vec<&'s str>, usize> = FxHashMap::default();
        let mut groups: Vec<SameProperties<'s>> = Vec::new();
        for &pattern in patterns {
            let names: Vec<&str> = pattern.properties().iter().map(|p| &*p.name).collect();
            let group = match at.get(&names) {
                Some(&group) => group,
                None => {
                    let mut properties = Vec::with_capacity(names.len());
                    for property in pattern.properties() {
                        properties.push((&*property.name, self.field_of(property)?));
                    }
                    at.insert(names, groups.len());
                    groups.push(SameProperties {
                        properties,
                        wanted: FxHashMap::default(),
                    });
                    groups.len() - 1
                }
            };
            groups[group]
                .wanted
                .entry(pattern.values_key())
                .or_default()
                .push(pattern);
        }
        Ok(groups)
    }

    /// The id `property` is stored under. One the statement did not know, as
    /// no node had carried it, may have been given since.
    fn field_of(&mut self, property: &SoughtProperty) -> StorageResult<Option<u32>> {
        if property.field.is_some() {
            return Ok(property.field);
        }
        let dictionary = match &mut self.dictionary {
            Some(loaded) => loaded,
            None => self
                .dictionary
                .insert(crate::engine::metadata::load_field_dictionary(self.engine)?),
        };
        Ok(dictionary.lookup(&property.name))
    }

    /// The node row under `key` as it stands, with the commit that wrote it.
    fn row(&self, part: Partition, key: &[u8]) -> StorageResult<Option<(NodeRecord, u64)>> {
        let Some((bytes, commit_ts)) = self.engine.get_versioned(part, key)? else {
            return Ok(None);
        };
        // A copy of a temporal node's state is no node row.
        if is_node_copy(&bytes) {
            return Ok(None);
        }
        Ok(Some((decoded_node(&bytes)?, commit_ts)))
    }

    /// Whether `record`, written under `key` since the view, is a node of
    /// `pattern` the attempt did not see. At an end of a path it may have
    /// seen the node: as one of the pattern in its view, untouched since any
    /// commit that view may have missed.
    fn is_unseen(
        &mut self,
        pattern: &SoughtNode,
        (part, key): (Partition, &[u8]),
        record: &NodeRecord,
    ) -> StorageResult<bool> {
        if !self.matches(pattern, record)? {
            return Ok(false);
        }
        if !pattern.is_end_of_path()
            || self
                .engine
                .written_between(part, key, self.unseen_from, self.view)?
        {
            return Ok(true);
        }
        let Some(seen) = self.engine.snapshot_get(&self.view, part, key)? else {
            return Ok(true);
        };
        Ok(is_node_copy(&seen) || !self.matches(pattern, &decoded_node(&seen)?)?)
    }

    /// Whether `record` is a node of `pattern`, as a match judges it: a
    /// document property compares under what the node's type declares of it.
    fn matches(&mut self, pattern: &SoughtNode, record: &NodeRecord) -> StorageResult<bool> {
        for property in pattern.properties() {
            let field = self.field_of(property)?;
            let Some(value) = held(record, &property.name, field) else {
                return Ok(false);
            };
            if !self.equal(record, &property.name, value, &property.value)? {
                return Ok(false);
            }
        }
        for label in pattern.labels() {
            if !self.closures.carries_named(&record.labels, label)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn equal(
        &mut self,
        record: &NodeRecord,
        name: &str,
        value: &Value,
        wanted: &Value,
    ) -> StorageResult<bool> {
        let structured =
            |v: &Value| matches!(v, Value::Map(_) | Value::Array(_) | Value::Document(_));
        if !(structured(value) && structured(wanted)) {
            return Ok(value == wanted);
        }
        let Some(&primary) = record.labels.first() else {
            return Ok(value.same_value(wanted));
        };
        if !self.types.contains_key(&primary) {
            let definition = self.definition_of(primary)?;
            self.types.insert(primary, definition);
        }
        let declared = self
            .types
            .get(&primary)
            .and_then(Option::as_ref)
            .and_then(|definition| definition.get_property(name));
        Ok(match declared {
            Some(property) => {
                let sets: Vec<&[String]> = property.unordered.iter().map(Vec::as_slice).collect();
                value.same_value_under(wanted, &sets)
            }
            None => value.same_value(wanted),
        })
    }

    fn definition_of(&self, label: LabelId) -> StorageResult<Option<LabelSchema>> {
        let staged_points = self.closures.staged_points;
        let name = self.closures.name_of(label)?;
        match current_binding(self.engine, &name, staged_points)?
            .filter(|binding| binding.live_id() == Some(label))
            .map(|binding| binding.declared_revision())
        {
            None | Some(0) => Ok(None),
            Some(revision) => label_body(self.engine, &name, revision, staged_points),
        }
    }
}

/// `next`, unless `known` was committed after it.
fn later(known: Option<UnseenNode>, next: UnseenNode) -> Option<UnseenNode> {
    Some(match known {
        Some(known) if known.commit_ts >= next.commit_ts => known,
        _ => next,
    })
}

/// The property `name` of `record`: under its id, or by name when the type
/// does not declare it.
fn held<'r>(record: &'r NodeRecord, name: &str, field: Option<u32>) -> Option<&'r Value> {
    field
        .and_then(|field| record.get(field))
        .or_else(|| record.get_extra(name))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
