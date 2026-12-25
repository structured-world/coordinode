//! Whether a match a find-or-create did not find was committed past its view.
//!
//! The attempt found no match, so any match there is now goes through
//! something written since: a node row, a relationship or its properties.
//! Those are the only places looked at, and from each of them the whole
//! pattern is checked as it stands, by the rules a match goes by. A match told
//! of here can be one the pattern itself would leave out only by a value that
//! is not kept (a computed property) or that the statement named no way to
//! tell: the statement then runs once more on a view holding the write, and
//! nothing written before that view tells again.

use coordinode_core::budget::QueryBudget;
use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{
    NodeId, NodeRecord, decode_written_node, encode_node_key, encode_temporal_node_key,
    temporal_node_id_prefix,
};
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::{LabelSchema, PropertyDef};
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::txn::sought::{SoughtEntries, SoughtMatch, SoughtNode, SoughtProperty};
use rustc_hash::FxHashMap;

use super::{Closures, StagedPoints, current_binding, decoded_node, is_node_copy, label_body};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;
use crate::error::StorageResult;

mod conditions;
mod paths;

use paths::{KnownType, Paths};

/// A match committed since the attempt's view that it looked for and did not
/// find.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnseenMatch {
    /// The node of it that was written, or the source of the relationship.
    pub node: NodeId,
    /// The commit that last wrote that: a view holding this commit finds it.
    pub commit_ts: u64,
}

/// The latest committed of the matches of any pattern of `sought` that came
/// with a write at or past `unseen_from`, the first commit the attempt's
/// view may not hold; `None` when every pattern is as absent as the attempt
/// found it.
///
/// A node an index answered for is looked up in that index's entries as they
/// stand; the others are decided together from the rows written since.
/// `budget` bounds the reading, and pays for what is remembered of it.
pub fn committed_since(
    engine: &StorageEngine,
    sought: &[SoughtMatch],
    unseen_from: lsm_tree::SeqNo,
    staged_points: StagedPoints<'_>,
    budget: Option<&QueryBudget>,
) -> StorageResult<Option<UnseenMatch>> {
    let mut search = Search {
        engine,
        unseen_from,
        closures: Closures::new(engine, staged_points),
        types: FxHashMap::default(),
        dictionary: None,
        edge_types: None,
        known_types: FxHashMap::default(),
        read: Vec::new(),
        budget,
        latest: None,
    };
    let mut paths = Paths::new(
        sought.iter().filter_map(|sought| match sought {
            SoughtMatch::Path(path) => Some(path),
            SoughtMatch::Node(_) => None,
        }),
        budget,
    );
    // The ordinary case: nothing was written since.
    let mut written = false;
    for part in super::NODE_ROW_PARTITIONS {
        written |= engine.may_have_changed_since(part, unseen_from)?;
    }
    if written {
        let mut by_row: Vec<Place<'_>> = Vec::new();
        for pattern in sought {
            let SoughtMatch::Node(pattern) = pattern else {
                continue;
            };
            let answered = match pattern.entries() {
                Some(entries) => search.by_entries(pattern, entries)?,
                None => false,
            };
            if !answered {
                by_row.push(Place {
                    pattern,
                    on_path: None,
                });
            }
        }
        for (at, path) in paths.iter() {
            let places = (0..=path.hops.len()).filter_map(|place| {
                Some(Place {
                    pattern: path.node_at(place)?,
                    on_path: Some((at, place)),
                })
            });
            // Written, a node in hand or any node at all becomes no other
            // one of the path, unless a condition reads what it holds.
            let read = |place| {
                let named = path.first_named(place);
                let mut reads = path.conditions.iter().flat_map(|c| c.read());
                reads.any(|read| read.place() == Some(named))
            };
            by_row.extend(places.filter(|at| {
                at.pattern.itself().is_none()
                    && (!at.pattern.is_any() || at.on_path.is_some_and(|(_, place)| read(place)))
            }));
        }
        if !by_row.is_empty() {
            search.by_written_rows(&by_row, &mut paths)?;
        }
    }
    if !paths.is_empty() {
        paths.by_written_relationships(&mut search)?;
    }
    Ok(search.latest)
}

/// A node pattern, alone or at a place of a path.
#[derive(Clone, Copy)]
struct Place<'s> {
    pattern: &'s SoughtNode,
    /// The number of the path and the place in it.
    on_path: Option<(usize, usize)>,
}

/// The patterns naming the same properties, by the key of the values each
/// one wants: a row is looked up in it once, however many there are.
struct SameProperties<'s> {
    properties: Vec<(&'s str, Option<u32>)>,
    wanted: FxHashMap<&'s [u8], Vec<Place<'s>>>,
}

/// The node rows read last, kept for the next pattern to be judged by: the
/// two ends of one relationship are read for every path it may be on.
const ROWS_KEPT: usize = 4;

type NodeRows = std::rc::Rc<[NodeRecord]>;

struct Search<'e> {
    engine: &'e StorageEngine,
    unseen_from: lsm_tree::SeqNo,
    closures: Closures<'e>,
    /// The definition of each type met; `None` for one without.
    types: FxHashMap<LabelId, Option<LabelSchema>>,
    /// Loaded once a property is met whose id the statement did not know.
    dictionary: Option<FieldInterner>,
    /// Every relationship type, once a pattern names none.
    edge_types: Option<std::rc::Rc<[String]>>,
    /// The relationship types a route met, by name.
    known_types: FxHashMap<String, std::rc::Rc<KnownType>>,
    /// The last [`ROWS_KEPT`] nodes read, the latest last.
    read: Vec<((u16, NodeId), NodeRows)>,
    budget: Option<&'e QueryBudget>,
    latest: Option<UnseenMatch>,
}

impl Search<'_> {
    /// Count `units` of work, stopping where the statement has to.
    fn work(&self, units: u64) -> StorageResult<()> {
        if let Some(budget) = self.budget {
            budget.work(units)?;
        }
        Ok(())
    }

    /// Look `pattern` up by its index `entries`. `false` when they prove
    /// nothing: the index changed since the attempt's view, so entries it
    /// was answered from may be gone.
    fn by_entries(&mut self, pattern: &SoughtNode, entries: &SoughtEntries) -> StorageResult<bool> {
        use coordinode_core::index::encoding::{decode_entry, entry_value_prefix};

        // A common value has many entries: each is judged as it is read.
        let mut named: Option<UnseenMatch> = None;
        for &generation in &entries.generations {
            let prefix = entry_value_prefix(generation, &entries.tuple);
            for guard in self.engine.prefix_scan(Partition::Idx, &prefix)? {
                let (key, _) = guard.into_inner()?;
                self.work(1)?;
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
                // An entry the attempt's view held names a node it judged,
                // and one of the pattern's as it stands is one it missed.
                if self
                    .engine
                    .written_since_snapshot(part, &key, self.unseen_from)?
                    && let Some((record, commit_ts)) = self.row(part, &key)?
                    && self.matches(pattern, &record)?
                {
                    named = later(named, UnseenMatch { node, commit_ts });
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

    /// Look all of `places` up in the node rows written since the view. A
    /// node at a place of one of `paths` tells of a match when the path leads
    /// both ways from it.
    fn by_written_rows(
        &mut self,
        places: &[Place<'_>],
        paths: &mut Paths<'_>,
    ) -> StorageResult<()> {
        let mut groups: Option<Vec<SameProperties<'_>>> = None;
        let mut key_of_row = Vec::new();
        for part in super::NODE_ROW_PARTITIONS {
            for key in self.engine.changed_keys_since(part, self.unseen_from)? {
                self.work(1)?;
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
                    None => groups.insert(self.grouped(places)?),
                };
                for group in groups.iter() {
                    key_of_row.clear();
                    let whole = group.properties.iter().all(|&(name, field)| {
                        held(&record, name, field)
                            .inspect(|value| SoughtNode::append_lookup_key(value, &mut key_of_row))
                            .is_some()
                    });
                    if !whole {
                        continue;
                    }
                    for place in group
                        .wanted
                        .get(key_of_row.as_slice())
                        .into_iter()
                        .flatten()
                    {
                        let matches = self.matches(place.pattern, &record)?
                            && match place.on_path {
                                None => true,
                                Some((at, place)) => paths.leads_through(at, place, node, self)?,
                            };
                        if matches {
                            self.latest = later(self.latest, UnseenMatch { node, commit_ts });
                            break;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn grouped<'s>(&mut self, places: &[Place<'s>]) -> StorageResult<Vec<SameProperties<'s>>> {
        let mut at: FxHashMap<Vec<&'s str>, usize> = FxHashMap::default();
        let mut groups: Vec<SameProperties<'s>> = Vec::new();
        for &place in places {
            let pattern = place.pattern;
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
                .entry(pattern.lookup_key())
                .or_default()
                .push(place);
        }
        Ok(groups)
    }

    /// The id `property` is stored under. One the statement did not know, as
    /// no node had carried it, may have been given since.
    fn field_of(&mut self, property: &SoughtProperty) -> StorageResult<Option<u32>> {
        self.field_named(&property.name, property.field)
    }

    /// As [`Self::field_of`], of the property `name` the statement knew the
    /// id `known` of.
    fn field_named(&mut self, name: &str, known: Option<u32>) -> StorageResult<Option<u32>> {
        if known.is_some() {
            return Ok(known);
        }
        let dictionary = match &mut self.dictionary {
            Some(loaded) => loaded,
            None => self
                .dictionary
                .insert(crate::engine::metadata::load_field_dictionary(self.engine)?),
        };
        Ok(dictionary.lookup(name))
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

    /// Whether the node `node` of `shard` is one of `pattern` as it stands, a
    /// temporal one in any of its versions.
    fn is_node_of(
        &mut self,
        pattern: &SoughtNode,
        shard: u16,
        node: NodeId,
    ) -> StorageResult<bool> {
        if let Some(itself) = pattern.itself() {
            return Ok(itself == node);
        }
        if pattern.is_any() {
            return Ok(true);
        }
        let rows = self.rows_of(shard, node)?;
        for record in rows.iter() {
            if self.matches(pattern, record)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The rows of `node`: its one row, or a version each.
    fn rows_of(&mut self, shard: u16, node: NodeId) -> StorageResult<NodeRows> {
        let named = (shard, node);
        if let Some((_, rows)) = self.read.iter().find(|(read, _)| *read == named) {
            return Ok(std::rc::Rc::clone(rows));
        }
        let mut rows = Vec::new();
        match self
            .engine
            .get(Partition::Node, &encode_node_key(shard, node))?
        {
            // A copy of a temporal node's state is no node row.
            Some(bytes) if !is_node_copy(&bytes) => rows.push(decoded_node(&bytes)?),
            _ => {
                let versions = temporal_node_id_prefix(shard, node);
                for guard in self.engine.prefix_scan(Partition::NodeHistory, &versions)? {
                    let (_, bytes) = guard.into_inner()?;
                    self.work(1)?;
                    rows.push(decoded_node(&bytes)?);
                }
            }
        }
        let rows: NodeRows = rows.into();
        if self.read.len() == ROWS_KEPT {
            self.read.remove(0);
        }
        self.read.push((named, std::rc::Rc::clone(&rows)));
        Ok(rows)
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
        if !(structured(value) && structured(wanted)) {
            return Ok(value == wanted);
        }
        Ok(match self.declared(record, name)? {
            Some(property) => {
                let sets: Vec<&[String]> = property.unordered.iter().map(Vec::as_slice).collect();
                value.same_value_under(wanted, &sets)
            }
            None => value.same_value(wanted),
        })
    }

    /// What the type of `record` declares of its property `name`.
    fn declared(&mut self, record: &NodeRecord, name: &str) -> StorageResult<Option<&PropertyDef>> {
        let Some(&primary) = record.labels.first() else {
            return Ok(None);
        };
        if !self.types.contains_key(&primary) {
            let definition = self.definition_of(primary)?;
            self.types.insert(primary, definition);
        }
        let definition = self.types.get(&primary).and_then(Option::as_ref);
        Ok(definition.and_then(|definition| definition.get_property(name)))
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

/// Whether `value` is compared by what it holds.
fn structured(value: &Value) -> bool {
    matches!(value, Value::Map(_) | Value::Array(_) | Value::Document(_))
}

/// `next`, unless `known` was committed after it.
fn later(known: Option<UnseenMatch>, next: UnseenMatch) -> Option<UnseenMatch> {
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
