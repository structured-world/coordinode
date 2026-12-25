//! Whether a match a find-or-create did not find was committed past its view.
//!
//! The attempt found no match, so any match there is now goes through
//! something written since: a node row, a relationship or its properties.
//! Those are the only places looked at, and from each of them the whole
//! pattern is checked as it stands, by the rules a match goes by: a property
//! asked for by what the match itself binds is judged by the statement that
//! asks, on the rows and relationships found here.

use std::borrow::Cow;
use std::cell::OnceCell;
use std::sync::Arc;

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{
    NodeId, NodeRecord, decode_written_node, encode_node_key, encode_temporal_node_key,
    temporal_node_id_prefix,
};
use coordinode_core::graph::types::Value;
use coordinode_core::schema::computed::ComputedSpec;
use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::schema::labels::LabelView;
use coordinode_core::txn::sought::{SoughtEntries, SoughtMatch, SoughtNode, SoughtProperty};
use rustc_hash::FxHashMap;

use super::{Closures, StagedPoints, current_binding, decoded_node, is_node_copy, label_body};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;
use crate::error::{StorageError, StorageResult};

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
        labels: LabelView::default(),
        dictionary: OnceCell::new(),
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
            // Written, a node asked for nothing becomes no other one of the
            // path, unless a condition reads what it holds.
            let read = |place| {
                let named = path.first_named(place);
                let mut parts = path.conditions.iter().flat_map(|c| c.parts());
                parts.any(|part| part.place() == Some(named))
            };
            by_row.extend(places.filter(|at| {
                !at.pattern.asks_nothing() || at.on_path.is_some_and(|(_, place)| read(place))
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

type NodeRows<'e> = std::rc::Rc<ReadRows<'e>>;

/// The rows of one node, with what pays for them while they are kept.
struct ReadRows<'e> {
    records: Vec<NodeRecord>,
    _paid: Option<MemoryCharge<'e>>,
}

struct Search<'e> {
    engine: &'e StorageEngine,
    unseen_from: lsm_tree::SeqNo,
    closures: Closures<'e>,
    /// The definition of each type met; `None` for one without.
    types: FxHashMap<LabelId, Option<Arc<LabelSchema>>>,
    /// The names of the labels of the nodes conditions were judged on, and
    /// what their types imply.
    labels: LabelView,
    /// Loaded once a property is met whose id the statement did not know.
    dictionary: OnceCell<FieldInterner>,
    /// Every relationship type, once a pattern names none.
    edge_types: Option<std::rc::Rc<[String]>>,
    /// The relationship types a route met, by name.
    known_types: FxHashMap<String, std::rc::Rc<KnownType>>,
    /// The last [`ROWS_KEPT`] nodes read, the latest last.
    read: Vec<((u16, NodeId), NodeRows<'e>)>,
    budget: Option<&'e QueryBudget>,
    latest: Option<UnseenMatch>,
}

impl<'e> Search<'e> {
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
                    && let Some((record, _paid, commit_ts)) = self.row(part, &key)?
                    && self.matches(pattern, node, &record)?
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
                let Some((record, _paid, commit_ts)) = self.row(part, &key)? else {
                    continue;
                };
                // Built once a row is there to look up.
                let groups = match &mut groups {
                    Some(groups) => groups,
                    None => groups.insert(self.grouped(places)?),
                };
                for group in groups.iter() {
                    key_of_row.clear();
                    // A computed value is another at another instant: each
                    // place is asked about with its own.
                    let (mut whole, mut computed) = (true, false);
                    for &(name, field) in &group.properties {
                        if self.computed(&record, name)?.is_some() {
                            computed = true;
                        } else if let Some(value) = held(&record, name, field) {
                            SoughtNode::append_lookup_key(value, &mut key_of_row);
                        } else {
                            whole = false;
                            break;
                        }
                    }
                    if !whole {
                        continue;
                    }
                    let every = computed.then(|| group.wanted.values());
                    let equal = if computed {
                        None
                    } else {
                        group.wanted.get(key_of_row.as_slice())
                    };
                    for place in every.into_iter().flatten().chain(equal).flatten() {
                        let matches = self.matches(place.pattern, node, &record)?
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
        Ok(self.dictionary()?.lookup(name))
    }

    /// The property names as they stand, loaded once.
    fn dictionary(&self) -> StorageResult<&FieldInterner> {
        if let Some(loaded) = self.dictionary.get() {
            return Ok(loaded);
        }
        let loaded = crate::engine::metadata::load_field_dictionary(self.engine)?;
        Ok(self.dictionary.get_or_init(|| loaded))
    }

    /// The node row under `key` as it stands, with what pays for it and the
    /// commit that wrote it.
    fn row(&self, part: Partition, key: &[u8]) -> StorageResult<Option<ReadRow<'e>>> {
        let Some((bytes, commit_ts)) = self.engine.get_versioned(part, key)? else {
            return Ok(None);
        };
        // A copy of a temporal node's state is no node row.
        if is_node_copy(&bytes) {
            return Ok(None);
        }
        let mut paid = self.budget.map(QueryBudget::empty_charge);
        let record = decoded_under(&bytes, &mut paid)?;
        Ok(Some((record, paid, commit_ts)))
    }

    /// Whether the node `node` of `shard` is one of `pattern` as it stands, a
    /// temporal one in any of its versions.
    fn is_node_of(
        &mut self,
        pattern: &SoughtNode,
        shard: u16,
        node: NodeId,
    ) -> StorageResult<bool> {
        if pattern.itself().is_some_and(|itself| itself != node) {
            return Ok(false);
        }
        if pattern.asks_nothing() {
            return Ok(true);
        }
        let rows = self.rows_of(shard, node)?;
        for record in &rows.records {
            if self.matches(pattern, node, record)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The rows of `node`: its one row, or a version each.
    fn rows_of(&mut self, shard: u16, node: NodeId) -> StorageResult<NodeRows<'e>> {
        let named = (shard, node);
        if let Some((_, rows)) = self.read.iter().find(|(read, _)| *read == named) {
            return Ok(std::rc::Rc::clone(rows));
        }
        let mut paid = self.budget.map(QueryBudget::empty_charge);
        let mut records = Vec::new();
        match self
            .engine
            .get(Partition::Node, &encode_node_key(shard, node))?
        {
            // A copy of a temporal node's state is no node row.
            Some(bytes) if !is_node_copy(&bytes) => {
                push_row(&mut records, &bytes, &mut paid)?;
            }
            _ => {
                let versions = temporal_node_id_prefix(shard, node);
                for guard in self.engine.prefix_scan(Partition::NodeHistory, &versions)? {
                    let (_, bytes) = guard.into_inner()?;
                    self.work(1)?;
                    push_row(&mut records, &bytes, &mut paid)?;
                }
            }
        }
        let rows = std::rc::Rc::new(ReadRows {
            records,
            _paid: paid,
        });
        if self.read.len() == ROWS_KEPT {
            self.read.remove(0);
        }
        self.read.push((named, std::rc::Rc::clone(&rows)));
        Ok(rows)
    }

    /// Whether `node`, as `record` has it, is a node of `pattern`, as a
    /// match judges it: a document property compares under what the node's
    /// type declares of it.
    fn matches(
        &mut self,
        pattern: &SoughtNode,
        node: NodeId,
        record: &NodeRecord,
    ) -> StorageResult<bool> {
        if pattern.itself().is_some_and(|itself| itself != node) {
            return Ok(false);
        }
        for property in pattern.properties() {
            let field = self.field_of(property)?;
            let instant = pattern.evaluation_instant();
            let Some(value) = self.value_of(record, (&property.name, field), instant)? else {
                return Ok(false);
            };
            if !self.equal(record, &property.name, &value, &property.value)? {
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

    /// The value `record` holds of a property, a computed one's at
    /// `instant`.
    fn value_of<'r>(
        &mut self,
        record: &'r NodeRecord,
        (name, field): (&str, Option<u32>),
        instant: i64,
    ) -> StorageResult<Option<Cow<'r, Value>>> {
        let Some(spec) = self.computed(record, name)?.cloned() else {
            return Ok(held(record, name, field).map(Cow::Borrowed));
        };
        let anchor = self.field_named(spec.anchor_field(), None)?;
        let anchor = held(record, spec.anchor_field(), anchor);
        Ok(Some(Cow::Owned(spec.value_at(anchor, instant))))
    }

    /// How the type of `record` computes its property `name`; `None` for one
    /// it keeps.
    fn computed(
        &mut self,
        record: &NodeRecord,
        name: &str,
    ) -> StorageResult<Option<&ComputedSpec>> {
        let declared = self.declared(record, name)?;
        Ok(declared.and_then(|property| match &property.property_type {
            PropertyType::Computed(spec) => Some(spec),
            _ => None,
        }))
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
        self.learn_type(record)?;
        let definition = self.definition(record);
        Ok(definition.and_then(|definition| definition.get_property(name)))
    }

    /// Load the definition of the type of `record`, once.
    fn learn_type(&mut self, record: &NodeRecord) -> StorageResult<()> {
        if let Some(&primary) = record.labels.first()
            && !self.types.contains_key(&primary)
        {
            let definition = self.definition_of(primary)?.map(Arc::new);
            self.types.insert(primary, definition);
        }
        Ok(())
    }

    /// The definition of the type of `record`, once it is loaded.
    fn definition(&self, record: &NodeRecord) -> Option<&Arc<LabelSchema>> {
        self.types.get(record.labels.first()?)?.as_ref()
    }

    /// Load the names of the labels `record` carries, what its type implies
    /// and the definition of that.
    fn learn_labels(&mut self, record: &NodeRecord) -> StorageResult<()> {
        self.learn_type(record)?;
        let Some(&primary) = record.labels.first() else {
            return Ok(());
        };
        let closures = &mut self.closures;
        let implied = self.labels.implied_mut();
        implied
            .compile(primary, |id| closures.facts(id))?
            .map_err(|e| {
                StorageError::Serialization(format!("labels imply one another in a cycle: {e:?}"))
            })?;
        let carried: Vec<LabelId> = implied
            .membership(&record.labels)
            .map(|membership| membership.iter().collect())
            .unwrap_or_default();
        for id in carried {
            if self.labels.name(id).is_some() {
                continue;
            }
            let name = self.closures.name_of(id)?;
            let bound = self.closures.label_id(&name)?;
            self.labels.learn_id(&name, bound);
            self.labels.learn_name(id, name);
        }
        Ok(())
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

/// A node row, what pays for it, and the commit that wrote it.
type ReadRow<'e> = (NodeRecord, Option<MemoryCharge<'e>>, u64);

/// The node row `bytes`, with `paid` growing by the most its decoding takes
/// before that and kept at what the row holds.
fn decoded_under(bytes: &[u8], paid: &mut Option<MemoryCharge<'_>>) -> StorageResult<NodeRecord> {
    let Some(paid) = paid else {
        return decoded_node(bytes);
    };
    let bound = NodeRecord::decode_bound(bytes)
        .map_err(|e| StorageError::Serialization(format!("node record: {e}")))?;
    let bound = (size_of::<NodeRecord>() + bound) as u64;
    paid.grow(bound)?;
    let record = decoded_node(bytes)?;
    paid.shrink(bound.checked_sub(record.held_bytes()).ok_or_else(|| {
        StorageError::Serialization("a node record holds more than its decoding takes".into())
    })?);
    Ok(record)
}

/// Add the node row `bytes` to `rows`, with `paid` covering the room of the
/// list and what each row holds outside it.
fn push_row(
    rows: &mut Vec<NodeRecord>,
    bytes: &[u8],
    paid: &mut Option<MemoryCharge<'_>>,
) -> StorageResult<()> {
    let row = decoded_under(bytes, paid)?;
    make_room(rows, paid)?;
    if let Some(paid) = paid {
        // Paid for as a place of the list from here on.
        paid.shrink(size_of::<NodeRecord>() as u64);
    }
    rows.push(row);
    Ok(())
}

/// Make room in `list` for one more: one place at first, then as many again
/// as it has. Under a budget `paid` grows by the whole new room before it is
/// taken, since a list that moves holds both rooms at once.
fn make_room<T>(list: &mut Vec<T>, paid: &mut Option<MemoryCharge<'_>>) -> StorageResult<()> {
    let Some(paid) = paid else {
        return Ok(());
    };
    let places = list.capacity();
    if list.len() < places {
        return Ok(());
    }
    let more = places.max(1);
    paid.grow(((places + more) * size_of::<T>()) as u64)?;
    list.reserve_exact(more);
    paid.shrink((places * size_of::<T>()) as u64);
    Ok(())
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
