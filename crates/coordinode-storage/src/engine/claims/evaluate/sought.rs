//! Whether a match a find-or-create did not find was committed past its view.
//!
//! The attempt found no match, so any match there is now goes through
//! something written since: a node row, a relationship or its properties.
//! Those are the only places looked at, and from each of them the whole
//! pattern is checked as it stands, by the rules a match goes by: a property
//! asked for by what the match itself binds is judged by the statement that
//! asks, on the rows and relationships found here.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::Arc;

use coordinode_core::budget::{BatchedWork, MemoryCharge, Meter, QueryBudget, Unmetered};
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

use super::{
    Closures, LabelDefinition, StagedPoints, count_visited, current_binding, decoded_node,
    field_name, field_name_record, grown_bytes, identity_name, identity_record, is_node_copy,
    label_body, make_room, paid,
};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;
use crate::error::StorageResult;

mod conditions;
mod paths;

use paths::{KnownType, Paths, TypeNames};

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
        closures: Closures::new(engine, staged_points, budget),
        types: FxHashMap::default(),
        labels: LabelView::default(),
        fields: RefCell::new(FieldIds {
            ids: FxHashMap::default(),
            paid: budget.map(QueryBudget::empty_charge),
        }),
        field_names: FieldInterner::new(),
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
    )?;
    // The ordinary case: nothing was written since.
    let mut written = false;
    for part in super::NODE_ROW_PARTITIONS {
        written |= engine.may_have_changed_since(part, unseen_from)?;
    }
    if written {
        let mut by_row: Vec<Place<'_>> = Vec::new();
        let mut by_row_paid = budget.map(QueryBudget::empty_charge);
        let mut visited = budget.map(BatchedWork::new);
        for pattern in sought {
            let SoughtMatch::Node(pattern) = pattern else {
                continue;
            };
            let answered = match pattern.entries() {
                Some(entries) => search.by_entries(pattern, entries, &mut visited)?,
                None => false,
            };
            if !answered {
                make_room(&mut by_row, &mut by_row_paid)?;
                by_row.push(Place {
                    pattern,
                    on_path: None,
                });
            }
        }
        if let Some(visited) = visited {
            visited.hand_over()?;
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
            for place in places.filter(|at| {
                !at.pattern.asks_nothing() || at.on_path.is_some_and(|(_, place)| read(place))
            }) {
                make_room(&mut by_row, &mut by_row_paid)?;
                by_row.push(place);
            }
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

/// The patterns naming the same properties, by the node each one is bound to,
/// if any, and by the key of the values it wants: a row is looked up among
/// those of its node and those of any, however many are bound to others.
struct SameProperties<'s> {
    properties: Vec<(&'s str, Option<u32>)>,
    wanted: FxHashMap<Option<NodeId>, ByValues<'s>>,
}

type ByValues<'s> = FxHashMap<u64, Vec<Place<'s>>>;

/// The node rows read last, kept for the next pattern to be judged by: the
/// two ends of one relationship are read for every path it may be on.
const ROWS_KEPT: usize = 4;

type NodeRows<'e> = std::rc::Rc<ReadRows<'e>>;

/// The rows of one node, with what pays for them while they are kept.
struct ReadRows<'e> {
    records: Vec<NodeRecord>,
    _paid: Option<MemoryCharge<'e>>,
}

/// The ids of properties as they stand, each looked up once by its name, with
/// what pays for them; `None` for a name no record has carried.
struct FieldIds<'e> {
    ids: FxHashMap<Box<str>, Option<u32>>,
    paid: Option<MemoryCharge<'e>>,
}

/// A definition kept for the whole search.
type KnownDefinition<'e> = (Arc<LabelSchema>, Option<MemoryCharge<'e>>);

struct Search<'e> {
    engine: &'e StorageEngine,
    unseen_from: lsm_tree::SeqNo,
    closures: Closures<'e>,
    /// The definition of each type met, with what pays for it; `None` for one
    /// without.
    types: FxHashMap<LabelId, Option<KnownDefinition<'e>>>,
    /// The names of the labels of the nodes conditions were judged on, and
    /// what their types imply.
    labels: LabelView,
    /// The ids of the properties whose id the statement did not know.
    fields: RefCell<FieldIds<'e>>,
    /// The names of the properties of the records conditions are judged on.
    field_names: FieldInterner,
    /// Every relationship type, once a pattern names none.
    edge_types: Option<std::rc::Rc<TypeNames<'e>>>,
    /// The relationship types a route met, by name.
    known_types: FxHashMap<std::rc::Rc<str>, std::rc::Rc<KnownType>>,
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

    /// The keys of `part` written since the view, with what pays for them.
    fn changed_keys(
        &self,
        part: Partition,
    ) -> StorageResult<(BTreeSet<Vec<u8>>, Option<MemoryCharge<'e>>)> {
        let mut paid = self.budget.map(QueryBudget::empty_charge);
        let keys = self
            .engine
            .changed_keys_since_within(part, self.unseen_from, paid.as_mut())?;
        Ok((keys, paid))
    }

    /// Look `pattern` up by its index `entries`. `false` when they prove
    /// nothing: the index changed since the attempt's view, so entries it
    /// was answered from may be gone. Each lookup counts in `visited`, whether
    /// it finds an entry or not, and so does each entry.
    fn by_entries(
        &mut self,
        pattern: &SoughtNode,
        entries: &SoughtEntries,
        visited: &mut Option<BatchedWork<'_>>,
    ) -> StorageResult<bool> {
        use coordinode_core::index::encoding::{
            decode_entry, entry_value_prefix, entry_value_prefix_bytes,
        };

        // The value's prefix, and the copies a scan makes of it: the stored
        // form and the two ends of its range.
        let _scanning = paid(self.budget, 4 * entry_value_prefix_bytes(&entries.tuple))?;
        // A common value has many entries: each is judged as it is read.
        let mut named: Option<UnseenMatch> = None;
        for &generation in &entries.generations {
            count_visited(visited)?;
            let prefix = entry_value_prefix(generation, &entries.tuple);
            for guard in self.engine.prefix_scan(Partition::Idx, &prefix)? {
                let (key, value) = guard.into_inner()?;
                count_visited(visited)?;
                let _entry = paid(self.budget, key.len() + value.len())?;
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
                    && let Some(row) = self.row(part, &key)?
                    && self.matches(pattern, node, &row.record)?
                {
                    let commit_ts = row.commit_ts;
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
        let mut visited = self.budget.map(BatchedWork::new);
        let mut groups: Option<Vec<SameProperties<'_>>> = None;
        for part in super::NODE_ROW_PARTITIONS {
            // Kept with what pays for them, which goes after them.
            let keys = self.changed_keys(part)?;
            for key in &keys.0 {
                count_visited(&mut visited)?;
                if Partition::of_node_row(key) != part {
                    continue;
                }
                let Some((_, node)) = decode_written_node(key) else {
                    continue;
                };
                let Some(row) = self.row(part, key)? else {
                    continue;
                };
                let commit_ts = row.commit_ts;
                // Built once a row is there to look up.
                let groups = match &mut groups {
                    Some(groups) => groups,
                    None => groups.insert(self.grouped(places, &mut visited)?),
                };
                for group in groups.iter() {
                    count_visited(&mut visited)?;
                    if self.matches_in(group, node, &row.record, paths, &mut visited)? {
                        self.latest = later(self.latest, UnseenMatch { node, commit_ts });
                    }
                }
            }
        }
        if let Some(visited) = visited {
            visited.hand_over()?;
        }
        Ok(())
    }

    /// Whether `node`, written as `record`, is a match at one of the places
    /// of `group`. Each place judged counts in `visited`.
    fn matches_in(
        &mut self,
        group: &SameProperties<'_>,
        node: NodeId,
        record: &NodeRecord,
        paths: &mut Paths<'_>,
        visited: &mut Option<BatchedWork<'_>>,
    ) -> StorageResult<bool> {
        let mut key = SoughtNode::NO_VALUES_KEY;
        // A computed value is another at another instant: each place is asked
        // about with its own.
        let mut computed = false;
        for &(name, field) in &group.properties {
            if self.computed(record, name)?.is_some() {
                computed = true;
            } else if let Some(value) = held(record, name, field) {
                key = match visited {
                    Some(visited) => SoughtNode::extended_lookup_key_metered(key, value, visited)?,
                    None => SoughtNode::extended_lookup_key(key, value),
                };
            } else {
                return Ok(false);
            }
        }
        // A pattern bound to another node is none of this one's.
        for wanted in [None, Some(node)] {
            let Some(wanted) = group.wanted.get(&wanted) else {
                continue;
            };
            let every = computed.then(|| wanted.values());
            let equal = if computed { None } else { wanted.get(&key) };
            for place in every.into_iter().flatten().chain(equal).flatten() {
                count_visited(visited)?;
                let matches = self.matches(place.pattern, node, record)?
                    && match place.on_path {
                        None => true,
                        Some((at, place)) => paths.leads_through(at, place, node, self)?,
                    };
                if matches {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// `places` by the properties they name, each counted in `visited`.
    fn grouped<'s>(
        &mut self,
        places: &[Place<'s>],
        visited: &mut Option<BatchedWork<'_>>,
    ) -> StorageResult<Vec<SameProperties<'s>>> {
        // What a place takes at most: a group of its own, found by its names,
        // with one node in it and a list with room for the first four.
        const PLACE: u64 = grown_bytes::<(Vec<&str>, usize)>()
            + grown_bytes::<SameProperties<'_>>()
            + grown_bytes::<(Option<NodeId>, ByValues<'_>)>()
            + grown_bytes::<(u64, Vec<Place<'_>>)>()
            + 4 * size_of::<Place<'_>>() as u64;
        const PROPERTY: usize = 2 * size_of::<&str>() + size_of::<(&str, Option<u32>)>();
        let mut at: FxHashMap<Vec<&'s str>, usize> = FxHashMap::default();
        let mut groups: Vec<SameProperties<'s>> = Vec::new();
        for &place in places {
            count_visited(visited)?;
            let pattern = place.pattern;
            self.closures
                .keep(PLACE + (pattern.properties().len() * PROPERTY) as u64)?;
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
                .entry(pattern.itself())
                .or_default()
                .entry(pattern.lookup_key())
                .or_default()
                .push(place);
        }
        Ok(groups)
    }

    /// The id `property` is stored under. One the statement did not know, as
    /// no node had carried it, may have been given since.
    fn field_of(&self, property: &SoughtProperty) -> StorageResult<Option<u32>> {
        self.field_named(&property.name, property.field)
    }

    /// As [`Self::field_of`], of the property `name` the statement knew the
    /// id `known` of.
    fn field_named(&self, name: &str, known: Option<u32>) -> StorageResult<Option<u32>> {
        if known.is_some() {
            return Ok(known);
        }
        if let Some(&field) = self.fields.borrow().ids.get(name) {
            return Ok(field);
        }
        let field = crate::engine::metadata::field_id(self.engine, name)?;
        let FieldIds { ids, paid } = &mut *self.fields.borrow_mut();
        if let Some(paid) = paid {
            paid.grow(grown_bytes::<(Box<str>, Option<u32>)>() + name.len() as u64)?;
        }
        ids.insert(name.into(), field);
        Ok(field)
    }

    /// Load the names of the properties `ids`, which a condition is judged on
    /// a record holding.
    fn learn_fields(&mut self, ids: impl Iterator<Item = u32>) -> StorageResult<()> {
        for id in ids {
            if self.field_names.resolve(id).is_some() {
                continue;
            }
            self.work(1)?;
            let record = field_name_record(self.engine, id)?;
            let name = field_name(id, &record)?;
            // Kept both ways, by the name and by the id.
            self.closures.keep(
                grown_bytes::<(String, u32)>()
                    + grown_bytes::<(u32, String)>()
                    + 2 * name.len() as u64,
            )?;
            self.field_names.insert_binding(name, id)?;
        }
        Ok(())
    }

    /// The node row under `key` as it stands, with what pays for it and the
    /// commit that wrote it.
    fn row(&self, part: Partition, key: &[u8]) -> StorageResult<Option<ReadRow<'e>>> {
        self.engine.read_versioned(part, key, |found| {
            // A copy of a temporal node's state is no node row.
            let Some((bytes, commit_ts)) = found.filter(|(bytes, _)| !is_node_copy(bytes)) else {
                return Ok(None);
            };
            let mut paid = self.budget.map(QueryBudget::empty_charge);
            let record = decoded_node(bytes, &mut paid)?;
            Ok(Some(ReadRow {
                record,
                commit_ts,
                _paid: paid,
            }))
        })?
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
        let key = encode_node_key(shard, node);
        self.engine
            .with_latest_value(Partition::Node, &key, |stored| match stored {
                // A copy of a temporal node's state is no node row.
                Some(bytes) if !is_node_copy(bytes) => push_row(&mut records, bytes, &mut paid),
                _ => Ok(()),
            })??;
        if records.is_empty() {
            let versions = temporal_node_id_prefix(shard, node);
            for guard in self.engine.prefix_scan(Partition::NodeHistory, &versions)? {
                let (_, bytes) = guard.into_inner()?;
                self.work(1)?;
                push_row(&mut records, &bytes, &mut paid)?;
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
        self.learn_type(record)?;
        let Some(spec) = self.declared_computed(record, name) else {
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
        self.learn_type(record)?;
        Ok(self.declared_computed(record, name))
    }

    /// [`Self::computed`], once the type of `record` is loaded.
    fn declared_computed(&self, record: &NodeRecord, name: &str) -> Option<&ComputedSpec> {
        match &self.definition(record)?.get_property(name)?.property_type {
            PropertyType::Computed(spec) => Some(spec),
            _ => None,
        }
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
        let budget = self.budget;
        match self.declared(record, name)? {
            Some(property) => {
                let _paid = paid(budget, property.unordered.len() * size_of::<&[String]>())?;
                let sets: Vec<&[String]> = property.unordered.iter().map(Vec::as_slice).collect();
                same_content(value, wanted, &sets, budget)
            }
            None => same_content(value, wanted, &[], budget),
        }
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
            let definition = self
                .definition_of(primary)?
                .map(|LabelDefinition { schema, paid }| (Arc::new(schema), paid));
            self.closures
                .keep(grown_bytes::<(LabelId, Option<KnownDefinition<'_>>)>())?;
            self.types.insert(primary, definition);
        }
        Ok(())
    }

    /// The definition of the type of `record`, once it is loaded.
    fn definition(&self, record: &NodeRecord) -> Option<&Arc<LabelSchema>> {
        let known = self.types.get(record.labels.first()?)?.as_ref();
        known.map(|(definition, _paid)| definition)
    }

    /// Load the names of the labels `record` carries, what its type implies
    /// and the definition of that.
    fn learn_labels(&mut self, record: &NodeRecord) -> StorageResult<()> {
        self.learn_type(record)?;
        let Some(&primary) = record.labels.first() else {
            return Ok(());
        };
        self.closures
            .compile_into(self.labels.implied_mut(), primary)?;
        let implied = self
            .labels
            .implied()
            .implied(primary)
            .map_or(&[][..], |implied| implied.as_slice());
        let _paid = paid(self.budget, size_of_val(implied))?;
        let implied = implied.to_vec();
        for &id in record.labels.iter().chain(&implied) {
            if self.labels.name(id).is_some() {
                continue;
            }
            let identity = identity_record(self.engine, self.closures.staged_points, id)?;
            let name = identity_name(id, &identity)?;
            let bound = self.closures.label_id(name)?;
            // Kept both ways, by the name and by the identity.
            self.closures.keep(
                grown_bytes::<(String, Option<LabelId>)>()
                    + grown_bytes::<(LabelId, String)>()
                    + 2 * name.len() as u64,
            )?;
            self.labels.learn_id(name, bound);
            self.labels.learn_name(id, name.to_string());
        }
        Ok(())
    }

    fn definition_of(&self, label: LabelId) -> StorageResult<Option<LabelDefinition<'e>>> {
        let staged_points = self.closures.staged_points;
        let identity = identity_record(self.engine, staged_points, label)?;
        let name = identity_name(label, &identity)?;
        match current_binding(self.engine, name, staged_points)?
            .filter(|binding| binding.live_id() == Some(label))
            .map(|binding| binding.declared_revision())
        {
            None | Some(0) => Ok(None),
            Some(revision) => label_body(self.engine, name, revision, staged_points, self.budget),
        }
    }
}

/// A node row and the commit that wrote it. What pays for the row goes back
/// after it, being the last of the fields.
struct ReadRow<'e> {
    record: NodeRecord,
    commit_ts: u64,
    _paid: Option<MemoryCharge<'e>>,
}

/// Add the node row `bytes` to `rows`, with `paid` covering the room of the
/// list and what each row holds outside it.
fn push_row(
    rows: &mut Vec<NodeRecord>,
    bytes: &[u8],
    paid: &mut Option<MemoryCharge<'_>>,
) -> StorageResult<()> {
    let row = decoded_node(bytes, paid)?;
    make_room(rows, paid)?;
    if let Some(paid) = paid {
        // Paid for as a place of the list from here on.
        paid.shrink(size_of::<NodeRecord>() as u64);
    }
    rows.push(row);
    Ok(())
}

/// Whether `value` is compared by what it holds.
fn structured(value: &Value) -> bool {
    matches!(value, Value::Map(_) | Value::Array(_) | Value::Document(_))
}

/// Whether `value` is the value `wanted`, with the lists at `sets` in any
/// order ([`Value::same_value_under`]). Those compared as documents are first
/// told apart by their keys, which leave the order of every list out and
/// allocate nothing; those of one key are compared, `budget` paying for what
/// that allocates. Both passes count their work to it.
fn same_content(
    value: &Value,
    wanted: &Value,
    sets: &[&[String]],
    budget: Option<&QueryBudget>,
) -> StorageResult<bool> {
    if !(structured(value) && structured(wanted)) {
        return Ok(value == wanted);
    }
    let Some(budget) = budget else {
        let Ok(same) = same_by_key(value, wanted, sets, &mut Unmetered);
        return Ok(same);
    };
    let mut compared = BatchedWork::new(budget);
    let same = same_by_key(value, wanted, sets, &mut compared)?;
    compared.hand_over()?;
    Ok(same)
}

/// [`same_content`] of two structured values, `meter` counting the work and
/// paying for the memory.
fn same_by_key<M: Meter>(
    value: &Value,
    wanted: &Value,
    sets: &[&[String]],
    meter: &mut M,
) -> Result<bool, M::Stop> {
    if value.compares_as_document(wanted, sets) {
        let none = SoughtNode::NO_VALUES_KEY;
        let key = SoughtNode::extended_lookup_key_metered(none, value, meter)?;
        if key != SoughtNode::extended_lookup_key_metered(none, wanted, meter)? {
            return Ok(false);
        }
    }
    value.same_value_metered(wanted, sets, meter)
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
