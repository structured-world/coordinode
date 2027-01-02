//! Whether relationships and the definition of their type agree at a commit.
//!
//! A writer stores relationships in the shape the definition in its view gives
//! them, and a declaration decides over the relationships already stored. Each
//! is decided here from the authoritative state, with the registry keeping the
//! other out while it is: whichever commits first is seen by the second.

use std::ops::Bound;

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::codec::UidPack;
use coordinode_core::graph::edge::{
    AdjDirection, PostingList, adj_key_prefix, edge_type_key_len, encode_adj_key_forward,
    encode_edgeprop_key, stored_edge_props,
};
use coordinode_core::graph::intern::{decode_field_id, field_name_key};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::{
    EdgeTypeSchema, PropertyDef, encode_edge_type_current_revision_key, encode_edge_type_schema_key,
};
use coordinode_core::schema::validation::validate_edge_property;
use coordinode_core::txn::invariant::Direction;
use rustc_hash::FxHashMap;

use super::{StagedAdj, StagedPoints, Verdict, paid, staged_schema_read};
use crate::engine::cardinality::{adj_parts, decode_edge_type, read_edge_type};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;
use crate::engine::transaction::AdjOp;
use crate::error::{StorageError, StorageResult};

/// A decoded definition, and what pays for it while it is held.
pub(in crate::engine) struct Definition<'b> {
    pub(in crate::engine) schema: EdgeTypeSchema,
    _paid: Option<MemoryCharge<'b>>,
}

impl<'b> Definition<'b> {
    /// The definition stored as `body` at `key`, paid for before it is
    /// decoded.
    fn decode(key: &[u8], body: &[u8], budget: Option<&'b QueryBudget>) -> StorageResult<Self> {
        let paid = paid(budget, EdgeTypeSchema::decode_bound(body))?;
        Ok(Self {
            schema: decode_edge_type(key, body)?,
            _paid: paid,
        })
    }

    /// The definition of `edge_type` in force, or, given the attempt's
    /// `staged` writes, the one it leaves.
    pub(in crate::engine) fn of(
        engine: &StorageEngine,
        staged: Option<StagedPoints<'_>>,
        edge_type: &str,
        budget: Option<&'b QueryBudget>,
    ) -> StorageResult<Option<Self>> {
        read_edge_type(engine, staged, edge_type, |key, body| {
            Self::decode(key, body, budget)
        })
    }
}

/// Whether the definition of `edge_type` is still the one the attempt's view
/// showed, `unseen_from` being the first sequence number it could not have
/// seen: every publication of a definition rewrites the pointer to it. A type
/// with none now never had one, since a definition is never withdrawn.
pub(crate) fn unchanged_since(
    engine: &StorageEngine,
    edge_type: &str,
    unseen_from: u64,
) -> StorageResult<Verdict> {
    let pointer = encode_edge_type_current_revision_key(edge_type);
    let declared_since = engine
        .record_condition(Partition::Schema, &pointer)?
        .is_some_and(|version| version >= unseen_from);
    Ok(if declared_since {
        Verdict::Broken
    } else {
        Verdict::Holds
    })
}

/// Whether the relationships of `edge_type` stored now fit the definition the
/// attempt makes current at `revision`.
///
/// What identifies a relationship is fixed by what is stored: by a definition
/// in force, and without one by relationships written as one per pair, whose
/// keys hold no other identity. Those are found through adjacency, since one
/// without properties has no record of its own. Properties are checked against
/// the rules the definition adds or changes, so one adding none reads no
/// relationship.
///
/// What the check decodes is paid from `budget` first. Its deadline or
/// cancellation ends a check of any length, before anything is published.
pub(super) fn admits_stored(
    engine: &StorageEngine,
    edge_type: &str,
    revision: u64,
    staged_points: StagedPoints<'_>,
    budget: Option<&QueryBudget>,
) -> StorageResult<Verdict> {
    let key = encode_edge_type_schema_key(edge_type, revision);
    let Some(body) = staged_schema_read(engine, staged_points, key.clone())? else {
        // An activation of a revision that is nowhere describes nothing the
        // relationships could be checked against.
        return Ok(Verdict::Undecidable);
    };
    let next = Definition::decode(&key, &body, budget)?;
    let found = definition_contradiction(engine, &next.schema, budget)?;
    // One that came during a check too short to have looked for it.
    if let Some(budget) = budget {
        budget.check()?;
    }
    Ok(match found {
        Some(why) => Verdict::Contradicts(why),
        None => Verdict::Holds,
    })
}

/// Why the relationships stored under `next`'s type do not fit it: what
/// identifies them, as [`identity_contradiction`] finds it, or a property
/// rule the definition in force does not state already. `None` when they fit.
/// Only the properties the rules name are decoded, each paid for from
/// `budget` before it is.
///
/// # Errors
///
/// A read failure, a stored record that does not decode, or the budget's
/// refusal.
pub fn definition_contradiction(
    engine: &StorageEngine,
    next: &EdgeTypeSchema,
    budget: Option<&QueryBudget>,
) -> StorageResult<Option<String>> {
    let current = Definition::of(engine, None, &next.name, budget)?;
    let current = current.as_ref().map(|current| &current.schema);
    if let Some(why) = changed_identity(engine, current, next, budget)? {
        return Ok(Some(why));
    }
    Rules::added(stored_field_id(engine), current, next, budget)?.first_violation(engine, budget)
}

/// What the relationships an attempt writes say of the definitions it leaves
/// in force.
pub(crate) struct Written<'k, 'b> {
    /// The types with a relationship that breaks its definition, each with
    /// the first one found and the rule it breaks.
    pub(crate) broken: Vec<(&'k str, String)>,
    /// What the answer rests on for the other types.
    pub(crate) rests_on: RestsOn<'b>,
}

/// The keys of stored records an answer rests on: it holds for as long as
/// they stay. Paid for as a list, until its owner takes the keys over.
pub(crate) struct RestsOn<'b> {
    pub(crate) records: Vec<Vec<u8>>,
    pub(crate) paid: Option<MemoryCharge<'b>>,
}

impl RestsOn<'_> {
    /// Bytes paid for each entry of the list beside the key it holds: a list
    /// that doubles as it grows, with the one it is copied from beside it.
    pub(crate) const SLOT: usize = 3 * size_of::<Vec<u8>>();

    fn push(&mut self, key: Vec<u8>) -> StorageResult<()> {
        if let Some(paid) = &mut self.paid {
            paid.grow((Self::SLOT + key.len()) as u64)?;
        }
        self.records.push(key);
        Ok(())
    }
}

/// A type each of whose relationships needs a record: one without breaks
/// `why`.
struct NeedsRecord<'k> {
    edge_type: &'k str,
    why: String,
    broken: bool,
}

/// Judge the relationships of the types `written` as the attempt's staged
/// writes together leave them: each value of a type declared for it, and no
/// required property missing. A property a type does not declare breaks
/// nothing. A relationship the attempt adds without writing its properties
/// keeps those already stored for it.
///
/// Reads each definition once and no relationship but those written. Only the
/// properties the rules name are decoded. The adjacency changes are walked
/// once for all the types together, and only when one of them requires a
/// property. All of it is paid from `budget` first.
///
/// A posting written whole comes from a dump, which carries the records of
/// its relationships apart from it; those are judged as they are written.
///
/// # Errors
///
/// A read failure, a record that does not decode, or the budget's refusal.
pub(crate) fn judge_written<'k, 'b>(
    engine: &StorageEngine,
    written: &'k [impl AsRef<str>],
    staged: StagedAdj<'_>,
    staged_points: StagedPoints<'_>,
    budget: Option<&'b QueryBudget>,
) -> StorageResult<Written<'k, 'b>> {
    let mut found = Written {
        broken: Vec::new(),
        rests_on: RestsOn {
            records: Vec::new(),
            paid: budget.map(QueryBudget::empty_charge),
        },
    };
    let mut needing = Vec::new();
    for edge_type in written.iter().map(AsRef::as_ref) {
        let Some(definition) = Definition::of(engine, Some(staged_points), edge_type, budget)?
        else {
            continue;
        };
        let rules = Rules::added(stored_field_id(engine), None, &definition.schema, budget)?;
        if rules.rules.is_empty() {
            continue;
        }
        let mut broken = None;
        for (key, record) in staged_records(staged_points, &records_prefix(edge_type)) {
            if let Some(record) = record {
                broken = rules.judge(key, record, budget)?;
            }
            if broken.is_some() {
                break;
            }
        }
        if let Some(broken) = broken {
            found.broken.push((edge_type, broken));
        } else if !rules.has_records
            && let Some(why) = rules.broken_by_none()
        {
            needing.push(NeedsRecord {
                edge_type,
                why,
                broken: false,
            });
        }
    }
    if !needing.is_empty() {
        find_without_record(
            engine,
            &mut needing,
            (staged, staged_points),
            budget,
            &mut found,
        )?;
    }
    Ok(found)
}

/// Note in `found` each type of `needing` the attempt leaves a relationship
/// of without a record, and the stored records that keep the relationships it
/// adds from being one.
fn find_without_record<'k>(
    engine: &StorageEngine,
    needing: &mut [NeedsRecord<'k>],
    (staged, staged_points): (StagedAdj<'_>, StagedPoints<'_>),
    budget: Option<&QueryBudget>,
    found: &mut Written<'k, '_>,
) -> StorageResult<()> {
    let at: FxHashMap<&str, usize> = needing
        .iter()
        .enumerate()
        .map(|(index, needs)| (needs.edge_type, index))
        .collect();
    // Each change of a pair of those types: its type and ends, and whether it
    // leaves the pair adjacent.
    let changes = || {
        staged.iter().filter_map(|(key, op)| {
            let (edge_type, direction, source) = adj_parts(key)?;
            if direction != Direction::Outgoing {
                return None;
            }
            let index = *at.get(&*edge_type)?;
            let (target, adjacent) = match op {
                AdjOp::Add(target) => (*target, true),
                AdjOp::Remove(target) => (*target, false),
            };
            Some(((index, source.as_raw(), target), adjacent))
        })
    };
    // The last change of a pair decides. A table of N entries has fewer than
    // three slots for each, and four at least.
    let count = changes().count();
    let slots = if count == 0 { 0 } else { 3 * count + 4 };
    let _paid = paid(budget, slots * size_of::<((usize, u64, u64), bool)>())?;
    let mut pairs: FxHashMap<(usize, u64, u64), bool> = FxHashMap::default();
    pairs.reserve(count);
    pairs.extend(changes());

    for (&(index, source, target), &adjacent) in &pairs {
        work(budget, 1)?;
        let needs = &mut needing[index];
        if !adjacent || needs.broken {
            continue;
        }
        let (from, to) = (NodeId::from_raw(source), NodeId::from_raw(target));
        let record = (
            Partition::EdgeProp,
            encode_edgeprop_key(needs.edge_type, from, to),
        );
        let stored = match staged_points.get(&record) {
            // Judged with the other records written.
            Some(Some(_)) => continue,
            Some(None) => false,
            None => engine.record_condition(record.0, &record.1)?.is_some(),
        };
        if stored {
            found.rests_on.push(record.1)?;
        } else {
            needs.broken = true;
            found
                .broken
                .push((needs.edge_type, format!("{from} -> {to}: {}", needs.why)));
        }
    }
    // A relationship that lost its record and nothing else is still there.
    for (index, needs) in needing.iter().enumerate().filter(|(_, n)| !n.broken) {
        let prefix = records_prefix(needs.edge_type);
        for (key, record) in staged_records(staged_points, &prefix) {
            if record.is_some() {
                continue;
            }
            work(budget, 1)?;
            let Some((source, target)) = pair_at(key, prefix.len()) else {
                continue;
            };
            if !pairs.contains_key(&(index, source, target))
                && adjacent(
                    engine,
                    needs.edge_type,
                    (source, target),
                    staged_points,
                    budget,
                )?
            {
                let broken = format!("{}: {}", ends_of(key, prefix.len()), needs.why);
                found.broken.push((needs.edge_type, broken));
                break;
            }
        }
    }
    Ok(())
}

/// Whether `target` is a neighbour of `source` in the posting the attempt
/// leaves, no staged operand naming the pair.
fn adjacent(
    engine: &StorageEngine,
    edge_type: &str,
    (source, target): (u64, u64),
    staged_points: StagedPoints<'_>,
    budget: Option<&QueryBudget>,
) -> StorageResult<bool> {
    let at = (
        Partition::Adj,
        encode_adj_key_forward(edge_type, NodeId::from_raw(source)),
    );
    match staged_points.get(&at) {
        Some(written) => written
            .as_deref()
            .map_or(Ok(false), |bytes| holds(&at.1, bytes, target, budget)),
        None => engine.with_latest_value(Partition::Adj, &at.1, |stored| {
            stored.map_or(Ok(false), |bytes| holds(&at.1, bytes, target, budget))
        })?,
    }
}

/// Whether the posting stored as `bytes` at `key` holds `target`.
fn holds(
    key: &[u8],
    bytes: &[u8],
    target: u64,
    budget: Option<&QueryBudget>,
) -> StorageResult<bool> {
    let (_paid, list) = posting(key, bytes, budget)?;
    Ok(list.contains(target))
}

/// The list stored as `bytes` at `key`, paid for before it is decoded.
///
/// A list that does not decode is an error, never an empty one: a claim
/// decided on that could pass an absence the real data fails.
pub(super) fn posting<'b>(
    key: &[u8],
    bytes: &[u8],
    budget: Option<&'b QueryBudget>,
) -> StorageResult<(Option<MemoryCharge<'b>>, PostingList)> {
    let undecodable = |e| {
        StorageError::Serialization(format!(
            "adjacency posting {}: {e}",
            crate::error::printable_key(key)
        ))
    };
    let Some(budget) = budget else {
        return Ok((None, PostingList::from_bytes(bytes).map_err(undecodable)?));
    };
    let mut packed = budget.reserve(UidPack::decode_bound(bytes).map_err(undecodable)?)?;
    let pack = UidPack::from_slice(bytes).map_err(undecodable)?;
    packed.grow(pack.block_decode_bytes())?;
    let paid = budget.reserve(pack.total_uids() * size_of::<u64>() as u64)?;
    Ok((Some(paid), PostingList::from_pack(&pack)))
}

/// The records the attempt writes (`Some`) and deletes (`None`) under
/// `prefix`, in key order.
pub(in crate::engine) fn staged_records<'s>(
    staged_points: StagedPoints<'s>,
    prefix: &'s [u8],
) -> impl Iterator<Item = (&'s [u8], Option<&'s [u8]>)> {
    let from = Bound::Included((Partition::EdgeProp, prefix.to_vec()));
    staged_points
        .range((from, Bound::Unbounded))
        .take_while(move |((part, key), _)| *part == Partition::EdgeProp && key.starts_with(prefix))
        .map(|((_, key), record)| (key.as_slice(), record.as_deref()))
}

/// Why `next` would change what identifies the relationships of its type:
/// the definition in force identifies them otherwise, or, with none in
/// force, some are stored as the only one of their pair. `None` when it
/// keeps their identity.
///
/// # Errors
///
/// As [`definition_contradiction`].
pub fn identity_contradiction(
    engine: &StorageEngine,
    next: &EdgeTypeSchema,
    budget: Option<&QueryBudget>,
) -> StorageResult<Option<String>> {
    let current = Definition::of(engine, None, &next.name, budget)?;
    let current = current.as_ref().map(|current| &current.schema);
    changed_identity(engine, current, next, budget)
}

fn changed_identity(
    engine: &StorageEngine,
    current: Option<&EdgeTypeSchema>,
    next: &EdgeTypeSchema,
    budget: Option<&QueryBudget>,
) -> StorageResult<Option<String>> {
    if let Some(current) = current {
        let kept =
            current.temporal == next.temporal && current.discriminator() == next.discriminator();
        return Ok((!kept).then(|| {
            "what identifies a relationship is fixed by the definition in force".to_string()
        }));
    }
    if !next.temporal && next.discriminator().is_none() {
        return Ok(None);
    }
    Ok(
        first_pair(engine, &next.name, budget)?.map(|(source, target)| {
            format!(
                "the stored relationship {source} -> {target} is {}",
                only_one_of_its_pair(next)
            )
        }),
    )
}

/// What is wrong with a relationship stored as the only one of its pair
/// under `definition`, which identifies them otherwise.
fn only_one_of_its_pair(definition: &EdgeTypeSchema) -> String {
    let identity = match definition.discriminator() {
        Some(d) if !definition.is_start_identified() => format!("by '{}'", d.column),
        _ => "as TEMPORAL versions".to_string(),
    };
    format!("the only one of its pair, and the definition identifies relationships {identity}")
}

/// Length of [`records_prefix`]: where the ends of a relationship stand in
/// the key of its record.
fn records_prefix_len(edge_type: &str) -> usize {
    "edgeprop:".len() + edge_type_key_len(edge_type) + 1
}

/// Key prefix of every relationship record of `edge_type`.
fn records_prefix(edge_type: &str) -> Vec<u8> {
    let mut prefix = encode_edgeprop_key(edge_type, NodeId::from_raw(0), NodeId::from_raw(0));
    prefix.truncate(records_prefix_len(edge_type));
    prefix
}

/// Count `units` read, so that a long check meets the end of its `budget`.
fn work(budget: Option<&QueryBudget>, units: u64) -> StorageResult<()> {
    Ok(budget.map_or(Ok(()), |b| b.work(units))?)
}

/// The targets of one source's relationships, and what pays for the list.
struct Targets<'e> {
    source: NodeId,
    list: PostingList,
    _paid: Option<MemoryCharge<'e>>,
}

/// The outgoing `edge_type` relationships, by source.
fn outgoing<'e>(
    engine: &'e StorageEngine,
    prefix: &'e [u8],
    budget: Option<&'e QueryBudget>,
) -> StorageResult<impl Iterator<Item = StorageResult<Targets<'e>>> + 'e> {
    Ok(engine
        .prefix_scan(Partition::Adj, prefix)?
        .map(move |guard| {
            work(budget, 1)?;
            let (key, value) = guard.into_inner()?;
            let source: [u8; 8] = key[prefix.len()..].try_into().map_err(|_| {
                StorageError::Serialization(format!(
                    "adjacency key {} names no node",
                    crate::error::printable_key(&key)
                ))
            })?;
            let (paid, list) = posting(&key, &value, budget)?;
            Ok(Targets {
                source: NodeId::from_raw(u64::from_be_bytes(source)),
                list,
                _paid: paid,
            })
        }))
}

/// The ends of the first stored relationship of `edge_type`; `None` when
/// there is none. A list emptied by deletions holds none.
fn first_pair(
    engine: &StorageEngine,
    edge_type: &str,
    budget: Option<&QueryBudget>,
) -> StorageResult<Option<(NodeId, NodeId)>> {
    for targets in outgoing(
        engine,
        &adj_key_prefix(edge_type, AdjDirection::Out),
        budget,
    )? {
        let targets = targets?;
        if let Some(target) = targets.list.iter().next() {
            return Ok(Some((targets.source, NodeId::from_raw(target))));
        }
    }
    Ok(None)
}

/// The id a property name is stored under in `engine`.
fn stored_field_id(engine: &StorageEngine) -> impl Fn(&str) -> StorageResult<Option<u32>> + '_ {
    |name| {
        Ok(engine
            .get(Partition::Schema, &field_name_key(name))?
            .and_then(|bytes| decode_field_id(&bytes)))
    }
}

/// The definition in force as a judge of relationships that come as they were
/// stored elsewhere, each record by itself and apart from its posting.
pub struct IncomingRules<'s>(Rules<'s>);

impl<'s> IncomingRules<'s> {
    /// The rules of `definition` for records whose properties are stored
    /// under the ids `field_id` gives their names.
    ///
    /// # Errors
    ///
    /// What `field_id` fails with.
    pub fn of(
        definition: &'s EdgeTypeSchema,
        field_id: impl Fn(&str) -> StorageResult<Option<u32>>,
    ) -> StorageResult<Self> {
        Rules::added(field_id, None, definition, None).map(Self)
    }

    /// What the relationship whose `record` is stored at `key` breaks of the
    /// definition, after its ends: how it is identified, or a property.
    ///
    /// # Errors
    ///
    /// A record that does not decode.
    pub fn broken_by_record(&self, key: &[u8], record: &[u8]) -> StorageResult<Option<String>> {
        let definition = self.0.definition;
        let ends_at = records_prefix_len(&definition.name);
        // Two ids and the ':' between them; what identifies one of several
        // relationships of a pair follows.
        let of_several = key.len() > ends_at + 17;
        if of_several != self.0.has_records {
            let ends = ends_of(key, ends_at);
            return Ok(Some(if of_several {
                format!(
                    "{ends}: one of several relationships of its pair, and the definition has one \
                     for each"
                )
            } else {
                format!("{ends}: {}", only_one_of_its_pair(definition))
            }));
        }
        self.0.judge(key, record, None)
    }

    /// What a relationship that has no record breaks; `None` when the definition admits one.
    pub fn broken_without_record(&self) -> Option<String> {
        if self.0.has_records {
            Some(only_one_of_its_pair(self.0.definition))
        } else {
            self.0.broken_by_none()
        }
    }
}

/// The property rules a definition adds to the one in force.
struct Rules<'s> {
    /// The definition stating them.
    definition: &'s EdgeTypeSchema,
    /// Each rule with the id its property is stored under; `None` for a name
    /// no record was ever written with. In the order of the ids, as a record
    /// holds its properties.
    rules: Vec<(&'s PropertyDef, Option<u32>)>,
    /// Whether every relationship is a record of its own. A plain one without
    /// properties is only in its adjacency.
    has_records: bool,
    /// What pays for the list of the rules.
    _paid: Option<MemoryCharge<'s>>,
}

impl<'s> Rules<'s> {
    /// The rules of `next` that `current` does not state already: all of
    /// them when there is none. `field_id` gives the id a property is stored
    /// under.
    fn added(
        field_id: impl Fn(&str) -> StorageResult<Option<u32>>,
        current: Option<&EdgeTypeSchema>,
        next: &'s EdgeTypeSchema,
        budget: Option<&'s QueryBudget>,
    ) -> StorageResult<Self> {
        let count = next.properties.len();
        let paid = paid(budget, count * size_of::<(&PropertyDef, Option<u32>)>())?;
        let mut rules = Vec::with_capacity(count);
        for (name, def) in &next.properties {
            // The identity is in a relationship's key, checked as it is
            // written, and a computed property is stored nowhere.
            let in_key = next.discriminator().is_some_and(|d| d.column == *name);
            let in_force = current.is_some_and(|c| c.properties.get(name) == Some(def));
            if in_key || in_force || def.is_computed() {
                continue;
            }
            rules.push((def, field_id(name)?));
        }
        rules.sort_unstable_by_key(|(_, id)| *id);
        Ok(Self {
            definition: next,
            rules,
            has_records: next.temporal || next.discriminator().is_some(),
            _paid: paid,
        })
    }

    /// What `value` breaks of the rule `def` states.
    fn broken(&self, def: &PropertyDef, value: &Value) -> Option<String> {
        validate_edge_property(self.definition, def, value)
            .err()
            .map(|e| e.to_string())
    }

    /// What the relationship whose record is stored at `key` breaks first,
    /// after its ends.
    fn judge(
        &self,
        key: &[u8],
        record: &[u8],
        budget: Option<&QueryBudget>,
    ) -> StorageResult<Option<String>> {
        work(budget, 1)?;
        let ends = || ends_of(key, records_prefix_len(&self.definition.name));
        let why = self
            .broken_by(record, budget)
            .map_err(|error| match error {
                StorageError::Serialization(e) => {
                    StorageError::Serialization(format!("relationship {}: {e}", ends()))
                }
                other => other,
            })?;
        Ok(why.map(|why| format!("{}: {why}", ends())))
    }

    /// What a relationship without properties breaks first.
    fn broken_by_none(&self) -> Option<String> {
        self.rules
            .iter()
            .find_map(|(def, _)| self.broken(def, &Value::Null))
    }

    /// What the properties stored in `record` break first. Those no rule
    /// names are passed over in place, whatever their size.
    fn broken_by(
        &self,
        record: &[u8],
        budget: Option<&QueryBudget>,
    ) -> StorageResult<Option<String>> {
        // Records are in the order of the ids, as the rules are, so the two
        // are walked beside each other and no list of the found is kept.
        let mut stored = stored_edge_props(record).map_err(malformed)?;
        let mut next = stored.next().transpose().map_err(malformed)?;
        for (def, id) in &self.rules {
            while let Some(property) = &next
                && id.is_some_and(|id| property.field < id)
            {
                next = stored.next().transpose().map_err(malformed)?;
            }
            let why = match &next {
                Some(property) if Some(property.field) == *id => {
                    let _paid = paid(budget, property.decode_bound)?;
                    self.broken(def, &property.decode().map_err(malformed)?)
                }
                _ => self.broken(def, &Value::Null),
            };
            if why.is_some() {
                return Ok(why);
            }
        }
        Ok(None)
    }

    /// The first stored relationship of the type breaking a rule, with what
    /// it breaks.
    fn first_violation(
        &self,
        engine: &StorageEngine,
        budget: Option<&QueryBudget>,
    ) -> StorageResult<Option<String>> {
        if self.rules.is_empty() {
            return Ok(None);
        }
        let edge_type = self.definition.name.as_str();
        let mut records = engine
            .prefix_scan(Partition::EdgeProp, &records_prefix(edge_type))?
            .map(|guard| Ok::<_, StorageError>(guard.into_inner()?));
        let judge = |key: &[u8], value: &[u8]| self.judge(key, value, budget);
        // Only a rule a missing property breaks reads the relationships that
        // have no record. Both lists are in the order of source and target,
        // so they are walked beside each other, once.
        if !self.has_records
            && let Some(why) = self.broken_by_none()
        {
            let prefix = adj_key_prefix(edge_type, AdjDirection::Out);
            let mut record = records.next().transpose()?;
            for targets in outgoing(engine, &prefix, budget)? {
                let targets = targets?;
                let source = targets.source;
                for target in targets.list.iter().map(NodeId::from_raw) {
                    work(budget, 1)?;
                    let wanted = encode_edgeprop_key(edge_type, source, target);
                    while let Some((key, value)) = &record
                        && **key < *wanted
                    {
                        if let Some(broken) = judge(key, value)? {
                            return Ok(Some(broken));
                        }
                        record = records.next().transpose()?;
                    }
                    if record.as_ref().is_none_or(|(key, _)| **key != *wanted) {
                        return Ok(Some(format!("{source} -> {target}: {why}")));
                    }
                }
            }
            if let Some((key, value)) = &record
                && let Some(broken) = judge(key, value)?
            {
                return Ok(Some(broken));
            }
        }
        for record in records {
            let (key, value) = record?;
            if let Some(broken) = judge(&key, &value)? {
                return Ok(Some(broken));
            }
        }
        Ok(None)
    }
}

fn malformed(e: impl core::fmt::Display) -> StorageError {
    StorageError::Serialization(e.to_string())
}

/// The source and target a relationship record's key names from `ends_at`.
fn pair_at(key: &[u8], ends_at: usize) -> Option<(u64, u64)> {
    let end = |from: usize| {
        key.get(from..from + 8)
            .and_then(|raw| <[u8; 8]>::try_from(raw).ok())
            .map(u64::from_be_bytes)
    };
    end(ends_at).zip(end(ends_at + 9))
}

/// The ends a relationship record's key names, for a refusal.
fn ends_of(key: &[u8], ends_at: usize) -> String {
    match pair_at(key, ends_at) {
        Some((source, target)) => {
            format!(
                "{} -> {}",
                NodeId::from_raw(source),
                NodeId::from_raw(target)
            )
        }
        None => crate::error::printable_key(key),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
