//! Whether the values a route of a sought path holds meet what its pattern
//! asks of them by each other.

use std::rc::Rc;

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::edge::{
    decode_discriminator_value, decode_edge_props, edge_props_decode_bound, encode_edgeprop_key,
    split_discriminated_edgeprop_key, temporal_edgeprop_pair_prefix,
};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::PropertyType;
use coordinode_core::txn::sought::{
    SoughtCandidate, SoughtCondition, SoughtCrossed, SoughtElement, SoughtPart, SoughtPath,
    SoughtRelationship,
};

use super::paths::{Route, Step};
use super::{NodeRows, Search, make_room, paid};
use crate::engine::partition::Partition;
use crate::error::{StorageError, StorageResult};

/// What of a route a condition reads: the node at a place, or a relationship
/// by its number among those crossed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Node(usize),
    Crossed(usize),
}

/// The states a part is kept in that match the pattern: one, or the versions
/// of a temporal one.
enum States<'s, 'e> {
    Node {
        id: NodeId,
        rows: NodeRows<'e>,
        /// Those of `rows` that match.
        matching: Vec<usize>,
        /// Pays for `matching`.
        _paid: Option<MemoryCharge<'e>>,
    },
    Crossed(&'s Step, Records<'e>),
}

/// The records of one relationship, and what pays for the list of them.
struct Records<'e> {
    list: Vec<Record<'e>>,
    paid: Option<MemoryCharge<'e>>,
}

impl<'e> Records<'e> {
    fn push(&mut self, record: Record<'e>) -> StorageResult<()> {
        make_room(&mut self.list, &mut self.paid)?;
        self.list.push(record);
        Ok(())
    }
}

/// A relationship's record: the property its key tells it by, those stored,
/// and what pays for the two.
struct Record<'e> {
    identity: Option<(String, Value)>,
    stored: Vec<(u32, Value)>,
    _paid: Option<MemoryCharge<'e>>,
}

/// A condition on the parts of one route.
struct Check<'c> {
    condition: &'c SoughtCondition,
    /// The number of each part it goes by, in the condition's order; `None`
    /// of a hop that crossed nothing.
    parts: Vec<Option<usize>>,
    /// The last of them: judged once a state of that one is chosen.
    last: usize,
}

struct Judged<'s, 'e> {
    checks: Vec<Check<'s>>,
    states: Vec<States<'s, 'e>>,
}

impl States<'_, '_> {
    fn len(&self) -> usize {
        match self {
            Self::Node { matching, .. } => matching.len(),
            Self::Crossed(_, records) => records.list.len(),
        }
    }
}

impl<'e> Search<'e> {
    /// Whether the nodes and relationships of `route`, a whole one of `path`,
    /// meet its conditions, each in one of the states it is kept in.
    pub(super) fn meets_conditions(
        &mut self,
        path: &SoughtPath,
        route: &Route,
    ) -> StorageResult<bool> {
        if path.conditions.is_empty() {
            return Ok(true);
        }
        // Pays for every list made here, each before it grows.
        let mut listed = self.budget.map(QueryBudget::empty_charge);
        let mut parts = Vec::new();
        let mut checks = Vec::new();
        for condition in &path.conditions {
            checks_of(condition, path, route, &mut parts, &mut checks, &mut listed)?;
        }
        // The states, and the number of the one chosen of each.
        let _states = paid(
            self.budget,
            parts.len() * (size_of::<States<'_, '_>>() + size_of::<usize>()),
        )?;
        let mut chosen = Vec::with_capacity(parts.len());
        let mut states = Vec::with_capacity(parts.len());
        for part in parts {
            states.push(match part {
                Part::Node(place) => match route.nodes[place] {
                    Some(node) => self.node_states(path, place, node)?,
                    None => return Ok(false),
                },
                Part::Crossed(at) => {
                    let (hop, step) = &route.crossed[at];
                    let wanted = &path.hops[*hop].relationship;
                    States::Crossed(step, self.records_of(wanted, step)?)
                }
            });
        }
        self.some_choice(&Judged { checks, states }, &mut chosen)
    }

    /// The versions of the node at `place` that match the pattern wherever
    /// the path names it.
    fn node_states<'s>(
        &mut self,
        path: &SoughtPath,
        place: usize,
        node: NodeId,
    ) -> StorageResult<States<'s, 'e>> {
        let rows = self.rows_of(path.shard_id, node)?;
        let paid = paid(self.budget, rows.records.len() * size_of::<usize>())?;
        let mut matching = Vec::with_capacity(rows.records.len());
        for (at, record) in rows.records.iter().enumerate() {
            let mut matches = true;
            for named in (0..=path.hops.len()).filter(|&other| path.first_named(other) == place) {
                if let Some(pattern) = path.node_at(named) {
                    matches = matches && self.matches(pattern, node, record)?;
                }
            }
            if matches {
                self.learn_labels(record)?;
                self.learn_fields(record.props.keys().copied())?;
                matching.push(at);
            }
        }
        Ok(States::Node {
            id: node,
            rows,
            matching,
            _paid: paid,
        })
    }

    /// The records kept of the relationship `step` that `wanted` asks for: of
    /// one with none, an empty one.
    fn records_of(
        &mut self,
        wanted: &SoughtRelationship,
        step: &Step,
    ) -> StorageResult<Records<'e>> {
        let (of, engine) = (&step.of, self.engine);
        let mut records = Records {
            list: Vec::new(),
            paid: self.budget.map(QueryBudget::empty_charge),
        };
        if of.has_versions {
            let pair = temporal_edgeprop_pair_prefix(&of.name, step.source, step.target);
            for guard in engine.prefix_scan(Partition::EdgeProp, &pair)? {
                let (key, stored) = guard.into_inner()?;
                self.work(1)?;
                if let Some(record) = self.record_of(wanted, step, &key, &stored)? {
                    records.push(record)?;
                }
            }
            return Ok(records);
        }
        let mut key = encode_edgeprop_key(&of.name, step.source, step.target);
        if let Some(identity) = &step.instance {
            key.push(b':');
            key.extend_from_slice(identity);
        }
        match engine.get(Partition::EdgeProp, &key)? {
            Some(stored) => {
                if let Some(record) = self.record_of(wanted, step, &key, &stored)? {
                    records.push(record)?;
                }
            }
            None if step.instance.is_none() && wanted.properties.is_empty() => {
                records.push(Record {
                    identity: None,
                    stored: Vec::new(),
                    _paid: None,
                })?;
            }
            None => {}
        }
        Ok(records)
    }

    /// The record `stored` under `key` of the relationship `step`, when
    /// `wanted` asks for it.
    fn record_of(
        &mut self,
        wanted: &SoughtRelationship,
        step: &Step,
        key: &[u8],
        stored: &[u8],
    ) -> StorageResult<Option<Record<'e>>> {
        let mut paid = self.budget.map(QueryBudget::empty_charge);
        let stored = decoded_under(stored, &mut paid)?;
        if !self.record_holds(wanted, step.relationship(), key, &stored)? {
            return Ok(None);
        }
        self.learn_fields(stored.iter().map(|(id, _)| *id))?;
        if let Some(paid) = &mut paid {
            // The key spells the value it tells the record by in no fewer
            // bytes.
            let named = step.of.identity.as_ref().map_or(0, |i| i.column.len());
            paid.grow((named + key.len()) as u64)?;
        }
        let identity = step.of.identity.as_ref().and_then(|identity| {
            // A version is bound by its start as a number.
            let kind = if step.of.has_versions {
                &PropertyType::Int
            } else {
                &identity.value_type
            };
            let (.., suffix) = split_discriminated_edgeprop_key(key)?;
            let value = decode_discriminator_value(suffix, kind)?;
            Some((identity.column.clone(), value))
        });
        Ok(Some(Record {
            identity,
            stored,
            _paid: paid,
        }))
    }

    /// Whether the parts past those `chosen` have states that, with these,
    /// meet every check left.
    fn some_choice(&self, judged: &Judged<'_, 'e>, chosen: &mut Vec<usize>) -> StorageResult<bool> {
        let part = chosen.len();
        let Some(states) = judged.states.get(part) else {
            return Ok(true);
        };
        for state in 0..states.len() {
            self.work(1)?;
            chosen.push(state);
            let mut meets = true;
            for check in judged.checks.iter().filter(|check| check.last == part) {
                if !self.is_met(check, &judged.states, chosen)? {
                    meets = false;
                    break;
                }
            }
            if meets && self.some_choice(judged, chosen)? {
                return Ok(true);
            }
            chosen.pop();
        }
        Ok(false)
    }

    /// Whether `check` holds of the `chosen` states.
    fn is_met(
        &self,
        check: &Check<'_>,
        states: &[States<'_, 'e>],
        chosen: &[usize],
    ) -> StorageResult<bool> {
        let parts = check.parts.iter();
        let _elements = paid(
            self.budget,
            parts.len() * size_of::<Option<SoughtElement<'_>>>(),
        )?;
        let elements: Vec<_> = parts
            .map(|part| part.map(|part| self.element(&states[part], chosen[part])))
            .collect();
        let candidate = SoughtCandidate {
            elements: &elements,
            fields: &self.field_names,
            labels: &self.labels,
            budget: self.budget,
        };
        check
            .condition
            .holds(&candidate)
            .map_err(StorageError::Budget)
    }

    /// The part in its state `chosen`.
    fn element<'r>(&'r self, states: &'r States<'_, 'e>, chosen: usize) -> SoughtElement<'r> {
        match states {
            States::Node {
                id, rows, matching, ..
            } => {
                let record = &rows.records[matching[chosen]];
                SoughtElement::Node {
                    id: *id,
                    record,
                    definition: self.definition(record),
                }
            }
            States::Crossed(step, records) => {
                let Record {
                    identity, stored, ..
                } = &records.list[chosen];
                SoughtElement::Relationship(SoughtCrossed {
                    edge_type: &step.of.name,
                    source: step.source,
                    target: step.target,
                    identity: identity.as_ref().map(|(name, value)| (&**name, value)),
                    stored,
                })
            }
        }
    }
}

/// Add to `checks` what `condition` asks of `route`, and to `parts` what
/// that goes by. One on the relationships of a hop is asked of each crossed
/// in it; one that reads them goes by the last, as a walk binds its variable.
/// `paid` pays for what is added.
fn checks_of<'c>(
    condition: &'c SoughtCondition,
    path: &SoughtPath,
    route: &Route,
    parts: &mut Vec<Part>,
    checks: &mut Vec<Check<'c>>,
    paid: &mut Option<MemoryCharge<'_>>,
) -> StorageResult<()> {
    let crossed_by = |hop: usize| {
        let crossed = route.crossed.iter().enumerate();
        crossed.filter_map(move |(at, (of, _))| (*of == hop).then_some(at))
    };
    let found = |part: SoughtPart| match part {
        SoughtPart::Node(place) => Some(Part::Node(path.first_named(place))),
        SoughtPart::Relationship(hop) => crossed_by(hop).next_back().map(Part::Crossed),
    };
    let (node, hop) = match condition.on {
        SoughtPart::Node(_) => (found(condition.on), None),
        SoughtPart::Relationship(hop) => (None, Some(hop)),
    };
    let crossed = hop.into_iter().flat_map(crossed_by).map(Part::Crossed);
    for on in node.into_iter().chain(crossed) {
        let count = 1 + condition.reads.len();
        if let Some(paid) = paid {
            paid.grow((count * size_of::<Option<usize>>()) as u64)?;
        }
        let mut numbered = Vec::with_capacity(count);
        let reads = condition.reads.iter().map(|&read| found(read));
        for part in core::iter::once(Some(on)).chain(reads) {
            let Some(part) = part else {
                numbered.push(None);
                continue;
            };
            let at = match parts.iter().position(|known| *known == part) {
                Some(at) => at,
                None => {
                    make_room(parts, paid)?;
                    parts.push(part);
                    parts.len() - 1
                }
            };
            numbered.push(Some(at));
        }
        make_room(checks, paid)?;
        checks.push(Check {
            condition,
            last: numbered.iter().flatten().copied().max().unwrap_or(0),
            parts: numbered,
        });
    }
    Ok(())
}

/// The properties encoded in a relationship's record, with `paid` growing by
/// the most their decoding takes before that and kept at what they hold.
pub(super) fn decoded_under(
    stored: &[u8],
    paid: &mut Option<MemoryCharge<'_>>,
) -> StorageResult<Vec<(u32, Value)>> {
    let malformed = |e| StorageError::Serialization(format!("relationship properties: {e}"));
    let Some(paid) = paid else {
        return decode_edge_props(stored).map_err(malformed);
    };
    let bound = edge_props_decode_bound(stored).map_err(malformed)? as u64;
    paid.grow(bound)?;
    let properties = decode_edge_props(stored).map_err(malformed)?;
    let values = properties
        .iter()
        .map(|(_, value)| value.held_bytes() - size_of::<Value>() as u64);
    let held = (properties.capacity() * size_of::<(u32, Value)>()) as u64 + values.sum::<u64>();
    paid.shrink(bound.checked_sub(held).ok_or_else(|| {
        StorageError::Serialization("properties hold more than their decoding takes".into())
    })?);
    Ok(properties)
}

/// The identities of the relationships of one pair, each as its key ends.
pub(super) type Identities = Vec<Option<Rc<[u8]>>>;
