//! Whether the values a route of a sought path holds meet what its pattern
//! asks of them by each other.

use std::rc::Rc;

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::edge::{
    decode_discriminator_value, decode_edge_props, encode_edgeprop_key,
    split_discriminated_edgeprop_key, temporal_edgeprop_pair_prefix,
};
use coordinode_core::graph::node::NodeRecord;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::PropertyType;
use coordinode_core::txn::sought::{SoughtCondition, SoughtPath, SoughtRead, SoughtRelationship};

use super::paths::{Route, Step};
use super::{NodeRows, Search, held, structured};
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
enum States {
    Node(NodeRows, Vec<usize>),
    Crossed(Vec<Record>),
}

/// A relationship's record: the property its key tells it by, and those
/// stored.
struct Record {
    identity: Option<(String, Value)>,
    stored: Vec<(u32, Value)>,
}

/// Where a value a condition reads is found.
enum Source<'c> {
    Known(Value),
    Property {
        part: usize,
        name: &'c str,
        field: Option<u32>,
    },
}

/// A condition on the parts of one route.
struct Check<'c> {
    condition: &'c SoughtCondition,
    property: Source<'c>,
    reads: Vec<Source<'c>>,
    /// The last part it reads: judged once a state of that one is chosen.
    last: usize,
}

struct Judged<'c> {
    checks: Vec<Check<'c>>,
    states: Vec<States>,
}

impl States {
    fn len(&self) -> usize {
        match self {
            Self::Node(_, matching) => matching.len(),
            Self::Crossed(records) => records.len(),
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
        let mut parts = Vec::new();
        let mut checks = Vec::new();
        for condition in &path.conditions {
            self.checks_of(condition, path, route, &mut parts, &mut checks)?;
        }
        let mut paid = self.budget.map(QueryBudget::empty_charge);
        let mut states = Vec::with_capacity(parts.len());
        for part in parts {
            states.push(match part {
                Part::Node(place) => self.node_states(path, route, place)?,
                Part::Crossed(at) => {
                    let (hop, step) = &route.crossed[at];
                    let wanted = &path.hops[*hop].relationship;
                    States::Crossed(self.records_of(wanted, step, &mut paid)?)
                }
            });
        }
        self.some_choice(&Judged { checks, states }, &mut Vec::new())
    }

    /// Add to `checks` what `condition` asks of `route`, and to `parts` what
    /// that reads: of a hop crossing several relationships, each of them.
    fn checks_of<'c>(
        &mut self,
        condition: &'c SoughtCondition,
        path: &SoughtPath,
        route: &Route,
        parts: &mut Vec<Part>,
        checks: &mut Vec<Check<'c>>,
    ) -> StorageResult<()> {
        let crossed_by = |hop: usize| {
            let crossed = route.crossed.iter().enumerate();
            crossed.filter_map(move |(at, (of, _))| (*of == hop).then_some(at))
        };
        let several = condition
            .read()
            .filter_map(SoughtRead::hop)
            .find(|&hop| path.hops[hop].length != (1..=1));
        let each: Vec<Option<usize>> = match several {
            Some(hop) => crossed_by(hop).map(Some).collect(),
            None => vec![None],
        };
        for one in each {
            let mut last = 0;
            let mut sources = Vec::with_capacity(1 + condition.reads.len());
            for read in condition.read() {
                let (part, name, field) = match read {
                    SoughtRead::NodeId { place } => {
                        // Every place of a whole route has its node.
                        if let Some(node) = route.nodes[*place] {
                            sources.push(Source::Known(Value::Int(node.as_raw() as i64)));
                        }
                        continue;
                    }
                    SoughtRead::OfNode { place, name, field } => (Part::Node(*place), name, field),
                    SoughtRead::OfRelationship { hop, name, field } => {
                        let at = if several == Some(*hop) {
                            one
                        } else {
                            crossed_by(*hop).next()
                        };
                        let Some(at) = at else { continue };
                        (Part::Crossed(at), name, field)
                    }
                };
                let part = parts
                    .iter()
                    .position(|known| *known == part)
                    .unwrap_or_else(|| {
                        parts.push(part);
                        parts.len() - 1
                    });
                last = last.max(part);
                sources.push(Source::Property {
                    part,
                    name,
                    field: self.field_named(name, *field)?,
                });
            }
            // One not found is of a route that is not whole: nothing to go by.
            if sources.len() != 1 + condition.reads.len() {
                continue;
            }
            let reads = sources.split_off(1);
            if let Some(property) = sources.pop() {
                checks.push(Check {
                    condition,
                    property,
                    reads,
                    last,
                });
            }
        }
        Ok(())
    }

    /// The versions of the node at `place` that match the pattern wherever
    /// the path names it.
    fn node_states(
        &mut self,
        path: &SoughtPath,
        route: &Route,
        place: usize,
    ) -> StorageResult<States> {
        let Some(node) = route.nodes[place] else {
            return Ok(States::Crossed(Vec::new()));
        };
        let rows = self.rows_of(path.shard_id, node)?;
        let mut matching = Vec::with_capacity(rows.len());
        for (at, record) in rows.iter().enumerate() {
            let mut matches = true;
            for named in (0..=path.hops.len()).filter(|&other| path.first_named(other) == place) {
                if let Some(pattern) = path.node_at(named) {
                    matches = matches && self.matches(pattern, record)?;
                }
            }
            if matches {
                matching.push(at);
            }
        }
        Ok(States::Node(rows, matching))
    }

    /// The records kept of the relationship `step` that `wanted` asks for: of
    /// one with none, an empty one.
    fn records_of(
        &mut self,
        wanted: &SoughtRelationship,
        step: &Step,
        paid: &mut Option<MemoryCharge<'e>>,
    ) -> StorageResult<Vec<Record>> {
        let (of, engine) = (&step.of, self.engine);
        let mut records = Vec::new();
        if of.has_versions {
            let pair = temporal_edgeprop_pair_prefix(&of.name, step.source, step.target);
            for guard in engine.prefix_scan(Partition::EdgeProp, &pair)? {
                let (key, stored) = guard.into_inner()?;
                self.work(1)?;
                records.extend(self.record_of(wanted, step, &key, &stored, paid)?);
            }
            return Ok(records);
        }
        let mut key = encode_edgeprop_key(&of.name, step.source, step.target);
        if let Some(identity) = &step.instance {
            key.push(b':');
            key.extend_from_slice(identity);
        }
        match engine.get(Partition::EdgeProp, &key)? {
            Some(stored) => records.extend(self.record_of(wanted, step, &key, &stored, paid)?),
            None if step.instance.is_none() && wanted.properties.is_empty() => {
                records.push(Record {
                    identity: None,
                    stored: Vec::new(),
                });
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
        paid: &mut Option<MemoryCharge<'e>>,
    ) -> StorageResult<Option<Record>> {
        let stored = decoded(stored)?;
        if !self.record_holds(wanted, step.relationship(), key, &stored)? {
            return Ok(None);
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
        if let Some(paid) = paid {
            let properties = stored
                .iter()
                .map(|(_, value)| size_of::<(u32, Value)>() as u64 + value.held_bytes());
            let named = identity
                .as_ref()
                .map_or(0, |(name, value)| name.len() as u64 + value.held_bytes());
            paid.grow(size_of::<Record>() as u64 + properties.sum::<u64>() + named)?;
        }
        Ok(Some(Record { identity, stored }))
    }

    /// Whether the parts past those `chosen` have states that, with these,
    /// meet every check left.
    fn some_choice(&mut self, judged: &Judged<'_>, chosen: &mut Vec<usize>) -> StorageResult<bool> {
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

    /// Whether `check` holds of the `chosen` states. A value that is not kept
    /// leaves it open, which is taken for a match.
    fn is_met(
        &mut self,
        check: &Check<'_>,
        states: &[States],
        chosen: &[usize],
    ) -> StorageResult<bool> {
        let Some(actual) = self.value(&check.property, states, chosen)? else {
            return Ok(true);
        };
        let mut values = Vec::with_capacity(check.reads.len());
        for read in &check.reads {
            match self.value(read, states, chosen)? {
                Some(value) => values.push(value),
                None => return Ok(true),
            }
        }
        let Some(asked) = check.condition.asked(&values) else {
            return Ok(true);
        };
        if let Source::Property { part, name, .. } = check.property
            && let Some(record) = chosen_row(&states[part], chosen[part])
        {
            return self.equal(record, name, &actual, &asked);
        }
        Ok(actual == asked
            || (structured(&actual) && structured(&asked) && actual.same_value(&asked)))
    }

    /// The value at `source`, NULL when there is none; `None` for a computed
    /// property, which no row keeps.
    fn value(
        &mut self,
        source: &Source<'_>,
        states: &[States],
        chosen: &[usize],
    ) -> StorageResult<Option<Value>> {
        let (part, name, field) = match source {
            Source::Known(value) => return Ok(Some(value.clone())),
            Source::Property { part, name, field } => (*part, *name, *field),
        };
        let kept = match &states[part] {
            States::Node(..) => {
                let Some(record) = chosen_row(&states[part], chosen[part]) else {
                    return Ok(None);
                };
                let kept = held(record, name, field).cloned();
                if kept.is_none() && self.is_computed(record, name)? {
                    return Ok(None);
                }
                kept
            }
            States::Crossed(records) => {
                let Record { identity, stored } = &records[chosen[part]];
                let kept = stored.iter().rev().find(|(id, _)| Some(*id) == field);
                kept.map(|(_, value)| value.clone()).or_else(|| {
                    let identity = identity.as_ref().filter(|(column, _)| column == name);
                    identity.map(|(_, value)| value.clone())
                })
            }
        };
        Ok(Some(kept.unwrap_or(Value::Null)))
    }

    /// Whether the type of `record` computes its property `name`.
    fn is_computed(&mut self, record: &NodeRecord, name: &str) -> StorageResult<bool> {
        let declared = self.declared(record, name)?;
        Ok(declared.is_some_and(|property| property.is_computed()))
    }
}

/// The row of state `chosen` when `states` are a node's.
fn chosen_row(states: &States, chosen: usize) -> Option<&NodeRecord> {
    match states {
        States::Node(rows, matching) => Some(&rows[matching[chosen]]),
        States::Crossed(_) => None,
    }
}

/// The properties encoded in a relationship's record.
pub(super) fn decoded(stored: &[u8]) -> StorageResult<Vec<(u32, Value)>> {
    decode_edge_props(stored)
        .map_err(|e| StorageError::Serialization(format!("relationship properties: {e}")))
}

/// The identities of the relationships of one pair, each as its key ends.
pub(super) type Identities = Vec<Option<Rc<[u8]>>>;
