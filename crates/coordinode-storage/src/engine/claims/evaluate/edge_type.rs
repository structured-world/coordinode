//! Whether relationships and the definition of their type agree at a commit.
//!
//! A writer stores relationships in the shape the definition in its view gives
//! them, and a declaration decides over the relationships already stored. Each
//! is decided here from the authoritative state, with the registry keeping the
//! other out while it is: whichever commits first is seen by the second.

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::edge::{
    PostingList, encode_adj_key_forward, encode_edgeprop_key, stored_edge_props,
};
use coordinode_core::graph::intern::{decode_field_id, field_name_key};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::{
    EdgeTypeSchema, PropertyDef, encode_edge_type_current_revision_key, encode_edge_type_schema_key,
};
use coordinode_core::schema::validation::validate_one;

use super::{StagedPoints, Verdict, staged_schema_read};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;
use crate::error::{StorageError, StorageResult};

/// Whether the definition of `edge_type` is still the one the attempt's view
/// showed, `unseen_from` being the first sequence number it could not have
/// seen: every publication of a definition rewrites the pointer to it. A type
/// with none now never had one, since a definition is never withdrawn.
pub(super) fn unchanged_since(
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
    let Some(body) = staged_schema_read(engine, staged_points, &key)? else {
        // An activation of a revision that is nowhere describes nothing the
        // relationships could be checked against.
        return Ok(Verdict::Undecidable);
    };
    let next = EdgeTypeSchema::from_msgpack(&body)
        .map_err(|e| StorageError::Serialization(format!("edge type '{edge_type}': {e}")))?;
    let found = definition_contradiction(engine, &next, budget)?;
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
    let current = crate::engine::cardinality::load_edge_type(engine, &next.name)?;
    if let Some(why) = changed_identity(engine, current.as_ref(), next, budget)? {
        return Ok(Some(why));
    }
    Rules::added(engine, current.as_ref(), next)?.first_violation(engine, &next.name, budget)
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
    let current = crate::engine::cardinality::load_edge_type(engine, &next.name)?;
    changed_identity(engine, current.as_ref(), next, budget)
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
            let identity = match next.discriminator() {
                Some(d) if !next.is_start_identified() => format!("by '{}'", d.column),
                _ => "as TEMPORAL versions".to_string(),
            };
            format!(
                "the stored relationship {source} -> {target} is the only one of its pair, and the \
             definition identifies relationships {identity}"
            )
        }),
    )
}

/// Key prefix of the outgoing adjacency of every node under `edge_type`.
fn outgoing_prefix(edge_type: &str) -> Vec<u8> {
    let mut prefix = encode_adj_key_forward(edge_type, NodeId::from_raw(0));
    prefix.truncate(prefix.len() - core::mem::size_of::<u64>());
    prefix
}

/// Take `bytes` from `budget`, when there is one, for as long as the charge
/// is kept.
fn paid(budget: Option<&QueryBudget>, bytes: usize) -> StorageResult<Option<MemoryCharge<'_>>> {
    Ok(budget.map(|b| b.reserve(bytes as u64)).transpose()?)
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
            // Each target takes a byte at least.
            let paid = paid(budget, value.len() * size_of::<u64>())?;
            let list = PostingList::from_bytes(&value).map_err(|e| {
                StorageError::Serialization(format!(
                    "adjacency posting {}: {e}",
                    crate::error::printable_key(&key)
                ))
            })?;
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
    for targets in outgoing(engine, &outgoing_prefix(edge_type), budget)? {
        let targets = targets?;
        if let Some(target) = targets.list.iter().next() {
            return Ok(Some((targets.source, NodeId::from_raw(target))));
        }
    }
    Ok(None)
}

/// The property rules a definition adds to the one in force.
struct Rules<'s> {
    /// Each rule with the id its property is stored under; `None` for a name
    /// no record was ever written with. In the order of the ids, as a record
    /// holds its properties.
    rules: Vec<(&'s PropertyDef, Option<u32>)>,
    /// Whether every relationship is a record of its own. A plain one without
    /// properties is only in its adjacency.
    has_records: bool,
}

impl<'s> Rules<'s> {
    fn added(
        engine: &StorageEngine,
        current: Option<&EdgeTypeSchema>,
        next: &'s EdgeTypeSchema,
    ) -> StorageResult<Self> {
        let mut rules = Vec::new();
        for (name, def) in &next.properties {
            // The identity is in a relationship's key, checked as it is
            // written, and a computed property is stored nowhere.
            let in_key = next.discriminator().is_some_and(|d| d.column == *name);
            let in_force = current.is_some_and(|c| c.properties.get(name) == Some(def));
            if in_key || in_force || def.is_computed() {
                continue;
            }
            let id = engine
                .get(Partition::Schema, &field_name_key(name))?
                .and_then(|bytes| decode_field_id(&bytes));
            rules.push((def, id));
        }
        rules.sort_unstable_by_key(|(_, id)| *id);
        Ok(Self {
            rules,
            has_records: next.temporal || next.discriminator().is_some(),
        })
    }

    /// What a relationship without properties breaks first.
    fn broken_by_none(&self) -> Option<String> {
        self.rules
            .iter()
            .find_map(|(def, _)| broken(def, &Value::Null))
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
                    broken(def, &property.decode().map_err(malformed)?)
                }
                _ => broken(def, &Value::Null),
            };
            if why.is_some() {
                return Ok(why);
            }
        }
        Ok(None)
    }

    /// The first stored relationship of `edge_type` breaking a rule, with
    /// what it breaks.
    fn first_violation(
        &self,
        engine: &StorageEngine,
        edge_type: &str,
        budget: Option<&QueryBudget>,
    ) -> StorageResult<Option<String>> {
        if self.rules.is_empty() {
            return Ok(None);
        }
        let mut records_prefix =
            encode_edgeprop_key(edge_type, NodeId::from_raw(0), NodeId::from_raw(0));
        records_prefix.truncate("edgeprop:".len() + edge_type.len() + 1);
        let mut records = engine
            .prefix_scan(Partition::EdgeProp, &records_prefix)?
            .map(|guard| Ok::<_, StorageError>(guard.into_inner()?));
        let judge = |key: &[u8], value: &[u8]| -> StorageResult<Option<String>> {
            work(budget, 1)?;
            let ends = || ends_of(key, records_prefix.len());
            let why = self.broken_by(value, budget).map_err(|error| match error {
                StorageError::Serialization(e) => {
                    StorageError::Serialization(format!("relationship {}: {e}", ends()))
                }
                other => other,
            })?;
            Ok(why.map(|why| format!("{}: {why}", ends())))
        };
        // Only a rule a missing property breaks reads the relationships that
        // have no record. Both lists are in the order of source and target,
        // so they are walked beside each other, once.
        if !self.has_records
            && let Some(why) = self.broken_by_none()
        {
            let prefix = outgoing_prefix(edge_type);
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

/// What `value` breaks of the rule `def` states.
fn broken(def: &PropertyDef, value: &Value) -> Option<String> {
    validate_one(&def.name, value, def)
        .err()
        .map(|e| e.to_string())
}

fn malformed(e: impl core::fmt::Display) -> StorageError {
    StorageError::Serialization(e.to_string())
}

/// The ends a relationship record's key names, for a refusal.
fn ends_of(key: &[u8], ends_at: usize) -> String {
    let end = |from: usize| {
        key.get(from..from + 8)
            .and_then(|raw| <[u8; 8]>::try_from(raw).ok())
            .map(|raw| NodeId::from_raw(u64::from_be_bytes(raw)))
    };
    match (end(ends_at), end(ends_at + 9)) {
        (Some(source), Some(target)) => format!("{source} -> {target}"),
        _ => crate::error::printable_key(key),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
