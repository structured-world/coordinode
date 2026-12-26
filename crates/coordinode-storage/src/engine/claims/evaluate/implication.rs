//! Whether a label's published definition and the types it is directly linked
//! to by `IMPLIES` still agree at a commit.
//!
//! A definition names the labels it implies; the reverse implication records
//! name the types implying a label. The registry keeps a type being declared
//! over a label apart from a change of that label's definition, so whichever
//! commits first is in the records and definitions the second reads here,
//! including where it found no implying type at all.

use std::ops::Bound;

use coordinode_core::budget::{BudgetStop, MemoryCharge, QueryBudget};
use coordinode_core::schema::definition::{
    ImplicationOutcomes, LabelSchema, encode_label_current_revision_key, encode_label_schema_key,
};
use coordinode_core::schema::label_id::{
    LabelBinding, LabelId, decode_implied_by_key, implied_by_key, implied_by_prefix,
};
use coordinode_core::schema::labels::{direct_implication_conflict, implication_cycle};
use coordinode_core::txn::invariant::{ClaimPredicate, ClaimScope, ClaimSet};

use super::{
    Closures, StagedPoints, Verdict, current_binding, label_body, staged_schema_read,
    stored_binding,
};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;
use crate::engine::transaction::WriteBuffer;
use crate::error::{StorageError, StorageResult};

/// Whether the definition of `label` the attempt publishes at `revision`
/// (`0` drops the label) agrees with every label it implies and every type
/// implying it, under each interpretation of either that may come into force.
/// Only the direct implications are read: each type along a longer one was
/// held to the next when it was declared.
///
/// A dropped label must be implied by no type: the implication names the
/// identity the drop retires.
pub(super) fn agrees(
    engine: &StorageEngine,
    label: &str,
    revision: u64,
    staged_points: StagedPoints<'_>,
    budget: Option<&QueryBudget>,
) -> StorageResult<Verdict> {
    let Some(binding) = current_binding(engine, label, staged_points)? else {
        return Ok(if revision == 0 {
            Verdict::Holds
        } else {
            Verdict::Undecidable
        });
    };
    let implying = |parent| Implying {
        engine,
        staged_points,
        parent,
        budget,
    };
    // Dropped and made again in one attempt, the name is of another identity,
    // and the one the attempt retires is judged like any dropped label.
    let in_force = current_binding(engine, label, &WriteBuffer::new())?.and_then(|b| b.live_id());
    let retired = in_force
        .filter(|before| binding.live_id() != Some(*before))
        .or((revision == 0).then_some(binding.id));
    if let Some(retired) = retired
        && let Some(child) = implying(retired).find(|child| Some(child.name.clone()))?
    {
        return Ok(Verdict::Contradicts(format!(":{child} implies it")));
    }
    // A revision the attempt itself replaces, or drops, never comes into
    // force: the claim stated for what it leaves answers for the label.
    let replaced = binding.declared_revision() != revision
        && staged_points
            .contains_key(&(Partition::Schema, encode_label_current_revision_key(label)));
    if revision == 0 || replaced {
        return Ok(Verdict::Holds);
    }
    let Some(schema) = label_body(engine, label, revision, staged_points)? else {
        return Ok(Verdict::Undecidable);
    };
    for implied in schema.implications().into_keys() {
        // The record was staged under the identity the name had for the
        // attempt. A name dropped since, or used again, is of none or another:
        // the attempt is made again rather than left implying a retired label.
        let Some(parent) = current_binding(engine, implied, staged_points)?
            .and_then(|b| b.live_id())
            .map(|parent| implied_by_key(parent, binding.id))
        else {
            return Ok(Verdict::Broken);
        };
        if staged_schema_read(engine, staged_points, &parent)?.is_none() {
            return Ok(Verdict::Broken);
        }
        if let Some(parent) = definition(engine, implied, staged_points)?
            && let Some(conflict) = direct_implication_conflict(&schema, &parent)
        {
            return Ok(Verdict::Contradicts(conflict.to_string()));
        }
    }
    if !requires_more(engine, &schema)? {
        return Ok(Verdict::Holds);
    }
    let conflict = implying(binding.id)
        .find(|child| direct_implication_conflict(child, &schema).map(|why| why.to_string()))?;
    Ok(match conflict {
        Some(why) => Verdict::Contradicts(why),
        None => Verdict::Holds,
    })
}

/// Why a search for a cycle over the definitions there are now ended.
enum Unsearched {
    /// It reached a label no claim of the attempt covers: a change of that
    /// one could land beside the attempt.
    Uncovered,
    Storage(StorageError),
}

impl From<StorageError> for Unsearched {
    fn from(error: StorageError) -> Self {
        Self::Storage(error)
    }
}

impl From<BudgetStop> for Unsearched {
    fn from(stop: BudgetStop) -> Self {
        Self::Storage(stop.into())
    }
}

/// Whether a label whose definition the attempt publishes, `claims` being all
/// it states, would come to imply itself over the definitions committed now
/// with the attempt's own in place, under some outcome of the candidates.
///
/// Only the labels the attempt has a claim on, or binds itself, are gone
/// through: publications of those are kept out until it lands. A way leading
/// to any other is not followed, and `Broken` is the answer.
pub(super) fn published_cycle(
    engine: &StorageEngine,
    staged_points: StagedPoints<'_>,
    claims: &ClaimSet,
    budget: Option<&QueryBudget>,
) -> StorageResult<Verdict> {
    let unlimited = QueryBudget::new(u64::MAX);
    let budget = budget.unwrap_or(&unlimited);
    let published = || {
        claims
            .claims()
            .iter()
            .filter_map(|claim| match (&claim.scope, &claim.predicate) {
                (
                    ClaimScope::LabelSchema { label, .. },
                    ClaimPredicate::CandidatePublished { .. },
                ) => Some(label.as_str()),
                _ => None,
            })
    };
    loop {
        budget.check()?;
        let mut held = budget.empty_charge();
        let mut read: Vec<(String, Option<LabelBinding>)> = Vec::new();
        // What the answer in hand holds: the one before it is let go by the
        // time the next is asked for.
        let mut answer = budget.empty_charge();
        let found = implication_cycle(published(), budget, |name| {
            answer.shrink(answer.bytes());
            let own = staged_points
                .contains_key(&(Partition::Schema, encode_label_current_revision_key(name)));
            let scope = ClaimScope::LabelSchema {
                namespace: engine.namespace(),
                label: name.to_string(),
            };
            if !own && !claims.covers(&scope) {
                return Err(Unsearched::Uncovered);
            }
            let binding = current_binding(engine, name, staged_points)?;
            if !own {
                // Four times its own size for a vector that doubles.
                held.grow((name.len() + 4 * size_of::<(String, Option<LabelBinding>)>()) as u64)?;
                read.push((name.to_string(), binding));
            }
            outcomes(engine, name, binding, staged_points, &mut answer)
        });
        let cycle = match found {
            Ok(None) => return Ok(Verdict::Holds),
            Ok(Some(cycle)) => cycle,
            Err(Unsearched::Uncovered) => return Ok(Verdict::Broken),
            Err(Unsearched::Storage(error)) => return Err(error),
        };
        // An operation settling its candidates while they were read shows one
        // of them done and another not, a cycle there never was. Nothing else
        // can change them beside this attempt, and each is settled once, so
        // the search is made again no oftener than there are candidates.
        let mut settled = false;
        for (name, binding) in &read {
            settled |= stored_binding(engine, name)? != *binding;
        }
        if !settled {
            return Ok(Verdict::Contradicts(cycle.to_string()));
        }
    }
}

/// What label `name`, bound to `binding`, implies once the attempt commits,
/// under each outcome of its candidate; `None` without a definition. Only the
/// implied names are taken out of the definition, and `charge` pays for them
/// first.
fn outcomes(
    engine: &StorageEngine,
    name: &str,
    binding: Option<LabelBinding>,
    staged_points: StagedPoints<'_>,
    charge: &mut MemoryCharge<'_>,
) -> Result<Option<ImplicationOutcomes>, Unsearched> {
    let Some(binding) = binding.filter(|b| b.declared_revision() != 0) else {
        return Ok(None);
    };
    let key = encode_label_schema_key(binding.id, binding.revision);
    let stored;
    let body: &[u8] = match staged_points.get(&(Partition::Schema, key.clone())) {
        Some(staged) => staged.as_deref().ok_or(StorageError::Conflict)?,
        None => {
            stored = engine
                .get(Partition::Schema, &key)?
                .ok_or(StorageError::Conflict)?;
            &stored
        }
    };
    let undecodable =
        |e| StorageError::Serialization(format!("what label '{name}' implies: {e:?}"));
    let bound = LabelSchema::implication_facts_bound(body).map_err(undecodable)?;
    charge.grow(bound as u64)?;
    Ok(Some(
        LabelSchema::implication_outcomes_from_msgpack(body).map_err(undecodable)?,
    ))
}

/// Whether the types directly implying `label`, and the interpretation each
/// does so under, are committed now as an attempt viewing the store at
/// `read_ts` enumerated them, `unseen_from` being the first sequence number
/// it could not have seen.
pub(super) fn implying_types_unchanged(
    engine: &StorageEngine,
    label: LabelId,
    read_ts: u64,
    unseen_from: u64,
) -> StorageResult<Verdict> {
    let prefix = implied_by_prefix(label);
    let mut viewed = engine.snapshot_prefix_iter(&read_ts, Partition::Schema, &prefix)?;
    for guard in engine.prefix_scan(Partition::Schema, &prefix)? {
        let now = guard.into_inner()?;
        let then = viewed.next().map(|guard| guard.into_inner()).transpose()?;
        // One that landed beneath the view after it was read shows there now
        // too. A record that left the same way is of a type whose definition
        // changed, which the attempt's read of that definition answers for.
        if then.as_ref() != Some(&now)
            || engine.written_since_snapshot(Partition::Schema, &now.0, unseen_from)?
        {
            return Ok(Verdict::Broken);
        }
    }
    // A record left over is read before it counts: a failure to read it is
    // that failure, not a changed set.
    Ok(
        match viewed.next().map(|guard| guard.into_inner()).transpose()? {
            Some(_) => Verdict::Broken,
            None => Verdict::Holds,
        },
    )
}

/// Whether some interpretation of `schema` asks of the types implying it what
/// the definition in force before the attempt does not: that it be no
/// auxiliary label, or a property declared with another type or not at all.
/// A label without a definition asks nothing.
fn requires_more(engine: &StorageEngine, schema: &LabelSchema) -> StorageResult<bool> {
    let in_force = definition(engine, &schema.name, &WriteBuffer::new())?;
    let candidate = schema.candidate().map(|c| &c.properties);
    Ok(schema.is_auxiliary()
        || [Some(&schema.properties), candidate]
            .into_iter()
            .flatten()
            .flat_map(|properties| properties.values())
            .any(|declared| {
                in_force
                    .as_ref()
                    .and_then(|before| before.get_property(&declared.name))
                    .is_none_or(|before| before.property_type != declared.property_type)
            }))
}

/// The definition label `name` has once the attempt commits; `None` when it
/// is declared nowhere.
///
/// # Errors
///
/// [`StorageError::Conflict`] when the binding names a revision whose body is
/// not stored: a commit is still being applied, and is never read as a label
/// that declares nothing.
fn definition(
    engine: &StorageEngine,
    name: &str,
    staged_points: StagedPoints<'_>,
) -> StorageResult<Option<LabelSchema>> {
    let revision =
        current_binding(engine, name, staged_points)?.map_or(0, |b| b.declared_revision());
    if revision == 0 {
        return Ok(None);
    }
    label_body(engine, name, revision, staged_points)?
        .map(Some)
        .ok_or(StorageError::Conflict)
}

/// The types that directly imply one label, as the attempt leaves them.
struct Implying<'a> {
    engine: &'a StorageEngine,
    staged_points: StagedPoints<'a>,
    parent: LabelId,
    budget: Option<&'a QueryBudget>,
}

impl Implying<'_> {
    /// What `judge` finds in the first of them it finds anything in, each
    /// decoded as it is reached.
    fn find(
        &self,
        mut judge: impl FnMut(&LabelSchema) -> Option<String>,
    ) -> StorageResult<Option<String>> {
        let prefix = implied_by_prefix(self.parent);
        // The attempt's own records, and then the stored ones it leaves.
        let staged = self
            .staged_points
            .range((
                Bound::Included((Partition::Schema, prefix.to_vec())),
                Bound::Unbounded,
            ))
            .take_while(|((part, key), _)| *part == Partition::Schema && key.starts_with(&prefix));
        for ((_, key), value) in staged {
            if value.is_some()
                && let Some(found) = self.judged(key, &mut judge)?
            {
                return Ok(Some(found));
            }
        }
        for guard in self.engine.prefix_scan(Partition::Schema, &prefix)? {
            let (key, _) = guard.into_inner()?;
            if self
                .staged_points
                .contains_key(&(Partition::Schema, key.to_vec()))
            {
                continue;
            }
            if let Some(found) = self.judged(&key, &mut judge)? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// What `judge` finds in the type the record at `key` names.
    fn judged(
        &self,
        key: &[u8],
        judge: &mut impl FnMut(&LabelSchema) -> Option<String>,
    ) -> StorageResult<Option<String>> {
        if let Some(budget) = self.budget {
            budget.check()?;
        }
        let Some((_, child)) = decode_implied_by_key(key) else {
            return Err(StorageError::Serialization(format!(
                "a reverse implication record of label {} has a key of {} bytes",
                self.parent,
                key.len()
            )));
        };
        let name = Closures::new(self.engine, self.staged_points).name_of(child)?;
        // A record is written and removed with the definition that states it.
        // One without the other is a commit still being applied.
        let child =
            definition(self.engine, &name, self.staged_points)?.ok_or(StorageError::Conflict)?;
        Ok(judge(&child))
    }
}
