//! Which published changes of what a type implies a new one may not stand
//! beside.
//!
//! Whether the nodes of a type carry a label is decided by the ways leading
//! from the type to the label. A change being certified may end either way,
//! and its parts are laid out for the labels it moves by the definitions in
//! force. Two changes with a way through each, from one type to one label,
//! would each be laid out for an outcome of the other that may not come, so
//! the later one is refused until the earlier has ended, and waits for its
//! parts to be folded. Changes sharing no such way are independent, however
//! many labels both of them read.
//!
//! The ways are followed under every outcome a candidate may have: along the
//! implications in force, those a candidate declares and those it removes.
//! Everything read is read in the transaction publishing the change, and the
//! types found implying a label, none included, are held to its commit. Of
//! two changes prepared from one view, the second to commit is refused.

use std::collections::{BTreeMap, BTreeSet};

use coordinode_core::budget::QueryBudget;
use coordinode_core::schema::definition::LabelSchema;
use coordinode_modality::index::WriteBudget;
use coordinode_modality::{
    IndexStore as _, LocalIndexStore, LocalSchemaStore, SchemaStore as _, SelectionPart, StoreError,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::Transaction;

/// What a publication makes one type imply instead of what it implies now.
#[derive(Debug, Clone, Copy)]
pub struct ImpliesChange<'c> {
    /// The type.
    pub label: &'c str,
    /// The labels it implies in force; none for a type not declared yet.
    pub before: &'c [String],
    /// The labels it is to imply.
    pub after: &'c [String],
    /// Whether the change takes effect with the commit publishing it, as the
    /// first declaration of a type does, rather than once it is certified.
    pub at_commit: bool,
}

/// The ways one certified change of a publication has a part in.
#[derive(Debug)]
struct Moved {
    label: String,
    /// The labels the changed implications lead to.
    reach: BTreeSet<String>,
    /// The types leading to `label`, itself included, and every label a way
    /// from one of them goes through.
    around: BTreeSet<String>,
}

/// What the certified changes of one publication may not overlap, found by
/// [`admit_changes_txn`]. The default overlaps nothing.
#[derive(Debug, Default)]
pub struct ChangeScope {
    moved: Vec<Moved>,
}

/// Refuse `changes`, made by one publication together, while a change of
/// another one that shares a way with any of them is still being certified.
/// `staged` answers for the labels the publication itself defines, by the
/// definition it stages for each; every other label is read in `txn`, so a
/// change of it committed meanwhile refuses the commit.
///
/// The answer is what [`super::reconcile::propose_parts_txn`] holds the
/// parts of concluded changes to.
///
/// # Errors
///
/// [`StoreError::Invariant`] naming the change in the way, a storage
/// failure, or the refusal of the transaction's budget.
pub fn admit_changes_txn<'s>(
    engine: &StorageEngine,
    txn: &mut Transaction<'_>,
    changes: &[ImpliesChange<'_>],
    staged: &dyn for<'n> Fn(&'n str) -> Option<&'s LabelSchema>,
) -> Result<ChangeScope, StoreError> {
    let write_budget = WriteBudget::of(txn);
    let budget = write_budget.get();
    let mut ways = Ways {
        store: LocalSchemaStore::new(engine),
        budget,
        changes,
        staged,
        known: BTreeMap::new(),
    };
    let mut scope = ChangeScope::default();
    for change in changes {
        let targets = ways.differing(change.before, change.after)?;
        if targets.is_empty() {
            continue;
        }
        let types = ways.types_leading_to(txn, change.label)?;
        // A change taking effect with its commit moves no stored node and
        // keeps no parts: what is above it was laid out with it in place by
        // whoever writes its nodes. Only a change that decides which types
        // lead to it is in the way.
        let around = if change.at_commit {
            types
        } else {
            ways.reached_from(txn, types)?
        };
        let reach = ways.reached_from(txn, targets)?;
        for name in &around {
            if changes.iter().any(|c| c.label == *name) {
                continue;
            }
            let undecided = &ways.known(txn, name)?.undecided;
            if undecided.is_empty() {
                continue;
            }
            // What is kept of them is paid for; the copy is as large.
            budget
                .reserve(names_held(undecided))?
                .keep_until_query_ends();
            let undecided = undecided.clone();
            let theirs = ways.reached_from(txn, undecided)?;
            let shared = if change.at_commit {
                theirs.get(change.label)
            } else {
                theirs.intersection(&reach).next()
            };
            if let Some(shared) = shared {
                // The view may stand below the end of that change, which a
                // commit in flight holds it back from. An ended change is
                // waited for by its parts; without any, the commit is held to
                // the definition read here, which is no longer the latest.
                let viewed = ways.known(txn, name)?.viewed;
                if let Some(revision) = viewed
                    && ways.store.latest_label_revision(name)? != revision
                {
                    continue;
                }
                return Err(StoreError::Invariant(format!(
                    "an earlier change of what :{name} implies is still being certified, and \
                     what :{} implies decides with it which nodes carry :{shared}; wait for it \
                     or cancel it",
                    change.label
                )));
            }
        }
        if !change.at_commit {
            ways.keep(change.label.len() as u64 + 4 * size_of::<Moved>() as u64)?;
            scope.moved.push(Moved {
                label: change.label.to_string(),
                reach,
                around,
            });
        }
    }
    Ok(scope)
}

impl ChangeScope {
    /// Refuse the publication while `part`, of a concluded change, is of one
    /// it shares a way with: until its parts are folded, views before that
    /// change still read the index through them.
    ///
    /// # Errors
    ///
    /// [`StoreError::PartsNotFolded`] for the part's label, or a storage
    /// failure.
    pub(super) fn admit_beside(
        &self,
        engine: &StorageEngine,
        txn: &mut Transaction<'_>,
        part: &SelectionPart,
    ) -> Result<(), StoreError> {
        if self.moved.is_empty() {
            return Ok(());
        }
        let write_budget = WriteBudget::of(txn);
        let mut passing = write_budget.get().empty_charge();
        let Some(name) =
            LocalSchemaStore::new(engine).label_name_txn(txn, part.label, Some(&mut passing))?
        else {
            return Err(StoreError::Invariant(format!(
                "an index keeps a part for label {}, which has no identity record",
                part.label
            )));
        };
        // The types it changed. A part outlives no record of its operation;
        // one missing leaves only the label moved to judge by.
        let changed = LocalIndexStore::new(engine)
            .load_certification(part.operation)?
            .map(|(record, _)| record.labels);
        let overlaps = self.moved.iter().any(|moved| {
            // It moved carriers of the changed type itself: which types lead
            // to that one is what it decided.
            name == moved.label
                || match &changed {
                    None => moved.reach.contains(&name),
                    Some(types) => types.iter().any(|changed| {
                        moved.reach.contains(changed)
                            || moved.reach.contains(&name) && moved.around.contains(changed)
                    }),
                }
        });
        if overlaps {
            return Err(StoreError::PartsNotFolded {
                label: part.label,
                name,
            });
        }
        Ok(())
    }
}

/// The labels in one of the two lists but not in the other. The caller has
/// paid for both lists over again.
fn differing(before: &[String], after: &[String]) -> BTreeSet<String> {
    let before: BTreeSet<&String> = before.iter().collect();
    let after: BTreeSet<&String> = after.iter().collect();
    before
        .symmetric_difference(&after)
        .copied()
        .cloned()
        .collect()
}

/// What `names` take in a set of them.
fn names_held<'n>(names: impl IntoIterator<Item = &'n String>) -> u64 {
    // Bytes of memory held: fits in u64.
    names
        .into_iter()
        .map(|name| (name.len() + ENTRY) as u64)
        .sum()
}

/// One label as the publication leaves it.
#[derive(Default)]
struct Known {
    /// What it implies under any outcome.
    implies: BTreeSet<String>,
    /// What a change of another publication, still being certified, makes it
    /// imply or no longer imply.
    undecided: BTreeSet<String>,
    /// The revision the transaction's view gave; `None` for a definition the
    /// publication stages, or none at all.
    viewed: Option<u64>,
}

/// The implications around a set of changes, each definition read once.
struct Ways<'a, 's> {
    store: LocalSchemaStore<'a>,
    budget: &'a QueryBudget,
    changes: &'a [ImpliesChange<'a>],
    staged: &'a dyn for<'n> Fn(&'n str) -> Option<&'s LabelSchema>,
    known: BTreeMap<String, Known>,
}

impl Ways<'_, '_> {
    /// Pay for `bytes` until the query ends.
    fn keep(&self, bytes: u64) -> Result<(), StoreError> {
        self.budget.reserve(bytes)?.keep_until_query_ends();
        Ok(())
    }

    /// [`differing`], paid for first.
    fn differing(
        &self,
        before: &[String],
        after: &[String],
    ) -> Result<BTreeSet<String>, StoreError> {
        self.keep(names_held(before.iter().chain(after)))?;
        Ok(differing(before, after))
    }

    fn known(&mut self, txn: &mut Transaction<'_>, name: &str) -> Result<&Known, StoreError> {
        if !self.known.contains_key(name) {
            self.budget.work(1)?;
            // The definition goes once what it implies is copied.
            let mut passing = self.budget.empty_charge();
            let stored;
            let mut viewed = None;
            let schema = match (self.staged)(name) {
                Some(schema) => Some(schema),
                None => {
                    stored = self.store.load_label_txn(txn, name, Some(&mut passing))?;
                    viewed = stored.as_ref().map(|schema| schema.schema_revision);
                    stored.as_ref()
                }
            };
            let candidate = schema
                .and_then(|s| s.candidate())
                .and_then(|c| c.implies.as_deref());
            let own = self.changes.iter().filter(|c| c.label == name);
            // Before any of it is copied: each list for what is implied, and
            // those of a candidate for what is undecided too.
            let in_force = schema.map_or(&[][..], |s| s.implies());
            let mut held = (name.len() + ENTRY) as u64
                + names_held(in_force)
                + own
                    .clone()
                    .map(|c| names_held(c.before.iter().chain(c.after)))
                    .sum::<u64>();
            if let Some(candidate) = candidate {
                held += names_held(in_force) + 2 * names_held(candidate);
            }
            self.keep(held)?;
            let mut known = Known {
                viewed,
                ..Known::default()
            };
            if let Some(schema) = schema {
                known
                    .implies
                    .extend(schema.implications().into_keys().map(str::to_string));
            }
            if let Some(candidate) = candidate {
                known.undecided = differing(in_force, candidate);
            }
            for change in own {
                known.implies.extend(change.before.iter().cloned());
                known.implies.extend(change.after.iter().cloned());
            }
            self.known.insert(name.to_string(), known);
        }
        self.known.get(name).ok_or_else(|| {
            StoreError::Invariant(format!("what :{name} implies was not kept once read"))
        })
    }

    /// `from`, and every label a way from one of them goes through.
    fn reached_from(
        &mut self,
        txn: &mut Transaction<'_>,
        from: BTreeSet<String>,
    ) -> Result<BTreeSet<String>, StoreError> {
        let budget = self.budget;
        // The queue goes with the walk; what is reached is kept.
        let mut queued = budget.reserve(names_held(&from))?;
        let mut kept = budget.empty_charge();
        let mut pending: Vec<String> = from.iter().cloned().collect();
        let mut reached = from;
        while let Some(name) = pending.pop() {
            let implies = &self.known(txn, &name)?.implies;
            budget.work(1 + implies.len() as u64)?;
            for implied in implies {
                if !reached.contains(implied) {
                    let bytes = (implied.len() + ENTRY) as u64;
                    kept.grow(bytes)?;
                    queued.grow(bytes)?;
                    reached.insert(implied.clone());
                    pending.push(implied.clone());
                }
            }
        }
        kept.keep_until_query_ends();
        Ok(reached)
    }

    /// Type `label` and every type a way leads to it from.
    ///
    /// Those another change of the publication brings are left out: that
    /// change leads to whatever this one does, and is judged itself.
    fn types_leading_to(
        &self,
        txn: &mut Transaction<'_>,
        label: &str,
    ) -> Result<BTreeSet<String>, StoreError> {
        let mut types = BTreeSet::from([label.to_string()]);
        // Nothing implies a name without an identity.
        let Some(id) = self.store.label_id_txn(txn, label)? else {
            return Ok(types);
        };
        for id in self.store.implying_types_txn(txn, id, self.budget)? {
            let mut passing = self.budget.empty_charge();
            let Some(name) = self.store.label_name_txn(txn, id, Some(&mut passing))? else {
                return Err(StoreError::Invariant(format!(
                    "a type implying :{label} is label {id}, which has no identity record"
                )));
            };
            self.keep((name.len() + ENTRY) as u64)?;
            types.insert(name);
        }
        Ok(types)
    }
}

/// What a label kept in a set or a map takes besides its name.
const ENTRY: usize = 2 * core::mem::size_of::<String>() + core::mem::size_of::<Known>();

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
