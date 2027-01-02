//! Admission of a label declaration's kind: what it may declare, what the
//! labels it implies require of it, and the stored nodes it must leave
//! valid. Every surface that declares a label runs it before publishing.
//! What the declaration requires of the types implying the label is decided
//! by the commit, where no such type can still be on its way.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use coordinode_core::budget::{BudgetStop, MemoryCharge, push_charged};
use coordinode_core::schema::definition::{LabelKind, LabelSchema};
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::schema::labels::{Stands, check_label_declaration, labels_moved};
use coordinode_modality::index::WriteBudget;
use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::Transaction;

use super::runner::ExecutionError;

/// Admit `schema` as a declaration of its label in `txn`.
///
/// - It may declare only what its kind allows, and its `IMPLIES` reaches
///   neither itself nor an auxiliary label, with every property of an
///   implied label declared with the same type.
/// - When `created`, no stored node it types is left invalid: an auxiliary
///   label types none, and a type gains implied labels only while it types
///   none, since its stored nodes would carry them without the indexes and
///   constraints of those labels having covered them.
///
/// `staged` answers for labels the same publication declares, ahead of the
/// catalog. Each label read from the catalog is read in `txn`, so a change
/// of it committed meanwhile refuses this commit.
///
/// # Errors
///
/// `CatalogRefused` for a declaration the rules refuse, `SchemaViolation`
/// naming a stored node it would leave invalid, or a catalog read failure.
pub fn admit_label_kind<'s>(
    engine: &StorageEngine,
    txn: &mut Transaction<'_>,
    schema: &LabelSchema,
    created: bool,
    staged: &dyn for<'n> Fn(&'n str) -> Option<Cow<'s, LabelSchema>>,
) -> Result<(), ExecutionError> {
    let store = LocalSchemaStore::new(engine);
    // The other labels as this publication leaves them: the staged ones, then
    // the catalog read in `txn`. One is looked at at a time: what paid for it
    // pays for the next.
    let budget = WriteBudget::of(txn);
    let mut paid = budget.get().empty_charge();
    check_label_declaration(schema, budget.get(), |label| -> Result<_, ExecutionError> {
        if let Some(staged) = staged(label) {
            return Ok(Some(staged));
        }
        paid.shrink(paid.bytes());
        let stored = store.load_label_txn(txn, label, Some(&mut paid))?;
        Ok(stored.map(Cow::Owned))
    })?
    .map_err(|e| ExecutionError::CatalogRefused(e.to_string()))?;

    // A label without an identity yet types no stored node.
    if created
        && (schema.is_auxiliary() || !schema.implies().is_empty())
        && let Some(id) = store.label_id_txn(txn, &schema.name)?
    {
        let staged_writes = coordinode_storage::engine::transaction::WriteBuffer::new();
        if let Some(node) = coordinode_storage::engine::claims::evaluate::first_node_typed_by(
            engine,
            &[id],
            &staged_writes,
            Some(budget.get()),
        )? {
            let why = match schema.kind() {
                LabelKind::Auxiliary => "an auxiliary label cannot be a node's type".to_string(),
                LabelKind::Type => format!(
                    "a type that has stored nodes cannot gain implied labels ({})",
                    schema.implies().join(", ")
                ),
            };
            return Err(ExecutionError::SchemaViolation(format!(
                ":{} cannot be declared so: node {} has it as its type, and {why}",
                schema.name,
                node.as_raw()
            )));
        }
    }
    // Every implied label is a type a node can carry, so each has an
    // identity from the declaration on: lookup and indexes reach a node
    // through it before any node stores it.
    for implied in schema.implies() {
        store.bind_label_txn(txn, implied)?;
    }
    Ok(())
}

/// What a publication makes of one label it defines.
pub struct Defined<'s> {
    /// What the label implies in force once the publication commits.
    pub implies: &'s [String],
    /// Whether this is its first definition: before it, the label implied
    /// nothing.
    pub first: bool,
}

/// Admit what the first definition of a label, taking effect with `txn`'s
/// commit, makes it imply, over the types that implied the name before it was
/// defined: the nodes of one that would come to carry a label through it
/// have to be reconciled, which a first definition does not do. A type that
/// carries every such label already, or that has no stored node, is in no
/// one's way.
///
/// `defined` answers for the labels the same publication defines, `schema`
/// among them. The commit judges the same over the nodes stored by then; this
/// names the node beforehand.
///
/// # Errors
///
/// `SchemaViolation` naming a stored node, a catalog read failure, or the
/// refusal of the transaction's budget.
pub fn admit_first_implication<'s>(
    engine: &StorageEngine,
    txn: &mut Transaction<'_>,
    schema: &LabelSchema,
    defined: &dyn for<'n> Fn(&'n str) -> Option<Defined<'s>>,
) -> Result<(), ExecutionError> {
    if schema.implies().is_empty() {
        return Ok(());
    }
    let store = LocalSchemaStore::new(engine);
    let Some(id) = store.label_id_txn(txn, &schema.name)? else {
        return Ok(());
    };
    let write_budget = WriteBudget::of(txn);
    let budget = write_budget.get();
    let implying = store.implying_types_txn(txn, id, budget)?;
    // Only itself: no type implied the name.
    if implying.len() == 1 {
        return Ok(());
    }
    // What the labels `from` lead to once the publication commits, or before
    // it, when a label it defines first implied nothing. Each definition of
    // the catalog is read once, and only the names it implies are kept.
    let mut read: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut kept = budget.empty_charge();
    let mut reached = |txn: &mut Transaction<'_>,
                       from: &[String],
                       published: bool,
                       paid: &mut MemoryCharge<'_>|
     -> Result<BTreeSet<String>, ExecutionError> {
        let mut reached = BTreeSet::new();
        let mut pending = Vec::new();
        queue_names(from, &mut pending, paid)?;
        while let Some(name) = pending.pop() {
            budget.work(1)?;
            if reached.contains(&name) {
                continue;
            }
            match defined(&name) {
                Some(own) if own.first && !published => {}
                Some(own) => queue_names(own.implies, &mut pending, paid)?,
                None => {
                    if !read.contains_key(&name) {
                        let mut passing = budget.empty_charge();
                        let schema = store.load_label_txn(txn, &name, Some(&mut passing))?;
                        let implies = schema.as_ref().map_or(&[][..], |s| s.implies());
                        kept.grow(
                            PER_NAME
                                + name.len() as u64
                                + implies
                                    .iter()
                                    .map(|n| PER_NAME + n.len() as u64)
                                    .sum::<u64>(),
                        )?;
                        read.insert(name.clone(), implies.to_vec());
                    }
                    if let Some(implies) = read.get(&name) {
                        queue_names(implies, &mut pending, paid)?;
                    }
                }
            }
            reached.insert(name);
        }
        Ok(reached)
    };
    let mut held = budget.empty_charge();
    let brought = reached(txn, schema.implies(), true, &mut held)?;
    let mut gaining = Vec::new();
    for child in implying.into_iter().filter(|child| *child != id) {
        // What one type carries goes before the next is looked at.
        let mut passing = budget.empty_charge();
        let Some(name) = store.label_name_txn(txn, child, Some(&mut passing))? else {
            return Err(ExecutionError::Serialization(format!(
                "label {child} implies :{} and has no identity record",
                schema.name
            )));
        };
        let carried = reached(txn, &[name], false, &mut passing)?;
        if carried.contains(&schema.name) && !brought.is_subset(&carried) {
            gaining.push(child);
        }
    }
    if gaining.is_empty() {
        return Ok(());
    }
    let staged_writes = coordinode_storage::engine::transaction::WriteBuffer::new();
    match coordinode_storage::engine::claims::evaluate::first_node_typed_by(
        engine,
        &gaining,
        &staged_writes,
        Some(budget),
    )? {
        None => Ok(()),
        Some(node) => Err(ExecutionError::SchemaViolation(format!(
            ":{0} cannot be declared so: the type of stored node {1} implies :{0}, and the node \
             would come to carry what :{0} implies ({2}) unchecked; declare :{0} without IMPLIES, \
             then ALTER NODE TYPE {0} SET IMPLIES ({2})",
            schema.name,
            node.as_raw(),
            schema.implies().join(", ")
        ))),
    }
}

/// What a name takes at most in the queue of those to go through and in the
/// set it is moved to, besides its own bytes, each growing by doubling.
const PER_NAME: u64 = 8 * size_of::<String>() as u64;

/// Queue `names`, each paid for by `paid` before it is copied.
fn queue_names(
    names: &[String],
    pending: &mut Vec<String>,
    paid: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    for name in names {
        paid.grow(PER_NAME + name.len() as u64)?;
        pending.push(name.clone());
    }
    Ok(())
}

/// What a label implies before and after a change of definitions.
pub struct ImpliesAround<'s> {
    /// What it implies until the change is in force.
    pub before: &'s [String],
    /// What it implies once it is.
    pub after: &'s [String],
}

/// The labels whose carriers a change of what the types `changed` imply
/// moves, with their names, in identity order: those one of them carries
/// through its implications on only one side of the change. `staged` answers
/// for the labels the change declares, those of `changed` among them; any
/// other is read in `txn`, so a change of it committed meanwhile refuses the
/// commit.
///
/// The search is paid for by the budget of `paid`, which pays for the answer
/// too.
///
/// # Errors
///
/// `CatalogRefused` for a label moved that has no identity, a catalog read
/// failure, or what the budget refused.
pub fn moved_by_implications<'s>(
    store: &LocalSchemaStore<'_>,
    txn: &mut Transaction<'_>,
    changed: impl IntoIterator<Item = &'s str>,
    staged: &dyn for<'n> Fn(&'n str) -> Option<ImpliesAround<'s>>,
    paid: &mut MemoryCharge<'_>,
) -> Result<Vec<(LabelId, String)>, ExecutionError> {
    let budget = paid.budget();
    let mut read = budget.empty_charge();
    let moved = labels_moved(
        changed,
        budget,
        |label, implies| -> Result<(), ExecutionError> {
            if let Some(ImpliesAround { before, after }) = staged(label) {
                for implied in before {
                    implies(implied, Stands::Before)?;
                }
                for implied in after {
                    implies(implied, Stands::After)?;
                }
                return Ok(());
            }
            // Let go before the next is read: what paid for it pays for that.
            read.shrink(read.bytes());
            if let Some(schema) = store.load_label_txn(txn, label, Some(&mut read))? {
                for implied in schema.implies() {
                    implies(implied, Stands::Throughout)?;
                }
            }
            Ok(())
        },
    )?;
    let mut named = Vec::new();
    for name in moved.names() {
        budget.work(1)?;
        let id = store.label_id_txn(txn, name)?.ok_or_else(|| {
            ExecutionError::CatalogRefused(format!(":{name} is implied but has no identity"))
        })?;
        paid.grow(name.len() as u64)?;
        push_charged(&mut named, (id, name.to_string()), paid)?;
    }
    named.sort_unstable_by_key(|(id, _)| *id);
    Ok(named)
}
