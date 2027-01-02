//! The label definitions a reader of the catalog keeps, held to its budget.

use std::collections::HashMap;
use std::sync::Arc;

use coordinode_core::budget::{MemoryCharge, QueryBudget, QueryCharge, table_bytes, table_growth};
use coordinode_core::schema::definition::LabelSchema;
use coordinode_modality::EncryptedIndexDefinition;

use super::runner::{DeclaredShape, ExecutionError};

/// The counts beside a shared definition.
pub(super) const SHARED: usize = 2 * size_of::<usize>();

/// The definitions read so far, each once, by label name. Whoever keeps it
/// keeps what pays for it.
#[derive(Default)]
pub(crate) struct ReadDefinitions(HashMap<String, Option<Arc<LabelSchema>>>);

impl ReadDefinitions {
    /// What is known of `label`: `None` when it was not read yet, the inner
    /// `None` when it has no definition.
    pub(crate) fn get(&self, label: &str) -> Option<Option<&Arc<LabelSchema>>> {
        self.0.get(label).map(Option::as_ref)
    }

    /// Whether `label` was read, a definition found or not.
    pub(crate) fn has_read(&self, label: &str) -> bool {
        self.0.contains_key(label)
    }

    /// Every one of them, by label name.
    pub(super) fn by_name(&self) -> &HashMap<String, Option<Arc<LabelSchema>>> {
        &self.0
    }

    /// Add to `known` the revision of every label read, `0` for one without a
    /// definition, `paid` paying for each before it is there.
    ///
    /// # Errors
    ///
    /// The budget's refusal.
    pub(crate) fn note_revisions(
        &self,
        known: &mut HashMap<String, u64>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), ExecutionError> {
        for (label, definition) in &self.0 {
            if !known.contains_key(label) {
                let revision = definition.as_ref().map_or(0, |d| d.schema_revision);
                read_into(known, label, paid, |_| Ok(revision))?;
            }
        }
        Ok(())
    }

    /// Keep what `load` reads of `label`, not read yet, `paid` paying for all
    /// of it. `load` charges the definition before decoding it and leaves
    /// there what the one it returns holds, as
    /// [`SchemaStore::load_label_txn`] does.
    ///
    /// # Errors
    ///
    /// What `load` returns, or the budget's refusal. Nothing is kept then, and
    /// `paid` holds what it did.
    ///
    /// [`SchemaStore::load_label_txn`]: coordinode_modality::SchemaStore::load_label_txn
    pub(crate) fn read(
        &mut self,
        label: &str,
        paid: &mut MemoryCharge<'_>,
        load: impl FnOnce(&mut MemoryCharge<'_>) -> Result<Option<LabelSchema>, ExecutionError>,
    ) -> Result<(), ExecutionError> {
        read_into(&mut self.0, label, paid, |paid| {
            paid.grow(SHARED as u64)?;
            let definition = load(paid)?.map(Arc::new);
            if definition.is_none() {
                paid.shrink(SHARED as u64);
            }
            Ok(definition)
        })?;
        Ok(())
    }

    /// Forget what was read of `label`; what it was paid for with, the table
    /// staying as it is.
    fn forget(&mut self, label: &str) -> u64 {
        let Some((name, definition)) = self.0.remove_entry(label) else {
            return 0;
        };
        let held = definition.map_or(0, |definition| SHARED as u64 + definition.held_bytes());
        name.len() as u64 + held
    }
}

/// Put into `known`, under `name`, what `load` reads. `paid` pays for the
/// table and the name, and `load` leaves there what its answer holds; after a
/// refusal it holds what it did.
fn read_into<'k, T>(
    known: &'k mut HashMap<String, T>,
    name: &str,
    paid: &mut MemoryCharge<'_>,
    load: impl FnOnce(&mut MemoryCharge<'_>) -> Result<T, ExecutionError>,
) -> Result<&'k T, ExecutionError> {
    let before = paid.bytes();
    let room = known.capacity();
    let table = table_growth::<(String, T)>(known.len(), room);
    paid.grow(table + name.len() as u64)?;
    let found = match load(paid) {
        Ok(found) => found,
        Err(refused) => {
            paid.shrink(paid.bytes() - before);
            return Err(refused);
        }
    };
    let entry = known.entry(name.to_owned()).insert_entry(found);
    if table > 0 {
        paid.shrink(table_bytes::<(String, T)>(room));
    }
    Ok(entry.into_mut())
}

/// The definitions one statement has read. The query pays for each until the
/// statement forgets it, whichever part of the query's budget was in use when
/// it was read.
#[derive(Default)]
pub struct StatementDefinitions {
    read: ReadDefinitions,
    /// How the edges of a pair are told apart, by the name of their type.
    edge_shapes: HashMap<String, DeclaredShape>,
    /// The encrypted indexes there are; `None` before the first is asked for.
    encrypted_indexes: Option<Vec<EncryptedIndexDefinition>>,
    /// `None` before the first of them.
    paid: Option<QueryCharge>,
}

impl StatementDefinitions {
    /// As [`ReadDefinitions::get`].
    pub(crate) fn get(&self, label: &str) -> Option<Option<&Arc<LabelSchema>>> {
        self.read.get(label)
    }

    /// As [`ReadDefinitions::has_read`].
    pub(crate) fn has_read(&self, label: &str) -> bool {
        self.read.has_read(label)
    }

    /// Every one of them, by label name.
    pub(crate) fn by_name(&self) -> &HashMap<String, Option<Arc<LabelSchema>>> {
        &self.read.0
    }

    /// As [`ReadDefinitions::read`], paid for by the query `budget` is of.
    ///
    /// # Errors
    ///
    /// As [`ReadDefinitions::read`].
    pub(crate) fn read(
        &mut self,
        label: &str,
        budget: &Arc<QueryBudget>,
        load: impl FnOnce(&mut MemoryCharge<'_>) -> Result<Option<LabelSchema>, ExecutionError>,
    ) -> Result<(), ExecutionError> {
        let read = &mut self.read;
        paying(&mut self.paid, budget)?.with_charge(|paid| read.read(label, paid, load))
    }

    /// Lend the definitions read, and what pays for them, to `reading`, which
    /// may read more. The charge is of the query `budget` is of.
    ///
    /// # Errors
    ///
    /// The budget's refusal, with nothing lent.
    pub(super) fn lend<R>(
        &mut self,
        budget: &Arc<QueryBudget>,
        reading: impl FnOnce(&mut ReadDefinitions, &mut MemoryCharge<'_>) -> R,
    ) -> Result<R, ExecutionError> {
        let read = &mut self.read;
        Ok(paying(&mut self.paid, budget)?.with_charge(|paid| reading(read, paid)))
    }

    /// The shape of the edges of `edge_type`; `None` when it was not read yet.
    pub(super) fn edge_shape(&self, edge_type: &str) -> Option<&DeclaredShape> {
        self.edge_shapes.get(edge_type)
    }

    /// Keep the shape `load` reads of the edges of `edge_type`, not read yet,
    /// paid for by the query `budget` is of. `load` leaves with its charge
    /// what the shape holds.
    ///
    /// # Errors
    ///
    /// What `load` returns, or the budget's refusal. Nothing is kept then.
    pub(super) fn read_edge_shape(
        &mut self,
        edge_type: &str,
        budget: &Arc<QueryBudget>,
        load: impl FnOnce(&mut MemoryCharge<'_>) -> Result<DeclaredShape, ExecutionError>,
    ) -> Result<DeclaredShape, ExecutionError> {
        let shapes = &mut self.edge_shapes;
        paying(&mut self.paid, budget)?
            .with_charge(|paid| read_into(shapes, edge_type, paid, load).cloned())
    }

    /// Whether an encrypted index is over `property` of `label`, among those
    /// `load` reads the first time, paid for by the query `budget` is of.
    ///
    /// # Errors
    ///
    /// What `load` returns, or the budget's refusal. Nothing is kept then.
    pub(super) fn has_encrypted_index(
        &mut self,
        (label, property): (&str, &str),
        budget: &Arc<QueryBudget>,
        load: impl FnOnce(
            &mut MemoryCharge<'_>,
        ) -> Result<Vec<EncryptedIndexDefinition>, ExecutionError>,
    ) -> Result<bool, ExecutionError> {
        let known = match &self.encrypted_indexes {
            Some(known) => known,
            None => {
                let read = paying(&mut self.paid, budget)?.with_charge(load)?;
                &*self.encrypted_indexes.insert(read)
            }
        };
        Ok(known
            .iter()
            .any(|index| index.label == label && index.property == property))
    }

    /// Have the query `budget` is of pay for what `learn` keeps of the labels
    /// themselves, beside the definitions, until the statement forgets all of
    /// them.
    ///
    /// # Errors
    ///
    /// The budget's refusal, or what `learn` fails with.
    pub(crate) fn pay_for_labels<E>(
        &mut self,
        budget: &Arc<QueryBudget>,
        learn: impl FnOnce(&mut MemoryCharge<'_>) -> Result<(), E>,
    ) -> Result<(), ExecutionError>
    where
        ExecutionError: From<E>,
    {
        Ok(paying(&mut self.paid, budget)?.with_charge(learn)?)
    }

    /// Stop paying for `bytes` of what [`Self::pay_for_labels`] kept.
    pub(crate) fn labels_forgotten(&mut self, bytes: u64) {
        if let Some(paid) = &mut self.paid {
            paid.shrink(bytes);
        }
    }

    /// Forget what was read of `label`, which the statement changed.
    pub(crate) fn forget(&mut self, label: &str) {
        let held = self.read.forget(label);
        if let Some(paid) = &mut self.paid {
            paid.shrink(held);
        }
    }

    /// Forget all of them, and the table with them.
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Put `definition` in without its being read or paid for.
    #[cfg(test)]
    pub(crate) fn insert(&mut self, label: String, definition: Option<Arc<LabelSchema>>) {
        self.read.0.insert(label, definition);
    }
}

/// The charge in `paid`, made on the query `budget` is of when there is none.
fn paying<'p>(
    paid: &'p mut Option<QueryCharge>,
    budget: &Arc<QueryBudget>,
) -> Result<&'p mut QueryCharge, ExecutionError> {
    Ok(match paid {
        Some(paid) => paid,
        none => none.insert(budget.hold_for_query(0)?),
    })
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
