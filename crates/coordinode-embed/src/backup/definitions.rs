//! Whether a binary dump holds the definition each of its current revisions
//! names.
//!
//! A load that met the gap while it writes would leave its nodes in the
//! target beside a record of itself no input finishes, so the dump alone is
//! asked before anything is written. What the target stores answers nothing:
//! the dump is to be whole by itself.

use coordinode_core::budget::{BudgetStop, MemoryCharge, QueryBudget};
use coordinode_core::schema::definition::{EDGE_TYPE_SCHEMA_KEY_PREFIX, LABEL_SCHEMA_KEY_PREFIX};
use coordinode_core::schema::label_id::LabelId;

/// The keys of the definitions a dump holds and of those its current
/// revisions name, in whichever order it lists them. Only keys are kept, and
/// `charge` pays for them before they are.
pub(super) struct DumpedDefinitions<'b> {
    held: Vec<Box<[u8]>>,
    named: Vec<Named>,
    charge: MemoryCharge<'b>,
    labels: DumpedLabels<'b>,
}

/// The identity a dump binds each of its label names to. Empty for an input
/// that binds none.
#[derive(Default)]
pub(super) struct DumpedLabels<'b> {
    /// Sorted by name once the dump is read.
    names: Vec<(Box<str>, LabelId)>,
    charge: Option<MemoryCharge<'b>>,
}

impl DumpedLabels<'_> {
    pub(super) fn id(&self, name: &str) -> Option<LabelId> {
        let at = self
            .names
            .binary_search_by(|(known, _)| known.as_ref().cmp(name))
            .ok()?;
        self.names.get(at).map(|(_, id)| *id)
    }
}

/// A definition a current revision names.
struct Named {
    body: Box<[u8]>,
    /// The key of the record that names it.
    by: Box<[u8]>,
}

impl<'b> DumpedDefinitions<'b> {
    pub(super) fn new(budget: &'b QueryBudget) -> Self {
        Self {
            held: Vec::new(),
            named: Vec::new(),
            charge: budget.empty_charge(),
            labels: DumpedLabels {
                names: Vec::new(),
                charge: Some(budget.empty_charge()),
            },
        }
    }

    /// The dump binds label `name` to `id`.
    pub(super) fn label(&mut self, name: &str, id: LabelId) -> Result<(), BudgetStop> {
        let DumpedLabels { names, charge } = &mut self.labels;
        let Some(charge) = charge else {
            return Ok(());
        };
        charge.grow(name.len() as u64)?;
        push_paid(names, (name.into(), id), charge)
    }

    /// The dump's record `value` at `key`: kept when it is the body of a
    /// definition. An empty one only names an edge type.
    pub(super) fn record(&mut self, key: Vec<u8>, value: &[u8]) -> Result<(), BudgetStop> {
        let of_definition = key.starts_with(EDGE_TYPE_SCHEMA_KEY_PREFIX)
            || key.starts_with(LABEL_SCHEMA_KEY_PREFIX);
        if !of_definition || value.is_empty() {
            return Ok(());
        }
        self.charge.grow(key.len() as u64)?;
        push_paid(&mut self.held, key.into_boxed_slice(), &mut self.charge)
    }

    /// The dump's record at `by` makes the definition at `body` current.
    pub(super) fn current(&mut self, by: Vec<u8>, body: Vec<u8>) -> Result<(), BudgetStop> {
        self.charge.grow((by.len() + body.len()) as u64)?;
        let named = Named {
            body: body.into_boxed_slice(),
            by: by.into_boxed_slice(),
        };
        push_paid(&mut self.named, named, &mut self.charge)
    }

    /// Once the dump is read: the labels it binds, or the key of a record
    /// naming a definition the dump does not hold.
    pub(super) fn whole(mut self) -> Result<DumpedLabels<'b>, Box<[u8]>> {
        self.held.sort_unstable();
        let held = &self.held;
        let missing = self
            .named
            .into_iter()
            .find(|named| held.binary_search(&named.body).is_err());
        if let Some(named) = missing {
            return Err(named.by);
        }
        self.labels.names.sort_unstable();
        Ok(self.labels)
    }
}

/// Append `item`, the room `items` grows by paid from `charge` first: the old
/// allocation stands until the new one is filled.
fn push_paid<T>(
    items: &mut Vec<T>,
    item: T,
    charge: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    if items.len() == items.capacity() {
        let before = items.capacity();
        // At least double, so appending stays linear.
        let added = before.max(16);
        let bytes = |slots: usize| (slots * size_of::<T>()) as u64;
        charge.grow(bytes(before + added))?;
        items.reserve_exact(added);
        charge.shrink(bytes(before));
    }
    items.push(item);
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
