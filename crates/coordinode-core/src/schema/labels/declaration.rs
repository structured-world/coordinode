//! Whether a label may be declared as it is, beside the labels it implies.

use alloc::string::String;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::mem::size_of;

use super::graph::{GROWTH, Met, bytes};
use super::{LabelDeclarationError, Misfit, undeclared_property};
use crate::budget::{BatchedWork, BudgetStop, QueryBudget};
use crate::schema::definition::LabelSchema;

/// Check `schema` as a declaration: what an auxiliary label may declare,
/// and for a type label that its `IMPLIES` reaches neither itself nor an
/// auxiliary label and that it declares every property an implied label
/// declares, with the same type. `schema_of` answers for the other labels,
/// `None` for one without a definition, each asked for once and let go before
/// the next is; what an answer holds is its own to pay for. A label it answers
/// with a candidate is checked under both of its interpretations: the
/// candidate may come into force after `schema` does.
///
/// Every label reached is held once however many ways lead to it, and
/// `budget` pays for all of it before it is taken.
///
/// # Errors
///
/// The outer error is `schema_of`'s own, or what `budget` refused.
pub fn check_label_declaration<S: Borrow<LabelSchema>, E: From<BudgetStop>>(
    schema: &LabelSchema,
    budget: &QueryBudget,
    mut schema_of: impl FnMut(&str) -> Result<Option<S>, E>,
) -> Result<Result<(), LabelDeclarationError>, E> {
    if schema.is_auxiliary() {
        return Ok(match declared_beside_auxiliary(schema) {
            Some(what) => Err(LabelDeclarationError::AuxiliaryDeclares {
                label: schema.name.clone(),
                what,
            }),
            None => Ok(()),
        });
    }

    let mut work = BatchedWork::new(budget);
    let mut walk = Walk::of(&schema.name);
    for implied in schema.implies() {
        walk.meet(implied, ITSELF, &mut work)?;
    }
    let mut at = 0;
    loop {
        // Breadth-first: the way back is told once every label met before it
        // has passed, so the answer names a shortest one.
        if let Some((_, last)) = walk.back.filter(|(place, _)| *place == at) {
            return Ok(Err(LabelDeclarationError::ImpliesItself {
                label: schema.name.clone(),
                path: walk.way_to(last),
            }));
        }
        let Some(label) = walk.met.name(at).cloned() else {
            break;
        };
        if let Some(implied) = schema_of(&label)? {
            let implied = implied.borrow();
            if implied.is_auxiliary() {
                return Ok(Err(LabelDeclarationError::ImpliesAuxiliary {
                    label: schema.name.clone(),
                    implied: String::from(&*label),
                }));
            }
            let next = implied.candidate();
            let missing = undeclared_property(&schema.properties, &implied.properties)
                .or_else(|| undeclared_property(&schema.properties, &next?.properties));
            if let Some(property) = missing {
                // A candidate leaves the kind and the name as they are.
                let refused = Misfit::Property(property).refusing(&schema.name, &implied.name);
                return Ok(Err(refused));
            }
            let starting = next.iter().filter_map(|next| next.implies.as_ref());
            for next in implied.implies().iter().chain(starting.flatten()) {
                walk.meet(next, at, &mut work)?;
            }
        }
        at += 1;
    }
    work.finish()?;
    Ok(Ok(()))
}

/// What the auxiliary label `schema` declares that only a type may.
fn declared_beside_auxiliary(schema: &LabelSchema) -> Option<&'static str> {
    // Explicit constraints are allowed: one declared on the label binds every
    // node carrying it.
    if !schema.properties.is_empty() {
        Some("properties")
    } else if schema.temporal {
        Some("TEMPORAL")
    } else if schema.is_table() {
        Some("a table key")
    } else if !schema.implies().is_empty() {
        Some("IMPLIES")
    } else {
        None
    }
}

/// Stands for the declared label itself as what implies another.
const ITSELF: usize = usize::MAX;

/// The labels a declaration reaches, each with the one it was first met from.
struct Walk<'s> {
    label: &'s str,
    met: Met,
    from: Vec<usize>,
    /// Where the declared label was first implied: how many labels were met
    /// before, and by which it was.
    back: Option<(usize, usize)>,
}

impl<'s> Walk<'s> {
    fn of(label: &'s str) -> Self {
        Self {
            label,
            met: Met::default(),
            from: Vec::new(),
            back: None,
        }
    }

    /// `by` implies `implied`.
    fn meet(
        &mut self,
        implied: &str,
        by: usize,
        work: &mut BatchedWork<'_>,
    ) -> Result<(), BudgetStop> {
        work.add(1)?;
        if implied == self.label {
            self.back.get_or_insert((self.met.len(), by));
        } else if self.met.number(implied, work)?.1 {
            work.reserve(bytes(GROWTH, size_of::<usize>()))?;
            self.from.push(by);
        }
        Ok(())
    }

    /// The labels on the way from the declared one to `last`, both ends of
    /// the way to the declared label itself being left out.
    fn way_to(&self, last: usize) -> Vec<String> {
        let before = |label: &usize| self.from.get(*label).copied();
        let way = core::iter::successors(Some(last), before);
        let mut way: Vec<usize> = way.take_while(|label| *label != ITSELF).collect();
        way.reverse();
        self.met.names_of(way)
    }
}
