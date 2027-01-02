//! The labels whose carriers a change of what types imply moves.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use super::graph::{Graph, Met, bytes};
use crate::budget::{BatchedWork, BudgetStop, QueryBudget};

/// On which side of a change of definitions an implication stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stands {
    /// Only until the change is in force.
    Before,
    /// Only once it is.
    After,
    /// On either side.
    Throughout,
}

impl Stands {
    fn is_on(self, side: Self) -> bool {
        self == side || self == Self::Throughout
    }
}

/// The labels a change moves, each once, paid for while this is held.
pub struct MovedLabels<'b> {
    met: Met,
    moved: Vec<bool>,
    _held: BatchedWork<'b>,
}

impl MovedLabels<'_> {
    /// Their names, in no order to rely on.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        let numbers = self.moved.iter().enumerate();
        numbers
            .filter(|(_, moved)| **moved)
            .filter_map(|(label, _)| self.met.name(label).map(Arc::as_ref))
    }
}

/// The labels one of the types `changed` carries through its implications,
/// followed all the way, on only one side of a change; never that type itself.
/// `implied_by` hands on what a label implies and on which side, asked once
/// for each label reached on either.
///
/// Every name is held once however many ways lead to it, and `budget` pays
/// for all of it before it is taken.
///
/// # Errors
///
/// `implied_by`'s own, or what `budget` refused.
pub fn labels_moved<'l, 'b, E: From<BudgetStop>>(
    changed: impl IntoIterator<Item = &'l str>,
    budget: &'b QueryBudget,
    implied_by: impl FnMut(
        &str,
        &mut dyn FnMut(&str, Stands) -> Result<(), BudgetStop>,
    ) -> Result<(), E>,
) -> Result<MovedLabels<'b>, E> {
    let mut work = BatchedWork::new(budget);
    let (graph, asked) = Graph::reached(changed, &mut work, implied_by)?;
    let count = graph.met.len();
    // Two flags a label, and its place on the way of either side.
    work.reserve(bytes(count, 2 + 2 * size_of::<usize>()))?;
    let mut moved = vec![false; count];
    // The sides the type at hand carries each label on, a bit for each.
    let mut sides = vec![0_u8; count];
    let mut way: Vec<usize> = Vec::with_capacity(2 * count);
    for changed in 0..asked {
        for (side, bit) in [(Stands::Before, 1), (Stands::After, 2)] {
            let mut next = way.len();
            let mut at = changed;
            loop {
                for implication in graph.of(at) {
                    work.add(1)?;
                    if implication.when.is_on(side) && sides[implication.to] & bit == 0 {
                        sides[implication.to] |= bit;
                        way.push(implication.to);
                    }
                }
                let Some(&label) = way.get(next) else {
                    break;
                };
                at = label;
                next += 1;
            }
        }
        for &label in &way {
            moved[label] |= sides[label] != 3 && label != changed;
        }
        for label in way.drain(..) {
            sides[label] = 0;
        }
    }
    budget.check()?;
    Ok(MovedLabels {
        met: graph.met,
        moved,
        _held: work,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
