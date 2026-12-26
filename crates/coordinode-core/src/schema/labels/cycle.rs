//! Whether definitions published together with others close a cycle of
//! `IMPLIES` under some outcome of the candidates still being proved.
//!
//! A way through the implications rests on what became of the operations whose
//! candidates start or end them. Telling every combination of outcomes apart
//! would multiply the labels by the combinations, so the labels are met once
//! each, only those a way leads back from are searched, and of the operations
//! only the ones that can contradict themselves on such a way are told apart.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use super::LabelDeclarationError;
use crate::budget::{BatchedWork, BudgetStop, QueryBudget};
use crate::index::identity::GenerationId;
use crate::schema::definition::ImplicationOutcomes;

/// Whether an operation's candidates came into force.
type Outcome = (GenerationId, bool);
/// The outcomes a way rests on, in the operations' order.
type Outcomes = SmallVec<[Outcome; 2]>;

/// What an item takes in a container that grows by doubling, in sizes of the
/// item: the old half is held while it moves, and a hash table is never more
/// than 7/8 full.
const GROWTH: usize = 4;

/// How one of `labels` comes to imply itself under some outcome of the
/// candidates on the way, as the error refusing its definition; `None` when
/// none does under any. Candidates of one operation come into force together,
/// so an implication one of them ends is never beside one another of them
/// starts; those of different operations are independent. `implied_by` tells
/// what `labels` and each label they reach imply, asked once for each, `None`
/// for one without a definition. An answer is let go before the next is asked
/// for, and `implied_by` after the last; what an answer holds is its own to
/// pay for.
///
/// The search grows with the labels and implications reached, and with the
/// combinations of outcomes only of operations that both start and end
/// implications of different labels among those a way leads back from.
/// `budget` pays for its memory before it is taken.
///
/// # Errors
///
/// `implied_by`'s own, or what `budget` refused.
pub fn implication_cycle<'l, E: From<BudgetStop>>(
    labels: impl IntoIterator<Item = &'l str>,
    budget: &QueryBudget,
    implied_by: impl FnMut(&str) -> Result<Option<ImplicationOutcomes>, E>,
) -> Result<Option<LabelDeclarationError>, E> {
    let mut work = BatchedWork::new(budget);
    let (graph, asked) = Graph::reached(labels, &mut work, implied_by)?;
    let component = graph.components(&mut work)?;
    let contradictory = graph.contradictory(&component, &mut work)?;
    for label in 0..asked {
        let way = graph.way_back(label, &component, &contradictory, &mut work)?;
        if let Some(path) = way {
            return Ok(Some(LabelDeclarationError::ImpliesItself {
                label: graph.names[label].clone(),
                path,
            }));
        }
    }
    work.finish()?;
    Ok(None)
}

/// One label's implication of another, with the outcome it takes, if any.
#[derive(Clone, Copy)]
struct Implication {
    to: usize,
    when: Option<Outcome>,
}

/// The labels reached, by number, and what each implies.
struct Graph {
    names: Vec<String>,
    /// Where each label's implications begin, and where the last one's end.
    starts: Vec<usize>,
    implications: Vec<Implication>,
}

/// The labels that start, or that end, implications with one operation.
#[derive(Clone, Copy)]
enum Labels {
    None,
    One(usize),
    Several,
}

impl Labels {
    fn add(&mut self, label: usize) {
        *self = match *self {
            Self::None => Self::One(label),
            Self::One(known) if known == label => Self::One(label),
            Self::One(_) | Self::Several => Self::Several,
        };
    }
}

/// A label on a way, the step before it, and what the way rests on.
struct Step {
    at: usize,
    from: usize,
    outcomes: Outcomes,
}

fn bytes(count: usize, size: usize) -> u64 {
    // Sizes of what is held in memory already: far below the type's end.
    (count * size) as u64
}

/// Take the component of `root`, the first of it met, off `open`: the labels
/// met since that are in no component yet, and `root` itself.
fn close_component(root: usize, open: &mut Vec<usize>, component: &mut [usize]) {
    while let Some(member) = open.pop() {
        component[member] = root;
        if member == root {
            break;
        }
    }
}

impl Graph {
    /// The graph `labels` reach, and how many of them there are: they are
    /// its first.
    fn reached<'l, E: From<BudgetStop>>(
        labels: impl IntoIterator<Item = &'l str>,
        work: &mut BatchedWork<'_>,
        mut implied_by: impl FnMut(&str) -> Result<Option<ImplicationOutcomes>, E>,
    ) -> Result<(Self, usize), E> {
        let mut numbers: FxHashMap<String, usize> = FxHashMap::default();
        let mut graph = Self {
            names: Vec::new(),
            starts: vec![0],
            implications: Vec::new(),
        };
        for label in labels {
            graph.number(label, &mut numbers, work)?;
        }
        let asked = graph.names.len();
        // Each label met is read once, in the order it was met.
        while let Some(label) = graph.names.get(graph.starts.len() - 1) {
            let implications = implied_by(label)?;
            for (implied, when) in implications
                .iter()
                .flat_map(ImplicationOutcomes::by_outcome)
            {
                work.add(1)?;
                let to = graph.number(implied, &mut numbers, work)?;
                work.reserve(bytes(GROWTH, size_of::<Implication>()))?;
                graph.implications.push(Implication { to, when });
            }
            graph.starts.push(graph.implications.len());
        }
        Ok((graph, asked))
    }

    /// The number of `label`, given now if it is met for the first time.
    fn number(
        &mut self,
        label: &str,
        numbers: &mut FxHashMap<String, usize>,
        work: &mut BatchedWork<'_>,
    ) -> Result<usize, BudgetStop> {
        if let Some(&known) = numbers.get(label) {
            return Ok(known);
        }
        let kept = GROWTH * (2 * size_of::<String>() + 2 * size_of::<usize>());
        work.reserve(bytes(1, kept + 2 * label.len()))?;
        let number = self.names.len();
        self.names.push(label.into());
        numbers.insert(label.into(), number);
        Ok(number)
    }

    fn of(&self, label: usize) -> &[Implication] {
        &self.implications[self.starts[label]..self.starts[label + 1]]
    }

    /// The component of each label: two labels share one when a way leads
    /// from each to the other, whatever it rests on.
    fn components(&self, work: &mut BatchedWork<'_>) -> Result<Vec<usize>, BudgetStop> {
        const NONE: usize = usize::MAX;
        let count = self.names.len();
        work.reserve(bytes(count, 6 * size_of::<usize>()))?;
        // When each label was met, from 1, and the earliest it leads back to.
        let mut met = vec![0; count];
        let mut earliest = vec![0; count];
        let mut component = vec![NONE; count];
        let mut open = Vec::with_capacity(count);
        // The way to the label looked at, with the next implication of each.
        let mut way: Vec<(usize, usize)> = Vec::with_capacity(count);
        let mut last = 0;
        for first in 0..count {
            if met[first] == 0 {
                way.push((first, self.starts[first]));
            }
            while let Some((label, next)) = way.last_mut() {
                let label = *label;
                if met[label] == 0 {
                    last += 1;
                    met[label] = last;
                    earliest[label] = last;
                    open.push(label);
                }
                if *next < self.starts[label + 1] {
                    work.add(1)?;
                    let to = self.implications[*next].to;
                    *next += 1;
                    if met[to] == 0 {
                        way.push((to, self.starts[to]));
                    } else if component[to] == NONE {
                        earliest[label] = earliest[label].min(met[to]);
                    }
                    continue;
                }
                way.pop();
                if let Some(&(before, _)) = way.last() {
                    earliest[before] = earliest[before].min(earliest[label]);
                }
                if earliest[label] == met[label] {
                    close_component(label, &mut open, &mut component);
                }
            }
        }
        Ok(component)
    }

    /// The operations, by component, that a way within it could meet both
    /// done and not done: they start an implication of one label there and
    /// end one of another. A way never needs a label twice, so an operation
    /// changing one label alone contradicts nothing.
    fn contradictory(
        &self,
        component: &[usize],
        work: &mut BatchedWork<'_>,
    ) -> Result<FxHashSet<(usize, GenerationId)>, BudgetStop> {
        let mut changed: FxHashMap<(usize, GenerationId), [Labels; 2]> = FxHashMap::default();
        for label in 0..self.names.len() {
            for implication in self.of(label) {
                work.add(1)?;
                let within = component[label];
                let Some((operation, done)) = implication.when else {
                    continue;
                };
                if component[implication.to] != within {
                    continue;
                }
                let key = (within, operation);
                if !changed.contains_key(&key) {
                    // Counted for the set made of them too.
                    work.reserve(bytes(
                        2 * GROWTH,
                        size_of::<((usize, GenerationId), [Labels; 2])>(),
                    ))?;
                }
                changed.entry(key).or_insert([Labels::None; 2])[usize::from(done)].add(label);
            }
        }
        Ok(changed
            .into_iter()
            .filter(|(_, labels)| match labels {
                [Labels::None, _] | [_, Labels::None] => false,
                [Labels::One(ends), Labels::One(starts)] => ends != starts,
                _ => true,
            })
            .map(|(key, _)| key)
            .collect())
    }

    /// The labels between `label` and itself on a shortest way back to it.
    fn way_back(
        &self,
        label: usize,
        component: &[usize],
        contradictory: &FxHashSet<(usize, GenerationId)>,
        work: &mut BatchedWork<'_>,
    ) -> Result<Option<Vec<String>>, BudgetStop> {
        let within = component[label];
        let mut held = work.budget().empty_charge();
        let mut seen: FxHashSet<(usize, Outcomes)> = FxHashSet::default();
        let mut steps = vec![Step {
            at: label,
            from: 0,
            outcomes: Outcomes::new(),
        }];
        let mut now = 0;
        while now < steps.len() {
            for implication in self.of(steps[now].at) {
                work.add(1)?;
                if component[implication.to] != within {
                    continue;
                }
                let told = implication
                    .when
                    .filter(|(operation, _)| contradictory.contains(&(within, *operation)));
                let mut outcomes = steps[now].outcomes.clone();
                if let Some((operation, done)) = told {
                    match outcomes.binary_search_by_key(&operation, |(known, _)| *known) {
                        Ok(known) if outcomes[known].1 != done => continue,
                        Ok(_) => {}
                        Err(place) => outcomes.insert(place, (operation, done)),
                    }
                }
                if implication.to == label {
                    let mut path = Vec::new();
                    let mut step = now;
                    while step != 0 {
                        path.push(self.names[steps[step].at].clone());
                        step = steps[step].from;
                    }
                    path.reverse();
                    return Ok(Some(path));
                }
                // Reached resting on nothing, it leads wherever it does
                // resting on something.
                let next = (implication.to, outcomes);
                if seen.contains(&next) || seen.contains(&(next.0, Outcomes::new())) {
                    continue;
                }
                let kept = size_of::<Step>() + size_of::<(usize, Outcomes)>();
                held.grow(bytes(GROWTH, kept + next.1.len() * size_of::<Outcome>()))?;
                steps.push(Step {
                    at: next.0,
                    from: now,
                    outcomes: next.1.clone(),
                });
                seen.insert(next);
            }
            now += 1;
        }
        Ok(None)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
