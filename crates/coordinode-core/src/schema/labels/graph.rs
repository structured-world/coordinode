//! Labels and the implications between them, as a search over definitions
//! gathers them: each name is held once, each definition read once, and all
//! of it is paid for before it is taken.

use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use rustc_hash::FxHashMap;

use crate::budget::{BatchedWork, BudgetStop};

/// What an item takes in a container that grows by doubling, in sizes of the
/// item: the old half is held while it moves, and a hash table is never more
/// than 7/8 full.
pub(super) const GROWTH: usize = 4;

pub(super) fn bytes(count: usize, size: usize) -> u64 {
    // Sizes of what is held in memory already: far below the type's end.
    (count * size) as u64
}

/// The labels met, numbered in the order they were.
#[derive(Default)]
pub(super) struct Met {
    names: Vec<Arc<str>>,
    numbers: FxHashMap<Arc<str>, usize>,
}

impl Met {
    pub(super) fn len(&self) -> usize {
        self.names.len()
    }

    /// The name of label `number`; `None` when so many were not met yet.
    pub(super) fn name(&self, number: usize) -> Option<&Arc<str>> {
        self.names.get(number)
    }

    /// The names of the labels numbered `numbers`, in that order.
    pub(super) fn names_of(
        &self,
        numbers: impl IntoIterator<Item = usize>,
    ) -> Vec<alloc::string::String> {
        numbers
            .into_iter()
            .map(|number| self.names[number].to_string())
            .collect()
    }

    /// The number of `label`, and whether it was given now, the label being
    /// met for the first time.
    pub(super) fn number(
        &mut self,
        label: &str,
        work: &mut BatchedWork<'_>,
    ) -> Result<(usize, bool), BudgetStop> {
        if let Some(&known) = self.numbers.get(label) {
            return Ok((known, false));
        }
        // The name is one allocation with its two counts, padded to them.
        let name = (label.len() + 2 * size_of::<usize>()).next_multiple_of(size_of::<usize>());
        let places = size_of::<Arc<str>>() + size_of::<(Arc<str>, usize)>();
        work.reserve(bytes(1, name + GROWTH * places))?;
        let number = self.names.len();
        let label: Arc<str> = label.into();
        self.names.push(Arc::clone(&label));
        self.numbers.insert(label, number);
        Ok((number, true))
    }
}

/// One label's implication of another, with what it rests on.
#[derive(Clone, Copy)]
pub(super) struct Implication<W> {
    pub(super) to: usize,
    pub(super) when: W,
}

/// The labels reached, by number, and what each implies.
pub(super) struct Graph<W> {
    pub(super) met: Met,
    /// Where each label's implications begin, and where the last one's end.
    pub(super) starts: Vec<usize>,
    pub(super) implications: Vec<Implication<W>>,
}

impl<W> Graph<W> {
    /// The graph `labels` reach, and how many of them there are: they are
    /// its first. `read` hands on what a label implies, asked once for each
    /// in the order they are met.
    pub(super) fn reached<'l, E: From<BudgetStop>>(
        labels: impl IntoIterator<Item = &'l str>,
        work: &mut BatchedWork<'_>,
        mut read: impl FnMut(&str, &mut dyn FnMut(&str, W) -> Result<(), BudgetStop>) -> Result<(), E>,
    ) -> Result<(Self, usize), E> {
        let mut graph = Self {
            met: Met::default(),
            starts: vec![0],
            implications: Vec::new(),
        };
        for label in labels {
            graph.number(label, work)?;
        }
        let asked = graph.met.len();
        while let Some(label) = graph.met.name(graph.starts.len() - 1).cloned() {
            read(&label, &mut |implied, when| {
                work.add(1)?;
                let to = graph.number(implied, work)?;
                work.reserve(bytes(GROWTH, size_of::<Implication<W>>()))?;
                graph.implications.push(Implication { to, when });
                Ok(())
            })?;
            graph.starts.push(graph.implications.len());
        }
        Ok((graph, asked))
    }

    fn number(&mut self, label: &str, work: &mut BatchedWork<'_>) -> Result<usize, BudgetStop> {
        let (number, new) = self.met.number(label, work)?;
        if new {
            // Where its implications begin.
            work.reserve(bytes(GROWTH, size_of::<usize>()))?;
        }
        Ok(number)
    }

    pub(super) fn of(&self, label: usize) -> &[Implication<W>] {
        &self.implications[self.starts[label]..self.starts[label + 1]]
    }
}
