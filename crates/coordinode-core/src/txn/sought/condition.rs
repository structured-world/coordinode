//! Properties a sought pattern asks for by what the match itself binds.

// no-std: portable_atomic_util::Arc on targets without pointer atomics
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::budget::{BudgetStop, QueryBudget};
use crate::graph::intern::FieldInterner;
use crate::graph::node::{NodeId, NodeRecord};
use crate::graph::types::Value;
use crate::schema::definition::LabelSchema;
use crate::schema::labels::LabelView;

/// A part of a path a condition goes by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoughtPart {
    /// The node at a place, as [`SoughtPath::node_at`](super::SoughtPath::node_at)
    /// has it, the first one of its name.
    Node(usize),
    /// The relationship crossed in a hop. Of a hop crossing several, a
    /// condition on them holds of each one, and one that only reads them
    /// goes by the last.
    Relationship(usize),
}

impl SoughtPart {
    /// The place, of a node.
    pub fn place(self) -> Option<usize> {
        match self {
            Self::Node(place) => Some(place),
            Self::Relationship(_) => None,
        }
    }

    /// The hop, of a relationship.
    pub fn hop(self) -> Option<usize> {
        match self {
            Self::Relationship(hop) => Some(hop),
            Self::Node(_) => None,
        }
    }
}

/// What stands at a part in one match.
#[derive(Clone, Copy)]
pub enum SoughtElement<'r> {
    /// A node.
    Node {
        /// Its id.
        id: NodeId,
        /// Its row.
        record: &'r NodeRecord,
        /// The definition of its type, of one that has any.
        definition: Option<&'r Arc<LabelSchema>>,
    },
    /// A relationship.
    Relationship(SoughtCrossed<'r>),
}

/// A relationship a match crosses.
#[derive(Clone, Copy)]
pub struct SoughtCrossed<'r> {
    /// The name of its type.
    pub edge_type: &'r str,
    /// The node it leaves.
    pub source: NodeId,
    /// The node it comes to.
    pub target: NodeId,
    /// The property only its key keeps, with the value.
    pub identity: Option<(&'r str, &'r Value)>,
    /// The properties of its record; a later one of an id stands.
    pub stored: &'r [(u32, Value)],
}

/// One match a condition is judged by.
#[derive(Clone, Copy)]
pub struct SoughtCandidate<'r> {
    /// What stands at each of [`SoughtCondition::parts`], in their order;
    /// `None` for the relationship of a hop that crossed none.
    pub elements: &'r [Option<SoughtElement<'r>>],
    /// The names of the property ids of the elements, and maybe of others.
    pub fields: &'r FieldInterner,
    /// The names of the labels the nodes carry and what their types imply.
    pub labels: &'r LabelView,
    /// Pays for the copies the judging takes.
    pub budget: Option<&'r QueryBudget>,
}

/// Whether a match holds the property asked for.
type Holds = dyn Fn(&SoughtCandidate<'_>) -> Result<bool, BudgetStop> + Send + Sync;

/// A property a match has to hold with a value made of others of its own:
/// `n` of `b` in `(a)-[:R]->(b {n: a.n})`. It is judged by the evaluator of
/// the statement that asks, so a match is told the same way as when that
/// statement reads it.
#[derive(Clone)]
pub struct SoughtCondition {
    /// The part the property is of.
    pub on: SoughtPart,
    /// The other parts the value is made of, each once.
    pub reads: Vec<SoughtPart>,
    holds: Arc<Holds>,
    holds_bytes: u64,
}

impl SoughtCondition {
    /// The condition on the part `on`, reading `reads` too, that `holds`
    /// judges; `holds` keeps `holds_bytes` of its own. A candidate it cannot
    /// evaluate holds: the statement run again on it meets that failure.
    pub fn new(
        on: SoughtPart,
        reads: Vec<SoughtPart>,
        holds_bytes: u64,
        holds: impl Fn(&SoughtCandidate<'_>) -> Result<bool, BudgetStop> + Send + Sync + 'static,
    ) -> Self {
        Self {
            on,
            reads,
            holds: Arc::new(holds),
            holds_bytes,
        }
    }

    /// Whether `candidate` holds the property.
    ///
    /// # Errors
    ///
    /// The budget does not cover the copies, or the statement has to stop.
    pub fn holds(&self, candidate: &SoughtCandidate<'_>) -> Result<bool, BudgetStop> {
        (self.holds)(candidate)
    }

    /// Everything read of the match, the part the property is of first.
    pub fn parts(&self) -> impl Iterator<Item = SoughtPart> + '_ {
        core::iter::once(self.on).chain(self.reads.iter().copied())
    }

    /// The same condition of the node at `place` sought alone; `None` when
    /// it reads anything else of the path.
    pub fn of_node_alone(self, place: usize) -> Option<Self> {
        // Each part is named once: it reads no other than the one it is on.
        (self.on == SoughtPart::Node(place) && self.reads.is_empty()).then_some(Self {
            on: SoughtPart::Node(0),
            ..self
        })
    }

    /// The bytes it holds on the heap, at most.
    pub(super) fn held_bytes(&self) -> u64 {
        (self.reads.len() * size_of::<SoughtPart>()) as u64 + self.holds_bytes
    }
}

impl core::fmt::Debug for SoughtCondition {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SoughtCondition")
            .field("on", &self.on)
            .field("reads", &self.reads)
            .finish_non_exhaustive()
    }
}

impl PartialEq for SoughtCondition {
    fn eq(&self, other: &Self) -> bool {
        self.on == other.on && self.reads == other.reads && Arc::ptr_eq(&self.holds, &other.holds)
    }
}
