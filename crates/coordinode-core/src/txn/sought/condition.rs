//! Properties a sought pattern asks for by what the match itself binds.

use alloc::string::String;
// no-std: portable_atomic_util::Arc on targets without pointer atomics
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::graph::types::Value;

/// One value of a match a condition goes by. A place is as
/// [`SoughtPath::node_at`](super::SoughtPath::node_at) has it, the first one
/// of its name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SoughtRead {
    /// The id of the node at a place, as an integer.
    NodeId {
        /// The place.
        place: usize,
    },
    /// A property of the node at a place, NULL when it holds none.
    OfNode {
        /// The place.
        place: usize,
        /// The property's name.
        name: String,
        /// The id it is stored under, when the statement knew one.
        field: Option<u32>,
    },
    /// A property of the relationship crossed, NULL when it holds none; of
    /// each one crossed where the hop crosses several.
    OfRelationship {
        /// The number of the hop.
        hop: usize,
        /// The property's name.
        name: String,
        /// The id it is stored under, when the statement knew one.
        field: Option<u32>,
    },
}

impl SoughtRead {
    /// The place read, of a node.
    pub fn place(&self) -> Option<usize> {
        match self {
            Self::NodeId { place } | Self::OfNode { place, .. } => Some(*place),
            Self::OfRelationship { .. } => None,
        }
    }

    /// The hop read, of a relationship.
    pub fn hop(&self) -> Option<usize> {
        match self {
            Self::OfRelationship { hop, .. } => Some(*hop),
            Self::NodeId { .. } | Self::OfNode { .. } => None,
        }
    }

    fn moved_to_start(self) -> Self {
        match self {
            Self::NodeId { .. } => Self::NodeId { place: 0 },
            Self::OfNode { name, field, .. } => Self::OfNode {
                place: 0,
                name,
                field,
            },
            of_relationship @ Self::OfRelationship { .. } => of_relationship,
        }
    }
}

/// The value asked for, from the values read; `None` when it has none.
type Asked = dyn Fn(&[Value]) -> Option<Value> + Send + Sync;

/// A property a match has to hold with a value made of others of its own:
/// `n` of `b` in `(a)-[:R]->(b {n: a.n})`. NULL asks for a property that is
/// not there, as it does in a match.
#[derive(Clone)]
pub struct SoughtCondition {
    /// The property that has to equal the value.
    pub property: SoughtRead,
    /// What the value is made of.
    pub reads: Vec<SoughtRead>,
    asked: Arc<Asked>,
    asked_bytes: u64,
}

impl SoughtCondition {
    /// The condition that `property` equals what `asked` makes of the values
    /// of `reads`, in their order. `asked` holds `asked_bytes` of its own.
    pub fn new(
        property: SoughtRead,
        reads: Vec<SoughtRead>,
        asked_bytes: u64,
        asked: impl Fn(&[Value]) -> Option<Value> + Send + Sync + 'static,
    ) -> Self {
        Self {
            property,
            reads,
            asked: Arc::new(asked),
            asked_bytes,
        }
    }

    /// The value asked for when `values` are read; `None` when it has none,
    /// which settles nothing.
    pub fn asked(&self, values: &[Value]) -> Option<Value> {
        (self.asked)(values)
    }

    /// Everything read of the match, the property itself first.
    pub fn read(&self) -> impl Iterator<Item = &SoughtRead> {
        core::iter::once(&self.property).chain(&self.reads)
    }

    /// The same condition of the node at `place` sought alone; `None` when
    /// it reads anything else of the path.
    pub fn of_node_alone(self, place: usize) -> Option<Self> {
        if self.read().any(|read| read.place() != Some(place)) {
            return None;
        }
        Some(Self {
            property: self.property.moved_to_start(),
            reads: self
                .reads
                .into_iter()
                .map(SoughtRead::moved_to_start)
                .collect(),
            ..self
        })
    }

    /// The bytes it holds on the heap, at most.
    pub(super) fn held_bytes(&self) -> u64 {
        let names = self.read().map(|read| match read {
            SoughtRead::NodeId { .. } => 0,
            SoughtRead::OfNode { name, .. } | SoughtRead::OfRelationship { name, .. } => name.len(),
        });
        (names.sum::<usize>() + self.reads.len() * size_of::<SoughtRead>()) as u64
            + self.asked_bytes
    }
}

impl core::fmt::Debug for SoughtCondition {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SoughtCondition")
            .field("property", &self.property)
            .field("reads", &self.reads)
            .finish_non_exhaustive()
    }
}

impl PartialEq for SoughtCondition {
    fn eq(&self, other: &Self) -> bool {
        self.property == other.property
            && self.reads == other.reads
            && Arc::ptr_eq(&self.asked, &other.asked)
    }
}
