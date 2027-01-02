//! Exact relationship cardinality: the two measures over one incident scope,
//! and the pair transitions that change them.
//!
//! A scope is the edges of one type and direction incident to one node. Its
//! applicable set E is a set of logical edge identities, each reaching one
//! neighbour: the target for an outgoing scope, the source for an incoming
//! one. `EDGE_INSTANCES` counts the identities, `DISTINCT_NEIGHBORS` the
//! neighbours they reach. Neither is derived from the other, from the number
//! of mutations or from the number of property rows: an ordinary edge with
//! no properties is an instance, and three parallel edges to one neighbour
//! are three instances and one neighbour.
//!
//! A commit goes over the identities of each ordered pair it writes and tells
//! them to a [`PairChange`], which holds how many there were and how many it
//! leaves. Every maintained count follows from those two numbers, so they
//! cannot disagree.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use serde::{Deserialize, Serialize};

use crate::graph::edge::{edge_type_key_len, push_edge_type};
use crate::graph::node::NodeId;
pub use crate::txn::invariant::{CardinalityBound, CardinalityMeasure, Direction};

/// How the instances of an edge type's pairs are told apart, as its current
/// definition resolved them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityShape {
    /// At most one edge per pair: the pair's adjacency is the instance,
    /// whether or not it carries properties.
    Single,
    /// One instance per discriminator value, each an edge-property entry
    /// under the pair's prefix.
    Discriminated,
    /// A temporal type: its instances apply over valid time, so a count of
    /// its current entries is not what a bound over it decides.
    Temporal,
}

impl IdentityShape {
    /// The shape `schema` resolved; a type without a definition is
    /// single-edge.
    pub fn of(schema: Option<&crate::schema::definition::EdgeTypeSchema>) -> Self {
        match schema {
            None => Self::Single,
            Some(s) if s.temporal => Self::Temporal,
            Some(s) if s.discriminator().is_some() => Self::Discriminated,
            Some(_) => Self::Single,
        }
    }
}

/// The key that tells the instances of one ordered pair apart: the encoded
/// discriminator for a discriminated type, empty for a single-edge type.
pub type InstanceKey = Vec<u8>;

/// One logical edge identity in an incident scope, as the scope's node sees
/// it: the neighbour the edge reaches and the key that identifies it among
/// the edges between the two.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IncidentInstance {
    /// The opposite endpoint.
    pub neighbour: NodeId,
    /// The identity within the pair.
    pub key: InstanceKey,
}

/// Both measures of one incident scope.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IncidentCount {
    /// Distinct logical edge identities.
    pub instances: u64,
    /// Distinct neighbours those identities reach.
    pub neighbours: u64,
}

impl IncidentCount {
    /// The count `measure` reads.
    pub fn of(self, measure: CardinalityMeasure) -> u64 {
        match measure {
            CardinalityMeasure::EdgeInstances => self.instances,
            CardinalityMeasure::DistinctNeighbours => self.neighbours,
        }
    }

    /// Count the applicable set E. Repeated identities, as a duplicate
    /// binding or a replayed effect produces them, count once.
    pub fn of_set(instances: impl IntoIterator<Item = IncidentInstance>) -> Self {
        let identities: BTreeSet<IncidentInstance> = instances.into_iter().collect();
        let mut neighbours = 0u64;
        let mut last: Option<NodeId> = None;
        // Sorted by neighbour first, so each neighbour's identities are
        // adjacent and a change of neighbour is a new one.
        for instance in &identities {
            if last != Some(instance.neighbour) {
                neighbours += 1;
                last = Some(instance.neighbour);
            }
        }
        Self {
            // A set held in memory cannot hold more members than a u64
            // counts.
            instances: identities.len() as u64,
            neighbours,
        }
    }
}

/// How many identities one ordered pair holds before an effect and after it.
/// A pair is adjacent while it holds at least one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PairChange {
    /// Identities held before.
    pub before: u64,
    /// Identities held after.
    pub after: u64,
}

impl PairChange {
    /// Count one identity: whether the pair held it before the effect, and
    /// whether it holds it after.
    pub fn note(&mut self, before: bool, after: bool) {
        self.before += u64::from(before);
        self.after += u64::from(after);
    }

    /// The change in `measure` the effect makes to the scope of either
    /// endpoint: a pair is counted once on each side, by the same rule.
    pub fn delta(self, measure: CardinalityMeasure) -> i64 {
        match measure {
            // Each identity is a stored key, so far fewer than an i64 counts.
            CardinalityMeasure::EdgeInstances => self.after as i64 - self.before as i64,
            CardinalityMeasure::DistinctNeighbours => {
                i64::from(self.after > 0) - i64::from(self.before > 0)
            }
        }
    }
}

/// A declared relationship cardinality constraint, as every writer and the
/// commit decision read it: what is counted, over which scope and bound,
/// under which schema generation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CardinalityDescriptor {
    /// The edge type counted.
    pub edge_type: String,
    /// Which side of the constrained node is counted.
    pub direction: Direction,
    /// What is counted.
    pub measure: CardinalityMeasure,
    /// The counts admitted.
    pub bound: CardinalityBound,
    /// The schema generation the constraint was declared under. Maintained
    /// state and claims are bound to it; a count kept under another
    /// generation is not evidence for this one.
    pub schema_generation: u64,
}

impl CardinalityDescriptor {
    /// The key prefix of every count this descriptor keeps:
    /// `card:<type>:<direction><measure><generation BE>`, the type as every
    /// key holds it.
    pub fn counter_prefix(&self) -> Vec<u8> {
        self.scoped(CARDINALITY_COUNTER_PREFIX, None)
    }

    /// The key of the count kept for the scope of `node`.
    pub fn counter_key(&self, node: NodeId) -> Vec<u8> {
        self.scoped(CARDINALITY_COUNTER_PREFIX, Some(node))
    }

    /// Write [`Self::counter_key`] of `node` over what `key` holds.
    pub fn write_counter_key(&self, node: NodeId, key: &mut Vec<u8>) {
        key.clear();
        self.push_scoped(CARDINALITY_COUNTER_PREFIX, key);
        key.extend_from_slice(&node.as_raw().to_be_bytes());
    }

    /// The key under `family` naming this descriptor, and `node` last when
    /// one is given, in an allocation of its own length.
    fn scoped(&self, family: &[u8], node: Option<NodeId>) -> Vec<u8> {
        const IDENTITY: usize = 1 + 1 + 1 + size_of::<u64>();
        let tail = if node.is_some() { size_of::<u64>() } else { 0 };
        let len = family.len() + edge_type_key_len(&self.edge_type) + IDENTITY + tail;
        let mut key = Vec::with_capacity(len);
        self.push_scoped(family, &mut key);
        if let Some(node) = node {
            key.extend_from_slice(&node.as_raw().to_be_bytes());
        }
        key
    }

    fn push_scoped(&self, family: &[u8], key: &mut Vec<u8>) {
        key.extend_from_slice(family);
        push_edge_type(key, &self.edge_type);
        key.push(b':');
        key.push(direction_byte(self.direction));
        key.push(measure_byte(self.measure));
        key.extend_from_slice(&self.schema_generation.to_be_bytes());
    }

    /// The node a key under [`Self::counter_prefix`] counts for.
    pub fn counter_node(&self, key: &[u8]) -> Option<NodeId> {
        let rest = key.strip_prefix(self.counter_prefix().as_slice())?;
        let raw: [u8; 8] = rest.try_into().ok()?;
        Some(NodeId::from_raw(u64::from_be_bytes(raw)))
    }

    /// The schema key whose presence says every count of this descriptor
    /// has been built: `schema:cardinality_covered:<type>:<direction>
    /// <measure><generation BE>`. Without it a count is not evidence, and a
    /// missing count is not zero.
    pub fn coverage_key(&self) -> Vec<u8> {
        self.scoped(CARDINALITY_COVERAGE_PREFIX, None)
    }

    /// The neighbour an instance of pair `(source, target)` reaches in the
    /// scope of `node`, if the pair is incident to `node` on this
    /// descriptor's side.
    pub fn neighbour_in_scope(
        &self,
        node: NodeId,
        source: NodeId,
        target: NodeId,
    ) -> Option<NodeId> {
        match self.direction {
            Direction::Outgoing if source == node => Some(target),
            Direction::Incoming if target == node => Some(source),
            _ => None,
        }
    }
}

/// Key prefix of every maintained count, in the counter partition.
pub const CARDINALITY_COUNTER_PREFIX: &[u8] = b"card:";

/// Key prefix of the coverage markers, in the schema partition.
pub const CARDINALITY_COVERAGE_PREFIX: &[u8] = b"schema:cardinality_covered:";

/// Key prefix of the per-type profiles, in the schema partition.
pub const CARDINALITY_PROFILE_PREFIX: &[u8] = b"schema:cardinality:";

fn direction_byte(direction: Direction) -> u8 {
    match direction {
        Direction::Outgoing => 0,
        Direction::Incoming => 1,
    }
}

fn measure_byte(measure: CardinalityMeasure) -> u8 {
    match measure {
        CardinalityMeasure::EdgeInstances => 0,
        CardinalityMeasure::DistinctNeighbours => 1,
    }
}

/// What a commit needs to keep the declared counts of one edge type: how
/// its pair instances are told apart and which counts are kept. Stored
/// beside the type's definition, under [`encode_cardinality_profile_key`],
/// only while the type declares a constraint, so a commit writing an
/// unconstrained type finds nothing in one read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardinalityProfile {
    /// Instances are told apart by a discriminator, one edge-property entry
    /// each; otherwise the pair's adjacency is its one instance.
    pub discriminated: bool,
    /// The constraints whose counts are kept.
    pub descriptors: Vec<CardinalityDescriptor>,
}

impl CardinalityProfile {
    /// Serialize to MessagePack.
    pub fn to_msgpack(&self) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        rmp_serde::to_vec(self)
    }

    /// The most bytes [`Self::from_msgpack`] allocates for `data`, told from
    /// its head: a place for each constraint, and their names, which are no
    /// longer than `data` is.
    ///
    /// # Errors
    ///
    /// `data` does not begin as a profile does, or tells of more constraints
    /// than it has bytes for.
    pub fn decode_bound(data: &[u8]) -> Result<usize, rmp_serde::decode::Error> {
        let syntax = |e: &dyn core::fmt::Display| {
            rmp_serde::decode::Error::Syntax(format!("cardinality profile: {e}"))
        };
        let mut rest = data;
        rmp::decode::read_array_len(&mut rest).map_err(|e| syntax(&e))?;
        rmp::decode::read_bool(&mut rest).map_err(|e| syntax(&e))?;
        let count = rmp::decode::read_array_len(&mut rest).map_err(|e| syntax(&e))? as usize;
        if count > rest.len() {
            return Err(syntax(&"more constraints declared than there are bytes"));
        }
        Ok(count * size_of::<CardinalityDescriptor>() + rest.len())
    }

    /// Deserialize from MessagePack.
    pub fn from_msgpack(data: &[u8]) -> Result<Self, rmp_serde::decode::Error> {
        rmp_serde::from_slice(data)
    }
}

/// The schema key holding edge type `edge_type`'s [`CardinalityProfile`]:
/// `schema:cardinality:<type>`.
pub fn encode_cardinality_profile_key(edge_type: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(CARDINALITY_PROFILE_PREFIX.len() + edge_type.len());
    key.extend_from_slice(CARDINALITY_PROFILE_PREFIX);
    key.extend_from_slice(edge_type.as_bytes());
    key
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests;
