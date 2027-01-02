//! The match a find-or-create looked for and did not find.
//!
//! A statement that creates a node or a relationship because none matched its
//! pattern rests on that absence, and nothing it writes tells: what it
//! creates has an identity of its own, so another match of the same pattern
//! overlaps no key of it. What was sought is kept here and decided at the
//! commit against what was published since the statement's view.

use alloc::string::String;
use alloc::vec::Vec;

use crate::budget::{Meter, Unmetered};
use crate::graph::node::NodeId;
use crate::graph::types::Value;
use crate::index::identity::GenerationId;

mod condition;
mod key;
mod lookup;

pub use condition::{SoughtCandidate, SoughtCondition, SoughtCrossed, SoughtElement, SoughtPart};
use key::{LEN_BYTES, append_bytes, append_len, append_value};

/// One property a sought node or relationship had to hold.
#[derive(Debug, Clone, PartialEq)]
pub struct SoughtProperty {
    /// The property's name.
    pub name: String,
    /// The id it is stored under, when the statement knew one: a node can
    /// also keep it by name.
    pub field: Option<u32>,
    /// The value it had to equal.
    pub value: Value,
}

impl SoughtProperty {
    /// Whether no stored value equals the one asked for: it is NULL or NaN.
    pub fn equals_nothing(&self) -> bool {
        match &self.value {
            Value::Null => true,
            Value::Float(f) => f.is_nan(),
            _ => false,
        }
    }

    fn held_bytes(&self) -> u64 {
        (size_of::<Self>() + self.name.len()) as u64 + self.value.held_bytes()
    }
}

/// The index entries a sought node would be found by: every node holding the
/// value of one property has an entry under it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoughtEntries {
    /// The shard whose nodes the index covers.
    pub shard_id: u16,
    /// The generations the statement read the index's entries in.
    pub generations: Vec<GenerationId>,
    /// The encoded value.
    pub tuple: Vec<u8>,
    /// The storage key of the index's definition: while nothing wrote it, no
    /// entry of these generations was taken away but with its node.
    pub definition: Vec<u8>,
}

/// A node pattern: every label carried and every property equal.
#[derive(Debug, Clone, PartialEq)]
pub struct SoughtNode {
    /// The node itself, when the statement had it in hand.
    itself: Option<NodeId>,
    labels: Vec<String>,
    properties: Vec<SoughtProperty>,
    /// The names of the properties asked for by a [`SoughtCondition`], which
    /// the key of the pattern is made with.
    dependent: Vec<String>,
    /// The earlier place of the path this is the same node as.
    same_as: Option<usize>,
    /// The key the properties' values are looked up by, in their order.
    lookup_key: u64,
    entries: Option<SoughtEntries>,
    /// The instant computed properties are evaluated at, in microseconds
    /// since the Unix epoch.
    evaluated_at: i64,
}

impl SoughtNode {
    /// The pattern of `labels` and `properties`, in whatever order they were
    /// written. `None` when no node can match it: nothing equals NULL or NaN.
    pub fn new(mut labels: Vec<String>, mut properties: Vec<SoughtProperty>) -> Option<Self> {
        if properties.iter().any(SoughtProperty::equals_nothing) {
            return None;
        }
        labels.sort_unstable();
        labels.dedup();
        properties.sort_unstable_by(|a, b| {
            let hash = |of: &SoughtProperty| {
                let Ok(hash) = lookup::hash_of(&of.value, &mut Unmetered);
                hash
            };
            let by_value = || hash(a).cmp(&hash(b));
            a.name.cmp(&b.name).then_with(by_value)
        });
        let lookup_key = properties.iter().fold(Self::NO_VALUES_KEY, |key, p| {
            Self::extended_lookup_key(key, &p.value)
        });
        Some(Self {
            itself: None,
            labels,
            properties,
            dependent: Vec::new(),
            same_as: None,
            lookup_key,
            entries: None,
            evaluated_at: 0,
        })
    }

    /// The same pattern, for the very node `node`: the statement had it in
    /// hand, and asks these labels and properties of it.
    #[must_use]
    pub fn being(mut self, node: NodeId) -> Self {
        self.itself = Some(node);
        self
    }

    /// The one node `node`, whatever it carries and holds: the statement had
    /// it in hand.
    pub fn in_hand(node: NodeId) -> Self {
        Self {
            itself: Some(node),
            labels: Vec::new(),
            properties: Vec::new(),
            dependent: Vec::new(),
            same_as: None,
            lookup_key: Self::NO_VALUES_KEY,
            entries: None,
            evaluated_at: 0,
        }
    }

    /// The one node this is, when the statement had it in hand.
    pub fn itself(&self) -> Option<NodeId> {
        self.itself
    }

    /// Whether it asks for no label and no property: what a node carries and
    /// holds tells nothing of whether it is one of the pattern.
    pub fn asks_nothing(&self) -> bool {
        self.labels.is_empty() && self.properties.is_empty()
    }

    /// The same pattern, found by the `entries` of an index.
    #[must_use]
    pub fn found_by(mut self, entries: SoughtEntries) -> Self {
        self.entries = Some(entries);
        self
    }

    /// The same pattern with computed properties taking the value they have
    /// at `instant`, in microseconds since the Unix epoch: the one the
    /// statement evaluates them at.
    #[must_use]
    pub fn evaluated_at(mut self, instant: i64) -> Self {
        self.evaluated_at = instant;
        self
    }

    /// The instant computed properties are evaluated at.
    pub fn evaluation_instant(&self) -> i64 {
        self.evaluated_at
    }

    /// The same pattern asking for the properties `names` too, by a
    /// [`SoughtCondition`] each: the pattern is another one than without
    /// them.
    #[must_use]
    pub fn depending_on_match(mut self, mut names: Vec<String>) -> Self {
        names.sort_unstable();
        self.dependent = names;
        self
    }

    /// The same pattern at a later place of a path, for the very node at
    /// `place` ([`SoughtPath::node_at`]), the first the path names it at.
    #[must_use]
    pub fn same_as(mut self, place: usize) -> Self {
        self.same_as = Some(place);
        self
    }

    /// The earlier place of the path whose very node this is.
    pub fn earlier_place(&self) -> Option<usize> {
        self.same_as
    }

    /// The labels, sorted, each once.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// The properties, by name.
    pub fn properties(&self) -> &[SoughtProperty] {
        &self.properties
    }

    /// The index entries it is found by, when an index answered.
    pub fn entries(&self) -> Option<&SoughtEntries> {
        self.entries.as_ref()
    }

    /// The key of the values sought, for a node's own to be looked up by
    /// ([`Self::extended_lookup_key`]).
    pub fn lookup_key(&self) -> u64 {
        self.lookup_key
    }

    /// The key of no value at all.
    pub const NO_VALUES_KEY: u64 = 0;

    /// The key the values of `key` and then `value` are looked up by: equal
    /// values have one, in whatever form they are held. The converse does not
    /// hold, so a key tells where to look and the values decide. Nothing of
    /// `value` is copied for it.
    #[must_use]
    pub fn extended_lookup_key(key: u64, value: &Value) -> u64 {
        let Ok(key) = Self::extended_lookup_key_metered(key, value, &mut Unmetered);
        key
    }

    /// [`Self::extended_lookup_key`] for a query: each value inside a
    /// document, a list or a map is a unit of work of `meter`, and any other
    /// `value` counts for nothing.
    ///
    /// # Errors
    ///
    /// What `meter` stopped with.
    pub fn extended_lookup_key_metered<M: Meter>(
        key: u64,
        value: &Value,
        meter: &mut M,
    ) -> Result<u64, M::Stop> {
        Ok(lookup::joined(key, lookup::hash_of(value, meter)?))
    }

    /// The bytes it holds on the heap, at most.
    pub fn held_bytes(&self) -> u64 {
        let entries = self.entries.iter().map(|e| {
            e.tuple.len() + e.definition.len() + e.generations.len() * size_of::<GenerationId>()
        });
        let own = names_bytes(&self.labels) + names_bytes(&self.dependent);
        let properties: u64 = self.properties.iter().map(SoughtProperty::held_bytes).sum();
        (own + entries.sum::<usize>()) as u64 + properties
    }

    /// The length of what [`Self::append_claim_key`] appends, at most.
    fn claim_key_bytes(&self) -> u64 {
        5 * LEN_BYTES as u64
            + 1
            + named_bytes(&self.labels)
            + named_bytes(&self.dependent)
            + properties_key_bytes(&self.properties)
    }

    /// Append the bytes naming the pattern: the same for two patterns of the
    /// same labels, property names and equal values, whatever order either
    /// was written in, and for no others. `first_at` is the first place, in
    /// the order the path is read, naming the same node. `unordered` gives
    /// the lists of a property its definition declares unordered.
    fn append_claim_key<'d>(
        &self,
        first_at: usize,
        unordered: &impl Fn(&[String], &str) -> Vec<&'d [String]>,
        out: &mut Vec<u8>,
    ) {
        out.push(u8::from(self.itself.is_some()));
        out.extend_from_slice(&self.itself.map_or(0, NodeId::as_raw).to_be_bytes());
        append_len(first_at, out);
        append_names(&self.labels, out);
        append_names(&self.dependent, out);
        append_properties(&self.properties, |name| unordered(&self.labels, name), out);
    }
}

/// Which way a relationship is crossed from one node of a path to the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Crossing {
    /// From its source to its target.
    Along,
    /// From its target to its source.
    Against,
    /// Either way.
    Either,
}

/// What a sought relationship had to be: of one of the types, crossed one
/// way, and holding the properties.
#[derive(Debug, Clone, PartialEq)]
pub struct SoughtRelationship {
    /// Its type is one of these, or any when there is none.
    pub types: Vec<String>,
    /// Which way it is crossed.
    pub crossing: Crossing,
    /// The properties it has to hold.
    pub properties: Vec<SoughtProperty>,
    /// The names of the properties asked for by a [`SoughtCondition`], or by
    /// a value there is no telling.
    pub dependent: Vec<String>,
}

impl SoughtRelationship {
    /// The relationship of `types` crossed `crossing` with every one of
    /// `properties`; `dependent` as [`Self::dependent`]. `None` when none can
    /// match it: nothing equals NULL or NaN.
    pub fn new(
        mut types: Vec<String>,
        crossing: Crossing,
        mut properties: Vec<SoughtProperty>,
        mut dependent: Vec<String>,
    ) -> Option<Self> {
        if properties.iter().any(SoughtProperty::equals_nothing) {
            return None;
        }
        types.sort_unstable();
        types.dedup();
        properties.sort_by(|a, b| a.name.cmp(&b.name));
        dependent.sort_unstable();
        Some(Self {
            types,
            crossing,
            properties,
            dependent,
        })
    }

    /// Whether one of `edge_type` can be the relationship sought.
    pub fn is_of(&self, edge_type: &str) -> bool {
        self.types.is_empty() || self.types.iter().any(|t| t == edge_type)
    }

    fn held_bytes(&self) -> u64 {
        let properties: u64 = self.properties.iter().map(SoughtProperty::held_bytes).sum();
        (names_bytes(&self.types) + names_bytes(&self.dependent)) as u64 + properties
    }

    fn claim_key_bytes(&self) -> u64 {
        3 * LEN_BYTES as u64
            + 1
            + named_bytes(&self.types)
            + named_bytes(&self.dependent)
            + properties_key_bytes(&self.properties)
    }

    /// Append the bytes naming it as it is crossed when the path is read
    /// from its start, or `backwards`.
    fn append_claim_key(&self, backwards: bool, out: &mut Vec<u8>) {
        append_names(&self.types, out);
        out.push(match (self.crossing, backwards) {
            (Crossing::Along, false) | (Crossing::Against, true) => 0,
            (Crossing::Against, false) | (Crossing::Along, true) => 1,
            (Crossing::Either, _) => 2,
        });
        append_names(&self.dependent, out);
        append_properties(&self.properties, |_| Vec::new(), out);
    }
}

/// One step of a sought path: relationships crossed one after another, and
/// the node they end at.
#[derive(Debug, Clone, PartialEq)]
pub struct SoughtHop {
    /// What every relationship crossed has to be.
    pub relationship: SoughtRelationship,
    /// How many are crossed, at least and at most.
    pub length: core::ops::RangeInclusive<u32>,
    /// The node at the end.
    pub end: SoughtNode,
}

/// A path pattern: a node and the hops from it.
#[derive(Debug, Clone, PartialEq)]
pub struct SoughtPath {
    /// The shard its nodes are in.
    pub shard_id: u16,
    /// The node it starts at.
    pub start: SoughtNode,
    /// Its hops, in order; none for a node alone that a condition is on.
    pub hops: Vec<SoughtHop>,
    /// What its nodes and relationships have to hold by each other.
    pub conditions: Vec<SoughtCondition>,
}

impl SoughtPath {
    /// The node pattern at `place`: the start is at 0, the end of hop `h` at
    /// `h + 1`.
    pub fn node_at(&self, place: usize) -> Option<&SoughtNode> {
        match place.checked_sub(1) {
            None => Some(&self.start),
            Some(hop) => self.hops.get(hop).map(|hop| &hop.end),
        }
    }

    /// The first place the path names the node at `place` at.
    pub fn first_named(&self, place: usize) -> usize {
        self.node_at(place)
            .and_then(|node| node.same_as)
            .unwrap_or(place)
    }

    /// Append the bytes naming the path, read from its start or
    /// `backwards`.
    fn append_claim_key<'d>(
        &self,
        backwards: bool,
        unordered: &impl Fn(&[String], &str) -> Vec<&'d [String]>,
        out: &mut Vec<u8>,
    ) {
        let last = self.hops.len();
        let turned = |at: usize| if backwards { last - at } else { at };
        let append_node = |at: usize, out: &mut Vec<u8>| {
            let place = turned(at);
            let first_at = (0..at)
                .find(|&earlier| self.first_named(turned(earlier)) == self.first_named(place))
                .unwrap_or(at);
            if let Some(node) = self.node_at(place) {
                node.append_claim_key(first_at, unordered, out);
            }
        };
        append_node(0, out);
        for at in 0..last {
            let hop = if backwards { last - 1 - at } else { at };
            let hop = &self.hops[hop];
            hop.relationship.append_claim_key(backwards, out);
            out.extend_from_slice(&hop.length.start().to_be_bytes());
            out.extend_from_slice(&hop.length.end().to_be_bytes());
            append_node(at + 1, out);
        }
    }
}

/// A pattern a statement found no match of, and creates one for.
#[derive(Debug, Clone, PartialEq)]
pub enum SoughtMatch {
    /// A node.
    Node(SoughtNode),
    /// A path, its nodes found with it or in hand.
    Path(SoughtPath),
}

impl SoughtMatch {
    /// The bytes it holds on the heap, at most.
    pub fn held_bytes(&self) -> u64 {
        match self {
            Self::Node(node) => node.held_bytes(),
            Self::Path(path) => {
                let hops = path.hops.iter().map(|hop| {
                    size_of::<SoughtHop>() as u64
                        + hop.relationship.held_bytes()
                        + hop.end.held_bytes()
                });
                let conditions = path
                    .conditions
                    .iter()
                    .map(|condition| size_of::<SoughtCondition>() as u64 + condition.held_bytes());
                path.start.held_bytes() + hops.sum::<u64>() + conditions.sum::<u64>()
            }
        }
    }

    /// The length of [`Self::claim_key`], at most.
    pub fn claim_key_bytes(&self) -> u64 {
        // The kind, or the bounds of a hop.
        const FIXED: u64 = 8;
        match self {
            Self::Node(node) => FIXED + node.claim_key_bytes(),
            Self::Path(path) => {
                let hops = path.hops.iter().map(|hop| {
                    FIXED + hop.relationship.claim_key_bytes() + hop.end.claim_key_bytes()
                });
                FIXED + path.start.claim_key_bytes() + hops.sum::<u64>()
            }
        }
    }

    /// The bytes naming the whole pattern: the same for two patterns asking
    /// for the same, whatever order the labels, types and properties of
    /// either were written in and whichever end its path was written from,
    /// and for no others. Two that differ only in how a value the match binds
    /// is computed share them too. `unordered` gives, for a property of a
    /// node of the labels, the lists in it whose members have no order.
    pub fn claim_key<'d>(
        &self,
        unordered: impl Fn(&[String], &str) -> Vec<&'d [String]>,
    ) -> Vec<u8> {
        // A bound on what exists fits in usize.
        let mut key = Vec::with_capacity(self.claim_key_bytes() as usize);
        match self {
            Self::Node(node) => {
                key.push(0);
                node.append_claim_key(0, &unordered, &mut key);
            }
            Self::Path(path) => {
                key.push(1);
                path.append_claim_key(false, &unordered, &mut key);
                let mut turned = Vec::with_capacity(key.len());
                turned.push(1);
                path.append_claim_key(true, &unordered, &mut turned);
                if turned < key {
                    key = turned;
                }
            }
        }
        key
    }
}

/// The heap bytes of a list of names.
fn names_bytes(names: &[String]) -> usize {
    names.iter().map(|n| n.len() + size_of::<String>()).sum()
}

/// The bytes [`append_names`] writes for the names themselves.
fn named_bytes(names: &[String]) -> u64 {
    names.iter().map(|n| (LEN_BYTES + n.len()) as u64).sum()
}

fn append_names(names: &[String], out: &mut Vec<u8>) {
    append_len(names.len(), out);
    names
        .iter()
        .for_each(|name| append_bytes(name.as_bytes(), out));
}

/// The bytes [`append_properties`] writes for the properties themselves, at
/// most: a value's key is no longer than the value held.
fn properties_key_bytes(properties: &[SoughtProperty]) -> u64 {
    properties
        .iter()
        .map(|p| (LEN_BYTES + p.name.len()) as u64 + p.value.held_bytes())
        .sum()
}

fn append_properties<'d>(
    properties: &[SoughtProperty],
    unordered: impl Fn(&str) -> Vec<&'d [String]>,
    out: &mut Vec<u8>,
) {
    append_len(properties.len(), out);
    for property in properties {
        append_bytes(property.name.as_bytes(), out);
        append_value(&property.value, &unordered(&property.name), out);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
