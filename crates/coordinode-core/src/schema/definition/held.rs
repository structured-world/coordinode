//! The memory a definition holds, for the budget of whoever keeps one.

use std::collections::BTreeMap;

use super::{
    ConstraintKind, EdgeDiscriminator, EdgeTypeSchema, LabelCandidate, LabelSchema, NodeConstraint,
    PlacementPolicy, PropertyDef, PropertyType, ShardKeySpec,
};
use crate::budget::tree_bytes;
use crate::index::filter::PartialFilter;
use crate::schema::computed::ComputedSpec;

impl LabelSchema {
    /// Memory this definition holds: its own size plus everything it
    /// allocated. What [`Self::decode_bound`] settles to once the definition
    /// is decoded and kept.
    pub fn held_bytes(&self) -> u64 {
        let Self {
            name,
            properties,
            mode: _,
            placement,
            shard_keys,
            schema_revision: _,
            temporal: _,
            primary_key,
            storage_layout: _,
            keyed_by_row_id: _,
            constraints,
            candidate,
            kind: _,
            implies,
            history_layout: _,
        } = self;
        let placement = match placement {
            PlacementPolicy::NodeId => 0,
            PlacementPolicy::Hash(property) | PlacementPolicy::Range(property) => text(property),
        };
        size_of::<Self>() as u64
            + text(name)
            + declared(properties)
            + placement
            + places(shard_keys)
            + shard_keys.iter().map(shard_key).sum::<u64>()
            + names(primary_key)
            + places(constraints)
            + constraints
                .iter()
                .map(NodeConstraint::allocated_bytes)
                .sum::<u64>()
            + candidate.as_ref().map_or(0, facts)
            + names(implies)
    }

    /// The part of [`Self::held_bytes`] the property definitions in force
    /// take: what a copy of them costs.
    pub fn properties_bytes(&self) -> u64 {
        declared(&self.properties)
    }
}

impl EdgeTypeSchema {
    /// Memory this definition holds: its own size plus everything it
    /// allocated. What [`Self::decode_bound`] settles to once the definition
    /// is decoded and kept.
    pub fn held_bytes(&self) -> u64 {
        let Self {
            name,
            properties,
            temporal: _,
            discriminator,
            cardinality,
            placement: _,
            schema_revision: _,
        } = self;
        size_of::<Self>() as u64
            + text(name)
            + declared(properties)
            + discriminator
                .as_ref()
                .map_or(0, EdgeDiscriminator::allocated_bytes)
            + places(cardinality)
            + cardinality
                .iter()
                .map(|constraint| text(&constraint.edge_type))
                .sum::<u64>()
    }
}

impl EdgeDiscriminator {
    /// What this allocated beside its own place.
    pub fn allocated_bytes(&self) -> u64 {
        let Self { column, value_type } = self;
        text(column) + type_bytes(value_type)
    }
}

/// The bytes a string allocated.
fn text(text: &String) -> u64 {
    text.capacity() as u64
}

/// The bytes of a list's places, taken or not.
fn places<T>(list: &Vec<T>) -> u64 {
    (list.capacity() * size_of::<T>()) as u64
}

fn names(names: &Vec<String>) -> u64 {
    places(names) + names.iter().map(text).sum::<u64>()
}

fn declared(properties: &BTreeMap<String, PropertyDef>) -> u64 {
    tree_bytes::<String, PropertyDef>(properties.len())
        + properties
            .iter()
            .map(|(name, def)| text(name) + property(def))
            .sum::<u64>()
}

/// What `property` allocated beside its own place.
fn property(property: &PropertyDef) -> u64 {
    let PropertyDef {
        name,
        property_type,
        not_null: _,
        default,
        unordered,
    } = property;
    text(name)
        + type_bytes(property_type)
        + default.as_ref().map_or(0, |value| value.allocated_bytes())
        + places(unordered)
        + unordered.iter().map(names).sum::<u64>()
}

/// What `declared` allocated beside its own place: a box for each array it
/// nests, and the fields a computed property names.
fn type_bytes(declared: &PropertyType) -> u64 {
    let (arrays, base) = declared.array_nesting();
    let named = match base {
        PropertyType::Computed(
            ComputedSpec::Decay { anchor_field, .. }
            | ComputedSpec::VectorDecay { anchor_field, .. },
        ) => text(anchor_field),
        PropertyType::Computed(ComputedSpec::Ttl {
            anchor_field,
            target_field,
            ..
        }) => text(anchor_field) + target_field.as_ref().map_or(0, text),
        _ => 0,
    };
    (arrays * size_of::<PropertyType>()) as u64 + named
}

fn shard_key(key: &ShardKeySpec) -> u64 {
    text(&key.property)
}

impl NodeConstraint {
    /// What this allocated beside its own place.
    pub fn allocated_bytes(&self) -> u64 {
        let Self {
            name,
            properties,
            kind,
            state: _,
            scope,
        } = self;
        text(name)
            + names(properties)
            + kind.allocated_bytes()
            + scope.as_ref().map_or(0, PartialFilter::allocated_bytes)
    }
}

impl ConstraintKind {
    /// What this allocated beside its own place.
    pub fn allocated_bytes(&self) -> u64 {
        match self {
            Self::Type(required) => type_bytes(required),
            Self::Unique | Self::NotNull | Self::NodeKey => 0,
        }
    }
}

impl PartialFilter {
    /// What this allocated beside its own place.
    pub fn allocated_bytes(&self) -> u64 {
        match self {
            Self::PropertyEquals { property, value } => text(property) + text(value),
            Self::PropertyEqualsInt { property, .. }
            | Self::PropertyEqualsBool { property, .. }
            | Self::PropertyExists { property } => text(property),
        }
    }
}

/// What `candidate` allocated beside its own place.
fn facts(candidate: &LabelCandidate) -> u64 {
    let LabelCandidate {
        properties,
        mode: _,
        implies,
        operation: _,
    } = candidate;
    declared(properties) + implies.as_ref().map_or(0, names)
}
