use alloc::string::ToString;

use super::*;
use crate::graph::cardinality::encode_cardinality_profile_key;
use crate::graph::edge::{
    AdjDirection, encode_adj_key_forward, encode_adj_split_key, encode_temporal_edgeprop_key,
};
use crate::graph::intern::{MAX_NAME_BYTES, field_name_key};
use crate::graph::node::NodeId;
use crate::graph::stats::label_count_key;
use crate::schema::definition::{
    encode_chunk_assignments_key, encode_constraint_name_key,
    encode_edge_type_current_revision_key, encode_edge_type_name_key, encode_edge_type_schema_key,
    encode_label_binding_history_prefix, encode_label_current_revision_key,
    encode_migration_state_key,
};
use crate::schema::triggers::{
    encode_trigger_failure_key, encode_trigger_index_key, encode_trigger_key,
    encode_trigger_pending_key,
};

/// A refusal quotes a name whole up to the bound and a longer one by its
/// start and size, cut between characters, however the name is divided.
/// Bug prevented: a refusal made before any budget was open copied a name of
/// any length.
#[test]
fn a_refusal_quotes_a_long_name_by_its_start_and_size() {
    let whole = "n".repeat(QUOTED_NAME_BYTES);
    assert_eq!(quoted("").to_string(), "");
    assert_eq!(quoted("Thing").to_string(), "Thing");
    assert_eq!(quoted(&whole).to_string(), whole);

    let longer = "n".repeat(QUOTED_NAME_BYTES + 1);
    let told = alloc::format!("{whole}... (257 bytes)");
    assert_eq!(quoted(&longer).to_string(), told);
    let parts = [&longer[..100], "", &longer[100..]];
    assert_eq!(quoted_parts(parts.into_iter()).to_string(), told);
    // The bound falls between two parts.
    let parts = [whole.as_str(), "n"];
    assert_eq!(quoted_parts(parts.into_iter()).to_string(), told);

    // A character of three bytes stands across the bound.
    let wide = "\u{20ac}".repeat(100);
    let start = "\u{20ac}".repeat(QUOTED_NAME_BYTES / 3);
    assert_eq!(
        quoted(&wide).to_string(),
        alloc::format!("{start}... (300 bytes)")
    );
}

/// A key's length, as the store keeps it.
const KEY_LIMIT: usize = u16::MAX as usize;

/// Bug prevented: the limit was the length of a whole key, so a name at it
/// left no room for the rest of its keys and the store panicked on them.
#[test]
fn every_key_of_the_longest_name_fits() {
    let name = "x".repeat(MAX_NAME_BYTES);
    let node = NodeId::from_raw(u64::MAX);
    for (what, len) in [
        ("field", field_name_key(&name).len()),
        ("label", encode_label_current_revision_key(&name).len()),
        (
            "label history",
            // The commit that wrote the binding follows it.
            encode_label_binding_history_prefix(&name).len() + size_of::<u64>(),
        ),
        ("label count", label_count_key(&name).len()),
        ("chunks", encode_chunk_assignments_key(&name).len()),
        (
            "migration",
            encode_migration_state_key(&name, u64::MAX).len(),
        ),
        ("type", encode_edge_type_name_key(&name).len()),
        (
            "type definition",
            encode_edge_type_schema_key(&name, u64::MAX).len(),
        ),
        (
            "type pointer",
            encode_edge_type_current_revision_key(&name).len(),
        ),
        ("cardinality", encode_cardinality_profile_key(&name).len()),
        ("neighbours", encode_adj_key_forward(&name, node).len()),
        (
            "neighbours split",
            encode_adj_split_key(&name, AdjDirection::Out, node, u64::MAX).len(),
        ),
        (
            "relationship",
            encode_temporal_edgeprop_key(&name, node, node, i64::MAX).len(),
        ),
        ("constraint", encode_constraint_name_key(&name).len()),
        ("trigger", encode_trigger_key(&name).len()),
        (
            "trigger index",
            // The kind of the target stands before its name.
            encode_trigger_index_key(&format!("n:{name}"), "u").len(),
        ),
        (
            "trigger queue",
            encode_trigger_pending_key(&name, u64::MAX).len(),
        ),
        (
            "trigger failures",
            encode_trigger_failure_key(&name, u64::MAX).len(),
        ),
    ] {
        assert!(len <= KEY_LIMIT, "{what}: {len}");
    }
}

/// A byte that takes two in the keys of relationships counts for two in a
/// type's name, and for one in a label's, which no such key holds.
#[test]
fn a_type_is_measured_as_its_keys_hold_it() {
    let half = MAX_NAME_BYTES / 2;
    let fits = ":".repeat(half);
    let over = ":".repeat(half + 1);
    let of = |kind, name: &str| validate_graph_names(kind, &[name]);
    assert_eq!(of(GraphNameKind::RelationshipType, &fits), Ok(()));
    assert_eq!(
        of(GraphNameKind::RelationshipType, &over),
        Err(DictionaryError::NameTooLong {
            len: 2 * (half + 1),
            max: MAX_NAME_BYTES,
        })
    );
    assert_eq!(of(GraphNameKind::Label, &over), Ok(()));
}
