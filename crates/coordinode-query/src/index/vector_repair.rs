//! Restoring lost exact vectors from the nodes they are of.
//!
//! The tree of exact vectors holds, for every vector index, the vector each
//! node of its label has in the indexed property, and the node's own record
//! keeps that property. So the records tell both which vectors the tree must
//! hold and what each of them is, whatever a checkpoint kept of it.

use std::collections::BTreeMap;
use std::ops::ControlFlow;

use coordinode_core::graph::node::NodeId;
use coordinode_modality::vector::exact::{ExactVectorWriter, repair_exact_vectors};
use coordinode_modality::{LocalNodeStore, StoreError};
use coordinode_storage::engine::core::{KeyRange, StorageEngine};
use coordinode_storage::engine::metadata::load_field_dictionary;
use coordinode_storage::engine::rebuild::Rebuild;
use coordinode_storage::engine::vector_keys::decode_vector_key;
use coordinode_storage::error::{StorageError, StorageResult};

use super::definition::IndexType;
use super::membership::{CatalogMembership, LabelCarriers, label_carriers, label_carriers_in};
use super::ops::list_index_definitions;
use super::vector_build::member_vector;

/// A vector's place in the tree: label, property and node.
type Place = (u32, u32, u64);

/// Restore the exact vectors the store at `engine` lost: those in `ranges`
/// when the loss is known to lie in them, any otherwise. `damaged` says the
/// tree holds files that do not read, and is replaced whole, with every vector
/// it must hold, as is one owed a rebuild by now; it is only added to
/// otherwise. The nodes are those of `shard_id`.
///
/// The records of the nodes and of the schema must be whole.
///
/// # Errors
///
/// A record does not decode, or a read or a write fails.
pub fn repair_vectors(
    engine: &StorageEngine,
    shard_id: u16,
    ranges: Option<&[KeyRange]>,
    damaged: bool,
) -> StorageResult<Rebuild> {
    repair_exact_vectors(engine, ranges, damaged, |writer| {
        let places = lost_places(writer.ranges());
        for (index, carriers) in &indexed_properties(engine)? {
            for &(first, last) in &places {
                if let Some(nodes) = nodes_between(first, last, *index) {
                    give_vectors(engine, shard_id, nodes, *index, carriers, writer)?;
                }
            }
        }
        Ok(())
    })
}

/// Give `writer` the vector every node of `nodes` that carries the label has
/// in the `index` of a label and a property.
fn give_vectors(
    engine: &StorageEngine,
    shard_id: u16,
    nodes: (NodeId, NodeId),
    index: (u32, u32),
    carriers: &[LabelCarriers],
    writer: &mut ExactVectorWriter<'_, '_>,
) -> StorageResult<()> {
    LocalNodeStore::for_each_between(engine, shard_id, nodes, &mut |node, _, record| {
        let vector = carriers
            .iter()
            .find_map(|carriers| member_vector(Some(carriers), index.1, record));
        if let Some(vector) = vector {
            writer.give(index, node, &vector)?;
        }
        Ok(ControlFlow::Continue(()))
    })
    .map_err(storage_error)
}

/// The label and property of every vector index, in the order of their keys
/// in the tree, with the nodes carrying the label: by the facts in force, and
/// by those of a change of what a type implies, if one is being certified. The
/// index has stored the vectors of the nodes only the change brings, and does
/// not store them again when it comes into force.
fn indexed_properties(
    engine: &StorageEngine,
) -> StorageResult<BTreeMap<(u32, u32), Vec<LabelCarriers>>> {
    let fields = load_field_dictionary(engine)?;
    let mut indexed = BTreeMap::new();
    for def in list_index_definitions(engine)? {
        if def.index_type != IndexType::Hnsw || def.vector_config.is_none() {
            continue;
        }
        // Without a binding, or an identity of the label, no node was ever
        // indexed by it.
        let (Some(label), Some(property)) =
            (fields.lookup(&def.label), fields.lookup(def.property()))
        else {
            continue;
        };
        let in_force = label_carriers(engine, &def.label).map_err(storage_error)?;
        let candidate = label_carriers_in(
            engine,
            &def.label,
            &mut CatalogMembership::candidates(engine),
        )
        .map_err(storage_error)?
        .filter(|candidate| in_force.as_ref() != Some(candidate));
        let carriers: Vec<LabelCarriers> = in_force.into_iter().chain(candidate).collect();
        if !carriers.is_empty() {
            indexed.insert((label, property), carriers);
        }
    }
    Ok(indexed)
}

/// The places `ranges` span, both ends included: all of them without ranges,
/// or with one whose ends are no keys of vectors.
fn lost_places(ranges: Option<&[KeyRange]>) -> Vec<(Place, Place)> {
    ranges
        .and_then(|ranges| {
            ranges
                .iter()
                .map(|(min, max)| Some((decode_vector_key(min)?, decode_vector_key(max)?)))
                .collect()
        })
        .unwrap_or_else(|| vec![((0, 0, 0), (u32::MAX, u32::MAX, u64::MAX))])
}

/// The nodes whose vectors in the index of `index` lie between two places.
fn nodes_between(first: Place, last: Place, index: (u32, u32)) -> Option<(NodeId, NodeId)> {
    let (from, to) = ((first.0, first.1), (last.0, last.1));
    if index < from || to < index {
        return None;
    }
    let low = if index == from { first.2 } else { 0 };
    let high = if index == to { last.2 } else { u64::MAX };
    Some((NodeId::from_raw(low), NodeId::from_raw(high)))
}

fn storage_error(err: StoreError) -> StorageError {
    match err {
        StoreError::Storage(err) => err,
        other => StorageError::Serialization(other.to_string()),
    }
}

#[cfg(test)]
mod tests;
