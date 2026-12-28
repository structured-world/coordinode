//! What a change of what a type implies gives the vector indexes declared
//! without a dimension.
//!
//! Such an index takes the dimension of the first vector it accepts, and the
//! nodes a change brings it are accepted with the change. What they have is
//! known by then: the pass preparing the index for the candidate read those
//! stored before it, and the first one written since is recorded for the
//! change. The commit putting the change in force fixes the dimension from
//! the two, and nothing is read again; vectors that differ refuse the change.

use coordinode_modality::{
    BuildState, IndexDefinition, IndexState, IndexStore as _, LocalIndexStore, LocalSchemaStore,
    PartState, StoreError, takes_first_dimension,
};
use coordinode_storage::engine::StorageSnapshot;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::Transaction;
use coordinode_vector::hnsw::VectorDomainError;

use super::GenerationId;
use crate::index::VectorIndexRegistry;
use crate::index::dimension::kept_dimension;
use crate::index::membership::{CatalogMembership, implied_carriers_of, label_lookup_at};
use crate::index::selection::BothCarriers;
use crate::index::vector_registry::CatalogDimension;

/// What putting a change in force does to one index.
pub(super) struct GainedDimension {
    def: IndexDefinition,
    /// The version of the record of `def`.
    version: u64,
    /// The dimension the index takes; `None` when it has one already, or the
    /// change brings it no vector.
    takes: Option<u32>,
    /// The version of what the first vector written recorded for the change.
    proposed: Option<u64>,
}

impl GainedDimension {
    /// The index and the dimension it takes with the change, if one.
    pub(super) fn taken(&self) -> Option<(coordinode_modality::IndexId, usize)> {
        Some((self.def.id, self.takes? as usize))
    }
}

/// What a change gives every index of the labels it moves.
pub(super) enum GainedDimensions {
    Known(Vec<GainedDimension>),
    /// Not known yet for these, as `(label, property)`: this member's index
    /// is not prepared for the change, or the vectors stored before the index
    /// was created are still being surveyed.
    Unknown(Vec<(String, String)>),
    /// An index cannot hold what the change brings it, and why.
    Refused(String),
}

/// The carriers of `label` in force and with the published candidates, at
/// `snapshot`, when the certification `generation` moves it, as `lookup`, the
/// label lookup read there, says.
pub(super) fn moved_carriers(
    engine: &StorageEngine,
    snapshot: StorageSnapshot,
    lookup: Option<&IndexDefinition>,
    generation: GenerationId,
    label: &str,
) -> Result<Option<BothCarriers>, StoreError> {
    let Some(id) = LocalSchemaStore::new(engine).label_id_bound_at(snapshot, label)? else {
        return Ok(None);
    };
    if lookup.and_then(|l| l.proposed_operation(id)) != Some(generation) {
        return Ok(None);
    }
    let mut in_force = CatalogMembership::at(engine, snapshot);
    let mut candidates = CatalogMembership::candidates_at(engine, snapshot);
    Ok(Some((
        Some(implied_carriers_of(engine, snapshot, id, &mut in_force)?),
        Some(implied_carriers_of(engine, snapshot, id, &mut candidates)?),
    )))
}

/// The vector indexes declared without a dimension of the labels the
/// certification `generation` moves. The definitions are listed only for a
/// change that moves some.
fn undeclared(
    engine: &StorageEngine,
    snapshot: StorageSnapshot,
    lookup: Option<&IndexDefinition>,
    generation: GenerationId,
) -> Result<Vec<IndexDefinition>, StoreError> {
    let Some(lookup) = lookup.filter(|lookup| {
        lookup
            .selection
            .iter()
            .any(|p| p.operation == generation && p.state == PartState::Proposed)
    }) else {
        return Ok(Vec::new());
    };
    let mut labels = CatalogMembership::at(engine, snapshot);
    let mut moved = Vec::new();
    for def in LocalIndexStore::new(engine).list_definitions()? {
        if takes_first_dimension(&def)
            && let Some(label) = labels.label_id(&def.label)?
            && lookup.proposed_operation(label) == Some(generation)
        {
            moved.push(def);
        }
    }
    Ok(moved)
}

/// What the certification `generation` gives the indexes of the labels it
/// moves, from the catalog and from what the indexes of `registry` met while
/// they were prepared for it.
pub(super) fn gained_dimensions(
    engine: &StorageEngine,
    registry: Option<&VectorIndexRegistry>,
    generation: GenerationId,
) -> Result<GainedDimensions, StoreError> {
    let store = LocalIndexStore::new(engine);
    let (snapshot, _pin) = LocalSchemaStore::new(engine).pin_catalog_view();
    let lookup = label_lookup_at(engine, snapshot)?;
    let mut known = Vec::new();
    let mut unknown = Vec::new();
    for listed in undeclared(engine, snapshot, lookup.as_ref(), generation)? {
        let Some((def, version)) = store.definition_versioned(listed.id)? else {
            continue;
        };
        let proposed = store.proposed_dimension(def.id, generation)?;
        let bound = store.bound_dimension(def.id)?;
        let mut gained = GainedDimension {
            version,
            takes: None,
            proposed: proposed.map(|(_, version)| version),
            def,
        };
        let def = &gained.def;
        let mut surveyed = true;
        if bound.is_none() {
            let survey = store.load_build(def.generation)?.map(|(b, _)| b.state);
            if matches!(def.state, IndexState::Failed { .. })
                || matches!(
                    survey,
                    Some(BuildState::Failed { .. } | BuildState::Cancelled)
                )
            {
                // Kept failed, or on its way out: it takes nothing.
                known.push(gained);
                continue;
            }
            surveyed = matches!(survey, Some(BuildState::Published));
        }
        let mut met = None;
        if let Some(registry) = registry {
            if !surveyed && registry.dimension_of(def.id) == Some(CatalogDimension::Unended) {
                return Ok(GainedDimensions::Refused(format!(
                    "the dimension of the vector index on :{}({}) is not known: operation \
                     {}, which finds it out from the stored vectors, failed before it could \
                     record an outcome",
                    def.label,
                    def.property(),
                    def.generation.as_raw()
                )));
            }
            let moved = moved_carriers(engine, snapshot, lookup.as_ref(), generation, &def.label)?;
            // Asked of an index that has its dimension too: a member may have
            // fixed it once the index was prepared, by a vector unlike those
            // stored for the change. The index refuses the change then, and
            // is no longer prepared for it, but only once it learned of that
            // member; until then the two differ here. Read after the
            // catalog's dimension, so a later one conflicts with this commit
            // or is seen by the next look.
            let read = if moved.is_none_or(|(in_force, candidate)| in_force == candidate) {
                Some(None)
            } else {
                registry.gained_dimension((&def.label, def.property()), generation)
            };
            let Some(read) = read.filter(|_| surveyed) else {
                unknown.push((def.label.clone(), def.property().to_string()));
                continue;
            };
            met = read.map(kept_dimension).transpose()?;
        }
        let written = proposed.map(|(dimension, _)| dimension);
        let mut found = [bound, written, met].into_iter().flatten();
        let first = found.next();
        if let Some(first) = first
            && let Some(other) = found.find(|other| *other != first)
        {
            return Ok(GainedDimensions::Refused(format!(
                "the vector index on :{}({}) cannot hold the vectors the change brings it: {}",
                def.label,
                def.property(),
                VectorDomainError::DimensionMismatch {
                    left: other as usize,
                    right: first as usize,
                }
            )));
        }
        gained.takes = first.filter(|_| bound.is_none());
        known.push(gained);
    }
    Ok(if unknown.is_empty() {
        GainedDimensions::Known(known)
    } else {
        GainedDimensions::Unknown(unknown)
    })
}

/// Stage in `txn`, which puts the certification `generation` in force, what
/// it gives the indexes of `gained`. Refused at the commit when a vector fixed
/// or recorded a dimension since they were read.
pub(super) fn stage_gained(
    engine: &StorageEngine,
    txn: &mut Transaction<'_>,
    generation: GenerationId,
    gained: &[GainedDimension],
) -> Result<(), StoreError> {
    let store = LocalIndexStore::new(engine);
    for index in gained {
        if let Some(dimension) = index.takes {
            store.settle_dimension_txn(txn, &index.def, index.version, dimension)?;
        }
        store.end_proposed_dimension_txn(txn, index.def.id, generation, index.proposed)?;
    }
    Ok(())
}

/// Stage in `txn`, which withdraws the certification `generation`, the end of
/// what the vectors written for it recorded: they give no index a dimension.
pub(super) fn stage_none_gained(
    engine: &StorageEngine,
    txn: &mut Transaction<'_>,
    generation: GenerationId,
) -> Result<(), StoreError> {
    let store = LocalIndexStore::new(engine);
    let (snapshot, _pin) = LocalSchemaStore::new(engine).pin_catalog_view();
    let lookup = label_lookup_at(engine, snapshot)?;
    for def in undeclared(engine, snapshot, lookup.as_ref(), generation)? {
        let recorded = store.proposed_dimension(def.id, generation)?;
        store.end_proposed_dimension_txn(
            txn,
            def.id,
            generation,
            recorded.map(|(_, version)| version),
        )?;
    }
    Ok(())
}
