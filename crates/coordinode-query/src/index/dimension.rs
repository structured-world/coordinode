//! The dimension a vector index declared without one takes: that of the first
//! vector it accepts, for good.
//!
//! The catalog keeps it once per index
//! ([`LocalIndexStore::bound_dimension`]). The first commit to bring a vector
//! records it in its own unit of writes; over vectors stored before the index
//! the build that surveys them does, with its outcome. Until that outcome the
//! catalog does not say whether the index is free, so a first vector waits
//! for it.
//!
//! A change of what a type implies may bring vectors too, once it comes into
//! force. Until then the index takes nothing by them: the first one written
//! is recorded for the change alone
//! ([`LocalIndexStore::proposed_dimension`]), and the commit putting the
//! change in force fixes the dimension, or the change is refused.

use core::time::Duration;

use coordinode_core::graph::node::NodeId;
use coordinode_core::txn::invariant::ClaimScope;
use coordinode_modality::{
    BuildFailure, BuildState, IndexBuildRecord, IndexDefinition, IndexDescriptor, IndexId,
    IndexState, IndexStore, LocalIndexStore, StoreError, takes_first_dimension,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::Transaction;
use coordinode_vector::hnsw::VectorDomainError;

use super::membership::carriers_in_force;
use super::selection::HeldChanges;
use super::vector_registry::{
    CatalogDimension, CommittedVectors, FirstVector, GainedNode, VectorIndexRegistry,
};
use crate::executor::runner::ExecutionError;

/// Hold the index `def` to the dimension the catalog of `engine` says it took.
/// The record lands in one unit with the first vector, so a member calling
/// this before it puts applied vectors in the graph knows the dimension in
/// time. The catalog is read only while an index declared without a dimension
/// is not known to `registry` to have taken one.
///
/// # Errors
///
/// The record could not be read.
pub fn take_bound_dimension(
    engine: &StorageEngine,
    registry: &VectorIndexRegistry,
    def: &IndexDefinition,
) -> Result<(), StoreError> {
    if !takes_first_dimension(def)
        || matches!(
            registry.dimension_of(def.id),
            None | Some(CatalogDimension::Bound(_))
        )
    {
        return Ok(());
    }
    if let Some(bound) = LocalIndexStore::new(engine).bound_dimension(def.id)? {
        registry.take_dimension(def.id, bound as usize);
    }
    Ok(())
}

/// Stage a new index as [`IndexStore::publish_definition_txn`] does, with the
/// build that finds out what the vectors already stored say of its dimension
/// admitted in the same commit when it is a vector index declared without
/// one. Withdrawn if they have several.
///
/// # Errors
///
/// As [`IndexStore::publish_definition_txn`].
pub fn publish_with_survey_txn(
    engine: &StorageEngine,
    txn: &mut Transaction<'_>,
    descriptor: IndexDescriptor,
) -> Result<IndexDefinition, StoreError> {
    let store = LocalIndexStore::new(engine);
    let def = store.publish_definition_txn(txn, descriptor)?;
    if takes_first_dimension(&def) {
        let record = IndexBuildRecord::accepted(def.id, def.generation, BuildFailure::Withdraw);
        store.put_build_txn(txn, &record, None)?;
    }
    Ok(def)
}

/// Have the commits already checked by the vector indexes registered before,
/// and not admitted yet, checked again when they write nodes of `label`, whose
/// index was registered just now. Every commit admitted without it is in
/// flight or landed once this returns.
pub fn judge_by_registered(engine: &StorageEngine, label: &str) {
    engine
        .pending_commits()
        .change_judging_rules(&ClaimScope::LabelSchema {
            namespace: engine.namespace(),
            label: label.to_string(),
        });
}

/// `dimension` as the catalog keeps one.
///
/// # Errors
///
/// It is longer than that.
pub(crate) fn kept_dimension(dimension: usize) -> Result<u32, StoreError> {
    u32::try_from(dimension).map_err(|_| {
        StoreError::Invariant(format!(
            "a vector of {dimension} dimensions is longer than a dimension is kept in"
        ))
    })
}

/// Settle with the catalog the dimension of every index `vectors` brings a
/// first vector to: held to the one taken, or, while none is, taken with the
/// writes of `txn`. An index only a change not in force brings one to takes
/// none; its vector is held to the others the change brings.
///
/// # Errors
///
/// The vector of another dimension than its index took; the end of the
/// command's budget while the catalog did not say; or a read that failed.
pub(crate) fn settle_first_vectors(
    txn: &mut Transaction<'_>,
    engine: &StorageEngine,
    vectors: &CommittedVectors<'_>,
) -> Result<(), ExecutionError> {
    for (index, first, node) in vectors.to_settle() {
        settle(txn, engine, vectors.registry(), index, (first, node))?;
    }
    for (index, first, gained) in vectors.to_settle_if_in_force() {
        settle_gained(txn, engine, vectors.registry(), index, (first, gained))?;
    }
    Ok(())
}

/// What the catalog says of an index a vector is brought to.
enum Standing {
    /// It is gone, or kept failed: it holds a vector to nothing.
    Nothing,
    /// It took this dimension.
    Taken(usize),
    /// It took none.
    Open {
        def: Box<IndexDefinition>,
        /// The version of the record of `def`.
        version: u64,
        /// How far the build surveying the vectors stored before it is.
        survey: Option<BuildState>,
    },
}

fn standing(
    store: &LocalIndexStore<'_>,
    registry: &VectorIndexRegistry,
    index: IndexId,
) -> Result<Standing, StoreError> {
    let Some((def, version)) = store.definition_versioned(index)? else {
        return Ok(Standing::Nothing);
    };
    if let Some(bound) = store.bound_dimension(index)? {
        let bound = bound as usize;
        registry.take_dimension(index, bound);
        return Ok(Standing::Taken(bound));
    }
    let survey = store.load_build(def.generation)?.map(|(b, _)| b.state);
    if matches!(def.state, IndexState::Failed { .. })
        || matches!(
            survey,
            Some(BuildState::Failed { .. } | BuildState::Cancelled)
        )
    {
        return Ok(Standing::Nothing);
    }
    Ok(Standing::Open {
        def: Box::new(def),
        version,
        survey,
    })
}

/// Refuse the vector `first`, of `node`, of another dimension than
/// `dimension`.
fn hold(first: &FirstVector, node: NodeId, dimension: usize) -> Result<(), ExecutionError> {
    if dimension == first.dimension {
        return Ok(());
    }
    Err(ExecutionError::VectorRefused {
        label: first.index.0.clone(),
        property: first.index.1.clone(),
        element_id: node.to_element_id(),
        error: VectorDomainError::DimensionMismatch {
            left: first.dimension,
            right: dimension,
        },
    })
}

fn settle(
    txn: &mut Transaction<'_>,
    engine: &StorageEngine,
    registry: &VectorIndexRegistry,
    index: IndexId,
    (first, node): (&FirstVector, NodeId),
) -> Result<(), ExecutionError> {
    let store = LocalIndexStore::new(engine);
    let budget = txn.write_budget();
    loop {
        let changes = registry.held_changes();
        // Before the catalog is read: a change landing after moves the mark.
        let seen = changes.seen();
        // Removed since the vector was checked: nothing to be held to.
        let Some(known) = registry.dimension_of(index) else {
            return Ok(());
        };
        if let CatalogDimension::Bound(dimension) = known {
            return hold(first, node, dimension);
        }
        let (def, version, survey) = match standing(&store, registry, index)? {
            Standing::Nothing => return Ok(()),
            Standing::Taken(dimension) => return hold(first, node, dimension),
            Standing::Open {
                def,
                version,
                survey,
            } => (def, version, survey),
        };
        // Nothing stored before the index had a vector for it: the first to
        // land fixes the dimension.
        if matches!(survey, Some(BuildState::Published)) {
            let dimension = kept_dimension(first.dimension)?;
            return Ok(store.settle_dimension_txn(txn, &def, version, dimension)?);
        }
        // Not surveyed to the end, or the build of a store opened just now not
        // recorded yet.
        match known {
            // A vector like those met so far fits whatever the outcome: the
            // same dimension is taken, or the index goes.
            CatalogDimension::Surveyed(dimension) if dimension == first.dimension => {
                return Ok(());
            }
            // No event would end the wait.
            CatalogDimension::Unended => {
                return Err(ExecutionError::Unsupported(format!(
                    "a vector for the index on :{}({}), whose dimension is not known yet: \
                     operation {}, which finds it out from the stored vectors, failed before it \
                     could record an outcome and is taken up again at the next start or change \
                     of leader",
                    first.index.0,
                    first.index.1,
                    def.generation.as_raw()
                )));
            }
            _ => {}
        }
        // Whoever ends the build announces it where its outcome applies
        // (`Shared::survey`, the follower of the applied catalog), an outcome
        // that takes no dimension too, and an executor that fails without one
        // says so. Only a look of the maintainer that failed is asked for
        // again, once it is due.
        let mut wait = changes.ask_again().unwrap_or(Duration::MAX);
        let mut cancelled = None;
        if let Some(budget) = &budget {
            budget.check().map_err(ExecutionError::Budget)?;
            if let Some(left) = budget.time_left() {
                wait = wait.min(left);
            }
            let cancelled = cancelled.insert(budget.cancelled());
            super::lifecycle::wake_on_cancel(changes, cancelled, HeldChanges::wake);
        }
        changes.wait_past(seen, wait, cancelled.as_ref());
    }
}

/// Hold the vector `first` of a node only a change not in force brings the
/// index to the dimension the index took, else to that of the first vector
/// written which the change brings, else record it as that one. No survey is
/// waited for: the change is not put in force over vectors that differ.
fn settle_gained(
    txn: &mut Transaction<'_>,
    engine: &StorageEngine,
    registry: &VectorIndexRegistry,
    index: IndexId,
    (first, gained): (&FirstVector, &GainedNode),
) -> Result<(), ExecutionError> {
    let store = LocalIndexStore::new(engine);
    let (def, version) = match standing(&store, registry, index)? {
        Standing::Nothing => return Ok(()),
        Standing::Taken(dimension) => return hold(first, gained.node, dimension),
        Standing::Open { def, version, .. } => (def, version),
    };
    let lookup = match store.label_lookup()? {
        Some(lookup) => store.definition_versioned(lookup.id)?,
        None => None,
    };
    let proposed = lookup.and_then(|(lookup, lookup_version)| {
        let operation = lookup.proposed_operation(gained.label)?;
        Some((lookup, lookup_version, operation))
    });
    let Some((lookup, lookup_version, operation)) = proposed else {
        // Concluded since the node was judged: it is a member now, or none.
        let carriers = carriers_in_force(engine, &first.index.0)?;
        return if carriers.is_some_and(|c| c.carried_by(&gained.stored)) {
            settle(txn, engine, registry, index, (first, gained.node))
        } else {
            Ok(())
        };
    };
    if let Some((dimension, _)) = store.proposed_dimension(index, operation)? {
        return hold(first, gained.node, dimension as usize);
    }
    let dimension = kept_dimension(first.dimension)?;
    Ok(store.settle_proposed_dimension_txn(
        txn,
        (&def, version),
        (&lookup, lookup_version),
        operation,
        dimension,
    )?)
}
