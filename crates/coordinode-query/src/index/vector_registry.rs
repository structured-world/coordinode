//! Vector index registry: tracks active HNSW indexes for vector search acceleration.
//!
//! Holds in-memory HNSW index instances keyed by (label, property).
//! Indexes are populated from stored vectors on Database::open() and
//! maintained incrementally on node create/update/delete.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use coordinode_cluster::VectorShardRouter;
use coordinode_core::budget::Meter;
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::VectorMetric;
use coordinode_core::schema::label_id::LabelId;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_vector::VectorLoader;
use coordinode_vector::health::{HealthSignal, IndexHealthState};
use coordinode_vector::hnsw::{
    AdmissionError, DEFAULT_RETIRED_BYTES_BUDGET, HnswConfig, HnswIndex, PublicationSnapshot,
    SearchError, SearchResult, VectorDomainError,
};
use coordinode_vector::storage::lsm_backed::LsmVectorTier;
use coordinode_vector::storage::{VectorTierError, VectorTierHandle, VectorTierStorage};

use super::coverage::{IndexCoverage, IndexDelta};
use super::definition::{GenerationId, IndexDefinition, IndexId, OnlineDuringBuild};

mod selection;

pub use selection::{CertifiedChange, Following, Reader, RefusedChange};

/// Key for vector index lookup: (label, property).
type VectorIndexKey = (String, String);

/// The step a test runs in the thread starting a build, given the build's
/// token: after the index was registered for the build and its carriers
/// recorded, before the build starts.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_START: parking_lot::Mutex<Option<super::vector_build::BeforeTakeHook>> =
    parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn before_start(token: &BuildToken) {
    let hook = BEFORE_START.lock().take();
    if let Some(hook) = hook {
        hook(token);
    }
}

/// The step a test runs in a cancel once it chose the build to stop and
/// released the table, before it waits for that build.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_CANCEL_WAIT: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>> =
    parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn before_cancel_wait() {
    let hook = BEFORE_CANCEL_WAIT.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// The property whose index a search is about to take, and the step a test
/// runs there once: the caller has chosen its view, and what lands now is
/// after it.
#[cfg(any(test, feature = "test-hooks"))]
pub type SearchHook = (String, Box<dyn FnOnce() + Send>);

/// The step [`SearchHook`] names, taken by the next search of its property.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_SEARCH: parking_lot::Mutex<Option<SearchHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn before_search(property: &str) {
    let hook = BEFORE_SEARCH.lock().take_if(|(of, _)| of == property);
    if let Some((_, step)) = hook {
        step();
    }
}

#[cfg(test)]
thread_local! {
    /// The step a test runs once in the registration of an index on this
    /// thread, its signal in place and its graph not yet.
    static WHILE_REGISTERING: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };

    /// The step a test runs once while a vector is judged on this thread, the
    /// index it is brought to looked up and the vector not checked yet.
    static WHILE_ADMITTING: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn while_admitting() {
    if let Some(step) = WHILE_ADMITTING.take() {
        step();
    }
}

#[cfg(test)]
fn while_registering() {
    if let Some(step) = WHILE_REGISTERING.take() {
        step();
    }
}

/// What a search goes by beside its query: the loader reranking from disk,
/// and which members it may return (all of them without one).
type SearchWith<'a> = (
    Option<&'a dyn VectorLoader>,
    Option<&'a dyn Fn(u64) -> bool>,
);

/// Thread-safe handle to an HNSW index. Searches and inserts share the lock;
/// the exclusive side is for the transitions that rewrite every node at once
/// (codec calibration, reorder, wholesale replacement).
pub type HnswHandle = Arc<RwLock<HnswIndex>>;

/// The graph an index answers from, and which filling of it, of one
/// registration.
pub(crate) struct Serving {
    /// `None` when there is no index.
    graph: Option<HnswHandle>,
    /// The revision of the record of what the graph was filled with.
    filled: Option<u64>,
    /// What a read does while the graph is being filled; `None` when there is
    /// no index.
    policy: Option<OnlineDuringBuild>,
    /// Whether such a read is by facts of its label the graph is still being
    /// prepared for (see [`Self::follows_the_reader`]).
    following: bool,
    /// The signal of `graph`.
    health: Option<Arc<HealthSignal>>,
}

/// The graphs of one registration of an index.
enum Layout {
    Whole(HnswHandle),
    Partitioned(Arc<ShardedLayout>),
}

/// What one registration of an index holds a vector to.
struct Admission {
    metric: VectorMetric,
    /// The dimension the index was declared with.
    declared: Option<usize>,
    /// The dimension its first vector fixed, looked for only while none is
    /// declared.
    established: Option<usize>,
    /// The index, when its dimension is for the catalog to say and is not
    /// known here to be taken.
    settles: Option<IndexId>,
}

impl Layout {
    /// Hold every graph to `dimension`. The members `leaving` go when theirs
    /// is another, which is returned; a graph with others of it is no graph
    /// of this index: `health` tells its readers so. One step under the
    /// graphs' locks: a vector of the other dimension on its way in is either
    /// there to go or refused.
    fn hold_to(&self, dimension: usize, leaving: &[u64], health: &HealthSignal) -> Option<usize> {
        let held = match self {
            Self::Partitioned(layout) => layout.hold_to(dimension, leaving),
            Self::Whole(graph) => {
                let mut graph = graph.write().unwrap_or_else(PoisonError::into_inner);
                hold_graph_to(&mut graph, dimension, leaving)
            }
        };
        held.unwrap_or_else(|error| {
            health.mark_offline(error.to_string());
            None
        })
    }

    /// Let go of the dimension of vectors that all left again, unless the
    /// index has it for good: those of a change that did not come into force
    /// say nothing of the ones to come.
    fn let_go_of_dimension(&self) {
        match self {
            Self::Partitioned(layout) => layout.let_go_of_dimension(),
            Self::Whole(graph) => {
                let mut graph = graph.write().unwrap_or_else(PoisonError::into_inner);
                empty_afresh(&mut graph);
            }
        }
    }
}

/// Hold `graph` to `dimension`, without the members `leaving` when theirs is
/// another, which is returned.
fn hold_graph_to(
    graph: &mut HnswIndex,
    dimension: usize,
    leaving: &[u64],
) -> Result<Option<usize>, VectorDomainError> {
    let other = graph.dimension().filter(|other| *other != dimension);
    if other.is_some() {
        for id in leaving {
            graph.remove(*id);
        }
    }
    graph.declare_dimension(Some(dimension))?;
    Ok(other)
}

/// Have `graph` start afresh if its dimension is that of vectors that all left
/// again and was never declared. Whether it has none now.
fn empty_afresh(graph: &mut HnswIndex) -> bool {
    graph.declared_dimension().is_none()
        && graph.is_empty()
        && graph.declare_dimension(None).is_ok()
}

impl Serving {
    /// The state of the graph now, for the reader it was judged for. Taken
    /// before a search of it, its watermark is of writes that search meets.
    ///
    /// To a reader the graph is still being prepared for it is being filled,
    /// though ready for the readers of what it holds whole: some of the nodes
    /// that reader's facts bring are missing, whenever they were written, so
    /// no watermark is claimed.
    pub(crate) fn health(&self) -> Option<IndexHealthState> {
        let state = self.health.as_ref()?.snapshot();
        Some(match state {
            IndexHealthState::Ready { .. } if self.following => IndexHealthState::Rebuilding {
                progress: 0.0,
                eta_ms: 0,
                indexed_hlc: 0,
            },
            IndexHealthState::Rebuilding {
                progress, eta_ms, ..
            } if self.following => IndexHealthState::Rebuilding {
                progress,
                eta_ms,
                indexed_hlc: 0,
            },
            state => state,
        })
    }

    /// The turns of the graph's health, for a read waiting for it; `None`
    /// for a graph that is not being built.
    pub(crate) fn turned(&self) -> Option<&coordinode_core::wait::Changes> {
        self.health.as_deref().map(HealthSignal::turned)
    }

    /// What a read does while the graph is being filled, by the definition
    /// the graph was registered with; `None` when there is no index.
    pub(crate) fn policy(&self) -> Option<OnlineDuringBuild> {
        self.policy
    }

    /// Record whether the graph is still being prepared for the facts of the
    /// reader it is judged for, who takes what it holds so far. That it began
    /// to be only later shows in the revision of what it is filled with.
    pub(crate) fn follows_the_reader(&mut self, following: bool) {
        self.following = following;
    }

    /// Whether the graph's order is that of `function`, so the first hits of
    /// a search are the first of a ranking by it. Asked of the graph itself:
    /// the definition under its name may be a later one's. `None` without a
    /// graph.
    pub(crate) fn ranks_by(&self, function: &str) -> Option<bool> {
        let graph = self.graph.as_ref()?;
        let graph = graph.read().unwrap_or_else(PoisonError::into_inner);
        Some(metric_ranks_by(graph.config().metric, function))
    }

    /// Whether `self` and `other` are of one graph, or both of none.
    fn one_graph(&self, other: &Self) -> bool {
        match (&self.graph, &other.graph) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}

/// Whether an index of `metric` orders vectors as `function` scores them.
/// Another metric's nearest are other nodes: scoring them again by
/// `function` does not bring back those it left out.
pub(crate) fn metric_ranks_by(metric: VectorMetric, function: &str) -> bool {
    matches!(
        (function, metric),
        ("vector_distance", VectorMetric::L2)
            | ("vector_similarity", VectorMetric::Cosine)
            | ("vector_dot", VectorMetric::DotProduct)
            | ("vector_manhattan", VectorMetric::L1)
    )
}

/// Insert one vector under the shared lock, concurrently with searches and
/// other inserts. The exclusive lock is taken only for the calibration the
/// insert reports due.
///
/// # Errors
///
/// The vector the index's metric cannot evaluate; the graph is unchanged.
pub(crate) fn insert_one(
    handle: &RwLock<HnswIndex>,
    id: u64,
    vector: &[f32],
) -> Result<(), AdmissionError> {
    let due = match handle.read() {
        Ok(graph) => graph.insert_shared(id, vector)?,
        Err(_) => return Ok(()),
    };
    if due {
        calibrate(handle);
    }
    Ok(())
}

/// [`insert_one`] for a batch, through [`HnswIndex::insert_batch_shared`].
///
/// # Errors
///
/// The first vector the index cannot take; none of the batch is inserted.
pub(crate) fn insert_many(
    handle: &RwLock<HnswIndex>,
    items: Vec<(u64, Vec<f32>)>,
) -> Result<(), AdmissionError> {
    let due = match handle.read() {
        Ok(graph) => graph.insert_batch_shared(items)?,
        Err(_) => return Ok(()),
    };
    if due {
        calibrate(handle);
    }
    Ok(())
}

/// What a partition's `results` may add to the merge map of a scattered
/// search: an id and a score each, before duplicates across partitions fold.
fn merged_bytes(results: &[SearchResult]) -> u64 {
    (results.len() * core::mem::size_of::<(u64, f64)>()) as u64
}

#[cold]
fn calibrate(handle: &RwLock<HnswIndex>) {
    if let Ok(mut graph) = handle.write() {
        graph.calibrate_if_due();
    }
}

/// A similarity-partitioned (sharded) vector index: N per-partition HNSW
/// handles plus the router that maps a vector to its partitions.
///
/// This is the index-internal partition axis (not cross-node sharding): a
/// label whose index is partitioned by embedding similarity holds one
/// `HnswHandle` per partition, and the [`VectorShardRouter`] decides which
/// partitions a build vector lands in (closure replication may write to
/// several) and which a query scatters to (adaptive fan-out). The CE registry
/// only provides the mechanism; the router itself (the partitioning
/// intelligence) is injected, defaulting to a single partition for the
/// Unsharded path, with the EE centroid router swapped in for sharded labels.
struct ShardedLayout {
    /// One HNSW handle per partition, indexed by `PartitionId`.
    shards: Vec<HnswHandle>,
    /// Maps a vector to its partitions (build `assign` / query `route`).
    router: Arc<dyn VectorShardRouter>,
    /// The metric every partition evaluates.
    metric: VectorMetric,
    /// Whether the index was declared with [`Self::dimension`].
    declared: bool,
    /// The one dimension of every partition, zero while there is none: the
    /// declared one, the one the catalog binds the index to
    /// ([`VectorIndexRegistry::take_dimension`]) or, while there is neither,
    /// that of the first batch admitted. Here, not left to the graphs: two
    /// first vectors going to different partitions would fix one each. One
    /// cell for all three, so whichever comes first, the others are held to
    /// it. Changed only while no partition has a vector, every one locked.
    dimension: AtomicUsize,
}

impl ShardedLayout {
    /// Check that every partition can take `items`, whichever of them each
    /// goes to. The first batch to pass fixes the dimension, if none is
    /// declared.
    fn admit(&self, items: &[(u64, Vec<f32>)]) -> Result<(), AdmissionError> {
        let dimension = self.dimension();
        let vectors = items.iter().map(|(id, v)| (*id, v.as_slice()));
        admit_all(self.metric, dimension, vectors)?;
        let (None, Some((id, first))) = (dimension, items.first()) else {
            return Ok(());
        };
        // Another first batch, or the catalog, may have fixed it since it was
        // looked for.
        self.fix(first.len())
            .map_err(|error| AdmissionError { id: *id, error })
    }

    /// The dimension fixed, if one is.
    fn dimension(&self) -> Option<usize> {
        Some(self.dimension.load(Ordering::Acquire)).filter(|d| *d > 0)
    }

    /// Fix the dimension at `dimension`, unless another was fixed before.
    fn fix(&self, dimension: usize) -> Result<(), VectorDomainError> {
        match self
            .dimension
            .compare_exchange(0, dimension, Ordering::AcqRel, Ordering::Acquire)
        {
            Err(fixed) if fixed != dimension => Err(VectorDomainError::DimensionMismatch {
                left: dimension,
                right: fixed,
            }),
            _ => Ok(()),
        }
    }

    /// Every partition, locked against its writers.
    fn locked(&self) -> Vec<std::sync::RwLockWriteGuard<'_, HnswIndex>> {
        self.shards
            .iter()
            .map(|shard| shard.write().unwrap_or_else(PoisonError::into_inner))
            .collect()
    }

    /// [`Layout::hold_to`], whatever was fixed by vectors that all left again.
    /// Declared in each graph as well: a batch admitted before and not
    /// inserted yet is refused there.
    fn hold_to(
        &self,
        dimension: usize,
        leaving: &[u64],
    ) -> Result<Option<usize>, VectorDomainError> {
        let mut graphs = self.locked();
        let mut other = self.dimension().filter(|other| *other != dimension);
        for graph in &mut graphs {
            other = hold_graph_to(graph, dimension, leaving)?.or(other);
        }
        self.dimension.store(dimension, Ordering::Release);
        Ok(other)
    }

    /// [`Layout::let_go_of_dimension`].
    fn let_go_of_dimension(&self) {
        let mut graphs = self.locked();
        if graphs.iter_mut().all(|graph| empty_afresh(graph)) {
            self.dimension.store(0, Ordering::Release);
        }
    }
}

/// What the catalog knows of the dimension of an index declared without one,
/// which takes that of its first vector (`LocalIndexStore::bound_dimension`).
/// Kept by the identity of the index, whichever generation is registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CatalogDimension {
    /// None that this member knows of: the catalog is asked.
    Open,
    /// The vectors stored before the index was created are being surveyed,
    /// and the first of them has this one.
    Surveyed(usize),
    /// Their survey failed here without an outcome in the catalog, and is not
    /// taken up again yet.
    Unended,
    /// The index took this one, for good.
    Bound(usize),
}

/// The dimension `config` declares, if it declares one.
fn declared_dimension(config: &crate::index::VectorIndexConfig) -> Option<usize> {
    (config.dimensions > 0).then_some(config.dimensions as usize)
}

/// Refuse the first of `items` an index of `metric` cannot take: non-finite,
/// empty, zero under cosine, or of a dimension other than `reference` (the
/// declared one, else the one the index fixed, else the first item's).
fn admit_all<'v>(
    metric: VectorMetric,
    mut reference: Option<usize>,
    items: impl IntoIterator<Item = (u64, &'v [f32])>,
) -> Result<(), AdmissionError> {
    for (id, vector) in items {
        coordinode_vector::metrics::exact::admit(vector, metric)
            .map_err(|error| AdmissionError { id, error })?;
        let dim = *reference.get_or_insert(vector.len());
        if dim != vector.len() {
            return Err(AdmissionError {
                id,
                error: VectorDomainError::DimensionMismatch {
                    left: vector.len(),
                    right: dim,
                },
            });
        }
    }
    Ok(())
}

/// The vectors one commit brings to the indexes of a registry, checked before
/// it lands so that every vector committed is one its index takes. No index
/// is changed.
pub(crate) struct CommittedVectors<'r> {
    registry: &'r VectorIndexRegistry,
    /// The first vector brought to each index that had no dimension yet, whose
    /// dimension the others of the commit are held to as well. Empty while
    /// every index has its own.
    first: Vec<FirstVector>,
    /// Whether the commit takes a dimension not taken yet from the catalog
    /// ([`Self::to_settle`]), not from what the graphs here reached.
    settling: bool,
    /// The indexes the commit itself drops: they hold its vectors to nothing.
    dropped: Vec<IndexId>,
}

/// The first vector one commit brings to an index without a dimension.
pub(crate) struct FirstVector {
    /// The label and property of the index.
    pub(crate) index: VectorIndexKey,
    /// The dimension of the vector.
    pub(crate) dimension: usize,
    /// The index, when the catalog is to say whether the vector fits it.
    settles: Option<IndexId>,
    /// The first node to come into the index with this commit.
    member: Option<NodeId>,
    /// The first node a change of what a type implies would bring into it
    /// once in force. Until then it fixes nothing.
    gained: Option<GainedNode>,
}

/// A node only a change not in force brings to an index.
pub(crate) struct GainedNode {
    /// The node.
    pub(crate) node: NodeId,
    /// The label it would come to carry, which the index covers.
    pub(crate) label: LabelId,
    /// The labels its record stores.
    pub(crate) stored: Vec<LabelId>,
}

impl<'r> CommittedVectors<'r> {
    pub(crate) fn new(registry: &'r VectorIndexRegistry) -> Self {
        Self {
            registry,
            first: Vec::new(),
            settling: false,
            dropped: Vec::new(),
        }
    }

    /// [`Self::new`] for a commit that settles with the catalog the dimension
    /// of each index that has none known here. What the graph of such an
    /// index holds decides nothing: it follows the commits, and a build may
    /// be filling it with vectors that will refuse the index itself. The
    /// commit drops the indexes `dropped`, registered here until it lands.
    pub(crate) fn settling(registry: &'r VectorIndexRegistry, dropped: Vec<IndexId>) -> Self {
        Self {
            settling: true,
            dropped,
            ..Self::new(registry)
        }
    }

    /// The registry of the indexes checked.
    pub(crate) fn registry(&self) -> &'r VectorIndexRegistry {
        self.registry
    }

    /// Check that the index of `(label, property)` can take `vector` beside
    /// those of the commit checked before. No index: nothing to check.
    ///
    /// # Errors
    ///
    /// The reason the index refuses the vector: non-finite, empty, zero under
    /// cosine, or of another dimension than the declared or established one,
    /// or, while there is none, than the commit's first.
    pub(crate) fn check(
        &mut self,
        label: &str,
        property: &str,
        vector: &[f32],
    ) -> Result<(), VectorDomainError> {
        let Some(index) = self.registry.admits(label, property, &self.dropped) else {
            return Ok(());
        };
        coordinode_vector::metrics::exact::admit(vector, index.metric)?;
        let of_dimension = |dimension: usize| {
            if dimension == vector.len() {
                return Ok(());
            }
            Err(VectorDomainError::DimensionMismatch {
                left: vector.len(),
                right: dimension,
            })
        };
        if let Some(declared) = index.declared {
            return of_dimension(declared);
        }
        let first = self
            .first
            .iter()
            .find(|first| first.index.0 == label && first.index.1 == property)
            .map(|first| first.dimension);
        let settles = index.settles.filter(|_| self.settling);
        let established = index.established.filter(|_| settles.is_none());
        // Both: another commit may have fixed the index's since the first.
        for dimension in [established, first].into_iter().flatten() {
            of_dimension(dimension)?;
        }
        if established.is_none() && first.is_none() {
            self.first.push(FirstVector {
                index: (label.to_string(), property.to_string()),
                dimension: vector.len(),
                settles,
                member: None,
                gained: None,
            });
        }
        Ok(())
    }

    /// Note that the vector just checked for the index of `(label, property)`
    /// comes into it with this commit, of the node `node` names: read only
    /// for the first one of an index whose dimension the catalog settles.
    ///
    /// # Errors
    ///
    /// Whatever `node` returns.
    pub(crate) fn brings_member<E>(
        &mut self,
        label: &str,
        property: &str,
        node: impl FnOnce() -> Result<NodeId, E>,
    ) -> Result<(), E> {
        if let Some(first) = self.first_to_settle(label, property)
            && first.member.is_none()
        {
            first.member = Some(node()?);
        }
        Ok(())
    }

    /// [`Self::brings_member`] for a node a change not in force would bring
    /// into the index.
    ///
    /// # Errors
    ///
    /// Whatever `node` returns.
    pub(crate) fn would_bring<E>(
        &mut self,
        label: &str,
        property: &str,
        node: impl FnOnce() -> Result<GainedNode, E>,
    ) -> Result<(), E> {
        if let Some(first) = self.first_to_settle(label, property)
            && first.gained.is_none()
        {
            first.gained = Some(node()?);
        }
        Ok(())
    }

    fn first_to_settle(&mut self, label: &str, property: &str) -> Option<&mut FirstVector> {
        self.first.iter_mut().find(|first| {
            first.settles.is_some() && first.index.0 == label && first.index.1 == property
        })
    }

    /// The indexes whose dimension this commit may fix, each with its first
    /// vector and the node that has it.
    pub(crate) fn to_settle(&self) -> impl Iterator<Item = (IndexId, &FirstVector, NodeId)> {
        self.first
            .iter()
            .filter_map(|first| Some((first.settles?, first, first.member?)))
    }

    /// The indexes this commit brings a vector to only if a change comes into
    /// force: one a member comes into as well is settled by that one, whose
    /// dimension every vector of the commit has.
    pub(crate) fn to_settle_if_in_force(
        &self,
    ) -> impl Iterator<Item = (IndexId, &FirstVector, &GainedNode)> {
        self.first
            .iter()
            .filter(|first| first.member.is_none())
            .filter_map(|first| Some((first.settles?, first, first.gained.as_ref()?)))
    }
}

/// Registry of active HNSW vector indexes.
///
/// Uses interior mutability (`RwLock`) so `register` / `unregister` can be
/// called via `&self`. This allows Cypher DDL (`CREATE VECTOR INDEX`) executed
/// from within the runner to update the live registry without requiring
/// a `&mut` reference through the `ExecutionContext`.
///
/// Holds live HNSW graph structures in memory. Each index corresponds
/// to an `IndexDefinition` with `index_type == Hnsw` persisted in the
/// schema partition. The HNSW graph itself is rebuilt from stored vectors
/// on startup and maintained incrementally during writes.
pub struct VectorIndexRegistry {
    /// Active HNSW indexes: (label, property) → live HNSW graph. Holds the
    /// Unsharded (single-partition) indexes; sharded labels live in
    /// [`Self::sharded`] instead and are absent from this map.
    indexes: RwLock<HashMap<VectorIndexKey, HnswHandle>>,
    /// Similarity-partitioned indexes: (label, property) → N per-partition
    /// HNSW handles + router. A key is in exactly one of `indexes` (Unsharded)
    /// or `sharded` (partitioned), never both. Empty unless a label was
    /// registered with a multi-partition router via [`Self::register_sharded`].
    /// Taken before `indexes` where both are held.
    sharded: RwLock<HashMap<VectorIndexKey, Arc<ShardedLayout>>>,
    /// Index definitions keyed by (label, property) for metadata lookup.
    /// Write-locked through a registration or its removal, and taken before
    /// every other lock here: never while one of them is held.
    definitions: RwLock<HashMap<VectorIndexKey, IndexDefinition>>,
    /// Per-index lifecycle + freshness signal. Held as an
    /// `Arc<HealthSignal>` so the read + serving path reads the current
    /// state and `indexed_hlc` watermark without taking the `indexes`
    /// write lock. Advanced by the oplog-tailing maintenance worker as it
    /// applies writes, and transitioned around rebuilds.
    health: RwLock<HashMap<VectorIndexKey, Arc<HealthSignal>>>,
    /// Optional persistent f32 truth tier backend. When set,
    /// callers obtain a `VectorTierHandle` via [`Self::tier_handle`]
    /// using pre-resolved `(label_id, property_id)` and pass it to
    /// [`Self::register_with_tier`]. The registry intentionally does
    /// NOT carry an interner reference — interning lives at the
    /// caller (executor, Database) so we never re-enter the same
    /// `parking_lot` RwLock from inside an active write transaction.
    tier_backend: Option<Arc<dyn VectorTierStorage>>,
    /// The truth tier each index was registered with, let go of when another
    /// takes its place: the two share their keys.
    tiers: RwLock<HashMap<VectorIndexKey, VectorTierHandle>>,
    /// The build that owns each generation's index right now, from the moment
    /// the index is registered for it until the build ends.
    ///
    /// A build is a task the index owns, not a detached thread: DROP, a
    /// replacing CREATE or rebuild, and database shutdown all stop it here
    /// and wait for it before touching the index. Without that ownership the
    /// build outlives the index it belongs to and keeps writing under
    /// whatever comes next. Keyed by generation, a build of a dropped index
    /// can never be taken for one of an index created later under the same
    /// name.
    builds: Arc<Mutex<HashMap<GenerationId, BuildEntry>>>,
    /// Retired-memory budget each graph gets (see
    /// [`Self::set_retired_bytes_budget`]).
    retired_bytes_budget: AtomicUsize,
    /// The writes the indexes have not folded, when a worker maintains them
    /// from the applied entries; a registry without one serves what it holds.
    coverage: RwLock<Option<Arc<IndexCoverage>>>,
    /// The interpretations of its label each index holds, recorded by what
    /// filled it; an index without a record answers every reader whole.
    selections: RwLock<HashMap<VectorIndexKey, selection::Selection>>,
    /// Numbers each change of a record in [`Self::selections`], so a pass
    /// begun under one record never finishes under another.
    revisions: std::sync::atomic::AtomicU64,
    /// Moves whenever a record in [`Self::selections`] changes, or one in
    /// [`Self::dimensions`] that a commit may be waiting for, and once an
    /// index registered, replaced or removed is seen so by every reader.
    /// Shared with the builds the registry starts, which outlive its borrow.
    held_changes: Arc<crate::index::selection::HeldChanges>,
    /// What the catalog said of each index declared without a dimension that
    /// is followed ([`Self::follow_dimension`]), beside the latest generation
    /// it was followed at. By identity, so nothing said of an index removed
    /// since reaches the one in its place, nor of the survey of an earlier
    /// generation a later one.
    dimensions: RwLock<HashMap<IndexId, (GenerationId, CatalogDimension)>>,
}

/// What a vector an index's graph holds says of the one the truth tier has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierState {
    /// The tier has the same: it was stored before the graph took it.
    MatchesGraph,
    /// The tier may have another: a repair took the nodes since, and the
    /// changes it met are not all in the graph yet.
    RepairedSince,
}

/// The build owning one generation's index.
///
/// Carries what it is building rather than looking it up: a build outlives the
/// registry entry for its index by exactly the window this type exists to
/// close, and a progress surface that went silent in that window would report
/// "no builds running" while one still holds the index.
struct BuildEntry {
    owner: Arc<BuildOwner>,
    /// How the index is named in progress reports.
    index: String,
    label: String,
    property: String,
}

impl BuildEntry {
    /// Stop this entry's owner, the table locked by the caller: an absorb,
    /// checking the flag under the same lock, then never moves the entry
    /// past the stop.
    fn stop(&self) -> Arc<BuildOwner> {
        self.owner.stop.store(true, Ordering::Relaxed);
        Arc::clone(&self.owner)
    }
}

/// One build, over one or more generations: the flag that stops it and the
/// signal that it let its indexes go.
struct BuildOwner {
    stop: Arc<AtomicBool>,
    released: Mutex<bool>,
    on_release: std::sync::Condvar,
}

impl BuildOwner {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            stop: Arc::new(AtomicBool::new(false)),
            released: Mutex::new(false),
            on_release: std::sync::Condvar::new(),
        })
    }

    /// Wait until the build has let its indexes go: it writes nothing to them
    /// afterwards.
    fn wait_released(&self) {
        let mut released = self.released.lock().unwrap_or_else(PoisonError::into_inner);
        while !*released {
            released = self
                .on_release
                .wait(released)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// A build's ownership of the indexes it fills, from their registration until
/// it is dropped.
///
/// Whoever registers an index for a build holds the claim, through the start
/// of the build to its end. A newer owner (a rebuild, a DROP, shutdown) stops
/// the claim's build and waits for the claim to be dropped before writing:
/// a build cancelled before it started never starts, and one cancelled while
/// it runs writes nothing more once its claim is gone.
#[must_use = "dropping the claim lets the index go: only its holder may build it"]
pub struct BuildClaim {
    builds: Arc<Mutex<HashMap<GenerationId, BuildEntry>>>,
    owner: Arc<BuildOwner>,
    token: BuildToken,
    generations: Vec<GenerationId>,
}

impl BuildClaim {
    /// The token the claimed build runs under: cancelled once a newer owner
    /// takes any of its indexes over.
    pub fn token(&self) -> &BuildToken {
        &self.token
    }

    /// Take `other`'s indexes into this claim, so one build fills them all
    /// under one token. False, and nothing taken, when `other` was already
    /// cancelled: its index belongs to whoever cancelled it.
    pub fn absorb(&mut self, mut other: BuildClaim) -> bool {
        let mut builds = self.builds.lock().unwrap_or_else(PoisonError::into_inner);
        // A cancel or a takeover stops an owner under this lock: one that
        // came first keeps `other`'s indexes, one that comes after finds
        // them under this claim and stops it.
        if other.owner.stop.load(Ordering::Relaxed) {
            return false;
        }
        for generation in other.generations.drain(..) {
            if let Some(entry) = builds.get_mut(&generation)
                && Arc::ptr_eq(&entry.owner, &other.owner)
            {
                entry.owner = Arc::clone(&self.owner);
                self.generations.push(generation);
            }
        }
        true
    }
}

impl Drop for BuildClaim {
    fn drop(&mut self) {
        {
            let mut builds = self.builds.lock().unwrap_or_else(PoisonError::into_inner);
            for generation in &self.generations {
                if builds
                    .get(generation)
                    .is_some_and(|entry| Arc::ptr_eq(&entry.owner, &self.owner))
                {
                    builds.remove(generation);
                }
            }
        }
        *self
            .owner
            .released
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = true;
        self.owner.on_release.notify_all();
    }
}

/// Handed to a backfill so it can tell whether it should still be running.
///
/// The build checks this between batches; a cancelled build stops scanning
/// and, critically, writes nothing further — neither its terminal state nor
/// its progress — so the index it was building is free to be dropped or
/// replaced the moment the cancel returns.
#[derive(Clone)]
pub struct BuildToken {
    own: Arc<AtomicBool>,
    /// The token of whoever runs the build on its own thread (a worker
    /// rebuilding its indexes), which stops the build too.
    within: Option<Arc<AtomicBool>>,
}

impl BuildToken {
    /// True once someone has asked this build to stop.
    pub fn is_cancelled(&self) -> bool {
        self.own.load(Ordering::Relaxed)
            || self
                .within
                .as_ref()
                .is_some_and(|within| within.load(Ordering::Relaxed))
    }

    /// Ask the build to stop. The registry does this for the builds it owns;
    /// whoever runs a build of its own (a worker rebuilding its indexes)
    /// stops it with this.
    pub fn cancel(&self) {
        self.own.store(true, Ordering::Relaxed);
    }
}

impl VectorIndexRegistry {
    /// Create an empty registry with no persistent vector tier.
    pub fn new() -> Self {
        Self {
            indexes: RwLock::new(HashMap::new()),
            sharded: RwLock::new(HashMap::new()),
            definitions: RwLock::new(HashMap::new()),
            health: RwLock::new(HashMap::new()),
            tier_backend: None,
            tiers: RwLock::new(HashMap::new()),
            builds: Arc::new(Mutex::new(HashMap::new())),
            retired_bytes_budget: AtomicUsize::new(DEFAULT_RETIRED_BYTES_BUDGET),
            coverage: RwLock::new(None),
            selections: RwLock::new(HashMap::new()),
            revisions: std::sync::atomic::AtomicU64::new(0),
            held_changes: Default::default(),
            dimensions: Default::default(),
        }
    }

    /// Create a registry whose indexes keep their vectors in the
    /// `Partition::VectorF32` truth tier too: whoever writes an index stores
    /// them there first ([`Self::store_vectors`]).
    ///
    /// The `engine` is shared with the rest of the embed / query
    /// stack, so the truth tier is in the same LSM. Label / property interning is the
    /// caller's job — pass resolved ids through [`Self::tier_handle`]
    /// at register time so the insert path never touches a shared
    /// interner lock.
    pub fn with_vector_tier(engine: Arc<StorageEngine>) -> Self {
        let backend: Arc<dyn VectorTierStorage> = Arc::new(LsmVectorTier::new(engine));
        Self {
            indexes: RwLock::new(HashMap::new()),
            sharded: RwLock::new(HashMap::new()),
            definitions: RwLock::new(HashMap::new()),
            health: RwLock::new(HashMap::new()),
            tier_backend: Some(backend),
            tiers: RwLock::new(HashMap::new()),
            builds: Arc::new(Mutex::new(HashMap::new())),
            retired_bytes_budget: AtomicUsize::new(DEFAULT_RETIRED_BYTES_BUDGET),
            coverage: RwLock::new(None),
            selections: RwLock::new(HashMap::new()),
            revisions: std::sync::atomic::AtomicU64::new(0),
            held_changes: Default::default(),
            dimensions: Default::default(),
        }
    }

    /// Learn from `coverage` which writes the indexes have not folded, so a
    /// search answers for them itself.
    pub fn set_coverage(&self, coverage: Arc<IndexCoverage>) {
        *self
            .coverage
            .write()
            .unwrap_or_else(PoisonError::into_inner) = Some(coverage);
    }

    /// Where searches learn the writes the indexes have not folded, if a
    /// worker maintains them.
    pub fn coverage(&self) -> Option<Arc<IndexCoverage>> {
        self.coverage
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The outstanding changes retained by the feed the indexes' worker
    /// follows ([`IndexCoverage::delta`]), [`IndexDelta::Unknown`] included;
    /// none when no worker maintains them.
    pub fn delta(&self, shard_id: u16) -> IndexDelta {
        match self.coverage() {
            Some(coverage) => coverage.delta(shard_id),
            None => IndexDelta::Nodes(Default::default()),
        }
    }

    /// Set the retired-memory budget of every vector index, those registered
    /// later included: the bytes of replaced neighbour lists an index lets
    /// wait for reclamation before its writers hold off (see
    /// [`HnswConfig::retired_bytes_budget`]). Takes effect on the next write.
    pub fn set_retired_bytes_budget(&self, bytes: usize) {
        self.retired_bytes_budget.store(bytes, Ordering::Relaxed);
        for handle in self.all_graphs() {
            if let Ok(graph) = handle.read() {
                graph.set_retired_bytes_budget(bytes);
            }
        }
    }

    /// The retired-memory budget new indexes get.
    pub fn retired_bytes_budget(&self) -> usize {
        self.retired_bytes_budget.load(Ordering::Relaxed)
    }

    /// Every graph the registry holds: each plain index and each partition
    /// of a partitioned one.
    fn all_graphs(&self) -> Vec<HnswHandle> {
        let mut graphs: Vec<HnswHandle> = self
            .indexes
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        for layout in self
            .sharded
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
        {
            graphs.extend(layout.shards.iter().cloned());
        }
        graphs
    }

    /// Publication and reclamation figures per `(label, property)`, summed
    /// over the partitions of a partitioned index (the oldest operation is
    /// the oldest of any partition). For the metrics a scrape samples.
    pub fn all_publication_stats(&self) -> Vec<(String, String, PublicationSnapshot)> {
        let sum = |graphs: &[HnswHandle]| {
            graphs
                .iter()
                .filter_map(|g| g.read().ok().map(|g| g.publication_stats()))
                .fold(PublicationSnapshot::default(), |acc, s| {
                    PublicationSnapshot {
                        retired_bytes: acc.retired_bytes + s.retired_bytes,
                        retired_lists: acc.retired_lists + s.retired_lists,
                        lost_cas: acc.lost_cas + s.lost_cas,
                        admission_waits: acc.admission_waits + s.admission_waits,
                        admission_wait: acc.admission_wait + s.admission_wait,
                        oldest_operation: acc.oldest_operation.max(s.oldest_operation),
                        retired_nodes: acc.retired_nodes + s.retired_nodes,
                        free_slots: acc.free_slots + s.free_slots,
                    }
                })
        };
        let mut out: Vec<(String, String, PublicationSnapshot)> = self
            .indexes
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|((label, property), handle)| {
                (
                    label.clone(),
                    property.clone(),
                    sum(std::slice::from_ref(handle)),
                )
            })
            .collect();
        out.extend(
            self.sharded
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
                .map(|((label, property), layout)| {
                    (label.clone(), property.clone(), sum(&layout.shards))
                }),
        );
        out
    }

    /// Build a [`VectorTierHandle`] from pre-resolved
    /// `(label_id, property_id)`. Returns `None` if no tier backend
    /// is configured. The IDs MUST be obtained by the caller from
    /// the same interner the storage layer uses for node properties
    /// — the registry holds no interner reference of its own.
    pub fn tier_handle(&self, label_id: u32, property_id: u32) -> Option<VectorTierHandle> {
        let backend = self.tier_backend.as_ref()?.clone();
        Some(VectorTierHandle::new(backend, label_id, property_id))
    }

    /// Register a new vector index with an empty HNSW graph and NO
    /// persistent tier wiring. Equivalent to
    /// `register_with_tier(def, None)`. The graph is in-RAM only —
    /// f32 originals are not persisted, suitable for tests and
    /// ad-hoc analytics.
    pub fn register(&self, def: IndexDefinition) {
        self.register_with_tier(def, None);
    }

    /// Register a new vector index with an empty HNSW graph and a
    /// caller-provided tier handle, `None` for an index of no truth tier.
    ///
    /// The caller is responsible for populating the index with
    /// existing vectors (see `bulk_insert`).
    ///
    /// Uses interior mutability — safe to call via `&self`.
    pub fn register_with_tier(&self, def: IndexDefinition, tier: Option<VectorTierHandle>) {
        if let Some(hnsw) = self.new_graph(&def) {
            let layout = Layout::Whole(hnsw);
            self.register_layout(def, (layout, tier), HealthSignal::new_ready());
        }
    }

    /// [`Self::register_with_tier`] for an index a build is about to fill:
    /// published already rebuilding, so neither a reader nor a writer ever
    /// takes the empty graph for a finished one.
    ///
    /// Returns the claim on the index's build when it registered: the index
    /// is that build's from here, though the build has not started, and a
    /// newer owner stops it through the claim. A generation already
    /// registered keeps its graph, its health signal and the build filling
    /// them, and the caller starts no build of its own: the statement that
    /// created the index and this member's catalog follower both register it.
    /// So does a later generation: generations are numbered upwards, and the
    /// caller read `def` before the index it names was replaced.
    pub fn register_for_build(
        &self,
        def: IndexDefinition,
        tier: Option<VectorTierHandle>,
    ) -> Option<BuildClaim> {
        let key = (def.label.clone(), def.property().to_string());
        // Held from the check to the insert, so two registrations of one
        // generation cannot both pass the check.
        let mut definitions = self
            .definitions
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if definitions
            .get(&key)
            .is_some_and(|registered| registered.generation >= def.generation)
        {
            return None;
        }
        let hnsw = self.new_graph(&def)?;
        // A build of this generation outliving its unregistered index fills
        // the graph that went with it, not the one registered here, and no
        // truth tier, let go of with that index: stopped, it is not waited
        // for under the definitions lock, which the build it waits for may
        // need.
        let claim = self.claim_entries(&[&def], None, |_| {});
        let health = HealthSignal::new_rebuilding();
        self.publish(&mut definitions, def, (Layout::Whole(hnsw), tier), health);
        drop(definitions);
        self.held_changes.changed();
        Some(claim)
    }

    /// Put an index in the place of whatever is registered under its key, of
    /// either layout, with nothing recorded yet of what it was filled with.
    ///
    /// `definitions` is the registry's own table, write-locked by the caller:
    /// a reader taking a graph with its signal ([`Self::serving`]) holds it
    /// too, and finds the index before this one or this one, never the graph
    /// of one with the signal of the other. Once the lock is let go the caller
    /// tells [`Self::held_changes`].
    fn publish(
        &self,
        definitions: &mut HashMap<VectorIndexKey, IndexDefinition>,
        def: IndexDefinition,
        (layout, tier): (Layout, Option<VectorTierHandle>),
        health: Arc<HealthSignal>,
    ) {
        let key = (def.label.clone(), def.property().to_string());
        self.forget_selection(&key);
        self.take_tier(&key, tier);
        if let Some((_, CatalogDimension::Bound(dimension))) = self.dimension_followed(&def) {
            layout.hold_to(dimension, &[], &health);
        }
        // The signal before the graph: whoever goes straight for a graph a
        // build is about to fill finds it rebuilding.
        self.health
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key.clone(), health);
        #[cfg(test)]
        while_registering();
        // The graph before the other layout's goes, so writes always have one
        // to go to.
        match layout {
            Layout::Whole(hnsw) => {
                self.indexes
                    .write()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(key.clone(), hnsw);
                self.sharded
                    .write()
                    .unwrap_or_else(PoisonError::into_inner)
                    .remove(&key);
            }
            Layout::Partitioned(layout) => {
                self.sharded
                    .write()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(key.clone(), layout);
                self.indexes
                    .write()
                    .unwrap_or_else(PoisonError::into_inner)
                    .remove(&key);
            }
        }
        let id = def.id;
        if let Some(previous) = definitions.insert(key, def)
            && previous.id != id
        {
            self.forget_dimension(previous.id);
        }
    }

    /// [`Self::publish`] for a caller holding no lock.
    fn register_layout(
        &self,
        def: IndexDefinition,
        layout: (Layout, Option<VectorTierHandle>),
        health: Arc<HealthSignal>,
    ) {
        let mut definitions = self
            .definitions
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        self.publish(&mut definitions, def, layout, health);
        drop(definitions);
        self.held_changes.changed();
    }

    /// Take the indexes of `defs` over for a build run by the caller on its
    /// own thread, under `within`, which stops it too: every build owning one
    /// of them is stopped and waited for first, so nothing but this build
    /// writes them while the claim is held.
    pub fn claim_build(&self, defs: &[&IndexDefinition], within: &BuildToken) -> BuildClaim {
        self.claim_entries(defs, Some(Arc::clone(&within.own)), |previous| {
            previous.wait_released();
        })
    }

    /// Enter one owner for `defs`' generations. A generation owned already
    /// has its owner stopped under the table's lock, then handed to
    /// `take_over` with the table unlocked.
    fn claim_entries(
        &self,
        defs: &[&IndexDefinition],
        within: Option<Arc<AtomicBool>>,
        take_over: impl Fn(&BuildOwner),
    ) -> BuildClaim {
        let owner = BuildOwner::new();
        let token = BuildToken {
            own: Arc::clone(&owner.stop),
            within,
        };
        let mut generations = Vec::with_capacity(defs.len());
        for def in defs {
            loop {
                let previous = {
                    let mut builds = self.builds.lock().unwrap_or_else(PoisonError::into_inner);
                    match builds.get(&def.generation) {
                        Some(entry) => entry.stop(),
                        None => {
                            builds.insert(
                                def.generation,
                                BuildEntry {
                                    owner: Arc::clone(&owner),
                                    index: def.to_string(),
                                    label: def.label.clone(),
                                    property: def.property().to_string(),
                                },
                            );
                            break;
                        }
                    }
                };
                take_over(&previous);
                let mut builds = self.builds.lock().unwrap_or_else(PoisonError::into_inner);
                // Taken over without waiting: the previous owner's claim
                // leaves this entry alone when it is dropped.
                if builds
                    .get(&def.generation)
                    .is_some_and(|entry| Arc::ptr_eq(&entry.owner, &previous))
                {
                    builds.remove(&def.generation);
                }
            }
            generations.push(def.generation);
        }
        BuildClaim {
            builds: Arc::clone(&self.builds),
            owner,
            token,
            generations,
        }
    }

    /// Let go of the truth tier of the index under `key`, which another takes
    /// the place of with `tier`, or none.
    fn take_tier(&self, key: &VectorIndexKey, tier: Option<VectorTierHandle>) {
        let mut tiers = self.tiers.write().unwrap_or_else(PoisonError::into_inner);
        let before = match tier {
            Some(tier) => tiers.insert(key.clone(), tier),
            None => tiers.remove(key),
        };
        drop(tiers);
        if let Some(before) = before {
            before.let_go();
        }
    }

    /// What whoever fills the index of `(label, property)` writes, all of one
    /// registration: its graph, its health signal and its truth tier.
    pub fn graph_to_fill(
        &self,
        label: &str,
        property: &str,
    ) -> Option<(HnswHandle, Arc<HealthSignal>, Option<VectorTierHandle>)> {
        let key = (label.to_string(), property.to_string());
        // Held until all of it is taken (see `publish`).
        let _definitions = self
            .definitions
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        let graph = self
            .indexes
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned()?;
        let health = self
            .health
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned()?;
        let tier = self
            .tiers
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        Some((graph, health, tier))
    }

    /// An empty graph for `def`, or `None` when `def` is not a vector index.
    fn new_graph(&self, def: &IndexDefinition) -> Option<HnswHandle> {
        let Some(config) = def.vector_config.as_ref() else {
            tracing::error!("register called with non-vector IndexDefinition: {def}");
            return None;
        };
        // A build inserts into the graph itself: over stored vectors of
        // another dimension it must be refused, not take the first one's.
        let hnsw = HnswIndex::new_of_dimension(
            self.hnsw_config_from(config, def.property()),
            declared_dimension(config),
        );
        Some(Arc::new(RwLock::new(hnsw)))
    }

    /// Build the [`HnswConfig`] for an index from its vector config + property
    /// name. Shared by the Unsharded ([`Self::register_with_tier`]) and sharded
    /// ([`Self::register_sharded`]) registration paths so every per-partition
    /// graph uses identical parameters.
    fn hnsw_config_from(
        &self,
        config: &crate::index::VectorIndexConfig,
        property: &str,
    ) -> HnswConfig {
        HnswConfig {
            m: config.m,
            m_max0: config.m * 2,
            ef_construction: config.ef_construction,
            ef_search: config.ef_search.unwrap_or(200),
            metric: config.metric,
            max_dimensions: config.dimensions,
            quantization: config.quantization,
            rerank_candidates: config.rerank_candidates.unwrap_or(100),
            calibration_threshold: 1000,
            offload_vectors: config.offload_vectors,
            property_name: property.to_string(),
            max_elements: 1_000_000,
            retired_bytes_budget: self.retired_bytes_budget(),
            ..HnswConfig::default()
        }
    }

    /// Register a similarity-partitioned vector index: one empty HNSW graph per
    /// partition, routed by `router`. The label is stored with the partitioned
    /// indexes, not the plain ones; the build path distributes vectors via
    /// [`VectorShardRouter::assign`] (closure replication may write a boundary
    /// vector to several partitions) and search scatter-gathers via
    /// [`VectorShardRouter::route`] (adaptive fan-out), merging by ascending
    /// score with dedup-by-id.
    ///
    /// `router.n_partitions()` graphs are created. The per-partition graphs are
    /// in-RAM (truth-tier wiring for the sharded path is a follow-up); the
    /// router (the partitioning intelligence) is injected, so the EE centroid
    /// router plugs in here without the registry depending on EE.
    ///
    /// Uses interior mutability — safe to call via `&self`.
    pub fn register_sharded(&self, def: IndexDefinition, router: Arc<dyn VectorShardRouter>) {
        let Some(config) = def.vector_config.as_ref() else {
            tracing::error!("register_sharded called with non-vector IndexDefinition: {def}");
            return;
        };
        let n = router.n_partitions().max(1);
        let metric = config.metric;
        let declared = declared_dimension(config);
        let shards: Vec<HnswHandle> = (0..n)
            .map(|_| {
                Arc::new(RwLock::new(HnswIndex::new_of_dimension(
                    self.hnsw_config_from(config, def.property()),
                    declared,
                )))
            })
            .collect();

        let layout = Layout::Partitioned(Arc::new(ShardedLayout {
            shards,
            router,
            metric,
            declared: declared.is_some(),
            dimension: AtomicUsize::new(declared.unwrap_or(0)),
        }));
        self.register_layout(def, (layout, None), HealthSignal::new_ready());
    }

    /// Whether `(label, property)` is a similarity-partitioned (sharded) index.
    /// When `true`, build / search / insert route through the per-partition
    /// layout; when `false`, the single-graph Unsharded path is used,
    /// bit-identical to a registry with no sharding.
    pub fn is_sharded(&self, label: &str, property: &str) -> bool {
        self.sharded
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&(label.to_string(), property.to_string()))
    }

    /// Fold one partition's hits into the cross-partition best-by-id map,
    /// keeping the minimum score (closest occurrence) for an id seen in more
    /// than one partition (closure replication). `SearchResult.score` is a
    /// distance, so smaller wins.
    fn accumulate_best(best: &mut HashMap<u64, f64>, results: Vec<SearchResult>) {
        for r in results {
            best.entry(r.id)
                .and_modify(|s| {
                    // Exact scores are finite: plain comparison is total here.
                    if r.score < *s {
                        *s = r.score;
                    }
                })
                .or_insert(r.score);
        }
    }

    /// Materialise the merged best-by-id map into the final top-`k`: ascending
    /// by score (distance), equal scores by id, truncated to `k`. The map's
    /// iteration order is arbitrary, so the id tie-break is what makes the
    /// merge return the same results on every run.
    fn finalize_merge(best: HashMap<u64, f64>, k: usize) -> Vec<SearchResult> {
        let mut out: Vec<SearchResult> = best
            .into_iter()
            .map(|(id, score)| SearchResult { id, score })
            .collect();
        out.sort_by(|a, b| {
            coordinode_vector::metrics::exact::ranked_order(a.score, a.id, b.score, b.id)
        });
        out.truncate(k);
        out
    }

    /// Scatter-gather search over a sharded layout: route the query to its
    /// partitions, search each routed partition for `k`, then merge by
    /// ascending score keeping the best occurrence of each id (a vector
    /// replicated across partitions by closure replication appears once).
    /// `loader` is forwarded to each partition for disk-backed f32 rerank.
    fn search_sharded<M: Meter>(
        &self,
        layout: &ShardedLayout,
        query: &[f32],
        k: usize,
        (loader, admits): SearchWith<'_>,
        meter: &mut M,
    ) -> Result<Vec<SearchResult>, SearchError<M::Stop>> {
        let parts = layout.router.route(query, layout.shards.len());
        let mut best: HashMap<u64, f64> = HashMap::new();
        for &p in &parts {
            let Some(handle) = layout.shards.get(p as usize) else {
                continue;
            };
            let Ok(hnsw) = handle.read() else {
                continue;
            };
            let results = match (admits, loader) {
                (Some(admits), _) => hnsw.search_admitting_metered(query, k, admits, meter)?,
                (None, Some(l)) => hnsw.search_with_loader_metered(query, k, l, meter)?,
                (None, None) => hnsw.search_metered(query, k, meter)?,
            };
            meter
                .scratch(merged_bytes(&results))
                .map_err(SearchError::Stopped)?;
            Self::accumulate_best(&mut best, results);
        }
        Ok(Self::finalize_merge(best, k))
    }

    /// Distribute a batch of vectors into a sharded layout: group by assigned
    /// partition (closure replication clones a boundary vector into each), then
    /// `insert_batch` once per partition under a single write lock. Returns the
    /// number of distinct vectors (not insertions). Reused by the build and
    /// incremental-write paths.
    ///
    /// # Errors
    ///
    /// The first vector a partition cannot take. Every vector is checked
    /// before any partition is written, so a refused batch changes none.
    fn insert_batch_sharded(
        layout: &ShardedLayout,
        items: Vec<(u64, Vec<f32>)>,
    ) -> Result<usize, AdmissionError> {
        let n = layout.shards.len();
        // Routing reads the vector, so the whole batch is checked first,
        // against the one dimension every partition shares.
        layout.admit(&items)?;
        let mut per_shard: Vec<Vec<(u64, Vec<f32>)>> = (0..n).map(|_| Vec::new()).collect();
        let count = items.len();
        for (id, vec) in items {
            for &p in &layout.router.assign(&vec) {
                if (p as usize) < n {
                    per_shard[p as usize].push((id, vec.clone()));
                }
            }
        }
        for (p, batch) in per_shard.into_iter().enumerate() {
            if batch.is_empty() {
                continue;
            }
            insert_many(&layout.shards[p], batch)?;
        }
        Ok(count)
    }

    /// Register an index with a pre-built HNSW graph (e.g. after rebuild).
    ///
    /// Uses interior mutability — safe to call via `&self`.
    ///
    /// # Errors
    ///
    /// The graph's vectors have another dimension than `def` declares, so it
    /// could take none of the declared one. Nothing is registered: an index
    /// already there under the name goes on serving.
    pub fn register_with_index(
        &self,
        def: IndexDefinition,
        mut hnsw: HnswIndex,
    ) -> Result<(), VectorDomainError> {
        hnsw.declare_dimension(def.vector_config.as_ref().and_then(declared_dimension))?;
        hnsw.set_retired_bytes_budget(self.retired_bytes_budget());
        let layout = Layout::Whole(Arc::new(RwLock::new(hnsw)));
        self.register_layout(def, (layout, None), HealthSignal::new_ready());
        Ok(())
    }

    /// Unregister a vector index.
    ///
    /// Uses interior mutability — safe to call via `&self`.
    pub fn unregister(&self, label: &str, property: &str) {
        let key = (label.to_string(), property.to_string());
        // Held to the end, as in `publish`.
        let mut definitions = self
            .definitions
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        self.remove(&mut definitions, &key);
        drop(definitions);
        self.held_changes.changed();
    }

    /// [`Self::unregister`] the index `id`, whatever it is registered under:
    /// one created since under the same label and property stays. Returns
    /// whether it was registered.
    pub fn unregister_index(&self, id: IndexId) -> bool {
        let mut definitions = self
            .definitions
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let key = definitions
            .iter()
            .find(|(_, def)| def.id == id)
            .map(|(key, _)| key.clone());
        match &key {
            Some(key) => self.remove(&mut definitions, key),
            // Followed, and its registration never came.
            None => self.forget_dimension(id),
        }
        drop(definitions);
        self.held_changes.changed();
        key.is_some()
    }

    /// Let go of the index `id`, whose definition the catalog no longer has:
    /// stop the build filling it, wait for that build to leave it, and
    /// [unregister](Self::unregister_index) it. Returns whether it was
    /// registered. Only once the definition is gone: a build stopped while
    /// its index stands takes that for a failure and withdraws the index.
    pub fn let_go(&self, id: IndexId) -> bool {
        let generation = self
            .definitions
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .find(|def| def.id == id)
            .map(|def| def.generation);
        if let Some(generation) = generation {
            self.cancel_build(generation);
        }
        self.unregister_index(id)
    }

    /// Take the index under `key` out of every table, `definitions` being
    /// write-locked by the caller, who tells [`Self::held_changes`] once the
    /// lock is let go: a commit may be waiting for its dimension, and a read
    /// for the graph.
    fn remove(
        &self,
        definitions: &mut HashMap<VectorIndexKey, IndexDefinition>,
        key: &VectorIndexKey,
    ) {
        self.forget_selection(key);
        self.take_tier(key, None);
        self.indexes
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key);
        self.sharded
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key);
        self.health
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key);
        if let Some(def) = definitions.remove(key) {
            self.forget_dimension(def.id);
        }
    }

    /// Follow the dimension of the index `id` no more.
    fn forget_dimension(&self, id: IndexId) {
        self.dimensions
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&id);
    }

    /// Get a handle to the HNSW index for a (label, property) pair.
    pub fn get(&self, label: &str, property: &str) -> Option<HnswHandle> {
        self.indexes
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&(label.to_string(), property.to_string()))
            .cloned()
    }

    /// What the index of `(label, property)` answers from now, taken before
    /// its readiness is judged and compared after a search by
    /// [`Self::still_serves`].
    pub(crate) fn serving(&self, label: &str, property: &str) -> Serving {
        let key = (label.to_string(), property.to_string());
        // Held until all of it is taken: what is found is of one registration
        // (see `publish`).
        let definitions = self
            .definitions
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        let policy = definitions.get(&key).map(|def| def.online_during_build);
        let whole = self
            .indexes
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        // An index is of one layout. The partitions of one are registered
        // together: the first names them all.
        let graph = whole.or_else(|| {
            self.sharded
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&key)
                .and_then(|layout| layout.shards.first().cloned())
        });
        let health = self
            .health
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned();
        Serving {
            graph,
            filled: self.filled_at(&key),
            policy,
            following: false,
            health,
        }
    }

    /// Whether the index of `(label, property)` no longer answers from the
    /// graph of `judged`: another took its place, or none did.
    pub(crate) fn replaced(&self, (label, property): (&str, &str), judged: &Serving) -> bool {
        !self.serving(label, property).one_graph(judged)
    }

    /// The definition `judged` was registered by; `None` once it is
    /// [`Self::replaced`].
    pub(crate) fn definition_of(
        &self,
        index: (&str, &str),
        judged: &Serving,
    ) -> Option<IndexDefinition> {
        // In this order: a graph still in place was so when the definition
        // was read.
        let definition = self.get_definition(index.0, index.1)?;
        (!self.replaced(index, judged)).then_some(definition)
    }

    /// Whether a search made since `judged` was taken, and found in the state
    /// `before`, met what that state is of: the graph judged, not one
    /// registered in its place, holding what it held then, and, when it is to
    /// answer as a ready one, not being filled again. An answer the policy
    /// lets a read take from a graph being filled stands as that, whatever
    /// the filling reached since; what a failed filling left never does.
    /// Says nothing of the commits the graph followed meanwhile.
    pub(crate) fn still_serves(
        &self,
        (label, property): (&str, &str),
        judged: &Serving,
        before: Option<&IndexHealthState>,
    ) -> bool {
        let now = self.serving(label, property);
        if !now.one_graph(judged) || now.filled != judged.filled {
            return false;
        }
        let partial = judged.policy == Some(OnlineDuringBuild::PartialRecall);
        match before {
            Some(IndexHealthState::Rebuilding { .. }) if partial => true,
            Some(IndexHealthState::Offline { .. }) => false,
            _ => now.health().is_none_or(|s| s.is_ready()),
        }
    }

    /// Lock-free handle to a (label, property) index's lifecycle + freshness
    /// signal. `None` when no such index exists. Cloning the
    /// `Arc` lets the serving path read state without the `indexes` lock.
    pub fn health_handle(&self, label: &str, property: &str) -> Option<Arc<HealthSignal>> {
        self.health
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&(label.to_string(), property.to_string()))
            .cloned()
    }

    /// Current lifecycle state + freshness watermark of a (label, property)
    /// index. `None` when no such index exists. This is what the gRPC
    /// response metadata, EXPLAIN output, and Prometheus exporter read.
    pub fn health_snapshot(&self, label: &str, property: &str) -> Option<IndexHealthState> {
        self.health_handle(label, property).map(|h| h.snapshot())
    }

    /// Transition a single index to `Ready` (e.g. after a rebuild completes).
    /// No-op when the index is unknown.
    pub fn mark_health_ready(&self, label: &str, property: &str) {
        if let Some(h) = self.health_handle(label, property) {
            h.mark_ready();
        }
    }

    /// Report rebuild progress for a single index, transitioning it to
    /// `Rebuilding`. No-op when the index is unknown.
    pub fn report_health_rebuild(&self, label: &str, property: &str, progress: f32, eta_ms: u64) {
        if let Some(h) = self.health_handle(label, property) {
            h.report_rebuild_progress(progress, eta_ms);
        }
    }

    /// Whether a running build, not the writer, is responsible for folding
    /// writes into this index right now.
    ///
    /// While an index is being built the writer skips it: the build is
    /// scanning and draining in batches, which encodes and links far cheaper
    /// per vector than a write at a time, and it will pick this write up in
    /// its next drain pass anyway. Doing both would pay the expensive path
    /// during exactly the window the batched path exists for. Readers see the
    /// partial index under the documented rebuild policy until the build ends.
    fn build_owns_writes(&self, label: &str, property: &str) -> bool {
        self.health_handle(label, property)
            .is_some_and(|h| h.build_owns_writes())
    }

    /// Mint a cancellation token for a build run by its caller that owns no
    /// index of the registry: a worker's stop, a test's build.
    pub fn new_build_token(&self) -> BuildToken {
        BuildToken {
            own: Arc::new(AtomicBool::new(false)),
            within: None,
        }
    }

    /// Start the build `claim` owns on a thread named `thread`. `build` runs
    /// with the claim's token, and the claim is let go once it returns.
    ///
    /// A claim a newer owner cancelled before this start runs no build: the
    /// index is that owner's, and a build starting now would fill it under
    /// what it was given at registration.
    ///
    /// A build that left a freshness claim it could not check has the
    /// maintainer look at the catalog, which publishes it.
    ///
    /// # Errors
    ///
    /// The thread could not be spawned; the claim is let go.
    pub fn spawn_build(
        &self,
        claim: BuildClaim,
        thread: String,
        build: impl FnOnce(BuildToken) + Send + 'static,
    ) -> std::io::Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        before_start(claim.token());
        let built = self.signals_of(&claim);
        let held_changes = Arc::clone(&self.held_changes);
        std::thread::Builder::new().name(thread).spawn(move || {
            let token = claim.token().clone();
            if token.is_cancelled() {
                // What the build holds (the engine among it) goes before
                // the claim, whose release tells a waiting owner it is gone.
                drop(build);
            } else {
                build(token);
            }
            // Let go first: a look finding the index still owned by a build
            // takes it for one to be rebuilt after a change.
            drop(claim);
            if built.iter().any(|health| health.claim_left().is_some()) {
                held_changes.look();
            }
        })?;
        Ok(())
    }

    /// The freshness signals of the indexes `claim` owns.
    fn signals_of(&self, claim: &BuildClaim) -> Vec<Arc<HealthSignal>> {
        let builds = self.builds.lock().unwrap_or_else(PoisonError::into_inner);
        let named: Vec<(String, String)> = claim
            .generations
            .iter()
            .filter_map(|generation| builds.get(generation))
            .map(|entry| (entry.label.clone(), entry.property.clone()))
            .collect();
        drop(builds);
        named
            .iter()
            .filter_map(|(label, property)| self.health_handle(label, property))
            .collect()
    }

    /// Whether a build owns `generation`'s index: registered for it, or
    /// running, and not yet ended.
    pub fn is_building(&self, generation: GenerationId) -> bool {
        self.builds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&generation)
    }

    /// Stop the build owning `generation`'s index and wait for it to let the
    /// index go.
    ///
    /// Returns whether a build owned it. On return the build has stopped
    /// touching the index AND its persisted definition, which is what lets a
    /// caller drop or replace the index immediately afterwards without racing
    /// a write it cannot see. A cancel arriving while another one waits for
    /// the same build waits for it too.
    pub fn cancel_build(&self, generation: GenerationId) -> bool {
        let owner = self
            .builds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&generation)
            .map(BuildEntry::stop);
        let Some(owner) = owner else {
            return false;
        };
        #[cfg(any(test, feature = "test-hooks"))]
        before_cancel_wait();
        // Its claim removes the entry as it lets the index go.
        owner.wait_released();
        true
    }

    /// Stop every build and wait for each. Used on shutdown, where a build
    /// left running would keep writing into an engine that is closing.
    pub fn cancel_all_builds(&self) {
        let owners: Vec<Arc<BuildOwner>> = self
            .builds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .map(BuildEntry::stop)
            .collect();
        for owner in owners {
            owner.wait_released();
        }
    }

    /// Names of the indexes whose builds own them right now.
    pub fn running_builds(&self) -> Vec<String> {
        self.builds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .map(|h| h.index.clone())
            .collect()
    }

    /// Every backfill running right now, with the live progress of the index
    /// it is building.
    ///
    /// One node's answer: an index partitioned across nodes reports a build
    /// per node, and it is the coordinator that aggregates them into the
    /// cluster-wide picture. The progress comes from the same atomic signal
    /// the search path reads, so asking costs no lock on the build.
    pub fn build_progress(&self) -> Vec<(String, String, String, Option<IndexHealthState>)> {
        let running: Vec<(String, String, String)> = self
            .builds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .map(|h| (h.index.clone(), h.label.clone(), h.property.clone()))
            .collect();
        running
            .into_iter()
            .map(|(name, label, property)| {
                let state = self.health_snapshot(&label, &property);
                (name, label, property, state)
            })
            .collect()
    }

    /// Mark a single index `Offline` with a reason. No-op when unknown.
    pub fn mark_health_offline(&self, label: &str, property: &str, reason: impl Into<String>) {
        if let Some(h) = self.health_handle(label, property) {
            h.mark_offline(reason);
        }
    }

    /// Snapshot the health of every registered index as `(label, property,
    /// state)`. Used by the metrics exporter to publish per-index serving
    /// state and freshness-lag gauges each scrape interval.
    pub fn all_health(&self) -> Vec<(String, String, IndexHealthState)> {
        self.health
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|((label, property), h)| (label.clone(), property.clone(), h.snapshot()))
            .collect()
    }

    /// Update the in-memory state of a registered index without touching
    /// the persisted schema record. Called by the background backfill
    /// thread after `save_index_state` so reader-side state checks can
    /// answer without going to disk. Returns `true` when an index was
    /// updated, `false` if no entry exists for the given (label, property).
    pub fn set_state(&self, label: &str, property: &str, state: crate::index::IndexState) -> bool {
        let mut defs = self
            .definitions
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(def) = defs.get_mut(&(label.to_string(), property.to_string())) {
            def.state = state;
            true
        } else {
            false
        }
    }

    /// Quick read-side lookup: returns the live state and policy together
    /// with the HNSW handle so a caller can decide whether to proceed,
    /// wait, or error out without a separate `get_definition` call.
    pub fn policy_state(
        &self,
        label: &str,
        property: &str,
    ) -> Option<(
        crate::index::IndexState,
        crate::index::OnlineDuringBuild,
        HnswHandle,
    )> {
        let defs = self
            .definitions
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        let key = (label.to_string(), property.to_string());
        let def = defs.get(&key)?;
        let state = def.state.clone();
        let policy = def.online_during_build;
        drop(defs);
        let handle = self.get(label, property)?;
        Some((state, policy, handle))
    }

    /// Get the index definition for a (label, property) pair.
    pub fn get_definition(&self, label: &str, property: &str) -> Option<IndexDefinition> {
        self.definitions
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&(label.to_string(), property.to_string()))
            .cloned()
    }

    /// List all registered vector indexes for a given label.
    pub fn indexes_for_label(&self, label: &str) -> Vec<(String, HnswHandle)> {
        self.indexes
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|((l, _), _)| l == label)
            .map(|((_, p), h)| (p.clone(), h.clone()))
            .collect()
    }

    /// Check if a vector index exists for a (label, property), in either the
    /// Unsharded or the sharded layout.
    pub fn has_index(&self, label: &str, property: &str) -> bool {
        let key = (label.to_string(), property.to_string());
        self.sharded
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&key)
            || self
                .indexes
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .contains_key(&key)
    }

    /// Number of registered vector indexes (Unsharded + sharded). A sharded
    /// label counts once, not once per partition.
    pub fn len(&self) -> usize {
        self.sharded
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
            + self
                .indexes
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .len()
    }

    /// Whether the registry is empty (no Unsharded and no sharded indexes).
    pub fn is_empty(&self) -> bool {
        self.sharded
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
            && self
                .indexes
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty()
    }

    /// Iterate over all registered index definitions, calling `f` for each.
    ///
    /// Used during startup to rebuild HNSW graphs from stored vectors.
    pub fn for_each_definition(&self, mut f: impl FnMut(&IndexDefinition)) {
        let defs = self
            .definitions
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        for def in defs.values() {
            f(def);
        }
    }

    /// Collect all index definitions into a `Vec`.
    pub fn all_definitions(&self) -> Vec<IndexDefinition> {
        self.definitions
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .cloned()
            .collect()
    }

    /// Whether a vector index is registered for `label`.
    pub fn indexes_label(&self, label: &str) -> bool {
        self.definitions
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .keys()
            .any(|(l, _)| l == label)
    }

    /// Property names of every vector index registered for `label`.
    /// Empty when the label has no vector indexes — callers use this
    /// as a cheap pre-filter before decoding replicated node records.
    pub fn indexed_properties(&self, label: &str) -> Vec<String> {
        self.definitions
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .keys()
            .filter(|(l, _)| l == label)
            .map(|(_, p)| p.clone())
            .collect()
    }

    /// The graphs of the index of `(label, property)` as one registration left
    /// them, for a write to be judged by and to go to whatever replaces the
    /// index meanwhile. `None` without an index.
    fn layout(&self, label: &str, property: &str) -> Option<Layout> {
        self.layout_of(&(label.to_string(), property.to_string()))
    }

    /// [`Self::layout`] of the index registered under `key`.
    fn layout_of(&self, key: &VectorIndexKey) -> Option<Layout> {
        // Held over the other table too: an index changing its layout is put
        // in one before it leaves the other, and would be missed in both.
        let sharded = self.sharded.read().unwrap_or_else(PoisonError::into_inner);
        if let Some(layout) = sharded.get(key) {
            return Some(Layout::Partitioned(Arc::clone(layout)));
        }
        self.indexes
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(key)
            .map(|graph| Layout::Whole(Arc::clone(graph)))
    }

    /// What the index of `(label, property)` holds a vector to, of one
    /// registration. `None` without an index, or with one among `dropped`.
    fn admits(&self, label: &str, property: &str, dropped: &[IndexId]) -> Option<Admission> {
        let key = (label.to_string(), property.to_string());
        // The graphs with the identity they were registered under: what the
        // catalog says of that index, never of one that took its place.
        let (layout, catalog) = {
            let definitions = self
                .definitions
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            let def = definitions
                .get(&key)
                .filter(|def| !dropped.contains(&def.id))?;
            (self.layout_of(&key)?, self.dimension_followed(def))
        };
        #[cfg(test)]
        while_admitting();
        let (metric, declared, established) = match layout {
            Layout::Partitioned(layout) => {
                let dimension = layout.dimension();
                (
                    layout.metric,
                    dimension.filter(|_| layout.declared),
                    dimension.filter(|_| !layout.declared),
                )
            }
            Layout::Whole(graph) => {
                let graph = graph.read().ok()?;
                (
                    graph.config().metric,
                    graph.declared_dimension(),
                    graph.dimension(),
                )
            }
        };
        Some(match catalog {
            // The graphs follow the commits: the catalog decides, whatever
            // they reached.
            Some((_, CatalogDimension::Bound(bound))) => Admission {
                metric,
                declared: Some(bound),
                established: None,
                settles: None,
            },
            followed => Admission {
                metric,
                declared,
                established: established.filter(|_| declared.is_none()),
                settles: followed.map(|(id, _)| id),
            },
        })
    }

    /// What is known here of the dimension of `def`, when this registry
    /// follows it ([`Self::follow_dimension`]).
    fn dimension_followed(&self, def: &IndexDefinition) -> Option<(IndexId, CatalogDimension)> {
        if !coordinode_modality::takes_first_dimension(def) {
            return None;
        }
        self.dimension_of(def.id).map(|known| (def.id, known))
    }

    /// Follow what the catalog says of the dimension of `def`, declared
    /// without one, from before its registration to its removal: a commit
    /// with a vector of it is judged by the catalog, not by what the graphs
    /// here reached. An index that declares its dimension has nothing to
    /// follow. What is known of the generation of `def` stays, a survey that
    /// failed before the index was registered too; of an earlier one only a
    /// dimension taken does. A definition read before a later generation was
    /// followed changes nothing.
    pub fn follow_dimension(&self, def: &IndexDefinition) {
        self.follow(def, false);
    }

    /// [`Self::follow_dimension`] as a survey of the vectors stored for `def`
    /// begins: what one before it met, or that it did not end, is forgotten.
    pub(crate) fn survey_begins(&self, def: &IndexDefinition) {
        self.follow(def, true);
    }

    fn follow(&self, def: &IndexDefinition, surveyed_anew: bool) {
        if !coordinode_modality::takes_first_dimension(def) {
            return;
        }
        self.dimensions
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(def.id)
            .and_modify(|(generation, known)| {
                // Generations are numbered upwards.
                if def.generation < *generation {
                    return;
                }
                let afresh = surveyed_anew || def.generation > *generation;
                *generation = def.generation;
                if afresh && !matches!(known, CatalogDimension::Bound(_)) {
                    *known = CatalogDimension::Open;
                }
            })
            .or_insert((def.generation, CatalogDimension::Open));
    }

    /// What is known here of the dimension of the index `id`; `None` when it
    /// is not followed.
    pub(crate) fn dimension_of(&self, id: IndexId) -> Option<CatalogDimension> {
        self.dimensions
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .map(|(_, known)| *known)
    }

    /// Tell the commits waiting for the survey of `def` that its executor
    /// here failed without an outcome, whether the index has a graph
    /// registered yet or not: one registered later meets it. Nothing for a
    /// generation not followed or no longer the latest, or of an index whose
    /// dimension is taken.
    pub(crate) fn survey_unended(&self, def: &IndexDefinition) {
        self.tell_of_survey(def, |known| {
            (!matches!(known, CatalogDimension::Bound(_))).then_some(CatalogDimension::Unended)
        });
    }

    /// Tell the commits waiting for the survey of `def` that the first
    /// vector it read has `dimension`: one of the same need not wait for the
    /// rest. Nothing for a generation not followed or no longer the latest.
    pub(crate) fn survey_met(&self, def: &IndexDefinition, dimension: usize) {
        self.tell_of_survey(def, |known| {
            (known == CatalogDimension::Open).then_some(CatalogDimension::Surveyed(dimension))
        });
    }

    /// Put what `told` makes of what is known of the index `def` in its
    /// place, while it is followed at the generation of `def`, and wake the
    /// commits held by it; `None` leaves both.
    fn tell_of_survey(
        &self,
        def: &IndexDefinition,
        told: impl FnOnce(CatalogDimension) -> Option<CatalogDimension>,
    ) {
        {
            let mut dimensions = self
                .dimensions
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            let Some((followed, known)) = dimensions.get_mut(&def.id) else {
                return;
            };
            if *followed != def.generation {
                return;
            }
            let Some(now) = told(*known) else {
                return;
            };
            *known = now;
        }
        self.held_changes.changed();
    }

    /// Hold the index `id` to the `dimension` its catalog record names, the
    /// registered graphs and every later registration of it. For an index not
    /// followed here nothing: neither one removed since nor one that took its
    /// place under its label and property is touched.
    pub fn take_dimension(&self, id: IndexId, dimension: usize) {
        let registered = {
            // Held from the record to the lookup: a registration either is
            // found here or finds the record (`publish`).
            let definitions = self
                .definitions
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            {
                let mut dimensions = self
                    .dimensions
                    .write()
                    .unwrap_or_else(PoisonError::into_inner);
                match dimensions.get_mut(&id) {
                    None | Some((_, CatalogDimension::Bound(_))) => return,
                    Some((_, known)) => *known = CatalogDimension::Bound(dimension),
                }
            }
            definitions
                .iter()
                .find(|(_, def)| def.id == id)
                .and_then(|(key, _)| {
                    let health = self
                        .health
                        .read()
                        .unwrap_or_else(PoisonError::into_inner)
                        .get(key)
                        .cloned();
                    Some((key.clone(), self.layout_of(key)?, health?))
                })
        };
        if let Some((key, layout, health)) = registered {
            self.hold_layout_to(&key, &layout, dimension, &health);
        }
        self.held_changes.changed();
    }

    /// Store `items`, each vector as its node was just read, in the truth
    /// tier of the index of `(label, property)`, before
    /// [`Self::on_vectors_written`] takes them into its graph. `false`, and
    /// they are not to be inserted either, while a build owns the index or
    /// once another took its place: that build reads the nodes itself.
    ///
    /// Called holding the set of trees since before the nodes were read
    /// ([`VectorTierHandle::store`]). A vector the graph holds already was
    /// stored when it was taken in, and is not written again unless `tier_state`
    /// says the tier may have another.
    ///
    /// # Errors
    ///
    /// The store's failure; the graph has none of `items` then.
    pub fn store_vectors(
        &self,
        (label, property): (&str, &str),
        items: &[(NodeId, Vec<f32>)],
        tier_state: TierState,
    ) -> Result<bool, VectorTierError> {
        if items.is_empty() {
            return Ok(true);
        }
        // Taken before the owner is looked at: of an index registered in
        // between, this is the tier of the one before, let go of.
        let filled = self.graph_to_fill(label, property);
        if self.build_owns_writes(label, property) {
            return Ok(false);
        }
        let Some((graph, _, Some(tier))) = filled else {
            return Ok(true);
        };
        let repaired = tier_state == TierState::RepairedSince;
        let changed: Vec<(u64, &[f32])> = {
            // Taken even when it is not asked: a build's last fold reads its
            // nodes and stores them under this lock, so one that read them
            // before `items` were read has stored them by now.
            let graph = graph.read().unwrap_or_else(PoisonError::into_inner);
            items
                .iter()
                .map(|(id, vector)| (id.as_raw(), vector.as_slice()))
                .filter(|(id, vector)| repaired || !graph.holds_vector(*id, vector))
                .collect()
        };
        tier.store(changed)
    }

    /// Insert a vector into all applicable HNSW indexes for a node.
    ///
    /// Called on node creation or vector property update. For bulk
    /// loads use [`Self::on_vectors_written`], which spreads one batch
    /// across the rayon pool.
    ///
    /// # Errors
    ///
    /// The vector the index refuses: non-finite, empty, zero under cosine, or
    /// of another dimension than the declared or established one; the index
    /// is unchanged.
    pub fn on_vector_written(
        &self,
        label: &str,
        node_id: NodeId,
        property: &str,
        vector: &[f32],
    ) -> Result<(), AdmissionError> {
        self.on_vectors_written(label, property, vec![(node_id, vector.to_vec())])
    }

    /// Batched variant: insert N vectors into the same (label,
    /// property) HNSW index through [`HnswIndex::insert_batch_shared`],
    /// which seeds sequentially up to `SEED_DENSITY` and parallelises
    /// the rest via rayon, concurrently with searches.
    ///
    /// Caller is responsible for grouping by (label, property): one call
    /// per index keeps the rayon fan-out per batch rather than per row. The
    /// graph alone is written: of an index with a truth tier the caller has
    /// stored the vectors there ([`Self::store_vectors`]).
    ///
    /// `items` is consumed: each `(NodeId, Vec<f32>)` is forwarded
    /// to the HNSW insert path without further copies.
    ///
    /// # Errors
    ///
    /// The first vector the index refuses; none of the batch is inserted.
    pub fn on_vectors_written(
        &self,
        label: &str,
        property: &str,
        items: Vec<(NodeId, Vec<f32>)>,
    ) -> Result<(), AdmissionError> {
        if items.is_empty() || self.build_owns_writes(label, property) {
            return Ok(());
        }
        let items: Vec<(u64, Vec<f32>)> =
            items.into_iter().map(|(id, v)| (id.as_raw(), v)).collect();
        self.insert_into(label, property, items).map(drop)
    }

    /// Insert `items` into the index of `(label, property)`, every vector
    /// checked first against the declared dimension; the number inserted. No
    /// table of the registry is locked meanwhile.
    fn insert_into(
        &self,
        label: &str,
        property: &str,
        items: Vec<(u64, Vec<f32>)>,
    ) -> Result<usize, AdmissionError> {
        let layout = self.layout(label, property);
        #[cfg(test)]
        while_admitting();
        match layout {
            None => Ok(0),
            Some(Layout::Partitioned(layout)) => Self::insert_batch_sharded(&layout, items),
            // The graph itself checks every vector against the dimension it
            // was declared with, before it takes any.
            Some(Layout::Whole(graph)) => {
                let count = items.len();
                insert_many(&graph, items)?;
                Ok(count)
            }
        }
    }

    /// A statement deleted a node or its vector property, ahead of its
    /// commit. The graph keeps the node: removing it now would lose the
    /// vector of a deletion that then aborts. The MVCC visibility filter
    /// hides it from results until the committed deletion reaches
    /// [`Self::on_vector_removed`] through the applied-commit feed.
    pub fn on_vector_deleted(&self, _label: &str, _node_id: NodeId, _property: &str) {}

    /// Take `node_id` out of the index of `(label, property)`, every
    /// partition of a partitioned one, for a deletion that is committed.
    /// Runs beside searches and inserts; an absent node is a no-op. While a
    /// build owns the index, the build's own fold reconciles the node.
    pub fn on_vector_removed(&self, label: &str, property: &str, node_id: NodeId) {
        if self.build_owns_writes(label, property) {
            return;
        }
        self.remove_member(label, property, node_id.as_raw());
    }

    /// Take `id` out of every graph of the index of `(label, property)`.
    fn remove_member(&self, label: &str, property: &str, id: u64) {
        {
            let sharded = self.sharded.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(layout) = sharded.get(&(label.to_string(), property.to_string())) {
                for shard in &layout.shards {
                    if let Ok(graph) = shard.read() {
                        graph.remove(id);
                    }
                }
                return;
            }
        }
        if let Some(handle) = self.get(label, property)
            && let Ok(graph) = handle.read()
        {
            graph.remove(id);
        }
    }

    /// Whether the index of `(label, property)`, any partition of a
    /// partitioned one, holds `node_id`.
    pub fn holds(&self, label: &str, property: &str, node_id: NodeId) -> bool {
        {
            let sharded = self.sharded.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(layout) = sharded.get(&(label.to_string(), property.to_string())) {
                return layout
                    .shards
                    .iter()
                    .any(|shard| shard.read().is_ok_and(|g| g.contains(node_id.as_raw())));
            }
        }
        self.get(label, property)
            .is_some_and(|handle| handle.read().is_ok_and(|g| g.contains(node_id.as_raw())))
    }

    /// Search the HNSW index for a (label, property) pair, reporting the
    /// search's progress to `meter`, which can stop it.
    ///
    /// Returns `None` if no index exists, or the search results if found.
    ///
    /// # Errors
    ///
    /// The stop `meter` returned, or a query or candidate the index's metric
    /// cannot evaluate.
    pub fn search<M: Meter>(
        &self,
        (label, property): (&str, &str),
        reader: Reader<'_>,
        query: &[f32],
        k: usize,
        meter: &mut M,
    ) -> Result<Option<Vec<SearchResult>>, SearchError<M::Stop>> {
        self.search_with_loader((label, property), reader, query, k, None, meter)
    }

    /// Search with optional VectorLoader for disk-backed f32 reranking,
    /// reporting the search's progress to `meter`, answering `reader` with
    /// its own interpretation of the label.
    ///
    /// When the HNSW index has offloaded f32 vectors, the loader provides
    /// them on-demand for exact reranking. Falls back to in-memory search
    /// when no loader is provided or vectors are not offloaded. `Ok(None)`
    /// when there is no such index or it does not hold the reader's
    /// interpretation, which the store answers then.
    ///
    /// # Errors
    ///
    /// The stop `meter` returned, or a query or candidate the index's metric
    /// cannot evaluate.
    pub fn search_with_loader<M: Meter>(
        &self,
        (label, property): (&str, &str),
        reader: Reader<'_>,
        query: &[f32],
        k: usize,
        loader: Option<&dyn VectorLoader>,
        meter: &mut M,
    ) -> Result<Option<Vec<SearchResult>>, SearchError<M::Stop>> {
        #[cfg(any(test, feature = "test-hooks"))]
        before_search(property);
        self.with_admission((label, property), reader, |admits| {
            self.search_admitted((label, property), query, k, (loader, admits), meter)
        })
    }

    /// The `k` nearest members of `(label, property)`'s index that `admits`
    /// takes, all of them without it.
    fn search_admitted<M: Meter>(
        &self,
        (label, property): (&str, &str),
        query: &[f32],
        k: usize,
        (loader, admits): SearchWith<'_>,
        meter: &mut M,
    ) -> Result<Option<Vec<SearchResult>>, SearchError<M::Stop>> {
        {
            let sharded = self.sharded.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(layout) = sharded.get(&(label.to_string(), property.to_string())) {
                return self
                    .search_sharded(layout, query, k, (loader, admits), meter)
                    .map(Some);
            }
        }
        let Some(handle) = self.get(label, property) else {
            return Ok(None);
        };
        let Ok(hnsw) = handle.read() else {
            return Ok(None);
        };
        match (admits, loader) {
            (Some(admits), _) => hnsw.search_admitting_metered(query, k, admits, meter),
            (None, Some(loader)) => hnsw.search_with_loader_metered(query, k, loader, meter),
            (None, None) => hnsw.search_metered(query, k, meter),
        }
        .map(Some)
    }

    /// HNSW top-K of the members `is_visible` takes (filtered search): a
    /// member it refuses still leads the traversal on but is never a result,
    /// so the search ends with `k` visible members whenever the graph holds
    /// them. Answers `reader` with its own interpretation of the label, as
    /// [`Self::search_with_loader`] does. The search's progress is reported
    /// to `meter`, which can stop it.
    ///
    /// # Errors
    ///
    /// As [`Self::search_with_loader`].
    pub fn search_with_visibility<F, M: Meter>(
        &self,
        (label, property): (&str, &str),
        reader: Reader<'_>,
        query: &[f32],
        k: usize,
        is_visible: F,
        meter: &mut M,
    ) -> Result<Option<Vec<SearchResult>>, SearchError<M::Stop>>
    where
        F: Fn(u64) -> bool,
    {
        #[cfg(any(test, feature = "test-hooks"))]
        before_search(property);
        self.with_admission((label, property), reader, |admits| {
            let both = |id: u64| admits.is_none_or(|admits| admits(id)) && is_visible(id);
            self.search_admitted((label, property), query, k, (None, Some(&both)), meter)
        })
    }

    /// Bulk-insert multiple vectors into a specific HNSW index.
    ///
    /// Used during index rebuild (on Database::open or CREATE VECTOR INDEX).
    /// The caller is responsible for scanning stored nodes and extracting
    /// vectors — this method just does the HNSW insertions.
    ///
    /// # Errors
    ///
    /// The first vector the index refuses; none of the batch is inserted.
    pub fn bulk_insert(
        &self,
        label: &str,
        property: &str,
        vectors: impl Iterator<Item = (u64, Vec<f32>)>,
    ) -> Result<usize, AdmissionError> {
        self.insert_into(label, property, vectors.collect())
    }
}

impl Default for VectorIndexRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
