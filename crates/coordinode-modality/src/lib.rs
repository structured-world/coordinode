//! Layer 4 — typed modality stores over the multimodal coordinator.
//!
//! This crate sits between [`coordinode_storage`] (Layer 3 coordinator +
//! Layer 2 tier-aware partitions + Layer 1 endpoints) and
//! `coordinode-query` (Layer 5 query engine). It exposes one trait per
//! modality, each with typed get / put / scan / delete plus
//! modality-specific operations. The traits hide partition keys,
//! encoders, and physical placement from the query layer.
//!
//! ## Why a separate crate
//!
//! - **Crate-level isolation of physical layout.** Once the query layer
//!   migrates to these traits, `coordinode-query` no longer imports
//!   `Partition` or any `encode_*` key builder. The partition-key
//!   surface drops to `pub(in store impl)` and the physical layout
//!   becomes an internal detail.
//! - **Monomorphization for the planner.** Callers above are generic
//!   over the trait (`fn execute<E: EdgeStore>(...)`) so the compiler
//!   specializes per concrete impl — same zero-cost dispatch as direct
//!   storage calls, no `dyn` indirection on hot paths.
//! - **CE/EE seam.** The trait surface is identical in CE and EE; only
//!   the concrete impls differ (`LocalXStore` in CE, `ShardedXStore`
//!   in EE). The query layer compiles against the trait — picking the
//!   right impl is a binary build choice, not a runtime branch.
//!
//! ## Store inventory
//!
//! The **Threading** column records how each store reaches Layer 3.
//! `Transaction` stores thread the active transaction through every
//! method: writes buffer on it and commit atomically with the
//! surrounding graph mutation; reads go through its MVCC snapshot. The
//! exceptions: [`IndexStore`] is a hybrid whose secondary-index entry
//! writes stay engine-direct while DDL definition writes thread a
//! [`Transaction`]; [`BlobStore`] splits data plane from metadata plane
//! (an upload writes large chunks ahead of the property write in commits
//! of its own, the object-store pattern that keeps bulk data out of
//! transaction buffers, while the per-(node, prop) owner record and the
//! reference counts it moves are transactional); and
//! [`VectorStore`], whose HNSW graph is in-memory only (rebuilt on open,
//! no partition surface to thread).
//!
//! | Modality | Trait | CE impl | Threading |
//! |----------|-------|---------|-----------|
//! | Schema (label / edge-type / migration / chunk-assignment DDL state) | [`SchemaStore`] | [`LocalSchemaStore`] | `Transaction` |
//! | Node (incl. temporal versioning) | [`NodeStore`] | [`LocalNodeStore`] | `Transaction` |
//! | Edge (adjacency + properties, non-temporal) | [`EdgeStore`] | [`LocalEdgeStore`] | `Transaction` |
//! | Document (path-targeted DOCUMENT merge deltas) | [`DocumentStore`] | [`LocalDocumentStore`] | `Transaction` |
//! | Spatial (CRS point index) | [`SpatialStore`] | [`LocalSpatialStore`] | `Transaction` |
//! | TimeSeries (bucket + overflow) | [`TimeSeriesStore`] | [`LocalTimeSeriesStore`] | `Transaction` |
//! | Blob (property owners of shared chunks) | [`BlobStore`] | [`LocalBlobStore`] | split (upload ahead, publication `Transaction`) |
//! | Index (secondary indexes — btree, hash, fulltext term postings) | [`IndexStore`] | [`LocalIndexStore`] | hybrid (entries `engine`, DDL `Transaction`) |
//! | Table key (unique declared key → row) | [`TableKeyStore`] | [`LocalTableKeyStore`] | `Transaction` |
//! | Vector (HNSW KNN index) | [`VectorStore`] | [`LocalVectorStore`] | `engine` (in-memory graph) |
//!
//! ## Error model
//!
//! All store operations return [`StoreError`], a thin classification
//! wrapper over [`coordinode_storage::error::StorageError`]. Storage
//! errors propagate verbatim through the [`StoreError::Storage`]
//! variant so capacity-exhausted, checksum-mismatch, and other typed
//! engine errors are preserved end-to-end (the gRPC layer drills into
//! the chain to surface `RESOURCE_EXHAUSTED` correctly).
//!
//! [`Transaction`]: coordinode_storage::engine::transaction::Transaction

#![deny(missing_docs)]

pub mod blob;
pub mod change_interest;
pub mod document;
pub mod edge;
pub mod encrypted_index;
pub mod error;
pub mod index;
pub mod index_def;
pub mod node;
pub mod record_key;
pub mod schema;
pub mod spatial;
pub mod staged;
pub mod stats;
pub mod table_key;
pub mod timeseries;
pub mod trigger;
pub mod vector;

pub use blob::{BlobStore, LocalBlobStore};
pub use document::{DocumentStore, LocalDocumentStore};
pub use edge::{EdgeInstance, EdgePropList, EdgeStore, LocalEdgeStore};
pub use encrypted_index::{
    EncryptedIndexDefinition, EncryptedIndexStore, LocalEncryptedIndexStore,
};
pub use error::{StoreError, StoreResult};
pub use index::{
    EntryPage, IndexStore, LabelMembership, LabelScope, LatestEntry, LocalCopy, LocalIndexStore,
    StoredEntry, StoredEntryPage, dropped_definitions, takes_first_dimension,
};
pub use index_def::{
    BuildFailure, BuildState, CheckState, CopyQualification, DuplicateRepair,
    DuplicateRepairRecord, ENTRY_LAYOUT, FailureCause, GenerationId, IndexBuildRecord, IndexCheck,
    IndexDefinition, IndexDescriptor, IndexId, IndexIntegrityRecord, IndexMaintenance,
    IndexProfile, IndexState, IndexType, Integrity, Interpretation, LabelCertificationRecord,
    Mismatch, NamespaceIndexPolicy, OnlineDuringBuild, PartRole, PartState, PartialFilter,
    ProfileSource, SelectionPart, TextFieldConfig, TextIndexConfig, VectorIndexConfig,
};
pub use node::{LocalNodeStore, NodeStore, RowPage, VersionState};
pub use record_key::{AdjacencyKey, EdgeKeys, NodeRecordKey};
pub use schema::{LabelDependence, LocalSchemaStore, SchemaStore};
pub use spatial::{Bbox, Crs, LocalSpatialStore, Point, SpatialStore, distance};
pub use staged::StagedRecords;
pub use stats::{LocalStatsStore, StatsStore};
pub use table_key::{LocalTableKeyStore, TableKeyStore};
pub use timeseries::{
    Bucket, BucketControl, FieldStats, LocalTimeSeriesStore, Measurement, OverflowEntry,
    TimeSeriesStore,
};
pub use trigger::{LocalTriggerStore, TriggerStore};
pub use vector::{LocalVectorStore, VectorStore};
