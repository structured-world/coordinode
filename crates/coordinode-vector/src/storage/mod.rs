//! Storage tier trait for the vector indexes.
//!
//! Single persistent tier holding f32 originals:
//!
//! - **Truth tier** (`Partition::VectorF32` on the storage side) — every
//!   inserted vector's f32 bytes. Lets the index regenerate in-RAM
//!   codecs (RaBitQ default, optional SQ8 / PolarQuant / PQ) on
//!   calibration without re-ingest. Cross-shard rerank
//!   fetches f32 directly here: no intermediate quantized disk tier
//!   (matches Qdrant / Weaviate / ES BBQ pattern).
//!
//! Addressed by `(label_id, property_id, node_id)`. The
//! `coordinode-storage` crate implements this trait against its
//! `StorageEngine`; tests use the in-memory mock below.
//!
//! Why a trait, not a direct `StorageEngine` dependency: keeps
//! `coordinode-vector` from depending on `coordinode-storage`: crates
//! talk to each other through traits, never concrete types.
//
// no-std: `Send + Sync` super-bounds use `core` traits; `Arc<dyn _>` is
//         `alloc`-clean. The trait itself does not pull `std` types.

use alloc::sync::Arc;
use alloc::vec::Vec;

extern crate alloc;

pub mod lsm_backed;

/// Errors that the storage backend can report through the vector tier
/// API. Concrete variants are owned by the backend — the trait sees an
/// opaque `Box<dyn Error>` so different backends (LSM, RAM, future
/// remote tier) plug in cleanly.
pub type VectorTierError = alloc::boxed::Box<dyn core::error::Error + Send + Sync>;

/// Persistent backing for the f32 truth tier and the quantized rerank
/// tier of one vector index. Implementations are expected to be
/// thread-safe and idempotent under retries (writes use `put` overwrite
/// semantics, not append).
///
/// Every method takes `(label_id, property_id, node_id)`: the two
/// schema IDs identify the (label, property) the index covers (the
/// HNSW index is per-(label, property)), the node_id identifies the
/// row whose vector is being read or written.
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not implement `VectorTierStorage`",
    label = "this type can't back the HNSW truth + rerank tiers",
    note = "the canonical impl is in `coordinode-storage`; tests can use \
            `coordinode_vector::storage::InMemoryVectorTier`."
)]
pub trait VectorTierStorage: Send + Sync {
    /// Write a full-precision f32 vector to the truth tier. Overwrites
    /// any prior value at the same key.
    fn put_f32(
        &self,
        label_id: u32,
        property_id: u32,
        node_id: u64,
        vector: &[f32],
    ) -> Result<(), VectorTierError>;

    /// Batched fetch of f32 vectors. Returns one slot per requested
    /// `node_id`, in the same order; `None` for nodes whose f32 truth
    /// tier doesn't have the key (e.g. between Raft commit and HNSW
    /// worker apply). Used by cross-shard rerank,
    /// application-side rerank with custom metrics, and in-RAM codec
    /// (re)calibration.
    fn multi_get_f32(
        &self,
        label_id: u32,
        property_id: u32,
        node_ids: &[u64],
    ) -> Result<Vec<Option<Vec<f32>>>, VectorTierError>;

    /// How many times the tier's content was rewritten from another source,
    /// as a repair does: a vector stored before one may be another after it.
    /// Does not change while its writer holds the set of trees.
    fn rewrites(&self) -> u64;
}

/// The truth tier of one registered vector index: the backend and the two
/// ids of its `(label, property)` keys. Every clone is let go of together
/// ([`Self::let_go`]): whoever still fills an index another took the place
/// of writes nothing over what the later one stored.
#[derive(Clone)]
pub struct VectorTierHandle {
    pub backend: Arc<dyn VectorTierStorage>,
    pub label_id: u32,
    pub property_id: u32,
    /// Whether the index still writes its keys. Read-locked while a group is
    /// written, so the index let go of has no write under way.
    // no-std: spin::RwLock
    writes: Arc<parking_lot::RwLock<bool>>,
}

impl VectorTierHandle {
    pub fn new(backend: Arc<dyn VectorTierStorage>, label_id: u32, property_id: u32) -> Self {
        Self {
            backend,
            label_id,
            property_id,
            writes: Arc::new(parking_lot::RwLock::new(true)),
        }
    }

    /// How many times the tier was rewritten
    /// ([`VectorTierStorage::rewrites`]), read holding the set of trees.
    pub fn rewrites(&self) -> u64 {
        self.backend.rewrites()
    }

    /// Store a group of vectors, each as its node has it. `false`, and none
    /// stored, once the index was let go of.
    ///
    /// The caller holds the set of trees and takes the vectors into the graph
    /// after. It held the set since before it read the nodes, or found
    /// [`Self::rewrites`] as it was before that read: a repair in between
    /// took the nodes as they were by then, and an older vector stored over
    /// one of its is a loss whenever the index is let go of before the change
    /// of that node is folded.
    ///
    /// # Errors
    ///
    /// The backend's failure; the vectors before the one it met are stored.
    pub fn store<'v>(
        &self,
        vectors: impl IntoIterator<Item = (u64, &'v [f32])>,
    ) -> Result<bool, VectorTierError> {
        let writes = self.writes.read();
        if !*writes {
            return Ok(false);
        }
        for (node_id, vector) in vectors {
            self.backend
                .put_f32(self.label_id, self.property_id, node_id, vector)?;
        }
        Ok(true)
    }

    /// End the index's writes, waiting for the group being written.
    pub fn let_go(&self) {
        *self.writes.write() = false;
    }

    pub fn multi_get_f32(
        &self,
        node_ids: &[u64],
    ) -> Result<Vec<Option<Vec<f32>>>, VectorTierError> {
        self.backend
            .multi_get_f32(self.label_id, self.property_id, node_ids)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
