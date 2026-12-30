//! Repairing the tree of exact vectors, which is written past the journal.

use coordinode_core::graph::node::NodeId;
use coordinode_storage::engine::core::{ContentWriter, StorageEngine};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::rebuild::Rebuild;
use coordinode_storage::engine::vector_keys::{encode_f32_value, encode_vec_f32_key};
use coordinode_storage::error::StorageResult;

/// Takes the vectors a repair of the tree gives it.
pub struct ExactVectorWriter<'w, 't> {
    rows: &'w mut ContentWriter<'t>,
}

impl ExactVectorWriter<'_, '_> {
    /// The tree must hold `vector` for `node` in the index of `label` and
    /// `property`. Given in the order of the three; written unless the tree
    /// has it already, to the bit. A row the tree still has keeps its
    /// revision; that of a lost one is known no more.
    ///
    /// # Errors
    ///
    /// A read or the write fails.
    pub fn give(
        &mut self,
        (label, property): (u32, u32),
        node: NodeId,
        vector: &[f32],
    ) -> StorageResult<()> {
        let key = encode_vec_f32_key(label, property, node.as_raw());
        let value = encode_f32_value(vector);
        let held = self.rows.revision_of(&key, &value)?;
        if held.is_some() && !self.rows.wants_all() {
            return Ok(());
        }
        self.rows.write(&key, &value, held)
    }
}

/// Repair the tree of exact vectors of `engine` with those `give` gives, as
/// [`StorageEngine::repair_content`] does: only added to, or replaced whole
/// when `damaged`.
///
/// # Errors
///
/// As [`StorageEngine::repair_content`].
pub fn repair_exact_vectors(
    engine: &StorageEngine,
    damaged: bool,
    give: impl FnOnce(&mut ExactVectorWriter<'_, '_>) -> StorageResult<()>,
) -> StorageResult<Rebuild> {
    engine.repair_content(Partition::VectorF32, damaged, |rows| {
        give(&mut ExactVectorWriter { rows })?;
        Ok(None)
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
