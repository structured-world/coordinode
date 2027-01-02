//! What a transaction has written and not committed, asked by readers that do
//! not read through it.

use crate::record_key::{EdgeKeys, NodeRecordKey};
use coordinode_storage::engine::node_deltas::NodeDeltas;
use coordinode_storage::engine::transaction::{Transaction, WriteBuffer};

/// Tells the records a transaction has pending changes of, a removal
/// included. A reader of the transaction's snapshot on another thread gets
/// them as they were before: it leaves those to a read through the
/// transaction.
#[derive(Clone, Copy)]
pub struct StagedRecords<'t> {
    writes: &'t WriteBuffer,
    deltas: &'t NodeDeltas,
}

impl<'t> StagedRecords<'t> {
    /// Those of `txn`, or `None` when it has written nothing: its snapshot is
    /// then all it sees.
    pub fn of(txn: &'t Transaction<'_>) -> Option<Self> {
        let (writes, deltas) = (txn.write_buffer(), txn.node_deltas());
        if writes.is_empty() && deltas.is_empty() {
            return None;
        }
        Some(Self { writes, deltas })
    }

    /// Whether the plain record of the node `key` names is among them.
    pub fn has_node(&self, key: &NodeRecordKey) -> bool {
        self.deltas.of(&key.at.1).next().is_some() || self.writes.contains_key(&key.at)
    }

    /// Whether the properties of the relationship `keys` name are among them.
    pub fn has_edge_props(&self, keys: &EdgeKeys<'_>) -> bool {
        self.writes.contains_key(&keys.at)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
