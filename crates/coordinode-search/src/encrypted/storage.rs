//! Storage-backed persistent SSE token index.
//!
//! Stores search tokens in the `Idx` partition using the same key pattern
//! as B-tree indexes: `idx:sse:<label>:<field>:<token_hex>:<node_id>` → `[]`.
//!
//! This enables prefix scanning to find all nodes matching a token,
//! and per-field/per-label index isolation.

use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;

use super::field::SseError;
use super::token::{SEARCH_TOKEN_LEN, SearchToken};

/// Persistent SSE token index backed by CoordiNode storage.
///
/// Each (label, field) pair has its own namespace in the `Idx` partition.
/// Tokens are stored as hex-encoded keys for safe binary-to-key conversion.
///
/// ## Transaction threading
///
/// The index is a typed handle scoped to one `(label, field)` pair; it
/// holds no engine reference. Every method threads the active
/// [`Transaction`]: writes ([`Self::insert`] / [`Self::remove`] /
/// [`Self::remove_node`]) take `&mut Transaction` and buffer their
/// `Partition::Idx` mutations on it, so token postings commit
/// atomically with the node write that produced them (and, in
/// clustered mode, replicate through the Raft proposal pipeline that
/// the commit drives). Reads ([`Self::search`] / [`Self::count`]) take
/// `&Transaction` and walk the committed MVCC snapshot via
/// [`Transaction::base_prefix_scan`].
#[derive(Clone, Copy)]
pub struct EncryptedIndex<'n> {
    /// Label name (e.g., "User") for key prefix scoping.
    label: &'n str,
    /// Field name (e.g., "email") for key prefix scoping.
    field: &'n str,
}

impl<'n> EncryptedIndex<'n> {
    /// Create a persistent SSE index handle for a specific label + field.
    pub fn new(label: &'n str, field: &'n str) -> Self {
        Self { label, field }
    }

    /// Insert a token → node_id mapping. Buffered on `txn`.
    ///
    /// Idempotent: re-inserting the same (token, node_id) is a no-op
    /// (overwrites with same empty value).
    pub fn insert(
        &self,
        txn: &mut Transaction,
        token: &SearchToken,
        node_id: u64,
    ) -> Result<(), SseError> {
        let key = self.entry_key(token, node_id);
        txn.put(Partition::Idx, &key, &[])
            .map_err(|e| SseError::Storage(e.to_string()))
    }

    /// Remove a specific (token, node_id) mapping. Buffered on `txn`.
    pub fn remove(
        &self,
        txn: &mut Transaction,
        token: &SearchToken,
        node_id: u64,
    ) -> Result<(), SseError> {
        let key = self.entry_key(token, node_id);
        txn.delete(Partition::Idx, &key)
            .map_err(|e| SseError::Storage(e.to_string()))
    }

    /// Remove all tokens for a given node_id in this (label, field).
    ///
    /// Scans the entire (label, field) prefix and buffers a tombstone
    /// for every entry matching node_id on `txn`. Used when deleting or
    /// updating a node's encrypted field.
    pub fn remove_node(&self, txn: &mut Transaction, node_id: u64) -> Result<(), SseError> {
        let prefix = self.field_prefix();
        let node_suffix = format!(":{node_id:016x}");

        let pairs = txn
            .base_prefix_scan(Partition::Idx, &prefix)
            .map_err(|e| SseError::Storage(e.to_string()))?;

        let mut keys_to_delete = Vec::new();
        for (key, _value) in pairs {
            if let Ok(key_str) = std::str::from_utf8(&key)
                && key_str.ends_with(&node_suffix)
            {
                keys_to_delete.push(key);
            }
        }

        for key in keys_to_delete {
            txn.delete(Partition::Idx, &key)
                .map_err(|e| SseError::Storage(e.to_string()))?;
        }

        Ok(())
    }

    /// Search: find all node IDs matching a search token.
    ///
    /// Scans entries with prefix `idx:sse:<label>:<field>:<token_hex>:`
    /// and extracts node IDs from the key suffix.
    pub fn search(
        &self,
        txn: &Transaction,
        query_token: &SearchToken,
    ) -> Result<Vec<u64>, SseError> {
        self.search_within(
            txn,
            query_token,
            &coordinode_core::budget::QueryBudget::new(u64::MAX),
        )
    }

    /// [`Self::search`] within a query's `budget`: the entries stream past,
    /// each a unit of work, with the transaction's own writes over them,
    /// and the list of node ids is charged as it grows.
    ///
    /// # Errors
    ///
    /// A storage failure, or [`SseError::Budget`] when the budget stopped
    /// it.
    pub fn search_within(
        &self,
        txn: &Transaction,
        query_token: &SearchToken,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> Result<Vec<u64>, SseError> {
        let prefix = self.token_prefix(query_token);
        let mut held = budget.empty_charge();
        let mut node_ids = Vec::new();
        txn.prefix_for_each(Partition::Idx, &prefix, budget, |key, _value| {
            if let Some(node_id) = self.extract_node_id(key) {
                coordinode_core::budget::push_charged(&mut node_ids, node_id, &mut held)?;
            }
            Ok::<(), SseError>(())
        })?;
        held.keep_until_query_ends();
        Ok(node_ids)
    }

    /// Whether the index holds `token` for the node `node_id`: one point read,
    /// the transaction's own writes included.
    ///
    /// # Errors
    ///
    /// A storage failure.
    pub fn contains(
        &self,
        txn: &Transaction,
        token: &SearchToken,
        node_id: u64,
    ) -> Result<bool, SseError> {
        let key = self.entry_key(token, node_id);
        txn.read_with(Partition::Idx, &key, |entry| entry.is_some())
            .map_err(|e| SseError::Storage(e.to_string()))
    }

    /// Count of entries for a specific token.
    pub fn count(&self, txn: &Transaction, token: &SearchToken) -> Result<usize, SseError> {
        Ok(self.search(txn, token)?.len())
    }

    /// Build the full entry key: `idx:sse:<label>:<field>:<token_hex>:<node_id_hex>`
    fn entry_key(&self, token: &SearchToken, node_id: u64) -> Vec<u8> {
        let token_hex = hex_encode(token.as_bytes());
        let key = format!(
            "idx:sse:{}:{}:{}:{:016x}",
            self.label, self.field, token_hex, node_id
        );
        key.into_bytes()
    }

    /// Prefix for all entries of this (label, field): `idx:sse:<label>:<field>:`
    fn field_prefix(&self) -> Vec<u8> {
        format!("idx:sse:{}:{}:", self.label, self.field).into_bytes()
    }

    /// Prefix for a specific token: `idx:sse:<label>:<field>:<token_hex>:`
    fn token_prefix(&self, token: &SearchToken) -> Vec<u8> {
        let token_hex = hex_encode(token.as_bytes());
        format!("idx:sse:{}:{}:{}:", self.label, self.field, token_hex).into_bytes()
    }

    /// Extract node_id from the last segment of a key.
    fn extract_node_id(&self, key: &[u8]) -> Option<u64> {
        let key_str = std::str::from_utf8(key).ok()?;
        let last_colon = key_str.rfind(':')?;
        let hex_str = &key_str[last_colon + 1..];
        u64::from_str_radix(hex_str, 16).ok()
    }
}

/// Hex-encode bytes to a lowercase hex string.
fn hex_encode(bytes: &[u8; SEARCH_TOKEN_LEN]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(2 * SEARCH_TOKEN_LEN);
    for byte in bytes {
        hex.push(char::from(DIGITS[usize::from(byte >> 4)]));
        hex.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    hex
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
