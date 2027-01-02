//! Trigger store — DDL state for triggers, living in [`Partition::Schema`]
//! alongside label/edge-type schemas.
//!
//! Two key families, both under `schema:trigger`:
//!
//! - **Definitions** (`schema:trigger:<name>`): one serialized
//!   [`TriggerSchema`](coordinode_core::schema::triggers::TriggerSchema) per
//!   trigger.
//! - **Index** (`schema:trigger_index:<target>:<event>`): a `Vec<String>` of
//!   trigger names registered for a `(target, event)` pair, so the mutation
//!   path can look up matching triggers without scanning every definition.
//!
//! This store owns ONLY the key encoding and the `Partition::Schema` binding;
//! it hands raw bytes back and forth so the query layer keeps the value codec
//! (`rmp_serde`) and its diagnostic error messages (the raw-bytes pattern).

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::graph::intern::validate_name_len;
use coordinode_core::schema::triggers::{
    encode_trigger_index_key, encode_trigger_key, encode_trigger_pending_key,
    trigger_pending_key_len, trigger_scan_prefix,
};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;
use coordinode_storage::error::StorageError;

use crate::error::StoreResult;

/// Layer 4 trigger store over a [`Transaction`]. All reads are OCC-tracked
/// (a trigger a mutation consults must be conflict-checked); writes buffer for
/// atomic commit.
pub trait TriggerStore {
    /// Raw definition bytes for `name`, or `None` if no such trigger.
    fn get_definition(&self, txn: &mut Transaction, name: &str) -> StoreResult<Option<Vec<u8>>>;

    /// The raw definition bytes for `name` as `txn` sees them, handed to
    /// `read` where they are held; `None` if no such trigger.
    fn read_definition<R>(
        &self,
        txn: &Transaction,
        name: &str,
        read: impl FnOnce(Option<&[u8]>) -> R,
    ) -> StoreResult<R>;

    /// Buffer a trigger definition write (caller-encoded bytes).
    fn put_definition(&self, txn: &mut Transaction, name: &str, bytes: &[u8]) -> StoreResult<()>;

    /// Tombstone a trigger definition. Idempotent on a missing trigger.
    fn delete_definition(&self, txn: &mut Transaction, name: &str) -> StoreResult<()>;

    /// Raw index bytes (encoded `Vec<String>` of names) for a `(target, event)`
    /// pair, or `None` when no triggers are registered for it.
    fn get_index(
        &self,
        txn: &mut Transaction,
        target_segment: &str,
        event_segment: &str,
    ) -> StoreResult<Option<Vec<u8>>>;

    /// The raw index bytes for a `(target, event)` pair as `txn` sees them,
    /// handed to `read` where they are held; `None` when no triggers are
    /// registered for it.
    fn read_index<R>(
        &self,
        txn: &Transaction,
        target_segment: &str,
        event_segment: &str,
        read: impl FnOnce(Option<&[u8]>) -> R,
    ) -> StoreResult<R>;

    /// Buffer an index write (caller-encoded `Vec<String>` bytes).
    fn put_index(
        &self,
        txn: &mut Transaction,
        target_segment: &str,
        event_segment: &str,
        bytes: &[u8],
    ) -> StoreResult<()>;

    /// Tombstone an index entry (the list became empty).
    fn delete_index(
        &self,
        txn: &mut Transaction,
        target_segment: &str,
        event_segment: &str,
    ) -> StoreResult<()>;

    /// Hand the raw bytes of every trigger definition to `visit`, one at a
    /// time in the order of their names, the transaction's own writes
    /// included. The index family (`schema:trigger_index:…`) is excluded: the
    /// scan prefix (`schema:trigger:`) ends in `:`, while index keys have `_`
    /// at that byte. `budget` holds a definition while `visit` sees it and
    /// counts each as work.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or the first error of `visit`.
    fn visit_definitions<E: From<StorageError> + From<BudgetStop>>(
        &self,
        txn: &mut Transaction,
        budget: &QueryBudget,
        visit: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E>;

    /// Buffer a queued AFTER COMMIT event write at
    /// `trigger_pending:<name>:<seq>`. Called
    /// inside the committing transaction so the enqueue is atomic with the user
    /// mutation that triggered it; the dispatcher consumes the queue afterwards.
    /// `encode` makes the event, `len` bytes of it, once `txn`'s budget paid
    /// for them, and what it made is what is staged.
    ///
    /// # Errors
    ///
    /// The budget's refusal, before `encode` is called; what `encode` failed
    /// with; a storage failure.
    fn put_pending<E: From<StorageError> + From<BudgetStop>>(
        &self,
        txn: &mut Transaction,
        name: &str,
        seq: u64,
        len: usize,
        encode: impl FnOnce(usize) -> Result<Vec<u8>, E>,
    ) -> Result<(), E>;
}

/// CE single-shard implementation of [`TriggerStore`].
pub struct LocalTriggerStore;

impl TriggerStore for LocalTriggerStore {
    fn get_definition(&self, txn: &mut Transaction, name: &str) -> StoreResult<Option<Vec<u8>>> {
        Ok(txn.get(Partition::Schema, &encode_trigger_key(name))?)
    }

    fn read_definition<R>(
        &self,
        txn: &Transaction,
        name: &str,
        read: impl FnOnce(Option<&[u8]>) -> R,
    ) -> StoreResult<R> {
        Ok(txn.read_with(Partition::Schema, &encode_trigger_key(name), read)?)
    }

    fn put_definition(&self, txn: &mut Transaction, name: &str, bytes: &[u8]) -> StoreResult<()> {
        validate_name_len(name.len())?;
        txn.put(Partition::Schema, &encode_trigger_key(name), bytes)?;
        Ok(())
    }

    fn delete_definition(&self, txn: &mut Transaction, name: &str) -> StoreResult<()> {
        txn.delete(Partition::Schema, &encode_trigger_key(name))?;
        Ok(())
    }

    fn get_index(
        &self,
        txn: &mut Transaction,
        target_segment: &str,
        event_segment: &str,
    ) -> StoreResult<Option<Vec<u8>>> {
        let key = encode_trigger_index_key(target_segment, event_segment);
        Ok(txn.get(Partition::Schema, &key)?)
    }

    fn read_index<R>(
        &self,
        txn: &Transaction,
        target_segment: &str,
        event_segment: &str,
        read: impl FnOnce(Option<&[u8]>) -> R,
    ) -> StoreResult<R> {
        let key = encode_trigger_index_key(target_segment, event_segment);
        Ok(txn.read_with(Partition::Schema, &key, read)?)
    }

    fn put_index(
        &self,
        txn: &mut Transaction,
        target_segment: &str,
        event_segment: &str,
        bytes: &[u8],
    ) -> StoreResult<()> {
        let key = encode_trigger_index_key(target_segment, event_segment);
        txn.put(Partition::Schema, &key, bytes)?;
        Ok(())
    }

    fn delete_index(
        &self,
        txn: &mut Transaction,
        target_segment: &str,
        event_segment: &str,
    ) -> StoreResult<()> {
        let key = encode_trigger_index_key(target_segment, event_segment);
        txn.delete(Partition::Schema, &key)?;
        Ok(())
    }

    fn visit_definitions<E: From<StorageError> + From<BudgetStop>>(
        &self,
        txn: &mut Transaction,
        budget: &QueryBudget,
        mut visit: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        let prefix = trigger_scan_prefix();
        txn.prefix_for_each(Partition::Schema, prefix, budget, |key, stored| {
            // A trigger has a name.
            if key.len() == prefix.len() {
                return Ok(());
            }
            visit(stored)
        })
    }

    fn put_pending<E: From<StorageError> + From<BudgetStop>>(
        &self,
        txn: &mut Transaction,
        name: &str,
        seq: u64,
        len: usize,
        encode: impl FnOnce(usize) -> Result<Vec<u8>, E>,
    ) -> Result<(), E> {
        // The key made here, beside the copy the transaction stages.
        let budget = txn.write_budget();
        let _key = match &budget {
            Some(budget) => Some(budget.reserve(trigger_pending_key_len(name) as u64)?),
            None => None,
        };
        let key = encode_trigger_pending_key(name, seq);
        txn.put_encoded(Partition::Schema, &key, len, encode)
    }
}
