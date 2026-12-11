//! The transactions open on this engine, by the seqno they opened at.
//!
//! Some changes take effect for a writer only once it looks: a new index is
//! maintained by the transactions that see its definition, and a transaction
//! that decided what to maintain before the definition existed goes on
//! without it until it ends. Whoever makes such a change takes a
//! [`Deployment::snapshot_boundary`](crate::engine::core::Deployment::snapshot_boundary)
//! after it and waits for the transactions opened at or before it to end
//! ([`StorageEngine::await_transactions_through`](crate::engine::core::StorageEngine::await_transactions_through)),
//! the way PostgreSQL's concurrent index build waits for older snapshots.
//!
//! A snapshot pin does not mark a transaction's life: a statement repins at
//! its own snapshot, and a transaction can exist before it pins anything.
//! This table is entered when the transaction is created and left when its
//! last state is dropped, whatever it read in between.
//!
//! A transaction writes only its own namespace's data, so a change of one
//! namespace waits only for that namespace's transactions. One opened on an
//! engine bound to no namespace yet may write whichever namespace the engine
//! binds to, and every namespace's change waits for it.

use std::collections::BTreeMap;
use std::sync::Arc;

use coordinode_core::namespace::NamespaceId;
use parking_lot::Mutex;

/// Open transactions keyed by their namespace and the seqno each opened at.
#[derive(Debug, Default)]
pub(crate) struct OpenTransactions {
    by_seqno: Mutex<BTreeMap<(NamespaceId, u64), usize>>,
}

impl OpenTransactions {
    /// Enter one transaction of `namespace` at the seqno `current` reads;
    /// `None` for one of an engine bound to no namespace yet.
    ///
    /// The seqno is read under the table's lock, so a boundary allocated
    /// before a check that finds this transaction absent is below every
    /// seqno it can be entered at later.
    pub(crate) fn open(
        self: &Arc<Self>,
        namespace: Option<NamespaceId>,
        current: impl FnOnce() -> u64,
    ) -> OpenTransaction {
        let namespace = namespace.unwrap_or(UNBOUND);
        let mut table = self.by_seqno.lock();
        let seqno = current();
        // Pairs with the fence ahead of the boundary's allocation: a
        // transaction that reads a seqno past the boundary also sees what
        // was published before the boundary was taken.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        *table.entry((namespace, seqno)).or_insert(0) += 1;
        OpenTransaction {
            table: Arc::clone(self),
            key: (namespace, seqno),
        }
    }

    /// How many transactions that may write `namespace` and opened at or
    /// before `boundary` are still open.
    pub(crate) fn open_through(&self, namespace: NamespaceId, boundary: u64) -> usize {
        let table = self.by_seqno.lock();
        let of = |namespace| {
            table
                .range((namespace, 0)..=(namespace, boundary))
                .map(|(_, n)| *n)
                .sum::<usize>()
        };
        if namespace == UNBOUND {
            of(UNBOUND)
        } else {
            of(namespace) + of(UNBOUND)
        }
    }

    fn close(&self, key: (NamespaceId, u64)) {
        let mut table = self.by_seqno.lock();
        if let Some(count) = table.get_mut(&key) {
            *count -= 1;
            if *count == 0 {
                table.remove(&key);
            }
        }
    }
}

/// The key of a transaction of an engine bound to no namespace yet. The
/// catalog hands out ids from 1, so no namespace has it.
const UNBOUND: NamespaceId = NamespaceId::from_raw(0);

/// One open transaction. Moves with the transaction's parked state between
/// the statements of an interactive transaction; leaves the table on drop.
#[derive(Debug)]
pub struct OpenTransaction {
    table: Arc<OpenTransactions>,
    key: (NamespaceId, u64),
}

impl Drop for OpenTransaction {
    fn drop(&mut self) {
        self.table.close(self.key);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests;
