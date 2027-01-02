//! The memory a text view reads its documents into, charged to the query
//! before it is taken and a block at a time: small rows, texts and list slots
//! spend what is charged already and give back to it, so reading a node is
//! not a change of the query's shared counters.

use coordinode_core::budget::{BudgetStop, QueryCharge};
use coordinode_core::graph::node::NodeRecord;
use coordinode_modality::LocalNodeStore;
use coordinode_storage::engine::transaction::Transaction;

use super::{FindError, Versions};

/// How far ahead the charge is raised, when the limit allows it, and the most
/// that stays charged unused once a node was visited.
const AHEAD: u64 = 64 << 10;

/// One charge for all a view holds and for the node it is reading.
#[derive(Debug)]
pub(super) struct ReadMemory {
    /// Covers the three below; what is past them is unused.
    charge: QueryCharge,
    /// Held until it is let go of: texts, node ids, the lists of them.
    kept: u64,
    /// The rows of the node being visited, a temporal node's versions
    /// together, until [`Self::visited`].
    visiting: u64,
    /// The stored row a scan stands at.
    row: u64,
}

/// Bytes of `slots` slots of a list. Cannot overflow: a list in memory is at
/// most `isize::MAX` bytes, and one about to grow asks for twice that at
/// most, its own room again or that of as many items already in memory.
fn slots<T>(slots: usize) -> u64 {
    (slots * size_of::<T>()) as u64
}

impl ReadMemory {
    /// All `charge` holds is kept already.
    pub(super) fn new(charge: QueryCharge) -> Self {
        Self {
            kept: charge.bytes(),
            visiting: 0,
            row: 0,
            charge,
        }
    }

    fn unused(&self) -> u64 {
        self.charge.bytes() - self.kept - self.visiting - self.row
    }

    /// Have `bytes` charged and unused. Only when the limit refuses the block
    /// ahead is exactly what is missing asked for.
    fn reserve(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        let unused = self.unused();
        if bytes <= unused {
            return Ok(());
        }
        let short = bytes - unused;
        if let Some(block) = short.checked_add(AHEAD)
            && self.charge.grow(block).is_ok()
        {
            return Ok(());
        }
        self.charge.grow(short)
    }

    /// Charge `bytes` about to be held until [`Self::let_go`].
    pub(super) fn keep(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        self.reserve(bytes)?;
        self.kept += bytes;
        Ok(())
    }

    /// `bytes` of what is kept are no longer held.
    pub(super) fn let_go(&mut self, bytes: u64) {
        debug_assert!(bytes <= self.kept, "{bytes} of {} kept", self.kept);
        self.kept -= bytes;
    }

    /// Make room in `list` for `more` items and have `beside` bytes unused
    /// besides. The room is charged before it is allocated, together with the
    /// room the items are moved from, and counted in what `held` names by the
    /// list's whole capacity, whatever is in it.
    fn grow_list<T>(
        &mut self,
        list: &mut Vec<T>,
        more: usize,
        beside: u64,
        held: fn(&mut Self) -> &mut u64,
    ) -> Result<(), BudgetStop> {
        let old = list.capacity();
        if more <= old - list.len() {
            return self.reserve(beside);
        }
        let needed = list.len() + more;
        let doubled = needed.max(2 * old).max(4);
        // The room first, then what is beside it: each is asked of the limit
        // as it is, with no sum of the two to overflow.
        let mut take = |room: usize| {
            let bytes = slots::<T>(room);
            self.reserve(bytes)?;
            *held(self) += bytes;
            self.reserve(beside).inspect_err(|_| *held(self) -= bytes)
        };
        // Without room to spare, the limit refuses only what is needed.
        let new = match take(doubled) {
            Ok(()) => doubled,
            Err(_) => {
                take(needed)?;
                needed
            }
        };
        list.reserve_exact(new - list.len());
        debug_assert_eq!(list.capacity(), new);
        *held(self) -= slots::<T>(old);
        Ok(())
    }

    /// Make room in `list` for `more` items, kept with the list's whole
    /// capacity until [`Self::drop_list`].
    pub(super) fn room_for<T>(&mut self, list: &mut Vec<T>, more: usize) -> Result<(), BudgetStop> {
        self.grow_list(list, more, 0, |memory| &mut memory.kept)
    }

    /// [`Self::room_for`] one item that owns `bytes` besides its place, kept
    /// with it: those are for [`Self::let_go`] once the item is dropped.
    pub(super) fn room_for_owning<T>(
        &mut self,
        list: &mut Vec<T>,
        bytes: u64,
    ) -> Result<(), BudgetStop> {
        self.grow_list(list, 1, bytes, |memory| &mut memory.kept)?;
        self.kept += bytes;
        Ok(())
    }

    /// Drop `list`, grown for what is kept alone, with the charge of its
    /// room. What its items own besides is not counted here.
    pub(super) fn drop_list<T>(&mut self, list: Vec<T>) {
        let held = slots::<T>(list.capacity());
        drop(list);
        self.let_go(held);
    }

    /// The stored row a scan hands over next is `bytes` long, and the one
    /// before it is gone.
    pub(super) fn row(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        self.row = 0;
        self.reserve(bytes)?;
        self.row = bytes;
        Ok(())
    }

    /// Decode `stored`, charged before, as a row of the node being visited:
    /// its only one, or one to join `versions`, which has room for it then
    /// and was grown here alone. Held until [`Self::visited`].
    pub(super) fn decode(
        &mut self,
        stored: &[u8],
        versions: Option<&mut Versions>,
    ) -> Result<NodeRecord, FindError> {
        let (record, held) =
            LocalNodeStore::decode_record_reserving(stored, |bound| match versions {
                Some(versions) => self.grow_list(versions, 1, bound, |memory| &mut memory.visiting),
                None => self.reserve(bound),
            })?;
        self.visiting += held;
        Ok(record)
    }

    /// Apply to `record`, decoded here last from the row at `key`, the changes
    /// `txn` has pending for it. Held with the record.
    pub(super) fn apply_own_deltas(
        &mut self,
        txn: &Transaction<'_>,
        key: &[u8],
        record: &mut NodeRecord,
    ) -> Result<(), FindError> {
        let deltas = txn.node_deltas();
        if deltas.of(key).next().is_none() {
            return Ok(());
        }
        // The deltas ask the limit for what they take, with nothing kept from
        // it unused.
        self.charge.shrink(self.unused());
        let before = self.charge.bytes();
        let applied = self
            .charge
            .with_charge(|charge| LocalNodeStore::apply_own_deltas(deltas, key, record, charge));
        // Shrunk by no more than the record held, which is counted here.
        self.visiting = self.visiting + self.charge.bytes() - before;
        Ok(applied?)
    }

    /// The node being visited is let go of. What it took is there for the
    /// next one, except past a block: one large node does not keep the limit
    /// from the rest of the query.
    pub(super) fn visited(&mut self) {
        self.visiting = 0;
        let unused = self.unused();
        if unused > AHEAD {
            self.charge.shrink(unused - AHEAD);
        }
    }

    /// Nothing is being read: return all that is not kept, before another
    /// part of the query charges its own.
    pub(super) fn settle(&mut self) {
        self.visiting = 0;
        self.row = 0;
        let unused = self.unused();
        if unused > 0 {
            self.charge.shrink(unused);
        }
    }

    /// An empty charge on the same query, for memory owned apart from this.
    pub(super) fn apart(&self) -> QueryCharge {
        self.charge.empty_like()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
