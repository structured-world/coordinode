//! Keys of records that one thread asks about and reads one after another,
//! each made in the buffer of the one before.

use coordinode_core::budget::{BudgetStop, MemoryCharge, QueryBudget};
use coordinode_core::graph::edge::{
    AdjDirection, adj_key_len, edgeprop_instance_key_len, push_adj_key,
    push_edgeprop_discriminator, push_edgeprop_ends, push_edgeprop_type, push_edgeprop_version,
    push_edgeprop_versions_end,
};
use coordinode_core::graph::node::{NODE_KEY_LEN, NodeId, push_node_key};
use coordinode_storage::engine::partition::Partition;

use crate::edge::{EdgeInstance, LocalEdgeStore};
use crate::error::StoreResult;

/// The key of a node's plain record.
pub struct NodeRecordKey {
    /// As a transaction keeps its writes by.
    pub(crate) at: (Partition, Vec<u8>),
}

impl NodeRecordKey {
    /// Room for the key of any node, which names none yet. `charge` pays for
    /// it before it is taken and is to outlive it.
    pub fn paid_by(charge: &mut MemoryCharge<'_>) -> Result<Self, BudgetStop> {
        let key = paid_room(NODE_KEY_LEN, charge)?;
        Ok(Self {
            at: (Partition::Node, key),
        })
    }

    /// Name node `node_id`.
    pub fn set(&mut self, shard_id: u16, node_id: NodeId) {
        let key = &mut self.at.1;
        key.clear();
        push_node_key(key, shard_id, node_id);
    }
}

/// The keys one reader names the property records of relationships by, one
/// pair of nodes after another. The part that names the type is written once
/// for the pairs of one type that follow each other. The buffers take room for
/// the types met, paid for before it is taken: nothing is charged for a pair.
pub struct EdgeKeys<'b> {
    /// The key of a record, or where the records of a pair begin, as a
    /// transaction keeps its writes by.
    pub(crate) at: (Partition, Vec<u8>),
    /// Where the records of a pair end.
    end: Vec<u8>,
    /// How much of `at` names the type.
    typed: usize,
    /// Whether that part has the type's name as it is, with nothing escaped.
    plain: bool,
    /// Pays for both buffers. After them, so that it is given back once they
    /// are gone.
    held: MemoryCharge<'b>,
}

impl<'b> EdgeKeys<'b> {
    /// Keys that name no relationship and have room for none.
    pub fn on(budget: &'b QueryBudget) -> Self {
        Self {
            at: (Partition::EdgeProp, Vec::new()),
            end: Vec::new(),
            typed: 0,
            plain: false,
            held: budget.empty_charge(),
        }
    }

    /// Name the only `edge_type` relationship from `src` to `tgt`.
    ///
    /// # Errors
    ///
    /// The budget's refusal of room for the type.
    pub fn name_sole(
        &mut self,
        (edge_type, src, tgt): (&str, NodeId, NodeId),
    ) -> Result<(), BudgetStop> {
        self.name_type(edge_type)?;
        push_edgeprop_ends(&mut self.at.1, src, tgt);
        Ok(())
    }

    /// Name the relationship `instance` of the pair and give its key.
    pub(crate) fn of(
        &mut self,
        pair: (&str, NodeId, NodeId),
        instance: &EdgeInstance,
    ) -> StoreResult<&[u8]> {
        match instance {
            EdgeInstance::Sole => self.name_sole(pair)?,
            EdgeInstance::StartingAt(start) => {
                self.name_sole(pair)?;
                push_edgeprop_version(&mut self.at.1, *start);
            }
            EdgeInstance::IdentifiedBy(discriminator) => {
                let (edge_type, src, tgt) = pair;
                let len = LocalEdgeStore::discriminated_key_len(edge_type, discriminator)?;
                self.make_room(len)?;
                let key = &mut self.at.1;
                push_edgeprop_type(key, edge_type);
                push_edgeprop_ends(key, src, tgt);
                // Of a type that identifies, or its length would not be told.
                push_edgeprop_discriminator(key, discriminator);
            }
        }
        Ok(&self.at.1)
    }

    /// Where the records of the pair kept apart by a suffix begin and end;
    /// with `upper_ms`, those of versions starting no later.
    pub(crate) fn range(
        &mut self,
        pair: (&str, NodeId, NodeId),
        upper_ms: Option<i64>,
    ) -> Result<(&[u8], &[u8]), BudgetStop> {
        self.name_sole(pair)?;
        // The pair, the separator and a start: not all the room there is in
        // `at`, which may have held a long discriminator.
        let len = self.at.1.len() + 1 + upper_ms.map_or(0, |_| size_of::<i64>());
        reuse_or_replace(&mut self.end, len, &mut self.held)?;
        self.end.extend_from_slice(&self.at.1);
        push_edgeprop_versions_end(&mut self.end, upper_ms);
        self.at.1.push(b':');
        Ok((&self.at.1, &self.end))
    }

    /// Leave in `at` what names `edge_type`, with room for a pair and a
    /// version after it.
    fn name_type(&mut self, edge_type: &str) -> Result<(), BudgetStop> {
        // The usual case, a pair of the type before: one comparison. A name
        // kept as it is has no byte that would be escaped, so only the same
        // name is equal to it.
        if self.plain && self.type_name() == edge_type.as_bytes() {
            self.at.1.truncate(self.typed);
            return Ok(());
        }
        self.make_room(edgeprop_instance_key_len(edge_type, size_of::<i64>()))?;
        let key = &mut self.at.1;
        push_edgeprop_type(key, edge_type);
        self.typed = key.len();
        self.plain = self.type_name().len() == edge_type.len();
        Ok(())
    }

    /// The name of the type as `at` has it, between `edgeprop:` and `:`.
    fn type_name(&self) -> &[u8] {
        &self.at.1[b"edgeprop:".len()..self.typed - 1]
    }

    /// Empty `at`, which names no type then, and give it room for `len` bytes.
    fn make_room(&mut self, len: usize) -> Result<(), BudgetStop> {
        self.plain = false;
        reuse_or_replace(&mut self.at.1, len, &mut self.held)
    }
}

/// Empty `buffer` and give it room for `len` bytes, which `held` pays for. A
/// shorter one goes before the longer is paid for.
fn reuse_or_replace(
    buffer: &mut Vec<u8>,
    len: usize,
    held: &mut MemoryCharge<'_>,
) -> Result<(), BudgetStop> {
    buffer.clear();
    let room = buffer.capacity();
    if room < len {
        *buffer = Vec::new();
        held.shrink(room as u64);
        *buffer = paid_room(len, held)?;
    }
    Ok(())
}

/// The key of the adjacency list of a node on one side of a type.
pub struct AdjacencyKey {
    key: Vec<u8>,
}

impl AdjacencyKey {
    /// Room for the key of any node's list of one of `edge_types` on
    /// `longest`, or on a side whose keys are no longer: those of
    /// [`AdjDirection::Out`] are the longer ones. It names no list yet.
    /// `charge` pays for the room before it is taken and is to outlive it.
    pub fn paid_by(
        edge_types: &[String],
        longest: AdjDirection,
        charge: &mut MemoryCharge<'_>,
    ) -> Result<Self, BudgetStop> {
        let lengths = edge_types.iter().map(|name| adj_key_len(name, longest));
        let key = paid_room(lengths.max().unwrap_or(0), charge)?;
        Ok(Self { key })
    }

    /// The key of `node`'s list on side `direction` of `edge_type`, a type and
    /// a side there is room for.
    pub fn of(&mut self, edge_type: &str, node: NodeId, direction: AdjDirection) -> &[u8] {
        debug_assert!(
            adj_key_len(edge_type, direction) <= self.key.capacity(),
            "a key longer than what is paid for"
        );
        self.key.clear();
        push_adj_key(&mut self.key, edge_type, node, direction);
        &self.key
    }
}

fn paid_room(bytes: usize, charge: &mut MemoryCharge<'_>) -> Result<Vec<u8>, BudgetStop> {
    charge.grow(bytes as u64)?;
    Ok(Vec::with_capacity(bytes))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
