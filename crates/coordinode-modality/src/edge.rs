//! Edge store — typed read/write of edges across the three keyspaces
//! that together make up an edge:
//!
//! - **Adjacency** (`Partition::Adj`): one posting list per
//!   `(edge_type, source)` for forward neighbours and one per
//!   `(edge_type, target)` for reverse neighbours. Mutations are
//!   commutative merge-operator deltas buffered on the transaction
//!   (`Transaction::merge_adj_add` / `merge_adj_remove`) so concurrent
//!   edge writes to the same endpoint never need an OCC retry loop.
//! - **Edge properties** (`Partition::EdgeProp`): keyed by
//!   `(edge_type, src, tgt)`. Optional per-edge.
//!
//! ## Transaction threading
//!
//! Every method takes an explicit `&mut Transaction` (writes) or
//! `&Transaction` (reads). Writes buffer on the transaction and are
//! applied atomically by [`Transaction::commit`]; the forward
//! adjacency merge, the reverse adjacency merge, and the optional
//! edgeprop body all land in one commit (or none), so readers never
//! observe a half-built edge. Adjacency reads overlay the
//! transaction's pending merge operands (read-your-own-writes) on the
//! committed posting list.
//!
//! ## Temporal edges
//!
//! [`EdgeStore::put_edge_temporal`] writes one version per
//! `valid_from_ms` via [`encode_temporal_edgeprop_key`], so every
//! edge update appends a new row rather than overwriting.
//! [`EdgeStore::get_props_at`] scans the `(edge_type, src, tgt)`
//! prefix and returns the version whose `valid_from_ms <= at_ms` is
//! largest. Adjacency entries are written by the temporal path too.
//! Adjacency versioning itself (tombstone markers vs. per-version
//! posting lists) is a separate design and intentionally NOT decided here.

use core::ops::ControlFlow;

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::graph::edge::{
    EdgeProperties, MAX_EDGEPROP_KEY_LEN, PostingList, decode_discriminator_value,
    decode_temporal_edgeprop_key, discriminated_edgeprop_key_len, edgeprop_instance_key_len,
    encode_adj_key_forward, encode_adj_key_reverse, encode_discriminated_edgeprop_key,
    encode_edge_props, encode_edgeprop_instance_key, encode_edgeprop_key,
    encode_temporal_edgeprop_key, temporal_edgeprop_pair_prefix, valid_from_upper_bound_key,
    write_adj_key_forward, write_adj_key_reverse,
};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::PropertyType;
use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope};
use coordinode_storage::engine::StorageSnapshot;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;
use coordinode_storage::error::StorageError;

use crate::error::{StoreError, StoreResult};

/// Which edge of one `(type, source, target)` a property read or write
/// addresses. The type's schema says which form its edges take.
#[derive(Debug, Clone, PartialEq)]
pub enum EdgeInstance {
    /// The pair's only edge: the type declares no discriminator.
    Sole,
    /// The version of a temporal edge starting at this millisecond.
    StartingAt(i64),
    /// The edge this value of the type's discriminator identifies.
    IdentifiedBy(Value),
}

/// Layer 4 edge store. Reads/writes the adjacency + edgeprop pair
/// behind a typed API over a [`Transaction`]; hides merge-operator
/// deltas and key shape from callers.
pub trait EdgeStore {
    /// Create (or upsert) an edge `src --edge_type--> tgt` with
    /// optional properties. Buffers forward + reverse adjacency merges
    /// and the edgeprop body on the transaction; they commit atomically.
    fn put_edge(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        props: Option<&EdgeProperties>,
    ) -> StoreResult<()>;

    /// Read the edge properties for `(edge_type, src, tgt)`. Returns
    /// `None` if the edge has no property body — an edge CAN exist
    /// (visible in the adjacency lists) with no property body, the
    /// common case for property-less edges.
    fn get_props(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<Option<EdgeProperties>>;

    /// Every property body of `(edge_type, src, tgt)` visible at an MVCC
    /// [`StorageSnapshot`], for backup export, which reads every edge through
    /// one snapshot taken up front. The body of a plain edge comes with `None`;
    /// each instance of a `DISCRIMINATED BY` or temporal edge type comes with
    /// its key suffix, the encoded discriminator, so an export carries it byte
    /// for byte. Empty when the edge has no property body.
    fn scan_props_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: &StorageSnapshot,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<Vec<(Option<Vec<u8>>, EdgeProperties)>>;

    /// Stage one edge property body in `txn` under the instance `suffix`, for
    /// the backup restore path, which carries an instance's encoded
    /// discriminator rather than its valid-from instant. `suffix` is as
    /// [`Self::scan_props_snapshot`] reports it, or `None` for a plain edge.
    /// Writes ONLY the edgeprop body (adjacency is restored separately) through
    /// the single canonical edge-property codec, so restored bytes are identical
    /// to a transactional write. A typed helper so restore never hand-rolls the
    /// edge-prop key.
    fn put_restored_props(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        suffix: Option<&[u8]>,
        props: &EdgeProperties,
    ) -> StoreResult<()>;

    /// Remove an edge. Buffers remove merges on both adjacency posting
    /// lists and a tombstone on the edgeprop body; commits atomically.
    /// Idempotent on already-missing edges.
    fn delete_edge(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<()>;

    /// Forward neighbours: targets reachable as `src --edge_type--> ?`.
    /// Returns the posting-list contents (read-your-own-writes applied)
    /// in ascending node-id order.
    fn scan_neighbors_out(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
    ) -> StoreResult<Vec<NodeId>>;

    /// Reverse neighbours: sources of edges `? --edge_type--> tgt`.
    /// Symmetric to [`Self::scan_neighbors_out`].
    fn scan_neighbors_in(
        &self,
        txn: &Transaction,
        edge_type: &str,
        tgt: NodeId,
    ) -> StoreResult<Vec<NodeId>>;

    /// Both cardinality measures of `node`'s `edge_type` edges in
    /// `direction`, counted by logical identity over the committed edges
    /// and the transaction's staged writes: a property-less edge is an
    /// instance, parallel discriminated instances to one neighbour are
    /// several instances and one neighbour. `None` when the scope cannot be
    /// counted exactly (a temporal type, or a discriminated pair adjacent
    /// with no instance). An observation: a result that depends on a bound
    /// states it as a claim for the commit to decide.
    fn incident_count(
        &self,
        txn: &Transaction,
        node: NodeId,
        edge_type: &str,
        direction: coordinode_core::txn::invariant::Direction,
    ) -> StoreResult<Option<coordinode_core::graph::cardinality::IncidentCount>>;

    /// Per-version write of edge properties for `(edge_type, src, tgt)`
    /// (temporal edges). Stores `props` under the temporal
    /// edgeprop key suffixed with `valid_from_ms`; multiple versions
    /// coexist. Adjacency entries are written too (same merge as the
    /// non-temporal path) so the edge is visible to neighbour scans.
    fn put_edge_temporal(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        valid_from_ms: i64,
        props: &EdgeProperties,
    ) -> StoreResult<()>;

    /// Read the edge-property version active at `at_ms`: the version
    /// whose `valid_from_ms <= at_ms` is largest. `None` if none exists.
    fn get_props_at(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        at_ms: i64,
    ) -> StoreResult<Option<EdgeProperties>>;

    /// All temporal versions of `(edge_type, src, tgt)`, sorted by
    /// `valid_from_ms` ascending.
    fn scan_edge_versions(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<Vec<(i64, EdgeProperties)>>;

    /// Tombstone one specific temporal version. Idempotent on a missing
    /// version. Adjacency entries are NOT touched — removing the last
    /// version of an edge needs versioned adjacency.
    fn delete_edge_temporal(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        valid_from_ms: i64,
    ) -> StoreResult<()>;

    /// Write one instance of a `DISCRIMINATED BY (col)` edge: the
    /// edgeprop body is keyed by the discriminator value, and the adjacency
    /// posting gets a set-semantics add (a target appears iff at least one
    /// instance exists for the pair). `discriminator` must be a supported
    /// discriminator type (Int / Timestamp / Float / Bool / String / Binary /
    /// Blob); a non-supported value is a [`StoreError::Invariant`]: the schema
    /// validates the column type at DDL time, so this cannot happen for correct
    /// callers. A value whose complete key is longer than
    /// [`MAX_EDGEPROP_KEY_LEN`] is a [`StoreError::Invariant`] too: it is never
    /// cut to fit. Either way nothing is staged.
    fn put_edge_discriminated(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator: &Value,
        props: &EdgeProperties,
    ) -> StoreResult<()>;

    /// Point-read the properties of one discriminated edge instance, keyed by
    /// the exact `discriminator` value. `None` if no such instance exists.
    fn get_props_for(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator: &Value,
    ) -> StoreResult<Option<EdgeProperties>>;

    /// Enumerate every discriminated instance of `(edge_type, src, tgt)`,
    /// returning `(discriminator_value, props)` pairs sorted ascending by the
    /// order-preserving key encoding: [`Self::for_each_discriminated`],
    /// collected. For a pair whose instances are known to be few.
    fn scan_discriminators(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator_kind: &PropertyType,
    ) -> StoreResult<Vec<(Value, EdgeProperties)>>;

    /// Hand every discriminated instance of `(edge_type, src, tgt)` this
    /// transaction sees, its own writes included, to `visit`: the
    /// discriminator's value and the encoded property body, ascending by the
    /// order-preserving key encoding, until `visit` breaks. An instance
    /// without properties has an empty body, never none.
    ///
    /// `discriminator_kind` is the column's declared [`PropertyType`], read
    /// from the edge type's schema by the caller. Each instance counts one
    /// unit of `budget`'s work and holds its bytes while `visit` sees it.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, the first error of `visit`,
    /// or [`StoreError::Decode`] for a stored key that holds no value of the
    /// declared type: an instance is never passed over.
    #[allow(clippy::too_many_arguments)]
    fn for_each_discriminated<E>(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator_kind: &PropertyType,
        budget: &QueryBudget,
        visit: impl FnMut(Value, &[u8]) -> Result<ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<StorageError> + From<BudgetStop> + From<StoreError>;

    /// Delete the one instance `discriminator` identifies, and say whether it
    /// was there; nothing is staged when it was not. The pair's other
    /// instances stay. The two ends stop being neighbours only when none is
    /// left: a concurrent writer of another instance, or a concurrent delete
    /// of the instance this one leaves the pair adjacent by, conflicts with
    /// this transaction instead of leaving a neighbour with no edge or an
    /// edge with no neighbour.
    ///
    /// # Errors
    ///
    /// As [`Self::get_props_for`], or the budget's refusal.
    fn delete_edge_discriminated(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator: &Value,
        budget: &QueryBudget,
    ) -> StoreResult<bool>;

    // ── Query-execution edge-property API (executor `Vec<(field_id, Value)>`
    // shape) ──────────────────────────────────────────────────────────────
    // The query layer reads/writes edge properties as a flat
    // `Vec<(interned_field_id, Value)>` (no HashMap), matching the on-disk
    // codec. The `EdgeInstance` selects the key. These own both key encoding
    // and the value codec (Layer-4 responsibility).

    /// Raw edge-property read of one instance as this transaction sees it.
    /// Returns the raw bytes: the query layer decodes them (it owns the
    /// diagnostic error contract), while the store owns key encoding.
    fn get_props_raw_tracked(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        instance: &EdgeInstance,
    ) -> StoreResult<Option<Vec<u8>>>;

    /// Buffer an edge-property write in executor shape (encodes value + key).
    /// The adjacency is not touched: the edge is there already, or its writer
    /// attaches it.
    fn put_props(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        instance: &EdgeInstance,
        props: &[(u32, Value)],
    ) -> StoreResult<()>;

    /// Tombstone the property body of one edge of the pair. The adjacency is
    /// not touched; an instance a discriminator identifies is its body, and
    /// is deleted with [`Self::delete_edge_discriminated`].
    fn delete_props(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        instance: &EdgeInstance,
    ) -> StoreResult<()>;

    /// Physically move a non-temporal edge-property body from one endpoint pair
    /// to another (read old bytes → write at new key → tombstone old). No-op
    /// when the old key has no body. Used by edge-rewiring (MERGE NODES /
    /// TRANSFER EDGES) — the body moves verbatim, no decode/re-encode.
    fn move_props(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        old_src: NodeId,
        old_tgt: NodeId,
        new_src: NodeId,
        new_tgt: NodeId,
    ) -> StoreResult<()>;

    /// Stateless parallel-read of an edge-property body: encode the key and
    /// read raw bytes from the engine at `snapshot` (or latest when `None`),
    /// no [`Transaction`]. Returns the key alongside the bytes so a parallel
    /// worker records it in its own OCC accumulator (mirror of
    /// [`crate::NodeStore::read_record_at_snapshot`] — snapshot-bound read).
    fn edgeprop_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<(Vec<u8>, Option<Vec<u8>>)>;

    /// Count the live temporal edge-property versions of `(edge_type, src, tgt)`:
    /// snapshot versions minus those tombstoned in this transaction's write
    /// buffer. Used post-delete to decide whether the adjacency posting (which
    /// tracks pair existence, not version count) can be cleared.
    fn count_live_versions(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<usize>;

    /// Tombstone every temporal edge-property version of `(edge_type, src, tgt)`
    /// (DETACH / edge-delete on a temporal edge type, which keeps one row per
    /// `valid_from`).
    fn delete_all_versions(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<()>;

    /// Tombstone every instance row of `(edge_type, src, tgt)`, whatever the
    /// type's keying: the pair's own key and every version or discriminator
    /// keyed beneath it. For deleting an endpoint, where the caller need not
    /// know how the type keys its instances.
    fn delete_pair_instances(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<()>;

    /// Move every temporal edge-property version from one endpoint pair to
    /// another, preserving each version's `valid_from` (edge-rewiring on a
    /// temporal edge type). A version already present at the new key is kept
    /// (same-`valid_from` duplicates collapse); the old version is tombstoned.
    fn transfer_all_versions(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        old_src: NodeId,
        old_tgt: NodeId,
        new_src: NodeId,
        new_tgt: NodeId,
    ) -> StoreResult<()>;

    /// OCC-tracked scan of all temporal edge-property versions of
    /// `(edge_type, src, tgt)`, optionally bounded to `valid_from <= upper_ms`.
    /// Returns `(valid_from, raw_props_bytes)` pairs in key order — the store
    /// decodes the per-version key (no error contract on key decode) and hands
    /// back the property bytes for the query layer to decode (it owns the
    /// diagnostic contract). Joins the read-set in MVCC mode.
    fn scan_versions_raw_tracked(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        upper_ms: Option<i64>,
    ) -> StoreResult<Vec<(i64, Vec<u8>)>>;

    // ── Query-execution adjacency API (typed, posting-list returning) ──────
    // The query traversal reads posting lists (efficient set ops) and buffers
    // commutative merge operands by `(edge_type, node)`; the store owns
    // adj-key encoding. Adjacency stays off the OCC path (commutative merges).

    /// Write the forward-adjacency key for `(edge_type, src)` into a reusable
    /// buffer (clears it first). The traversal hot path reuses one buffer
    /// across edge types to avoid a per-step allocation on super-nodes; this
    /// keeps the key encoding in Layer 4 without giving up that reuse.
    fn write_fwd_key(&self, buf: &mut Vec<u8>, edge_type: &str, src: NodeId);
    /// Write the reverse-adjacency key for `(edge_type, tgt)` into a buffer.
    fn write_rev_key(&self, buf: &mut Vec<u8>, edge_type: &str, tgt: NodeId);

    /// Posting read with read-your-own-writes for a pre-built adjacency key
    /// (paired with [`Self::write_fwd_key`] / [`Self::write_rev_key`]).
    /// `None` when the list is empty.
    fn posting_for_key(
        &self,
        txn: &Transaction,
        adj_key: &[u8],
    ) -> StoreResult<Option<PostingList>>;

    /// Forward-adjacency posting read with read-your-own-writes (`src`'s
    /// out-neighbours for `edge_type`). `None` when the list is empty.
    fn posting_fwd(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
    ) -> StoreResult<Option<PostingList>>;

    /// Reverse-adjacency posting read (`tgt`'s in-neighbours).
    fn posting_rev(
        &self,
        txn: &Transaction,
        edge_type: &str,
        tgt: NodeId,
    ) -> StoreResult<Option<PostingList>>;

    /// Stateless posting read for a pre-built adjacency key, straight from the
    /// engine at `snapshot` (latest when `None`), with no [`Transaction`].
    /// `None` only when the adjacency key is absent; an existing key with an
    /// empty list returns `Some(empty)` (unlike the RYOW [`Self::posting_fwd`]
    /// which collapses empty to `None`) so a background scanner can tell
    /// "no key" from "key present but drained" and clean up the latter. For
    /// background walks (TTL reaper) with no MVCC transaction; mirrors the
    /// [`crate::NodeStore::read_record_at_snapshot`] snapshot-bound read model.
    fn posting_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        adj_key: &[u8],
    ) -> StoreResult<Option<PostingList>>;

    /// Buffer a forward-adjacency add (`src` gains out-neighbour `uid`).
    fn merge_add_fwd(&self, txn: &mut Transaction, edge_type: &str, src: NodeId, uid: u64);
    /// Buffer a reverse-adjacency add (`tgt` gains in-neighbour `uid`).
    fn merge_add_rev(&self, txn: &mut Transaction, edge_type: &str, tgt: NodeId, uid: u64);
    /// Buffer a forward-adjacency remove (`src` loses out-neighbour `uid`).
    fn merge_remove_fwd(&self, txn: &mut Transaction, edge_type: &str, src: NodeId, uid: u64);
    /// Buffer a reverse-adjacency remove (`tgt` loses in-neighbour `uid`).
    fn merge_remove_rev(&self, txn: &mut Transaction, edge_type: &str, tgt: NodeId, uid: u64);

    /// Remove the relationship `src -> tgt` whose forward entry goes with
    /// `src`'s whole forward list, deleted or purged by the caller: `tgt`
    /// loses in-neighbour `src`, and the removal is recorded for the change
    /// feed, as no forward removal names it.
    fn unhook_from_target(&self, txn: &mut Transaction, edge_type: &str, src: NodeId, tgt: NodeId);

    /// Buffered wholesale delete (tombstone) of a node's forward posting list.
    fn delete_adj_fwd(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
    ) -> StoreResult<()>;
    /// Buffered wholesale delete of a node's reverse posting list.
    fn delete_adj_rev(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        tgt: NodeId,
    ) -> StoreResult<()>;

    /// Buffered purge of a node's posting list on a direction (`forward`),
    /// also dropping any pending merge operands for that key so a buffered
    /// edge cannot resurrect the posting list a node-delete cascade tombstoned.
    fn purge_adj(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        node: NodeId,
        forward: bool,
    ) -> StoreResult<()>;
}

/// CE single-shard implementation of [`EdgeStore`]. Stateless — all
/// storage access flows through the [`Transaction`] passed to each
/// method.
pub struct LocalEdgeStore;

impl LocalEdgeStore {
    /// State what attaching an edge depends on: both endpoints keeping their
    /// identity until the attachment lands.
    ///
    /// Only the attaching side states it. A detachment needs no such claim:
    /// removing a member from a posting list that a concurrent node deletion
    /// is purging anyway leaves the same empty adjacency either way, and
    /// claiming the endpoint there would make two agreeing removals queue.
    ///
    /// The claim is `EndpointAlive`, which many attempts hold at once, so
    /// edges attaching to one popular node do not serialise against each
    /// other; the only thing it excludes is that node being destroyed.
    fn claim_endpoints_alive(txn: &mut Transaction, src: NodeId, tgt: NodeId) {
        let generation = txn.schema_generation();
        txn.claim(Claim::new(
            ClaimScope::Node(src),
            ClaimPredicate::EndpointAlive,
            generation,
        ));
        if tgt != src {
            txn.claim(Claim::new(
                ClaimScope::Node(tgt),
                ClaimPredicate::EndpointAlive,
                generation,
            ));
        }
    }

    /// State a change to the membership of one pair whose instances are
    /// keyed per version or per discriminator. Such a pair can hold several
    /// instances, so erasing the last one and writing another are the race the
    /// claims exist for; a pair with one instance at most has no such race.
    fn claim_pair(
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        predicate: ClaimPredicate,
    ) {
        let generation = txn.schema_generation();
        txn.claim(Claim::new(
            ClaimScope::Pair {
                source: src,
                target: tgt,
                edge_type: edge_type.to_string(),
            },
            predicate,
            generation,
        ));
    }

    fn decode_err(e: impl core::fmt::Display) -> StoreError {
        StoreError::Decode {
            kind: "posting list",
            message: format!("{e}"),
        }
    }

    /// Read a posting list at `adj_key` with read-your-own-writes:
    /// buffered point overlay (tombstone/put), else the committed base
    /// posting list (snapshot-aware), then the transaction's pending
    /// adjacency merge operands.
    fn read_posting_list(txn: &Transaction, adj_key: &[u8]) -> StoreResult<PostingList> {
        // Buffered point overlay wins over on-disk state; probe only
        // when the write buffer holds something (skips a key allocation
        // on the read-only hot path).
        let buffered = if txn.write_buffer_is_empty() {
            None
        } else {
            txn.buffered(Partition::Adj, adj_key)
        };
        let mut plist = match buffered {
            Some(None) => PostingList::new(),
            Some(Some(bytes)) => PostingList::from_bytes(bytes).map_err(Self::decode_err)?,
            None => match txn.adj_base_get(adj_key)? {
                Some(b) => PostingList::from_bytes(&b).map_err(Self::decode_err)?,
                None => PostingList::new(),
            },
        };
        // Own staged operands, replayed in the order they were staged: an add
        // and a remove of one member do not commute, so applying all the adds
        // and then all the removes would answer with a state the commit will
        // not produce.
        txn.apply_staged_adj(adj_key, &mut plist);
        Ok(plist)
    }

    fn read_posting(txn: &Transaction, adj_key: &[u8]) -> StoreResult<Vec<NodeId>> {
        Ok(Self::read_posting_list(txn, adj_key)?
            .iter()
            .map(NodeId::from_raw)
            .collect())
    }

    /// The edge-property key of `instance` of `(edge_type, src, tgt)`.
    fn edgeprop_key(
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        instance: &EdgeInstance,
    ) -> StoreResult<Vec<u8>> {
        match instance {
            EdgeInstance::Sole => Ok(encode_edgeprop_key(edge_type, src, tgt)),
            EdgeInstance::StartingAt(valid_from) => Ok(encode_temporal_edgeprop_key(
                edge_type,
                src,
                tgt,
                *valid_from,
            )),
            EdgeInstance::IdentifiedBy(discriminator) => {
                Self::discriminated_key(edge_type, src, tgt, discriminator)
            }
        }
    }

    /// The key of the instance `discriminator` identifies, refused when no
    /// instance can be identified by it: a value of no supported type, or one
    /// whose complete key is longer than a key may be.
    fn discriminated_key(
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator: &Value,
    ) -> StoreResult<Vec<u8>> {
        let unsupported = || Self::unsupported_discriminator(edge_type, discriminator);
        let len =
            discriminated_edgeprop_key_len(edge_type, discriminator).ok_or_else(unsupported)?;
        Self::check_key_len(edge_type, len)?;
        encode_discriminated_edgeprop_key(edge_type, src, tgt, discriminator)
            .ok_or_else(unsupported)
    }

    /// The first key past every instance of the pair whose keys start with
    /// `pair_prefix`: the prefix ends in ':' and every instance key extends
    /// it, so the next byte value bounds them.
    fn pair_instances_end(pair_prefix: &[u8]) -> Vec<u8> {
        let mut end = pair_prefix.to_vec();
        if let Some(separator) = end.last_mut() {
            *separator = b':' + 1;
        }
        end
    }

    /// The key of an instance of the pair other than the one at `deleted`,
    /// whose deletion is staged, or `None` when none is left. The instances
    /// after it are looked at first: deleting a pair's instances in key order
    /// then reads one row each, not every tombstone staged before it.
    fn surviving_instance(
        txn: &Transaction,
        pair_prefix: &[u8],
        deleted: &[u8],
        budget: &QueryBudget,
    ) -> StoreResult<Option<Vec<u8>>> {
        let end = Self::pair_instances_end(pair_prefix);
        for (from, to) in [(deleted, end.as_slice()), (pair_prefix, deleted)] {
            let mut found = None;
            txn.range_for_each(Partition::EdgeProp, from, to, budget, |key, _| {
                found = Some(key.to_vec());
                Ok::<_, StoreError>(ControlFlow::Break(()))
            })?;
            if found.is_some() {
                return Ok(found);
            }
        }
        Ok(None)
    }

    /// Refuse an instance of `edge_type` whose key would take `len` bytes,
    /// more than the engine admits, before its value is copied into a key
    /// and before anything of its write is staged.
    fn check_key_len(edge_type: &str, len: usize) -> StoreResult<()> {
        if len > MAX_EDGEPROP_KEY_LEN {
            return Err(StoreError::Invariant(format!(
                "the key of an instance of edge type {edge_type} takes {len} bytes with its \
                 discriminator, over the {MAX_EDGEPROP_KEY_LEN} a key may take"
            )));
        }
        Ok(())
    }

    /// The refusal of a discriminator value no instance is identified by. It
    /// names the value's type, not the value, which may be of any size.
    fn unsupported_discriminator(edge_type: &str, discriminator: &Value) -> StoreError {
        StoreError::Invariant(format!(
            "unsupported discriminator value for edge type {edge_type}: {}",
            discriminator.type_name()
        ))
    }

    fn encode_props(props: &EdgeProperties) -> StoreResult<Vec<u8>> {
        props.to_msgpack().map_err(|e| StoreError::Decode {
            kind: "edge properties",
            message: format!("encode: {e}"),
        })
    }

    fn decode_props(bytes: &[u8]) -> StoreResult<EdgeProperties> {
        EdgeProperties::from_msgpack(bytes).map_err(|e| StoreError::Decode {
            kind: "edge properties",
            message: format!("decode: {e}"),
        })
    }
}

impl EdgeStore for LocalEdgeStore {
    fn put_edge(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        props: Option<&EdgeProperties>,
    ) -> StoreResult<()> {
        Self::claim_endpoints_alive(txn, src, tgt);
        let fwd_key = encode_adj_key_forward(edge_type, src);
        let rev_key = encode_adj_key_reverse(edge_type, tgt);
        txn.merge_adj_add(&fwd_key, tgt.as_raw());
        txn.merge_adj_add(&rev_key, src.as_raw());
        if let Some(p) = props
            && !p.is_empty()
        {
            let body = Self::encode_props(p)?;
            txn.put(
                Partition::EdgeProp,
                &encode_edgeprop_key(edge_type, src, tgt),
                &body,
            )?;
        }
        Ok(())
    }

    fn get_props(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<Option<EdgeProperties>> {
        let key = encode_edgeprop_key(edge_type, src, tgt);
        match txn.read_untracked(Partition::EdgeProp, &key)? {
            Some(bytes) => Self::decode_props(&bytes).map(Some),
            None => Ok(None),
        }
    }

    fn scan_props_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: &StorageSnapshot,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<Vec<(Option<Vec<u8>>, EdgeProperties)>> {
        let mut out = Vec::new();
        let key = encode_edgeprop_key(edge_type, src, tgt);
        if let Some(bytes) = engine.snapshot_get(snapshot, Partition::EdgeProp, &key)? {
            out.push((None, Self::decode_props(&bytes)?));
        }
        // Instances sit under the pair key plus ':'; the plain key above has
        // no ':' after the target, so the scan does not meet it again.
        let prefix = temporal_edgeprop_pair_prefix(edge_type, src, tgt);
        for (key, bytes) in engine.snapshot_prefix_scan(snapshot, Partition::EdgeProp, &prefix)? {
            let suffix = key[prefix.len()..].to_vec();
            out.push((Some(suffix), Self::decode_props(&bytes)?));
        }
        Ok(out)
    }

    fn put_restored_props(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        suffix: Option<&[u8]>,
        props: &EdgeProperties,
    ) -> StoreResult<()> {
        let key = match suffix {
            None => encode_edgeprop_key(edge_type, src, tgt),
            Some(suffix) => {
                Self::check_key_len(
                    edge_type,
                    edgeprop_instance_key_len(edge_type, suffix.len()),
                )?;
                encode_edgeprop_instance_key(edge_type, src, tgt, suffix)
            }
        };
        let value = Self::encode_props(props)?;
        txn.put(Partition::EdgeProp, &key, &value)?;
        Ok(())
    }

    fn delete_edge(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<()> {
        let fwd_key = encode_adj_key_forward(edge_type, src);
        let rev_key = encode_adj_key_reverse(edge_type, tgt);
        txn.merge_adj_remove(&fwd_key, tgt.as_raw());
        txn.merge_adj_remove(&rev_key, src.as_raw());
        txn.delete(
            Partition::EdgeProp,
            &encode_edgeprop_key(edge_type, src, tgt),
        )?;
        Ok(())
    }

    fn scan_neighbors_out(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
    ) -> StoreResult<Vec<NodeId>> {
        Self::read_posting(txn, &encode_adj_key_forward(edge_type, src))
    }

    fn scan_neighbors_in(
        &self,
        txn: &Transaction,
        edge_type: &str,
        tgt: NodeId,
    ) -> StoreResult<Vec<NodeId>> {
        Self::read_posting(txn, &encode_adj_key_reverse(edge_type, tgt))
    }

    fn incident_count(
        &self,
        txn: &Transaction,
        node: NodeId,
        edge_type: &str,
        direction: coordinode_core::txn::invariant::Direction,
    ) -> StoreResult<Option<coordinode_core::graph::cardinality::IncidentCount>> {
        Ok(txn.incident_count(node, edge_type, direction)?)
    }

    fn put_edge_temporal(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        valid_from_ms: i64,
        props: &EdgeProperties,
    ) -> StoreResult<()> {
        let fwd_key = encode_adj_key_forward(edge_type, src);
        let rev_key = encode_adj_key_reverse(edge_type, tgt);
        let ep_key = encode_temporal_edgeprop_key(edge_type, src, tgt, valid_from_ms);
        let body = Self::encode_props(props)?;
        Self::claim_endpoints_alive(txn, src, tgt);
        Self::claim_pair(
            txn,
            edge_type,
            src,
            tgt,
            ClaimPredicate::PairInstanceWritten,
        );
        txn.merge_adj_add(&fwd_key, tgt.as_raw());
        txn.merge_adj_add(&rev_key, src.as_raw());
        txn.put(Partition::EdgeProp, &ep_key, &body)?;
        Ok(())
    }

    fn get_props_at(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        at_ms: i64,
    ) -> StoreResult<Option<EdgeProperties>> {
        let prefix = temporal_edgeprop_pair_prefix(edge_type, src, tgt);
        let mut best: Option<(i64, EdgeProperties)> = None;
        for (key, value) in txn.base_prefix_scan(Partition::EdgeProp, &prefix)? {
            let Some((_, _, _, valid_from)) = decode_temporal_edgeprop_key(&key) else {
                continue;
            };
            if valid_from > at_ms {
                continue;
            }
            let props = Self::decode_props(&value)?;
            best = match best {
                Some((vf, _)) if vf >= valid_from => best,
                _ => Some((valid_from, props)),
            };
        }
        Ok(best.map(|(_, p)| p))
    }

    fn scan_edge_versions(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<Vec<(i64, EdgeProperties)>> {
        let prefix = temporal_edgeprop_pair_prefix(edge_type, src, tgt);
        let mut out = Vec::new();
        for (key, value) in txn.base_prefix_scan(Partition::EdgeProp, &prefix)? {
            let Some((_, _, _, valid_from)) = decode_temporal_edgeprop_key(&key) else {
                continue;
            };
            out.push((valid_from, Self::decode_props(&value)?));
        }
        out.sort_by_key(|(vf, _)| *vf);
        Ok(out)
    }

    fn delete_edge_temporal(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        valid_from_ms: i64,
    ) -> StoreResult<()> {
        let key = encode_temporal_edgeprop_key(edge_type, src, tgt, valid_from_ms);
        txn.delete(Partition::EdgeProp, &key)?;
        Ok(())
    }

    fn put_edge_discriminated(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator: &Value,
        props: &EdgeProperties,
    ) -> StoreResult<()> {
        let ep_key = Self::discriminated_key(edge_type, src, tgt, discriminator)?;
        let body = Self::encode_props(props)?;
        Self::claim_endpoints_alive(txn, src, tgt);
        Self::claim_pair(
            txn,
            edge_type,
            src,
            tgt,
            ClaimPredicate::PairInstanceWritten,
        );
        txn.merge_adj_add(&encode_adj_key_forward(edge_type, src), tgt.as_raw());
        txn.merge_adj_add(&encode_adj_key_reverse(edge_type, tgt), src.as_raw());
        txn.put(Partition::EdgeProp, &ep_key, &body)?;
        Ok(())
    }

    fn get_props_for(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator: &Value,
    ) -> StoreResult<Option<EdgeProperties>> {
        let unsupported = || Self::unsupported_discriminator(edge_type, discriminator);
        let len =
            discriminated_edgeprop_key_len(edge_type, discriminator).ok_or_else(unsupported)?;
        // No stored key is this long, and the engine takes none to look up.
        if len > MAX_EDGEPROP_KEY_LEN {
            return Ok(None);
        }
        let key = encode_discriminated_edgeprop_key(edge_type, src, tgt, discriminator)
            .ok_or_else(unsupported)?;
        match txn.read_untracked(Partition::EdgeProp, &key)? {
            Some(bytes) => Self::decode_props(&bytes).map(Some),
            None => Ok(None),
        }
    }

    fn scan_discriminators(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator_kind: &PropertyType,
    ) -> StoreResult<Vec<(Value, EdgeProperties)>> {
        let budget = QueryBudget::new(u64::MAX);
        let mut instances = Vec::new();
        self.for_each_discriminated(
            txn,
            edge_type,
            src,
            tgt,
            discriminator_kind,
            &budget,
            |discriminator, body| {
                instances.push((discriminator, Self::decode_props(body)?));
                Ok::<_, StoreError>(ControlFlow::Continue(()))
            },
        )?;
        Ok(instances)
    }

    fn for_each_discriminated<E>(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator_kind: &PropertyType,
        budget: &QueryBudget,
        mut visit: impl FnMut(Value, &[u8]) -> Result<ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<StorageError> + From<BudgetStop> + From<StoreError>,
    {
        let prefix = temporal_edgeprop_pair_prefix(edge_type, src, tgt);
        let end = Self::pair_instances_end(&prefix);
        txn.range_for_each(Partition::EdgeProp, &prefix, &end, budget, |key, body| {
            let discriminator =
                decode_discriminator_value(&key[prefix.len()..], discriminator_kind).ok_or_else(
                    || StoreError::Decode {
                        kind: "edge discriminator",
                        message: format!(
                            "an instance of edge type {edge_type} is keyed by no \
                             {discriminator_kind} value"
                        ),
                    },
                )?;
            visit(discriminator, body)
        })
    }

    fn delete_edge_discriminated(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        discriminator: &Value,
        budget: &QueryBudget,
    ) -> StoreResult<bool> {
        let key = Self::discriminated_key(edge_type, src, tgt, discriminator)?;
        if !txn.read_with(Partition::EdgeProp, &key, |body| body.is_some())? {
            return Ok(false);
        }
        txn.delete(Partition::EdgeProp, &key)?;
        let prefix = temporal_edgeprop_pair_prefix(edge_type, src, tgt);
        match Self::surviving_instance(txn, &prefix, &key, budget)? {
            // The pair stays adjacent by this instance alone, for all this
            // transaction knows. Two transactions deleting different
            // instances write no common key; whichever commits last would
            // otherwise leave the neighbour with no edge.
            Some(survivor) => txn.protect_read(Partition::EdgeProp, &survivor),
            None => {
                Self::claim_pair(
                    txn,
                    edge_type,
                    src,
                    tgt,
                    ClaimPredicate::PairInstancesComplete,
                );
                txn.merge_adj_remove(&encode_adj_key_forward(edge_type, src), tgt.as_raw());
                txn.merge_adj_remove(&encode_adj_key_reverse(edge_type, tgt), src.as_raw());
            }
        }
        Ok(true)
    }

    fn get_props_raw_tracked(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        instance: &EdgeInstance,
    ) -> StoreResult<Option<Vec<u8>>> {
        let key = Self::edgeprop_key(edge_type, src, tgt, instance)?;
        Ok(txn.get(Partition::EdgeProp, &key)?)
    }

    fn put_props(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        instance: &EdgeInstance,
        props: &[(u32, Value)],
    ) -> StoreResult<()> {
        let key = Self::edgeprop_key(edge_type, src, tgt, instance)?;
        let bytes = encode_edge_props(props).map_err(|e| StoreError::Decode {
            kind: "edge properties",
            message: format!("encode: {e}"),
        })?;
        if *instance != EdgeInstance::Sole {
            Self::claim_pair(
                txn,
                edge_type,
                src,
                tgt,
                ClaimPredicate::PairInstanceWritten,
            );
        }
        txn.put(Partition::EdgeProp, &key, &bytes)?;
        Ok(())
    }

    fn delete_props(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        instance: &EdgeInstance,
    ) -> StoreResult<()> {
        let key = Self::edgeprop_key(edge_type, src, tgt, instance)?;
        txn.delete(Partition::EdgeProp, &key)?;
        Ok(())
    }

    fn move_props(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        old_src: NodeId,
        old_tgt: NodeId,
        new_src: NodeId,
        new_tgt: NodeId,
    ) -> StoreResult<()> {
        let old_key = encode_edgeprop_key(edge_type, old_src, old_tgt);
        if let Some(bytes) = txn.get(Partition::EdgeProp, &old_key)? {
            let new_key = encode_edgeprop_key(edge_type, new_src, new_tgt);
            txn.put(Partition::EdgeProp, &new_key, &bytes)?;
            txn.delete(Partition::EdgeProp, &old_key)?;
        }
        Ok(())
    }

    fn edgeprop_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<(Vec<u8>, Option<Vec<u8>>)> {
        let key = encode_edgeprop_key(edge_type, src, tgt);
        let bytes = match snapshot {
            Some(snap) => engine
                .snapshot_get(&snap, Partition::EdgeProp, &key)?
                .map(|b| b.to_vec()),
            None => engine.get(Partition::EdgeProp, &key)?.map(|b| b.to_vec()),
        };
        Ok((key, bytes))
    }

    fn count_live_versions(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<usize> {
        let prefix = temporal_edgeprop_pair_prefix(edge_type, src, tgt);
        Ok(txn.prefix_scan(Partition::EdgeProp, &prefix)?.len())
    }

    fn delete_all_versions(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<()> {
        let versions = self.scan_versions_raw_tracked(txn, edge_type, src, tgt, None)?;
        Self::claim_pair(
            txn,
            edge_type,
            src,
            tgt,
            ClaimPredicate::PairInstancesComplete,
        );
        for (vf, _) in versions {
            let key = encode_temporal_edgeprop_key(edge_type, src, tgt, vf);
            txn.delete(Partition::EdgeProp, &key)?;
        }
        Ok(())
    }

    fn delete_pair_instances(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
    ) -> StoreResult<()> {
        // Every instance key starts with the pair's own key: a version or a
        // discriminator is appended after a separator, and the endpoint ids
        // are fixed-width, so the prefix reaches no other pair.
        let pair = encode_edgeprop_key(edge_type, src, tgt);
        let stored = txn.prefix_scan(Partition::EdgeProp, &pair)?;
        // Only a pair of several instances can gain another one meanwhile,
        // which this deletion would then not have covered.
        if stored.iter().any(|(key, _)| key.len() > pair.len()) {
            Self::claim_pair(
                txn,
                edge_type,
                src,
                tgt,
                ClaimPredicate::PairInstancesComplete,
            );
        }
        for (key, _) in stored {
            txn.delete(Partition::EdgeProp, &key)?;
        }
        Ok(())
    }

    fn transfer_all_versions(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        old_src: NodeId,
        old_tgt: NodeId,
        new_src: NodeId,
        new_tgt: NodeId,
    ) -> StoreResult<()> {
        let versions = self.scan_versions_raw_tracked(txn, edge_type, old_src, old_tgt, None)?;
        // Moving every version empties the old pair and writes into the new
        // one, so both ends of the move state their membership change.
        Self::claim_pair(
            txn,
            edge_type,
            old_src,
            old_tgt,
            ClaimPredicate::PairInstancesComplete,
        );
        if !versions.is_empty() {
            Self::claim_pair(
                txn,
                edge_type,
                new_src,
                new_tgt,
                ClaimPredicate::PairInstanceWritten,
            );
        }
        for (vf, bytes) in versions {
            let new_key = encode_temporal_edgeprop_key(edge_type, new_src, new_tgt, vf);
            // Same-version duplicate at the new key collapses to the existing one.
            if txn.get(Partition::EdgeProp, &new_key)?.is_none() {
                txn.put(Partition::EdgeProp, &new_key, &bytes)?;
            }
            let old_key = encode_temporal_edgeprop_key(edge_type, old_src, old_tgt, vf);
            txn.delete(Partition::EdgeProp, &old_key)?;
        }
        Ok(())
    }

    fn scan_versions_raw_tracked(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
        tgt: NodeId,
        upper_ms: Option<i64>,
    ) -> StoreResult<Vec<(i64, Vec<u8>)>> {
        let prefix = temporal_edgeprop_pair_prefix(edge_type, src, tgt);
        let scanned = txn.prefix_scan(Partition::EdgeProp, &prefix)?;
        let bound = upper_ms.map(|ms| valid_from_upper_bound_key(edge_type, src, tgt, ms));
        let mut out = Vec::new();
        for (key, bytes) in scanned {
            if let Some(ref b) = bound
                && &key >= b
            {
                continue;
            }
            if let Some((_, _, _, vf)) = decode_temporal_edgeprop_key(&key) {
                out.push((vf, bytes));
            }
        }
        Ok(out)
    }

    fn write_fwd_key(&self, buf: &mut Vec<u8>, edge_type: &str, src: NodeId) {
        write_adj_key_forward(edge_type, src, buf);
    }

    fn write_rev_key(&self, buf: &mut Vec<u8>, edge_type: &str, tgt: NodeId) {
        write_adj_key_reverse(edge_type, tgt, buf);
    }

    fn posting_for_key(
        &self,
        txn: &Transaction,
        adj_key: &[u8],
    ) -> StoreResult<Option<PostingList>> {
        let plist = Self::read_posting_list(txn, adj_key)?;
        Ok((!plist.is_empty()).then_some(plist))
    }

    fn posting_fwd(
        &self,
        txn: &Transaction,
        edge_type: &str,
        src: NodeId,
    ) -> StoreResult<Option<PostingList>> {
        let plist = Self::read_posting_list(txn, &encode_adj_key_forward(edge_type, src))?;
        Ok((!plist.is_empty()).then_some(plist))
    }

    fn posting_rev(
        &self,
        txn: &Transaction,
        edge_type: &str,
        tgt: NodeId,
    ) -> StoreResult<Option<PostingList>> {
        let plist = Self::read_posting_list(txn, &encode_adj_key_reverse(edge_type, tgt))?;
        Ok((!plist.is_empty()).then_some(plist))
    }

    fn posting_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        adj_key: &[u8],
    ) -> StoreResult<Option<PostingList>> {
        let bytes = match snapshot {
            Some(snap) => engine.snapshot_get(&snap, Partition::Adj, adj_key)?,
            None => engine.get(Partition::Adj, adj_key)?,
        };
        match bytes {
            Some(b) => Ok(Some(PostingList::from_bytes(&b).map_err(Self::decode_err)?)),
            None => Ok(None),
        }
    }

    fn merge_add_fwd(&self, txn: &mut Transaction, edge_type: &str, src: NodeId, uid: u64) {
        // Every adjacency add goes through here or through its reverse twin,
        // whichever layer above stages it, so this is where the attachment
        // states what it needs: both ends keeping their identity. The two
        // sides state the same pair and the set keeps one copy.
        Self::claim_endpoints_alive(txn, src, NodeId::from_raw(uid));
        txn.merge_adj_add(&encode_adj_key_forward(edge_type, src), uid);
    }

    fn merge_add_rev(&self, txn: &mut Transaction, edge_type: &str, tgt: NodeId, uid: u64) {
        Self::claim_endpoints_alive(txn, NodeId::from_raw(uid), tgt);
        txn.merge_adj_add(&encode_adj_key_reverse(edge_type, tgt), uid);
    }

    fn merge_remove_fwd(&self, txn: &mut Transaction, edge_type: &str, src: NodeId, uid: u64) {
        txn.merge_adj_remove(&encode_adj_key_forward(edge_type, src), uid);
    }

    fn merge_remove_rev(&self, txn: &mut Transaction, edge_type: &str, tgt: NodeId, uid: u64) {
        txn.merge_adj_remove(&encode_adj_key_reverse(edge_type, tgt), uid);
    }

    fn unhook_from_target(&self, txn: &mut Transaction, edge_type: &str, src: NodeId, tgt: NodeId) {
        txn.merge_adj_remove(&encode_adj_key_reverse(edge_type, tgt), src.as_raw());
        txn.note_removed_edge(&encode_edgeprop_key(edge_type, src, tgt));
    }

    fn delete_adj_fwd(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        src: NodeId,
    ) -> StoreResult<()> {
        txn.delete(Partition::Adj, &encode_adj_key_forward(edge_type, src))?;
        Ok(())
    }

    fn delete_adj_rev(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        tgt: NodeId,
    ) -> StoreResult<()> {
        txn.delete(Partition::Adj, &encode_adj_key_reverse(edge_type, tgt))?;
        Ok(())
    }

    fn purge_adj(
        &self,
        txn: &mut Transaction,
        edge_type: &str,
        node: NodeId,
        forward: bool,
    ) -> StoreResult<()> {
        let key = if forward {
            encode_adj_key_forward(edge_type, node)
        } else {
            encode_adj_key_reverse(edge_type, node)
        };
        txn.delete(Partition::Adj, &key)?;
        txn.drop_adj_merges(&key);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;
