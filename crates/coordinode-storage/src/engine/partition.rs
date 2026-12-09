//! Storage partitions (column families) for different data categories.

/// The logical partitions used by the storage engine.
///
/// Each partition maps to a storage partition (similar to a column family in
/// RocksDB). Data is separated by category for independent compaction,
/// compression tuning, and scan isolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Partition {
    /// `node:` — Node properties (MessagePack-encoded).
    /// Key format: `node:<shard_id>:<node_id>`
    Node,

    /// `adj:` — Adjacency posting lists (forward + reverse edges).
    /// Key format: `adj:<TYPE>:{out|in}:<src_or_tgt>`
    Adj,

    /// `edgeprop:` — Edge properties (facets).
    /// Key format: `edgeprop:<TYPE>:<src>:<tgt>`
    EdgeProp,

    /// `blob:`: BlobStore chunk payload, one immutable copy per content
    /// and generation. Key format: `blob:<scope><content><generation>`
    Blob,

    /// BlobStore records: the catalog of chunk copies (`blobcat:`), the
    /// owners referencing chunks (`blobmeta:`, `s3:`, `blobref:`), staged
    /// uploads (`blobstage:`) and release candidates (`blobcand:`).
    BlobRef,

    /// `schema:` — Graph schema definitions (labels, edge types, constraints).
    /// Key format: `schema:<kind>:<name>`
    Schema,

    /// `idx:` — Secondary index entries (B-tree, vector, full-text).
    /// Key format: `idx:<index_name>:<encoded_value>:<node_id>`
    Idx,

    /// `raft:` — Raft log entries and consensus metadata.
    /// Key format: `raft:<kind>:<index>`
    Raft,

    /// `counter:` — Atomic i64 counters (node degree cache, analytics).
    /// Key format: `counter:<scope>:<id>` (e.g., `counter:degree:42`)
    /// Uses `CounterMerge` operator: base i64 + sum of delta operands.
    Counter,

    /// `vec:` — f32 vector truth tier.
    /// Key format: `vec:<label_id>:<property_id>:<node_id>`
    /// Value: dense f32 little-endian bytes (`dim × 4` bytes).
    /// Per-vector source of truth; HNSW in-RAM codecs (RaBitQ default,
    /// optional SQ8 / PolarQuant / PQ) regenerate from here on
    /// calibration. Cross-shard rerank fetches f32 directly
    /// (matches Qdrant / Weaviate / ES BBQ pattern — no intermediate
    /// quantized disk tier).
    VectorF32,

    /// `registry:` — per-shard consumer-retention registry.
    /// Key format: `registry:<consumer_id>`. Holds `ConsumerRegistration`
    /// records replicated through this shard's Raft group; the minimum
    /// checkpoint over the keyspace is the shard's retention floor.
    Registry,

    /// The canonical timeline of temporal nodes: one entry per version of a
    /// node at its version key `node:<shard>:<id>:<valid_from>`, holding the
    /// state as currently known, and the history of what each commit stated
    /// of a version (assertions naming entries of per-commit blocks).
    /// Application data, kept past the time-travel window.
    NodeHistory,

    /// The system set's Schema tree: the records that hold for the whole
    /// deployment or its replication group rather than one namespace (the
    /// namespace catalog and its policies, identifier leases, client
    /// operation records, the consensus state machine's records, the group's
    /// version and identity, the engine's own placement and recovery
    /// records). Kept like a namespace's Schema tree: the same replication,
    /// coverage, retention and backup.
    Deployment,
}

impl From<coordinode_core::txn::proposal::PartitionId> for Partition {
    fn from(id: coordinode_core::txn::proposal::PartitionId) -> Self {
        use coordinode_core::txn::proposal::PartitionId;
        match id {
            PartitionId::Node => Self::Node,
            PartitionId::Adj => Self::Adj,
            PartitionId::EdgeProp => Self::EdgeProp,
            PartitionId::Blob => Self::Blob,
            PartitionId::BlobRef => Self::BlobRef,
            PartitionId::Schema => Self::Schema,
            PartitionId::Idx => Self::Idx,
            PartitionId::Counter => Self::Counter,
            PartitionId::VectorF32 => Self::VectorF32,
            PartitionId::Registry => Self::Registry,
            PartitionId::NodeHistory => Self::NodeHistory,
            PartitionId::Deployment => Self::Deployment,
        }
    }
}

impl Partition {
    /// Where the node row keyed `key` lives: a version of a temporal node
    /// in the canonical timeline, anything else (a node's own record) in
    /// [`Self::Node`].
    #[must_use]
    pub fn of_node_row(key: &[u8]) -> Self {
        if coordinode_core::graph::node::decode_temporal_node_key(key).is_some() {
            Self::NodeHistory
        } else {
            Self::Node
        }
    }

    /// The proposal partition a mutation of this partition names, or `None`
    /// for the Raft partition, which no proposal writes.
    pub fn proposal_id(self) -> Option<coordinode_core::txn::proposal::PartitionId> {
        use coordinode_core::txn::proposal::PartitionId;
        Some(match self {
            Self::Node => PartitionId::Node,
            Self::Adj => PartitionId::Adj,
            Self::EdgeProp => PartitionId::EdgeProp,
            Self::Blob => PartitionId::Blob,
            Self::BlobRef => PartitionId::BlobRef,
            Self::Schema => PartitionId::Schema,
            Self::Idx => PartitionId::Idx,
            Self::Raft => return None,
            Self::Counter => PartitionId::Counter,
            Self::VectorF32 => PartitionId::VectorF32,
            Self::Registry => PartitionId::Registry,
            Self::NodeHistory => PartitionId::NodeHistory,
            Self::Deployment => PartitionId::Deployment,
        })
    }

    /// The storage partition name for this logical partition.
    pub fn name(self) -> &'static str {
        match self {
            Self::Node => "node",
            Self::Adj => "adj",
            Self::EdgeProp => "edgeprop",
            Self::Blob => "blob",
            Self::BlobRef => "blobref",
            Self::Schema => "schema",
            Self::Idx => "idx",
            Self::Raft => "raft",
            Self::Counter => "counter",
            Self::VectorF32 => "vec",
            Self::Registry => "registry",
            Self::NodeHistory => "nodehist",
            Self::Deployment => "deployment",
        }
    }

    /// True when writes in this partition are commutative (merge
    /// operators) and therefore conflict-free for OCC purposes —
    /// concurrent writers cannot produce a lost-update because the
    /// merge function composes them at read time.
    ///
    /// Used by [`crate::engine::coordinator::MultiModalCoordinator::validate_occ`]
    /// to skip conflict checks on these partitions: a read of a
    /// commutative partition imposes no read-write ordering constraint.
    ///
    /// Currently `Adj` (posting-list merge ops for edge insertions and
    /// removals) and `Counter` (additive deltas).
    pub fn is_commutative(self) -> bool {
        matches!(self, Self::Adj | Self::Counter)
    }

    /// Whether a record of this partition carries its revision: the commit
    /// timestamp of the write that produced its value. Every partition whose
    /// records are replaced rather than folded from operands does.
    pub const fn carries_revision(self) -> bool {
        !matches!(self, Self::Adj | Self::Counter)
    }

    /// Whether this partition holds the deployment's own state (the consumer
    /// registry, this node's consensus state) rather than data. Its records
    /// are read only as they stand now, so the time-travel window keeps no
    /// history of them: compaction holds back only for live snapshot pins.
    pub const fn is_system(self) -> bool {
        matches!(self, Self::Registry | Self::Raft)
    }

    /// Whether this partition's tree belongs to the deployment's system set
    /// rather than to a namespace: the consensus log, the consumer registry
    /// and the deployment's records. Every other partition has a tree in
    /// each namespace's set.
    pub const fn is_deployment(self) -> bool {
        matches!(self, Self::Registry | Self::Raft | Self::Deployment)
    }

    /// The key prefix under which this partition holds data a user put
    /// there, or `None` when the whole partition is state the deployment
    /// keeps about itself.
    ///
    /// `Raft` is consensus state, `Registry` internal bookkeeping and
    /// `Deployment` the deployment's own records, so none of them holds
    /// any. A namespace's `Schema` tree keeps the operator's label and
    /// edge-type definitions under its own `schema:` prefix beside the
    /// records the engine derives for the namespace (field bindings, index
    /// state). Every other partition holds nothing but what was written to
    /// it.
    ///
    /// This is what lets a node answer whether it holds anything of its own,
    /// which decides whether it may join a group that already has data.
    pub fn user_data_prefix(self) -> Option<&'static [u8]> {
        match self {
            Self::Raft | Self::Registry | Self::Deployment => None,
            Self::Schema => Some(b"schema:"),
            _ => Some(b""),
        }
    }

    /// Whether `key` in this partition is data a user put there, by the
    /// measure of [`Self::user_data_prefix`].
    pub fn is_user_key(self, key: &[u8]) -> bool {
        self.user_data_prefix()
            .is_some_and(|prefix| key.starts_with(prefix))
    }

    /// This partition's position in [`Self::all`], for tables indexed by
    /// partition.
    pub(crate) const fn position(self) -> usize {
        match self {
            Self::Node => 0,
            Self::Adj => 1,
            Self::EdgeProp => 2,
            Self::Blob => 3,
            Self::BlobRef => 4,
            Self::Schema => 5,
            Self::Idx => 6,
            Self::Raft => 7,
            Self::Counter => 8,
            Self::VectorF32 => 9,
            Self::Registry => 10,
            Self::NodeHistory => 11,
            Self::Deployment => 12,
        }
    }

    /// The number of partitions.
    pub(crate) const COUNT: usize = 13;

    /// All partitions in creation order.
    pub fn all() -> &'static [Partition] {
        &[
            Self::Node,
            Self::Adj,
            Self::EdgeProp,
            Self::Blob,
            Self::BlobRef,
            Self::Schema,
            Self::Idx,
            Self::Raft,
            Self::Counter,
            Self::VectorF32,
            Self::Registry,
            Self::NodeHistory,
            Self::Deployment,
        ]
    }
}

#[cfg(test)]
mod tests;
