//! Raft proposal pipeline: abstraction for replicating mutations.
//!
//! The proposal pipeline sits between OCC validation (executor) and storage
//! (CoordiNode storage). In single-node CE, the [`ProposalPipeline`] implementation applies
//! mutations directly. In distributed CE, it replicates via Raft before
//! applying.
//!
//! ## Flow
//!
//! ```text
//! Executor: OCC check → assign commit_ts → create RaftProposal
//!   → pipeline.propose_and_wait(proposal)
//!     → [Raft replication in cluster mode]
//!     → apply mutations to MvccEngine at commit_ts
//!     → ACK
//! ```
//!
//! ## Design decisions
//!
//! - OCC check happens BEFORE the proposal (no wasted Raft bandwidth on
//!   doomed transactions).
//! - `commit_ts` is assigned BEFORE the proposal so all replicas apply at the
//!   same timestamp.
//! - The trait is synchronous for now (single-node). Distributed mode will
//!   add async propose-and-wait with error channels.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use super::timestamp::Timestamp;

/// Unique proposal identifier for deduplication.
///
/// In single-node mode, dedup is not strictly needed but the ID generator
/// prepares the abstraction for Raft replay scenarios where
/// leader changes can cause proposal re-delivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProposalId(u64);

impl ProposalId {
    /// Create from raw value (for testing / deserialization).
    pub fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Get the raw u64 value.
    pub fn as_raw(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for ProposalId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "prop:{}", self.0)
    }
}

/// Monotonic proposal ID generator.
///
/// Thread-safe, lock-free. Each call to `next()` returns a unique ID: a
/// monotonically increasing u64 counting up from the generator's base. A
/// process draws a random base, so two processes (or one restarted) do not
/// hand out the same ids.
pub struct ProposalIdGenerator {
    counter: AtomicU64,
}

impl ProposalIdGenerator {
    /// Create a new generator starting from 1.
    pub fn new() -> Self {
        Self {
            counter: AtomicU64::new(0),
        }
    }

    /// Create a generator whose ids start just after `base`.
    ///
    /// Ids must not repeat across processes: the state machine drops a
    /// proposal whose id and size it has already applied, and it re-applies
    /// the log of earlier incarnations after a restart. A production
    /// generator therefore starts at a base drawn fresh for each process (a
    /// random 64-bit point, so two processes' ranges overlap only with
    /// probability ids-issued / 2^64); a fixed base is for tests.
    pub fn with_base(base: u64) -> Self {
        Self {
            counter: AtomicU64::new(base),
        }
    }

    /// Allocate the next proposal ID.
    pub fn next(&self) -> ProposalId {
        // A random base may sit anywhere in the range; wrapping past the top
        // keeps the sequence unique for all but the one wrap.
        ProposalId(self.counter.fetch_add(1, Ordering::SeqCst).wrapping_add(1))
    }
}

impl Default for ProposalIdGenerator {
    fn default() -> Self {
        Self::new()
    }
}

/// A starting point for this process's proposal ids: random, so it repeats
/// neither an earlier incarnation's ids (whose log the state machine
/// re-applies after a restart) nor another member's.
///
/// `RandomState` draws its keys from OS entropy once per process and steps
/// them per instance; hashing the wall clock through it yields a fresh 64-bit
/// value without another dependency.
pub fn fresh_proposal_id_base() -> u64 {
    // no-std: a caller-provided entropy source.
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    hasher.write_u128(now);
    hasher.finish()
}

/// A single mutation within a proposal.
///
/// Represents a versioned put or delete on a specific partition and key.
/// The value is already serialized (MessagePack for nodes, posting lists
/// for adj, etc.). The commit_ts from the parent proposal is used to
/// encode the versioned key at apply time.
///
/// `Merge` mutations bypass MVCC key versioning — they write raw merge
/// operands directly to StorageEngine, not through MvccEngine. The LSM
/// engine combines operands lazily during reads and compaction. Used for
/// adjacency posting lists (conflict-free concurrent edge writes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Mutation {
    /// Write a key-value pair at the proposal's commit_ts.
    Put {
        /// Storage partition (node, adj, edgeprop, etc.).
        partition: PartitionId,
        /// User key (without MVCC timestamp suffix).
        key: Vec<u8>,
        /// Serialized value.
        value: Vec<u8>,
    },
    /// Write a tombstone (delete marker) at the proposal's commit_ts.
    Delete {
        /// Storage partition.
        partition: PartitionId,
        /// User key (without MVCC timestamp suffix).
        key: Vec<u8>,
    },
    /// Store a merge operand (bypasses MVCC key versioning).
    ///
    /// Applied via `StorageEngine::merge()` — the LSM engine's merge operator
    /// combines operands with any existing base value. For the `Adj` partition,
    /// operands are encoded via `coordinode_storage::engine::merge::encode_*`.
    ///
    /// Merge writes use raw keys (no timestamp suffix). MVCC visibility is
    /// handled by LSM sequence numbers, not application-level timestamps.
    Merge {
        /// Storage partition (typically Adj).
        partition: PartitionId,
        /// Raw key (no MVCC timestamp suffix).
        key: Vec<u8>,
        /// Encoded merge operand.
        operand: Vec<u8>,
    },
    /// Delete every key in the half-open range `[start, end)` with one MVCC
    /// range tombstone. Produced by run-length coalescing a dense
    /// contiguous run of deleted keys, or by a whole-prefix DROP. The range
    /// covers only keys that are all being deleted — never across a gap holding a
    /// surviving key.
    RemoveRange {
        /// Storage partition.
        partition: PartitionId,
        /// Inclusive start bound.
        start: Vec<u8>,
        /// Exclusive end bound.
        end: Vec<u8>,
    },
    /// A metadata change whose effects the ordered application decides
    /// against the state it applies to, rather than the proposer against the
    /// state it last read. Its effects land in the Schema partition.
    Command(MetadataCommand),
    /// Entry maintenance of a DERIVED index: every member derives the
    /// entries from the sealed interpretation and exact inputs carried here,
    /// never from its current catalog or rows.
    Derive(DerivedIndexWork),
    /// A change to the client operation records, decided where the unit is
    /// applied, in log order. A `Bind` decides whether the unit's other
    /// effects apply at all: the first attempt of an operation applies, any
    /// later one applies nothing.
    Operation(super::operation::OperationCommand),
    /// What the unit's application effects mean where its row changes alone
    /// cannot tell: the change feed reads it, applying it changes nothing.
    /// At most one per unit, after its row changes and before its operation
    /// command.
    Effects(UnitEffects),
    /// The namespace the operations after it, up to the next one, belong to.
    /// Every operation on a namespace's data
    /// ([`Mutation::requires_namespace`]) follows one; the deployment's own
    /// writes need none. A unit writing several namespaces names each before
    /// its writes, and applies as one.
    Namespace(crate::namespace::NamespaceId),
    /// The principal the unit acts for: every member checks the unit's
    /// grants against it, against the catalog state the log has produced up
    /// to the unit, as one step with applying it. At most one per unit, as
    /// its first operation; a unit with none is the store's own work or a
    /// write of an explicitly trusted caller.
    Actor(crate::access::PrincipalId),
}

/// An acting principal that is not the unit's first operation, or a second
/// one, at this position of its unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("operation {at} of the unit names an acting principal; only the first may")]
pub struct MisplacedActor {
    /// The operation's position in its unit.
    pub at: usize,
}

/// Refuse `mutations` when an acting principal is anything but their first
/// operation.
///
/// # Errors
///
/// [`MisplacedActor`] at the first such principal.
pub fn check_actor(mutations: &[Mutation]) -> Result<(), MisplacedActor> {
    match mutations
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, m)| matches!(m, Mutation::Actor(_)))
    {
        Some((at, _)) => Err(MisplacedActor { at }),
        None => Ok(()),
    }
}

/// Whether applying `mutations` may decide they take no effect: an operation
/// binding the log already holds refuses a repeat, and an acting principal
/// that lacks a grant at the unit's place in the log refuses the unit. A
/// reader of the raw log asks the applied state whether such a unit applied;
/// any other unit applied as recorded.
#[must_use]
pub fn decided_at_apply(mutations: &[Mutation]) -> bool {
    actor_of(mutations).is_some()
        || mutations
            .iter()
            .any(|m| matches!(m, Mutation::Operation(_)))
}

/// The operations of a unit after its acting principal: what applies once
/// the principal's grants are checked, and what the positions DERIVED work
/// names count in.
#[must_use]
pub fn unit_body(mutations: &[Mutation]) -> &[Mutation] {
    match mutations.split_first() {
        Some((Mutation::Actor(_), rest)) => rest,
        _ => mutations,
    }
}

/// The principal `mutations` act for, if they name one.
#[must_use]
pub fn actor_of(mutations: &[Mutation]) -> Option<&crate::access::PrincipalId> {
    match mutations.first() {
        Some(Mutation::Actor(principal)) => Some(principal),
        _ => None,
    }
}

/// An operation on a namespace's data with no namespace named before it, at
/// this position of its unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("operation {at} of the unit writes a namespace's data and names no namespace")]
pub struct Unscoped {
    /// The operation's position in its unit.
    pub at: usize,
}

/// The unit of `mutations` in `namespace`: the marker naming it, then the
/// operations.
pub fn in_namespace(
    namespace: crate::namespace::NamespaceId,
    mutations: impl IntoIterator<Item = Mutation>,
) -> Vec<Mutation> {
    core::iter::once(Mutation::Namespace(namespace))
        .chain(mutations)
        .collect()
}

/// Refuse `mutations` when an operation on a namespace's data comes before
/// any namespace is named.
///
/// # Errors
///
/// [`Unscoped`] at the first such operation.
pub fn check_scoped(mutations: &[Mutation]) -> Result<(), Unscoped> {
    let mut named = false;
    for (at, mutation) in mutations.iter().enumerate() {
        match mutation {
            Mutation::Namespace(_) => named = true,
            m if m.requires_namespace() && !named => return Err(Unscoped { at }),
            _ => {}
        }
    }
    Ok(())
}

/// The projection interpretation this build seals a unit's
/// [`UnitEffects`] under and reads them by.
pub const EFFECTS_INTERPRETATION: u32 = 1;

/// The logical context of one unit's application effects that its row
/// changes do not carry: the routing membership a node had before the unit,
/// and the relationships it removed without naming them. Payloads are never
/// repeated here; each entry names a target the unit's rows change.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UnitEffects {
    /// The projection interpretation the context was sealed under.
    pub interpretation: u32,
    /// Nodes whose row changes cannot prove their routing membership before
    /// the unit: removal, a document delta, or a record whose labels the
    /// unit changed. In key order.
    pub nodes: Vec<NodeBasis>,
    /// Relationships the unit removed that no forward adjacency removal of
    /// the unit names, as edge property keys: the pair's key, or an
    /// instance's key with its version or discriminator. In key order.
    pub removed_edges: Vec<Vec<u8>>,
    /// The range removals of the unit that stand for a run of point deletes:
    /// every key of the start's length from the start up to the end, each
    /// deleted on its own. Any other range removal of the unit removes a key
    /// range as such. Each is its position among the unit's row changes
    /// (puts, deletes, merges and range removals), which a reader of rows
    /// keeps as they are. Ascending, all before the context.
    pub runs: Vec<u32>,
    /// The labels each type label the unit routes by implied when it
    /// committed, transitively, for each type implying any: the
    /// interpretation the unit's node routing is read under, after the
    /// catalog has changed. In label order.
    pub implications: Vec<Implication>,
    /// Changes of what a type implies the unit put in force: every node of
    /// the type gains and loses labels without a row of its own changing.
    pub scope_changes: Vec<ScopeChange>,
    /// Labels the unit dropped: each identity ends here, whether or not a
    /// node of it was left to remove. In label order.
    pub dropped: Vec<crate::schema::label_id::LabelId>,
}

/// The labels a type label implies, transitively, without itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Implication {
    /// The type label.
    pub label: crate::schema::label_id::LabelId,
    /// What it implies, in label order.
    pub implies: Vec<crate::schema::label_id::LabelId>,
}

/// A change of what type `label` implies, put in force by one activation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeChange {
    /// The type label.
    pub label: crate::schema::label_id::LabelId,
    /// The activation that put it in force: distinct for every change, a
    /// change back to an earlier declaration included.
    pub activation: u64,
    /// What it implied before, transitively, in label order.
    pub before: Vec<crate::schema::label_id::LabelId>,
    /// What it implies after, transitively, in label order.
    pub after: Vec<crate::schema::label_id::LabelId>,
}

impl UnitEffects {
    /// An empty context under this build's interpretation.
    pub fn new() -> Self {
        Self {
            interpretation: EFFECTS_INTERPRETATION,
            nodes: Vec::new(),
            removed_edges: Vec::new(),
            runs: Vec::new(),
            implications: Vec::new(),
            scope_changes: Vec::new(),
            dropped: Vec::new(),
        }
    }

    /// Whether it says nothing beyond its interpretation.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
            && self.removed_edges.is_empty()
            && self.runs.is_empty()
            && self.implications.is_empty()
            && self.scope_changes.is_empty()
            && self.dropped.is_empty()
    }

    /// Approximate encoded size, for rate limiting and buffer accounting.
    pub fn size_estimate(&self) -> usize {
        let nodes: usize = self
            .nodes
            .iter()
            .map(|n| n.key.len() + 1 + n.labels.len() * 4)
            .sum();
        let edges: usize = self.removed_edges.iter().map(|k| k.len() + 1).sum();
        let implications: usize = self
            .implications
            .iter()
            .map(|i| 5 + i.implies.len() * 4)
            .sum();
        let scopes: usize = self
            .scope_changes
            .iter()
            .map(|s| 14 + (s.before.len() + s.after.len()) * 4)
            .sum();
        4 + nodes + edges + self.runs.len() * 4 + implications + scopes + self.dropped.len() * 5
    }
}

/// The labels a node stored when the unit first touched it: its type label
/// first, then its own auxiliary labels, as its record stores them. Empty
/// when the node did not exist then.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeBasis {
    /// The node's key in the node partition, a temporal version's included.
    pub key: Vec<u8>,
    /// Its stored labels before the unit.
    pub labels: Vec<crate::schema::label_id::LabelId>,
}

/// The maintenance binding a DERIVED effect was sealed under.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexBinding {
    /// The index's maintenance-policy epoch when the effect was sealed.
    pub epoch: u64,
    /// Everything that decides the index's entries.
    pub interpretation: crate::index::derive::IndexInterpretation,
}

/// Where a DERIVED effect finds a node's new membership.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DerivedSource {
    /// The node record put by the operation at this position of the same
    /// unit: members extract the membership from that record.
    UnitRecord(u32),
    /// The membership itself, when the unit holds no whole record to extract
    /// it from (a merge-operand update), or `None` when the node leaves the
    /// index.
    Values(Option<Vec<crate::graph::types::Value>>),
}

/// One node's membership change in one DERIVED index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DerivedIndexWork {
    /// The binding the change was sealed under.
    pub binding: IndexBinding,
    /// The node.
    pub node_id: u64,
    /// The `valid_from` of the node's version whose membership changes, for
    /// a temporal node; `None` for a node that is not temporal.
    pub valid_from: Option<i64>,
    /// Its membership before the unit, or `None` when it had no entry.
    pub old: Option<Vec<crate::graph::types::Value>>,
    /// Its membership after the unit.
    pub new: DerivedSource,
}

/// A metadata change decided at ordered application.
///
/// Two proposers reading the same state would pick the same new id; applying
/// the decision in log order is what makes one of them win and the other see
/// the winner. Each command's effects are write-once records (one key per
/// binding, one per lease), so the order commit timestamps put them in never
/// matters, only the order they were applied in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MetadataCommand {
    /// Get-or-create field bindings: each name without one gets the next id
    /// above the dictionary's frontier, in the order given. The whole batch
    /// is refused, publishing nothing, when it is invalid or the id space
    /// cannot hold it.
    RegisterFields {
        /// Names to bind, at most
        /// [`MAX_REGISTRATION_BATCH`](crate::graph::intern::MAX_REGISTRATION_BATCH).
        names: Vec<String>,
    },
    /// Publish exactly these bindings, for data already encoded with them.
    /// Refused as a whole when any contradicts a published binding.
    AdoptFields {
        /// `(name, id)` pairs to publish.
        bindings: Vec<(String, u32)>,
    },
    /// Get-or-create label identities: each name without a live binding gets
    /// the identity after the newest issued and an implicit binding, in the
    /// order given. A name already bound keeps its identity, so concurrent
    /// first uses of a label converge on one. Refused as a whole, publishing
    /// nothing, when invalid.
    BindLabels {
        /// Label names to bind, at most
        /// [`MAX_REGISTRATION_BATCH`](crate::graph::intern::MAX_REGISTRATION_BATCH).
        names: Vec<String>,
    },
    /// Grant the NodeId range `(base, ceiling]` to the proposer identified by
    /// `token`, only while the granted ceiling is still `base`.
    GrantNodeLease {
        /// The ceiling the proposer read.
        base: u64,
        /// The ceiling it asks for.
        ceiling: u64,
        /// Identifies the grant, so the proposer can tell it won.
        token: [u8; crate::graph::node::NODE_LEASE_TOKEN_LEN],
    },
    /// Record that the group runs `pair` from here on, unless the last
    /// record already says so. Proposed by the first leader at a pair.
    RecordGroupPair {
        /// The pair the leader runs.
        pair: crate::version::VersionPair,
    },
    /// Record the deployment's identity, unless one is recorded already:
    /// the first record stands for the deployment's life.
    RecordDeployment {
        /// The identity the founding leader chose.
        id: crate::group::DeploymentId,
    },
    /// Write `put` into the consumer registry only if every record named in
    /// `expect` holds exactly the bytes given (`None`: no record), decided
    /// against the registry as the command applies, in log order. Refused,
    /// writing nothing, when one differs. Its conditions and writes are all
    /// in the registry partition, so a replay that decides it again after a
    /// crash reads the same records it read the first time.
    ConditionalRegistryWrite {
        /// Registry keys and the exact bytes each must hold.
        expect: Vec<(Vec<u8>, Option<Vec<u8>>)>,
        /// Registry keys and the values written when every condition holds.
        put: Vec<(Vec<u8>, Vec<u8>)>,
    },
    /// Create a namespace named `name` under the next namespace id the
    /// deployment's catalog hands out, unless a live namespace holds the
    /// name or the name is not one a namespace may have: refused then,
    /// writing nothing. The record keeps `token`, so the proposer can tell
    /// its own creation from another one of the same name.
    CreateNamespace {
        /// The name, as [`crate::namespace::validate_namespace_name`] admits.
        name: String,
        /// Identifies the creation.
        token: [u8; crate::namespace::NAMESPACE_TOKEN_LEN],
        /// Its data-block storage settings; unset ones inherit the
        /// deployment's.
        storage: crate::namespace::NamespaceStorage,
    },
    /// Begin dropping the live namespace `name`: the name is free at once,
    /// and the namespace's record marks it dropping until its trees are
    /// gone. Refused, writing nothing, when no live namespace has the name.
    DropNamespace {
        /// The name of the namespace to drop.
        name: String,
    },
    /// Change the storage settings `change` names of the live namespace
    /// `name`, keeping the others; data written from then on follows them.
    /// Refused, writing nothing, when no live namespace has the name.
    SetNamespaceStorage {
        /// The name of the namespace.
        name: String,
        /// The settings to change; unset ones are kept.
        change: crate::namespace::NamespaceStorage,
    },
    /// Give `grantee` the right `role` on the live namespace `namespace`,
    /// replacing a right it held there. Refused, writing nothing, when the
    /// namespace or the role named is not live.
    GrantAccess {
        /// The namespace's name.
        namespace: String,
        /// Who receives the right.
        grantee: GranteeName,
        /// The right.
        role: crate::access::NamespaceRole,
    },
    /// Take every right `grantee` holds on each of `namespaces`, as one
    /// change: no state of the store has it holding some of them and not
    /// the others. Refused, writing nothing, when a namespace or the role
    /// named is not live.
    RevokeAccess {
        /// The namespaces' names.
        namespaces: Vec<String>,
        /// Who loses the rights.
        grantee: GranteeName,
    },
    /// Take the direct right `grantee` holds on `namespace`, only while its
    /// stored level is still `role` where the change applies: a grant an
    /// earlier change replaced with another level survives. Writes nothing
    /// otherwise.
    RevokeGrant {
        /// The namespace's name.
        namespace: String,
        /// Who loses the right.
        grantee: GranteeName,
        /// The level the right must still have.
        role: crate::access::NamespaceRole,
    },
    /// Move the right `role` on `namespace` from `from` to `to`, only while
    /// `from` holds exactly that right there; refused, writing nothing,
    /// otherwise.
    TransferAccess {
        /// The namespace's name.
        namespace: String,
        /// The right moved.
        role: crate::access::NamespaceRole,
        /// The principal that holds it now.
        from: crate::access::PrincipalId,
        /// The principal that receives it.
        to: crate::access::PrincipalId,
    },
    /// Set the deployment rights `principal` holds: each one named is set,
    /// the other kept.
    SetDeploymentRights {
        /// The principal.
        principal: crate::access::PrincipalId,
        /// Whether it may create namespaces.
        create_namespace: Option<bool>,
        /// Whether it holds every right on the whole deployment.
        admin: Option<bool>,
    },
    /// Create the role `name` in the live namespace `home`. An exclusive
    /// role names its eligible principals and the one of them that holds
    /// it. Refused, writing nothing, when `home` is not live, a role of the
    /// name exists there, or an exclusive role's holder is not eligible.
    CreateRole {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
        /// For an exclusive role, its eligible principals.
        eligible: Option<Vec<crate::access::PrincipalId>>,
        /// The principal that holds it from the start.
        holder: Option<crate::access::PrincipalId>,
    },
    /// Drop a role with every grant it holds and everyone holding it.
    DropRole {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
    },
    /// Replace an exclusive role's eligible principals; a holder no longer
    /// among them loses the role at once.
    SetRoleEligible {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
        /// The principals that may hold it from here on.
        eligible: Vec<crate::access::PrincipalId>,
    },
    /// Make `to` a holder of a role: of an exclusive one only while nobody
    /// holds it and `to` is eligible.
    GrantRole {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
        /// The principal that receives it.
        to: crate::access::PrincipalId,
    },
    /// Take a role from `from`, every right it carries on every namespace
    /// at once.
    RevokeRole {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
        /// The principal that loses it.
        from: crate::access::PrincipalId,
    },
    /// Move a role from `from` to `to`, only while `from` holds it (and, for
    /// an exclusive role, `to` is eligible): every right it carries, on
    /// every namespace, leaves one and reaches the other at once. Refused,
    /// writing nothing, otherwise; of two concurrent takers exactly one
    /// succeeds.
    TransferRole {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
        /// The principal that holds it now.
        from: crate::access::PrincipalId,
        /// The principal that receives it.
        to: crate::access::PrincipalId,
    },
}

impl GranteeName {
    /// Approximate encoded size.
    #[must_use]
    pub fn size_estimate(&self) -> usize {
        match self {
            Self::Principal(principal) => principal.len() + 4,
            Self::Role { home, name } => home.len() + name.len() + 4,
        }
    }
}

/// Who a grant names, as a statement names it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GranteeName {
    /// A principal.
    Principal(crate::access::PrincipalId),
    /// A role, by its home namespace's name and its own.
    Role {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
    },
}

/// One change to the grant catalog, as a statement or the embedded API names
/// it; both commit it as the same catalog command.
///
/// A change whose condition does not hold where the log applies it (a
/// transfer from a principal that no longer holds the right, a grant on a
/// namespace or role that is not live, a level-specific revocation of a
/// grant whose level changed) writes nothing; the catalog read afterwards
/// says what holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AccessChange {
    /// Give `grantee` the right `role` on `namespace`, replacing a right it
    /// held there.
    Grant {
        /// The namespace's name.
        namespace: String,
        /// Who receives the right.
        grantee: GranteeName,
        /// The right.
        role: crate::access::NamespaceRole,
    },
    /// Take every right `grantee` holds on each of `namespaces`, as one
    /// change: no state of the store has it holding some and not the others.
    Revoke {
        /// The namespaces' names.
        namespaces: Vec<String>,
        /// Who loses the rights.
        grantee: GranteeName,
    },
    /// Take the direct right `grantee` holds on `namespace`, only while its
    /// level is still `role` where the change applies: a grant an earlier
    /// change replaced with another level survives.
    RevokeGrant {
        /// The namespace's name.
        namespace: String,
        /// Who loses the right.
        grantee: GranteeName,
        /// The level the right must still have.
        role: crate::access::NamespaceRole,
    },
    /// Move the right `role` on `namespace` from `from` to `to`, only while
    /// `from` holds exactly that right there.
    Transfer {
        /// The namespace's name.
        namespace: String,
        /// The right moved.
        role: crate::access::NamespaceRole,
        /// The principal that holds it now.
        from: crate::access::PrincipalId,
        /// The principal that receives it.
        to: crate::access::PrincipalId,
    },
    /// Set the deployment rights of `principal`; each one left `None` is
    /// kept.
    DeploymentRights {
        /// The principal.
        principal: crate::access::PrincipalId,
        /// Whether it may create namespaces.
        create_namespace: Option<bool>,
        /// Whether it holds every right on the whole deployment.
        admin: Option<bool>,
    },
    /// Create the role `name` in the namespace `home`. An exclusive role
    /// names its eligible principals; `holder`, when named, holds it from
    /// the start and must be eligible.
    CreateRole {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
        /// For an exclusive role, its eligible principals.
        eligible: Option<Vec<crate::access::PrincipalId>>,
        /// The principal that holds it from the start.
        holder: Option<crate::access::PrincipalId>,
    },
    /// Drop a role with every grant it holds and everyone holding it.
    DropRole {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
    },
    /// Replace an exclusive role's eligible principals; a holder no longer
    /// among them loses the role in the same change.
    RoleEligible {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
        /// The principals that may hold it from here on.
        eligible: Vec<crate::access::PrincipalId>,
    },
    /// Make `to` a holder of a role: of an exclusive one only while nobody
    /// holds it and `to` is eligible.
    GrantRole {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
        /// The principal that receives it.
        to: crate::access::PrincipalId,
    },
    /// Take a role from `from`: every right it carries, on every namespace,
    /// in one change.
    RevokeRole {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
        /// The principal that loses it.
        from: crate::access::PrincipalId,
    },
    /// Move a role from `from` to `to`, only while `from` holds it and, for
    /// an exclusive role, `to` is eligible. Of two concurrent takers exactly
    /// one succeeds.
    TransferRole {
        /// The home namespace's name.
        home: String,
        /// The role's name.
        name: String,
        /// The principal that holds it now.
        from: crate::access::PrincipalId,
        /// The principal that receives it.
        to: crate::access::PrincipalId,
    },
}

impl From<AccessChange> for MetadataCommand {
    fn from(change: AccessChange) -> Self {
        match change {
            AccessChange::Grant {
                namespace,
                grantee,
                role,
            } => Self::GrantAccess {
                namespace,
                grantee,
                role,
            },
            AccessChange::Revoke {
                namespaces,
                grantee,
            } => Self::RevokeAccess {
                namespaces,
                grantee,
            },
            AccessChange::RevokeGrant {
                namespace,
                grantee,
                role,
            } => Self::RevokeGrant {
                namespace,
                grantee,
                role,
            },
            AccessChange::Transfer {
                namespace,
                role,
                from,
                to,
            } => Self::TransferAccess {
                namespace,
                role,
                from,
                to,
            },
            AccessChange::DeploymentRights {
                principal,
                create_namespace,
                admin,
            } => Self::SetDeploymentRights {
                principal,
                create_namespace,
                admin,
            },
            AccessChange::CreateRole {
                home,
                name,
                eligible,
                holder,
            } => Self::CreateRole {
                home,
                name,
                eligible,
                holder,
            },
            AccessChange::DropRole { home, name } => Self::DropRole { home, name },
            AccessChange::RoleEligible {
                home,
                name,
                eligible,
            } => Self::SetRoleEligible {
                home,
                name,
                eligible,
            },
            AccessChange::GrantRole { home, name, to } => Self::GrantRole { home, name, to },
            AccessChange::RevokeRole { home, name, from } => Self::RevokeRole { home, name, from },
            AccessChange::TransferRole {
                home,
                name,
                from,
                to,
            } => Self::TransferRole {
                home,
                name,
                from,
                to,
            },
        }
    }
}

impl MetadataCommand {
    /// Whether the command changes the grant catalog or the namespaces it
    /// grants on: a write acting for a principal must be checked against
    /// every such change before it and none after it.
    #[must_use]
    pub fn changes_access(&self) -> bool {
        matches!(
            self,
            Self::CreateNamespace { .. }
                | Self::DropNamespace { .. }
                | Self::GrantAccess { .. }
                | Self::RevokeAccess { .. }
                | Self::RevokeGrant { .. }
                | Self::TransferAccess { .. }
                | Self::SetDeploymentRights { .. }
                | Self::CreateRole { .. }
                | Self::DropRole { .. }
                | Self::SetRoleEligible { .. }
                | Self::GrantRole { .. }
                | Self::RevokeRole { .. }
                | Self::TransferRole { .. }
        )
    }
}

impl MetadataCommand {
    /// Whether the command changes the deployment's mutable catalog: its
    /// namespaces, their storage settings, grants and roles. Such changes
    /// are decided in log order and accepted only above the last accepted
    /// one's timestamp.
    #[must_use]
    pub fn changes_catalog(&self) -> bool {
        self.changes_access() || matches!(self, Self::SetNamespaceStorage { .. })
    }

    /// The live namespaces the command acts on, by name: those it changes,
    /// grants on or holds a role in. A namespace a creation names is not
    /// one of them: it does not exist yet.
    #[must_use]
    pub fn target_namespaces(&self) -> Vec<&str> {
        fn home_of(grantee: &GranteeName) -> Option<&str> {
            match grantee {
                GranteeName::Role { home, .. } => Some(home.as_str()),
                GranteeName::Principal(_) => None,
            }
        }
        match self {
            Self::DropNamespace { name } | Self::SetNamespaceStorage { name, .. } => {
                vec![name.as_str()]
            }
            Self::GrantAccess {
                namespace, grantee, ..
            }
            | Self::RevokeGrant {
                namespace, grantee, ..
            } => core::iter::once(namespace.as_str())
                .chain(home_of(grantee))
                .collect(),
            Self::RevokeAccess {
                namespaces,
                grantee,
            } => namespaces
                .iter()
                .map(String::as_str)
                .chain(home_of(grantee))
                .collect(),
            Self::TransferAccess { namespace, .. } => vec![namespace.as_str()],
            Self::CreateRole { home, .. }
            | Self::DropRole { home, .. }
            | Self::SetRoleEligible { home, .. }
            | Self::GrantRole { home, .. }
            | Self::RevokeRole { home, .. }
            | Self::TransferRole { home, .. } => vec![home.as_str()],
            _ => Vec::new(),
        }
    }
}

/// Why a unit committed to the log took no effect, told to its proposer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnitSkip {
    /// It carried a metadata command of a namespace dropped ahead of it.
    NamespaceDropped(crate::namespace::NamespaceId),
    /// It changed the mutable catalog at a timestamp at or below the last
    /// accepted change's: nothing of it applied, and it may be proposed
    /// again at a fresh timestamp.
    CatalogBehind,
}

impl MetadataCommand {
    /// The partition every effect of the command lands in: what replay,
    /// admission and the applied-change feed route it by. One partition per
    /// command, so a replay that decides it again reads the same tree it
    /// writes.
    pub fn partition(&self) -> PartitionId {
        match self {
            Self::RegisterFields { .. } | Self::AdoptFields { .. } | Self::BindLabels { .. } => {
                PartitionId::Schema
            }
            Self::GrantNodeLease { .. }
            | Self::RecordGroupPair { .. }
            | Self::RecordDeployment { .. }
            | Self::CreateNamespace { .. }
            | Self::DropNamespace { .. }
            | Self::SetNamespaceStorage { .. }
            | Self::GrantAccess { .. }
            | Self::RevokeAccess { .. }
            | Self::RevokeGrant { .. }
            | Self::TransferAccess { .. }
            | Self::SetDeploymentRights { .. }
            | Self::CreateRole { .. }
            | Self::DropRole { .. }
            | Self::SetRoleEligible { .. }
            | Self::GrantRole { .. }
            | Self::RevokeRole { .. }
            | Self::TransferRole { .. } => PartitionId::Deployment,
            Self::ConditionalRegistryWrite { .. } => PartitionId::Registry,
        }
    }

    /// Approximate encoded size, for rate limiting and dedup.
    pub fn size_estimate(&self) -> usize {
        match self {
            Self::RegisterFields { names } | Self::BindLabels { names } => {
                names.iter().map(|n| n.len() + 2).sum()
            }
            Self::AdoptFields { bindings } => bindings.iter().map(|(n, _)| n.len() + 6).sum(),
            Self::GrantNodeLease { token, .. } => 16 + token.len(),
            Self::RecordGroupPair { .. } => 12,
            Self::RecordDeployment { .. } => 16,
            Self::ConditionalRegistryWrite { expect, put } => {
                let expect: usize = expect
                    .iter()
                    .map(|(k, v)| k.len() + v.as_ref().map_or(1, |v| v.len() + 1))
                    .sum();
                let put: usize = put.iter().map(|(k, v)| k.len() + v.len()).sum();
                expect + put
            }
            // The settings are a few fixed-width fields.
            Self::CreateNamespace { name, token, .. } => name.len() + token.len() + 16,
            Self::DropNamespace { name } => name.len() + 2,
            Self::SetNamespaceStorage { name, .. } => name.len() + 16,
            Self::GrantAccess {
                namespace, grantee, ..
            }
            | Self::RevokeGrant {
                namespace, grantee, ..
            } => namespace.len() + grantee.size_estimate() + 4,
            Self::RevokeAccess {
                namespaces,
                grantee,
            } => namespaces.iter().map(|n| n.len() + 2).sum::<usize>() + grantee.size_estimate(),
            Self::TransferAccess {
                namespace,
                from,
                to,
                ..
            } => namespace.len() + from.len() + to.len() + 12,
            Self::SetDeploymentRights { principal, .. } => principal.len() + 8,
            Self::CreateRole {
                home,
                name,
                eligible,
                holder,
            } => {
                home.len()
                    + name.len()
                    + eligible
                        .iter()
                        .flatten()
                        .map(|p| p.len() + 4)
                        .sum::<usize>()
                    + holder.as_ref().map_or(1, |p| p.len() + 4)
            }
            Self::DropRole { home, name } => home.len() + name.len() + 4,
            Self::SetRoleEligible {
                home,
                name,
                eligible,
            } => home.len() + name.len() + eligible.iter().map(|p| p.len() + 4).sum::<usize>(),
            Self::GrantRole { home, name, to }
            | Self::RevokeRole {
                home,
                name,
                from: to,
            } => home.len() + name.len() + to.len() + 8,
            Self::TransferRole {
                home,
                name,
                from,
                to,
            } => home.len() + name.len() + from.len() + to.len() + 12,
        }
    }
}

impl DerivedIndexWork {
    /// Approximate encoded size, for rate limiting and buffer accounting.
    pub fn size_estimate(&self) -> usize {
        // An indexed value is rarely more than a short string.
        const VALUE_ESTIMATE: usize = 16;
        let interpretation = &self.binding.interpretation;
        let names: usize = interpretation
            .properties
            .iter()
            .map(|p| p.name.len() + 5)
            .sum();
        let values = |v: &Option<Vec<crate::graph::types::Value>>| {
            v.as_ref().map_or(1, |v| v.len() * VALUE_ESTIMATE)
        };
        let new = match &self.new {
            DerivedSource::UnitRecord(_) => 5,
            DerivedSource::Values(v) => values(v),
        };
        // The fixed part includes the generation, a u64.
        24 + names + values(&self.old) + new
    }
}

impl Mutation {
    /// Approximate encoded size, for rate limiting, dedup and buffer
    /// accounting.
    pub fn size_estimate(&self) -> usize {
        match self {
            Self::Put { key, value, .. } => 1 + key.len() + value.len(),
            Self::Delete { key, .. } => 1 + key.len(),
            Self::Merge { key, operand, .. } => 1 + key.len() + operand.len(),
            Self::RemoveRange { start, end, .. } => 1 + start.len() + end.len(),
            Self::Command(command) => 1 + command.size_estimate(),
            Self::Derive(work) => 1 + work.size_estimate(),
            Self::Operation(command) => 1 + command.size_estimate(),
            Self::Effects(effects) => 1 + effects.size_estimate(),
            Self::Namespace(_) => 1 + 8,
            Self::Actor(principal) => 3 + principal.len(),
        }
    }

    /// Whether the operation acts on a namespace's data, and so must follow
    /// a [`Mutation::Namespace`] naming it: a row change or metadata command
    /// of a namespace's partition, DERIVED index work and an effect context.
    /// The deployment's own writes, operation commands and the marker itself
    /// need none.
    #[must_use]
    pub fn requires_namespace(&self) -> bool {
        match self {
            Self::Put { partition, .. }
            | Self::Delete { partition, .. }
            | Self::Merge { partition, .. }
            | Self::RemoveRange { partition, .. } => !partition.is_deployment(),
            Self::Command(command) => !command.partition().is_deployment(),
            Self::Derive(_) | Self::Effects(_) => true,
            Self::Operation(_) | Self::Namespace(_) | Self::Actor(_) => false,
        }
    }
}

/// Partition identifier for serialization.
///
/// Mirrors `coordinode_storage::engine::partition::Partition` but without
/// the storage dependency. Converted at the pipeline boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PartitionId {
    Node,
    Adj,
    EdgeProp,
    Blob,
    BlobRef,
    Schema,
    Idx,
    Counter,
    /// `vec:` — f32 vector truth tier. Every vector property's
    /// full-precision bytes live here as the
    /// per-vector source of truth. Cross-shard rerank reads
    /// f32 directly from here (matches Qdrant / Weaviate / ES BBQ
    /// pattern — no intermediate quantized disk tier).
    VectorF32,

    /// `registry:` — per-shard consumer-retention registry.
    /// Holds `ConsumerRegistration` records replicated through this shard's
    /// Raft group; `min(checkpoint_seqno)` over the keyspace is the shard's
    /// retention floor consumed by LSM compaction, oplog retention, and the
    /// tiering validator.
    Registry,

    /// The canonical history of temporal nodes: one independent full
    /// record per assertion, keyed by the version it states and the commit
    /// that stated it.
    NodeHistory,

    /// The records that hold for the whole deployment or its replication
    /// group rather than one namespace: the deployment's own Schema tree.
    Deployment,
}

impl PartitionId {
    /// Whether the partition belongs to the deployment rather than to a
    /// namespace: the consumer registry and the deployment's records.
    #[must_use]
    pub const fn is_deployment(self) -> bool {
        matches!(self, Self::Registry | Self::Deployment)
    }
}

/// A batch of mutations to be proposed through Raft.
///
/// Created after OCC validation succeeds. Contains all buffered writes
/// from a single transaction, the assigned commit_ts, and metadata for
/// deduplication.
///
/// ## Serialization
///
/// Serializes as one [compact frame](super::frame), the encoding the log,
/// replication and recovery share, and deserializes from nothing else: a
/// proposal in any other form is refused before anything reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct RaftProposal {
    /// Unique proposal ID for deduplication.
    pub id: ProposalId,
    /// All mutations in this transaction.
    pub mutations: Vec<Mutation>,
    /// Commit timestamp — all replicas apply at this exact ts.
    pub commit_ts: Timestamp,
    /// Start timestamp — for audit and debugging.
    pub start_ts: Timestamp,
    /// If true, the proposal is the store's own work: it skips rate limiter
    /// acquisition, and every member admits it from its recovery reserve.
    ///
    /// Used for proposals that must not be delayed or refused:
    /// - Membership changes (add/remove node)
    /// - Delta proposals (commit/abort oracle decisions)
    /// - Work that gives room back: a consumer's acknowledgement, heartbeat,
    ///   cancellation or expiry, orphan collection
    ///
    /// Throttling or refusing these would stall the very commits that
    /// release the limiter's permits or the room client writes wait for.
    pub bypass_rate_limiter: bool,
}

impl Serialize for RaftProposal {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let frame = super::frame::encode_proposal(self).map_err(serde::ser::Error::custom)?;
        serializer.serialize_bytes(&frame)
    }
}

impl<'de> Deserialize<'de> for RaftProposal {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_bytes(ProposalVisitor)
    }
}

/// Reads a proposal from its frame, and from nothing else.
struct ProposalVisitor;

impl<'de> serde::de::Visitor<'de> for ProposalVisitor {
    type Value = RaftProposal;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a proposal frame")
    }

    fn visit_bytes<E: serde::de::Error>(self, frame: &[u8]) -> Result<RaftProposal, E> {
        super::frame::decode_proposal(frame, &super::frame::DecodeLimits::DEFAULT)
            .map_err(E::custom)
    }
}

impl RaftProposal {
    /// Number of mutations in this proposal.
    pub fn mutation_count(&self) -> usize {
        self.mutations.len()
    }

    /// Approximate serialized size (for dedup and rate limiting).
    pub fn size_estimate(&self) -> usize {
        // id(8) + commit_ts(8) + start_ts(8)
        24 + self
            .mutations
            .iter()
            .map(Mutation::size_estimate)
            .sum::<usize>()
    }
}

/// Why a write handed to the replication log has an unknown outcome: it may
/// have committed, or may yet, and nothing undoes it. Retrying it blindly can
/// apply it twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UnknownOutcome {
    /// The member stopped leading in `term` while the write waited for its
    /// quorum; another leader may still commit it.
    #[error("leadership in term {term} was lost while the write waited")]
    LeadershipLost {
        /// The term the write was handed to the log in.
        term: u64,
    },
    /// The write was not seen committed after `retries` retries.
    #[error("the write was not seen committed after {retries} retries")]
    NotSeenCommitted {
        /// The retries made.
        retries: u32,
    },
    /// The write concern's timeout ran out before the write was
    /// acknowledged; the write is not rolled back.
    #[error("the write concern's {timeout_ms} ms ran out before the write was acknowledged")]
    WriteConcernTimeout {
        /// The timeout, in milliseconds.
        timeout_ms: u32,
    },
    /// The statement's own time ran out before the write was acknowledged:
    /// the wait for the acknowledgement spends the statement's time, and
    /// the write is not rolled back.
    #[error(
        "the statement's time ran out {waited_ms} ms after its write was handed to the log, \
         before the write was acknowledged"
    )]
    StatementDeadline {
        /// How long the write waited for its acknowledgement, in
        /// milliseconds.
        waited_ms: u32,
    },
}

/// Error from the proposal pipeline.
#[derive(Debug, Clone, thiserror::Error)]
pub enum ProposalError {
    /// Storage-level error during apply.
    #[error("storage error: {0}")]
    Storage(String),

    /// The unit's principal lacked a right at the unit's place in the log:
    /// it committed as a refusal and changed nothing. Definite, not of
    /// unknown outcome: a retry of the same unit is refused alike while the
    /// grants stay as they are.
    #[error("access refused: {0}")]
    AccessRefused(crate::access::AccessRefusal),

    /// The unit carried a metadata command of a namespace dropped before the
    /// unit's place in the log: it committed as skipped and changed nothing.
    /// Definite, not of unknown outcome.
    #[error("{0} was dropped before the write applied")]
    NamespaceDropped(crate::namespace::NamespaceId),

    /// The unit changed the mutable catalog at a timestamp at or below the
    /// last accepted catalog change's: it committed as skipped, changing
    /// nothing, and may be proposed again at a fresh timestamp.
    #[error("the catalog change was ordered below a later one; nothing applied")]
    CatalogBehind,

    /// A targeted storage endpoint reached its hard limit and is no
    /// longer accepting writes. Carries the endpoint id and limit
    /// values so callers can route to a different endpoint, surface
    /// a meaningful client error (gRPC `RESOURCE_EXHAUSTED`), or
    /// trigger an operator-driven eviction.
    ///
    /// Distinct from the generic `Storage(String)` variant so that
    /// type information survives the propagation chain
    /// (`StorageError::CapacityExhausted` → `ProposalError` → query /
    /// gRPC layer) instead of being lost in a `to_string()` cast.
    #[error(
        "endpoint {endpoint_id:?} capacity exhausted (used={used_bytes}, hard_limit={hard_limit_bytes})"
    )]
    CapacityExhausted {
        endpoint_id: String,
        used_bytes: u64,
        hard_limit_bytes: u64,
    },

    /// Proposal was a duplicate (already applied). Not an error in
    /// normal operation — Raft replay can deliver the same proposal twice.
    #[error("duplicate proposal: {0}")]
    Duplicate(ProposalId),

    /// Pipeline is shutting down (node is stepping down as leader).
    #[error("pipeline shutting down")]
    ShuttingDown,

    /// The write concern cannot be satisfied by this group as it is: more
    /// acknowledging members were asked for than the group has.
    #[error("invalid write concern: {0}")]
    InvalidWriteConcern(String),

    /// The proposal was handed to the log and not seen committed: all
    /// retries timed out (3 attempts: 4s, 8s, 16s), or a retry could not be
    /// handed over again. The outcome is unknown; it may still commit.
    #[error("proposal timed out after {retries} retries")]
    Timeout { retries: u32 },

    /// This node is not the Raft leader. The proposal must be forwarded
    /// to the leader node. `leader_id` is `Some` if the leader is known.
    #[error("not leader, forward to {leader_id:?}")]
    NotLeader { leader_id: Option<u64> },

    /// This node handed the proposal to its log while leading in `term`, and
    /// can no longer be the one to commit it: it stopped leading, its term
    /// moved on, or no quorum acknowledged it for a whole lease. Another
    /// leader may still commit it, so the outcome is unknown, as with the
    /// answer a MongoDB primary gives the writes waiting on it when it steps
    /// down.
    #[error("leadership in term {term} lost while the proposal waited; its outcome is unknown")]
    LeadershipLost { term: u64 },

    /// Raft consensus error (e.g., network, quorum lost).
    #[error("raft error: {0}")]
    Raft(String),

    /// WriteConcern timeout: the client-specified `wtimeout` expired before
    /// the proposal was confirmed committed. The data may or may not have
    /// been written — it is NOT rolled back.
    ///
    /// Per MongoDB spec: "when wtimeout fires, the data is not rolled back —
    /// it may or may not replicate eventually. The client must handle this
    /// ambiguity (retry or read-back to verify)."
    ///
    /// Distinct from [`Timeout`](ProposalError::Timeout) which means all
    /// internal retry attempts were exhausted (Raft-level timeout).
    #[error("write concern timeout: {timeout_ms}ms exceeded")]
    WriteConcernTimeout { timeout_ms: u32 },

    /// The disk under a durable endpoint is below its free-space reserve, so
    /// the write was refused before anything was written; reads go on.
    #[error(
        "no space: {available_bytes} bytes free under {path}, below the {min_free_bytes}-byte \
         reserve; writes are refused until space is freed, reads continue"
    )]
    OutOfSpace {
        /// The endpoint path with the least free space.
        path: String,
        /// Free bytes there.
        available_bytes: u64,
        /// The reserve writes need.
        min_free_bytes: u64,
    },

    /// This member does not run the version its group runs, so it takes no
    /// writes. The error names both versions and the leader when known.
    #[error("this member is read-only: {0}")]
    Mismatched(crate::version::Mismatch),

    /// The proposal cannot be written to the log: it exceeds a frame bound,
    /// or carries DERIVED work no member could derive. Nothing was proposed.
    #[error("proposal refused before the log: {0}")]
    Unencodable(#[from] crate::txn::frame::FrameError),

    /// The proposal's commit timestamp is below a closed bound already in
    /// the log: entries there promise that no commit below it follows, so it
    /// cannot be appended. It was taken before this node learned the bound
    /// (a leader change). Nothing was proposed; retrying takes a new one.
    #[error("commit timestamp {commit_ts} is below the log's closed bound {closed_below}")]
    BelowClosedBound {
        /// The proposal's timestamp.
        commit_ts: u64,
        /// The bound already applied here.
        closed_below: u64,
    },

    /// This node leads but has not applied an entry of its own term yet, so
    /// it cannot vouch for the commits of earlier terms; nothing was
    /// proposed.
    #[error("the leader has not applied its term's first entry within {waited_ms} ms")]
    LeaderNotReady {
        /// How long the proposal waited.
        waited_ms: u64,
    },
}

/// Outcome of a successfully applied proposal.
///
/// Carries the Raft committed log index of this specific proposal so the
/// write path can return a faithful causal `operationTime` token to the
/// client. Without it, callers fall back to sampling the node's current
/// applied index, which is not the index of *this* write (it is captured
/// around execution and may precede or overshoot the write's own commit) —
/// the root of the `operationTime` inaccuracy.
///
/// `applied_index` is `None` for the local / embedded pipeline, which has
/// no Raft log and therefore no cluster-wide commit index. Causal sessions
/// are a cluster concept; in embedded mode the absence is correct, not a
/// missing value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProposalOutcome {
    /// Raft committed log index of this proposal, or `None` when applied
    /// through a non-replicated (local / embedded) pipeline.
    pub applied_index: Option<u64>,
}

impl ProposalOutcome {
    /// Outcome for a replicated proposal committed at `index`.
    pub fn replicated(index: u64) -> Self {
        Self {
            applied_index: Some(index),
        }
    }

    /// Outcome for a locally-applied proposal (no Raft index).
    pub fn local() -> Self {
        Self {
            applied_index: None,
        }
    }
}

/// Abstraction for replicating and applying mutation proposals.
///
/// ## Implementations
///
/// - `LocalProposalPipeline` / `OwnedLocalProposalPipeline`
///   (coordinode-storage): apply directly to the engine. Used by a store
///   that is not a member of a replicated group.
/// - `RaftProposalPipeline` (coordinode-raft, distributed mode): replicates via
///   openraft, applies after majority ACK.
///
/// ## Contract
///
/// - Caller has already performed OCC validation and assigned commit_ts.
/// - On `Ok(outcome)`, the mutations are durably applied at commit_ts;
///   `outcome.applied_index` is the Raft commit index when replicated.
/// - On `Err(ProposalError::Duplicate)`, the mutations were already applied
///   (safe to ignore).
/// - On `Err(ProposalError::Storage)`, the transaction should be retried.
pub trait ProposalPipeline: Send + Sync {
    /// Propose mutations and wait for durable application.
    ///
    /// In local mode: applies directly (synchronous).
    /// In cluster mode: replicates via Raft, waits for majority
    /// ACK, then applies. Returns after the mutations are durable, with the
    /// committed [`ProposalOutcome`].
    fn propose_and_wait(&self, proposal: &RaftProposal) -> Result<ProposalOutcome, ProposalError>;

    /// Propose mutations with a client-specified write concern timeout.
    ///
    /// If `timeout` elapses before the proposal is confirmed committed,
    /// returns [`ProposalError::WriteConcernTimeout`]. The proposal is NOT
    /// cancelled — data may still be committed after timeout fires.
    ///
    /// ## Default implementation
    ///
    /// Delegates to [`propose_and_wait`](Self::propose_and_wait) (ignoring
    /// timeout). This is correct for `LocalProposalPipeline` where proposals
    /// complete in microseconds. `RaftProposalPipeline` overrides with true
    /// async timeout via `tokio::time::timeout`.
    fn propose_with_timeout(
        &self,
        proposal: &RaftProposal,
        timeout: std::time::Duration,
    ) -> Result<ProposalOutcome, ProposalError> {
        let _ = timeout; // default: ignore timeout (local proposals are instant)
        self.propose_and_wait(proposal)
    }

    /// Propose mutations and return once the members `concern` asks for hold
    /// them in the state it asks for.
    ///
    /// `w: majority` is [`propose_and_wait`](Self::propose_and_wait).
    /// `w: 0` returns as soon as the proposal is on its way through the
    /// leader; `w: 1` once the leader's log holds it, `w: n` once `n`
    /// members' logs do. `j` says what "holds" means: synced for `journal`,
    /// written and not yet synced for `memory` and `cache`. The write itself
    /// commits and applies the same way under every concern. A nonzero
    /// `timeout_ms` bounds the wait for the acknowledgement, never the write.
    ///
    /// ## Default implementation
    ///
    /// Applies through [`propose_and_wait`](Self::propose_and_wait) /
    /// [`propose_with_timeout`](Self::propose_with_timeout): a local pipeline
    /// has one member, so every `w` is satisfied by the local apply, and the
    /// apply is durable.
    fn propose_with_concern(
        &self,
        proposal: &RaftProposal,
        concern: &crate::txn::write_concern::WriteConcern,
    ) -> Result<ProposalOutcome, ProposalError> {
        match concern.timeout_ms {
            0 => self.propose_and_wait(proposal),
            ms => self.propose_with_timeout(proposal, std::time::Duration::from_millis(ms.into())),
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
