//! Index store: secondary B-tree entries in [`Partition::Idx`] and the
//! index-definition catalog in [`Partition::Schema`].
//!
//! Entries are staged in the writing statement's [`Transaction`], so they
//! commit in the same log entry and at the same version as the data they
//! index: a crash keeps both or neither, a replica applies them like any other
//! key, a rolled-back statement leaves none behind, and a scan inside the
//! transaction sees its own writes.
//!
//! Two entry shapes, keyed by the index generation and the values' tuple
//! encoding ([`coordinode_core::index::encoding`]):
//!
//! - a non-unique index writes `<generation><tuple>:<node_id>` with an
//!   empty value, one entry per node, found by a prefix scan; on a temporal
//!   label the key also carries the version's `valid_from`, one entry per
//!   version;
//! - a unique index writes `<generation><tuple>` whose value is the holder's
//!   node id. Keyed by the value alone, the entry is its own uniqueness claim:
//!   two transactions inserting one value write one key, and write-write
//!   conflict detection lets only one of them commit. Checking the value is a
//!   point read the partition's bloom filters answer without touching tables
//!   that cannot hold it.
//!
//! A list value indexes each of its elements (multikey). A value with no key
//! (NaN, a map, a vector) is not indexed; a lookup of it reports so, and the
//! caller answers with a scan.
//!
//! The catalog keeps a definition under its [`IndexId`], a name binding per
//! named index, and the identity allocator. Publishing a definition allocates
//! its identities and binds its name in the publishing transaction, so a
//! failed or refused publication takes nothing, and no number is reused.

use coordinode_core::budget::{push_charged, reserve_charged};
use coordinode_core::graph::intern::validate_name_len;
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::index::derive::{
    EntryOwner, KeyTooLong, MAX_INDEX_KEY_LEN, effects_of, entry, tuples_within,
};
use coordinode_core::index::encoding::{
    decode_entry, decode_entry_parts, encode_element, encode_proposed_dimension_key, encode_tuple,
    encode_unique_claim_key, encode_vector_dimension_key, entries_prefix, entry_value_prefix,
    generation_ranges,
};
use coordinode_core::index::identity::IdentityAllocator;
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::txn::proposal::Mutation;
use coordinode_storage::engine::core::{LocalSync, LocalWrite, RecordRoom, StorageEngine};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;
use coordinode_storage::error::StorageError;

use crate::error::{StoreError, StoreResult};
use crate::index_def::{
    CopyQualification, DuplicateRepairRecord, GenerationId, IndexBuildRecord, IndexDefinition,
    IndexDescriptor, IndexId, IndexIntegrityRecord, IndexProfile, IndexType,
    LabelCertificationRecord, NamespaceIndexPolicy, SelectionPart,
};

/// One label's members in one shard of a label lookup: what
/// [`IndexStore::label_members`] reads.
#[derive(Debug, Clone, Copy)]
pub struct LabelScope<'a> {
    /// The label lookup.
    pub lookup: &'a IndexDefinition,
    /// The shard whose nodes are read.
    pub shard: u16,
    /// The label's catalog identity.
    pub label: LabelId,
    /// The interpretation the reader holds the label to, which picks the
    /// key scopes read.
    pub interpretation: crate::index_def::Interpretation,
}

/// The labels a node carries under the facts in force and under the
/// candidate of a change being certified: the same list while none is.
#[derive(Debug, Clone, Copy)]
pub struct LabelMembership<'a> {
    /// The labels under the facts in force.
    pub in_force: &'a [LabelId],
    /// The labels under the candidate interpretation.
    pub candidate: &'a [LabelId],
}

impl<'a> LabelMembership<'a> {
    /// A membership both interpretations agree on.
    pub fn settled(labels: &'a [LabelId]) -> Self {
        Self {
            in_force: labels,
            candidate: labels,
        }
    }

    /// Where `def` keeps the posting of `label` for this membership.
    fn placement(&self, def: &IndexDefinition, label: LabelId) -> Option<GenerationId> {
        def.placement(
            label,
            self.in_force.contains(&label),
            self.candidate.contains(&label),
        )
    }

    /// Every label either interpretation names, each once.
    fn labels(&self) -> impl Iterator<Item = LabelId> + '_ {
        self.in_force.iter().copied().chain(
            self.candidate
                .iter()
                .copied()
                .filter(|l| !self.in_force.contains(l)),
        )
    }
}

/// Record what moving the posting of `node` for `label` in shard `shard`
/// into scope `now` (`None`: out of every scope) does to the count of the
/// label once the change being certified for it is put in force: a gained
/// posting counts one more then, a retired one one fewer. Judged by the
/// postings the parts actually hold, so a writer and a preparation step
/// placing the same posting count it once.
fn pending_shift(
    txn: &mut Transaction,
    def: &IndexDefinition,
    (shard, node, label): (u16, NodeId, LabelId),
    now: Option<GenerationId>,
) -> StoreResult<()> {
    use crate::index_def::{PartRole, PartState};
    use crate::stats::{LocalStatsStore, StatsStore as _};
    use coordinode_core::index::encoding::encode_label_posting;
    let mut operation = None;
    let mut delta = 0i64;
    for part in def
        .selection
        .iter()
        .filter(|p| p.label == label && p.state == PartState::Proposed)
    {
        operation = Some(part.operation);
        let key = encode_label_posting(part.part, shard, label, node.as_raw());
        let held = i64::from(txn.get(Partition::Idx, &key)?.is_some());
        let will = i64::from(now == Some(part.part));
        delta += match part.role {
            PartRole::Gained => will - held,
            PartRole::Retired => held - will,
        };
    }
    if let Some(operation) = operation {
        LocalStatsStore.pending_moved(txn, operation.as_raw(), label, delta);
    }
    Ok(())
}

const LABEL_LOOKUP_KEY: &[u8] = IndexDefinition::LABEL_LOOKUP_KEY;

/// Prefix of the marks of generations this member found its own copy of
/// disagreeing with the records, one per generation, holding the copy's
/// installation. Under `meta:`, the class of node-local records a snapshot
/// or a partition copy neither carries nor replaces.
const UNFIT_HERE_PREFIX: &[u8] = b"meta:idxunfit:";

/// Prefix of the use guards of this member's local copies: one per copy
/// used as evidence since this member opened, removed when it closes
/// cleanly. Node-local like the marks.
const ARMED_HERE_PREFIX: &[u8] = b"meta:idxarmed:";

/// Prefix of the evidence this member keeps of its proved copies, one
/// [`CopyQualification`] per generation. Node-local like the marks.
const QUALIFIED_HERE_PREFIX: &[u8] = b"meta:idxqual:";

fn qualified_here_key(generation: GenerationId) -> Vec<u8> {
    let mut key = Vec::with_capacity(QUALIFIED_HERE_PREFIX.len() + 8);
    key.extend_from_slice(QUALIFIED_HERE_PREFIX);
    key.extend_from_slice(&generation.as_raw().to_be_bytes());
    key
}

fn unfit_here_key(generation: GenerationId) -> Vec<u8> {
    let mut key = Vec::with_capacity(UNFIT_HERE_PREFIX.len() + 8);
    key.extend_from_slice(UNFIT_HERE_PREFIX);
    key.extend_from_slice(&generation.as_raw().to_be_bytes());
    key
}

fn armed_here_key(copy: LocalCopy) -> Vec<u8> {
    let mut key = Vec::with_capacity(ARMED_HERE_PREFIX.len() + 16);
    key.extend_from_slice(ARMED_HERE_PREFIX);
    key.extend_from_slice(&copy.generation.as_raw().to_be_bytes());
    key.extend_from_slice(&copy.installation.to_be_bytes());
    key
}

/// One member's local copy of an index generation: the generation and the
/// installation that holds it here. A replacement of the copy is another
/// installation of the same generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalCopy {
    /// The generation the copy holds.
    pub generation: GenerationId,
    /// This member's installation holding it.
    pub installation: u64,
}

/// One page of an ordered read of index entries
/// ([`IndexStore::scan_entries_in`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryPage {
    /// The entries' owners in value order: the node, and the version's
    /// `valid_from` for an entry of one version of a temporal node.
    pub entries: Vec<(NodeId, Option<i64>)>,
    /// The key of the last entry read, where the next page resumes; `None`
    /// for an empty page.
    pub resume: Option<Vec<u8>>,
    /// No entry in the range follows this page.
    pub exhausted: bool,
}

/// One stored entry of a generation, as a check reads it: the value tuple
/// and the owner it names. A unique entry whose holder does not decode
/// names no owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredEntry {
    /// The encoded value tuple.
    pub tuple: Vec<u8>,
    /// The node, or temporal version, the entry names; `None` for a unique
    /// entry whose holder does not decode.
    pub owner: Option<EntryOwner>,
}

/// One page of a generation's stored entries in key order
/// ([`IndexStore::entries_page`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredEntryPage {
    /// The entries.
    pub entries: Vec<StoredEntry>,
    /// The key of the last entry read, where the next page resumes; `None`
    /// for an empty page.
    pub resume: Option<Vec<u8>>,
    /// No entry of the generation follows this page.
    pub exhausted: bool,
}

/// The latest committed state of one entry key, with the version of that
/// write: what a repair conditions its commit on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatestEntry {
    /// The version of the write that left it.
    pub version: u64,
}

/// Layer 4 store for secondary B-tree entries and the index catalog.
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not store index entries",
    label = "an index store is required here",
    note = "use `LocalIndexStore`, the CE implementation over a statement transaction"
)]
pub trait IndexStore {
    /// Stage the entry changes of `owner`'s membership in `index` moving
    /// from `old` to `new` (`None`: no entry), in the index's profile. The
    /// owner is a node, or one version of a temporal node. A RESOLVED index
    /// stages the entries as writes the unit logs; a DERIVED one stages them
    /// for this transaction's reads and conflicts, and the unit logs the
    /// change sealed under `index`'s binding, with property field ids from
    /// `field_of`. Every entry is keyed by its owner, in a unique index too;
    /// a unique index also advances the ownership revision of each value the
    /// owner takes or leaves, so two transactions changing who holds one
    /// value meet there. For a unique value the caller has checked
    /// [`Self::unique_conflict`] first. Returns how many entries were put.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn stage_membership(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        field_of: &dyn Fn(&str) -> Option<u32>,
        owner: EntryOwner,
        old: Option<&[Value]>,
        new: Option<&[Value]>,
    ) -> StoreResult<usize>;

    /// A node other than `node_id` with an entry holding one of the values
    /// `values` would take in the unique `index`, as the transaction sees it.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn unique_conflict(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        values: &[Value],
        node_id: NodeId,
    ) -> StoreResult<Option<NodeId>>;

    /// [`Self::unique_conflict`] against the latest committed state, outside
    /// any transaction. Tells a transaction that lost a race for a value
    /// which node won it. The tuples are charged to `budget` while they live.
    ///
    /// # Errors
    ///
    /// As [`Self::unique_conflict`], or the budget's refusal.
    fn committed_conflict(
        &self,
        index: &IndexDefinition,
        values: &[Value],
        node_id: NodeId,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<Option<NodeId>>;

    /// The nodes with an entry holding exactly `values`, as the transaction
    /// sees it, each once (a temporal node has an entry per version that
    /// holds them). `None` when the values have no key, so the index cannot
    /// answer.
    ///
    /// Each entry read counts one unit of `budget`'s work, and the nodes
    /// returned are charged to it, reserved before the list grows, for the
    /// rest of the query that reads them.
    ///
    /// # Errors
    ///
    /// A storage failure, an undecodable entry, or the budget's refusal.
    fn scan_exact(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        values: &[Value],
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<Option<Vec<NodeId>>>;

    /// [`Self::scan_exact`] of the single-property `index` for each of
    /// `keys`, in their order: a unique index reads all their entries in one
    /// batched read. Each result is what `scan_exact` gives for that key.
    ///
    /// # Errors
    ///
    /// As [`Self::scan_exact`].
    fn scan_exact_each(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        keys: &[&Value],
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<Vec<Option<Vec<NodeId>>>>;

    /// One page of the entries of the single-property `index` whose value is
    /// in `[from, to)`, in value order, after the entry key `after` when
    /// given: the ordered read that finds the values below a bound without
    /// reading the rest. `None` when `from` or `to` has no key.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable entry.
    fn scan_entries_in(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        from: &Value,
        to: &Value,
        after: Option<&[u8]>,
        limit: usize,
    ) -> StoreResult<Option<EntryPage>>;

    /// The node of every entry in `index`, in key order: a temporal node once
    /// per version with an entry.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable entry.
    fn scan_entry_ids(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
    ) -> StoreResult<Vec<NodeId>>;

    /// Stage the removal of every entry of the index generation `generation`,
    /// of both shapes, with the transaction's commit: for DDL that drops or
    /// replaces the definition in the same commit, which fences every writer
    /// bound to it.
    ///
    /// # Errors
    ///
    /// A storage failure in legacy (no-MVCC) mode, which removes at once.
    fn clear_txn(&self, txn: &mut Transaction, generation: GenerationId) -> StoreResult<()>;

    /// [`Self::clear_txn`] of everything the definition `def` keeps entries
    /// under: its generation and every part a change of what a type implies
    /// left it, for DDL or a withdrawn build that removes `def` in the same
    /// commit. A part outlives no definition: nothing finds it once `def` is
    /// gone.
    ///
    /// # Errors
    ///
    /// As [`Self::clear_txn`].
    fn clear_definition_txn(
        &self,
        txn: &mut Transaction,
        def: &IndexDefinition,
    ) -> StoreResult<()> {
        self.clear_txn(txn, def.generation)?;
        for part in &def.selection {
            self.clear_txn(txn, part.part)?;
        }
        Ok(())
    }

    /// Stage the move of up to `limit` entries of the key scope `part`, of
    /// both shapes, into the scope `base`, each keyed the same past its
    /// generation, as `txn` sees them. Returns how many were moved when
    /// `part` held no more, and is then empty once `txn` commits; `None` when
    /// it holds entries past the `limit`.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn move_scope_page_txn(
        &self,
        txn: &mut Transaction,
        part: GenerationId,
        base: GenerationId,
        limit: usize,
    ) -> StoreResult<Option<usize>>;

    /// Apply one unit of mutations straight to the engine as one batch, for a
    /// context that has no log to replicate them through.
    ///
    /// # Errors
    ///
    /// A storage failure, or DERIVED work that cannot be derived.
    fn apply_unreplicated(&self, mutations: &[Mutation]) -> StoreResult<()>;

    /// Load a persisted index definition.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable definition.
    fn load_definition(&self, id: IndexId) -> StoreResult<Option<IndexDefinition>>;

    /// The definition of index `id` as `txn` sees it: its snapshot with its
    /// own writes. A reader picks the scopes it reads from this record, so
    /// they agree with the entries at the same view; the read binds a
    /// writing transaction to it.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn definition_in(
        &self,
        txn: &mut Transaction,
        id: IndexId,
    ) -> StoreResult<Option<IndexDefinition>>;

    /// The generation of index `id`'s definition as `txn` sees it, with its
    /// [`IndexDefinition::eligible_scopes`] for `label` under
    /// `interpretation`, read without the rest of the definition; `None`
    /// when `txn` sees no definition.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable definition.
    fn eligible_scopes_in(
        &self,
        txn: &mut Transaction,
        id: IndexId,
        label: coordinode_core::schema::label_id::LabelId,
        interpretation: crate::index_def::Interpretation,
    ) -> StoreResult<Option<(GenerationId, smallvec::SmallVec<[GenerationId; 2]>)>>;

    /// The live index the name `name` binds, if any.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable binding.
    fn resolve_name(&self, name: &str) -> StoreResult<Option<IndexId>>;

    /// Every persisted index definition in identity order. A definition
    /// whose bytes do not decode is skipped with a warning, so one corrupt
    /// record does not take down the registry on open.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn list_definitions(&self) -> StoreResult<Vec<IndexDefinition>>;

    /// Publish a new index through a statement [`Transaction`]: allocate its
    /// identity and first generation, bind its name if it has one, and stage
    /// its definition, all with the statement's commit. The allocation is
    /// conditioned on the allocator record, so two concurrent publications
    /// cannot take one number, and a name another live index holds refuses
    /// the publication without staging anything.
    ///
    /// # Errors
    ///
    /// [`StoreError::IndexNameTaken`], [`StoreError::IdentityExhausted`], or
    /// a storage or encoding failure.
    fn publish_definition_txn(
        &self,
        txn: &mut Transaction,
        descriptor: IndexDescriptor,
    ) -> StoreResult<IndexDefinition>;

    /// The namespace's label lookup, when one was published.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn label_lookup(&self) -> StoreResult<Option<IndexDefinition>>;

    /// Publish the namespace's label lookup through a statement
    /// [`Transaction`] as `descriptor` says, unless one is published: the
    /// marker naming it is written only while absent at the commit, so two
    /// members provisioning it at once publish one. `None` when one is.
    ///
    /// # Errors
    ///
    /// As [`Self::publish_definition_txn`].
    fn publish_label_lookup_txn(
        &self,
        txn: &mut Transaction,
        descriptor: IndexDescriptor,
    ) -> StoreResult<Option<IndexDefinition>>;

    /// Stage node `node` of shard `shard` moving from the labels `before` to
    /// the labels `after` in the label lookup `def`, each under both
    /// interpretations: a label whose posting stays where it was costs
    /// nothing; one that moves is cleared from every scope it may be in and
    /// put where [`IndexDefinition::placement`] says.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn stage_label_postings_txn(
        &self,
        txn: &mut Transaction,
        def: &IndexDefinition,
        shard: u16,
        node: NodeId,
        before: LabelMembership<'_>,
        after: LabelMembership<'_>,
    ) -> StoreResult<()>;

    /// Stage the postings of node `node` of shard `shard` for the labels
    /// `held` in the label lookup `def` that it does not
    /// have yet, as `txn` sees it: what a version of a temporal node adds,
    /// whose earlier versions keep their labels in its history.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn stage_label_presence_txn(
        &self,
        txn: &mut Transaction,
        def: &IndexDefinition,
        shard: u16,
        node: NodeId,
        held: LabelMembership<'_>,
    ) -> StoreResult<()>;

    /// The nodes `scope` names, as `txn` sees them, in NodeId order after
    /// `after`, handed to `visit` until it breaks. Each posting costs one
    /// unit of `budget`'s work.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or the first error of
    /// `visit`.
    fn label_members<E>(
        &self,
        txn: &Transaction,
        scope: LabelScope<'_>,
        after: Option<NodeId>,
        budget: &coordinode_core::budget::QueryBudget,
        visit: impl FnMut(NodeId) -> Result<core::ops::ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>;

    /// Allocate a new generation for `def` through a statement
    /// [`Transaction`], for a rebuild that writes a new representation. The
    /// caller stages the definition that serves from it.
    ///
    /// # Errors
    ///
    /// As [`Self::publish_definition_txn`].
    fn allocate_generation_txn(&self, txn: &mut Transaction) -> StoreResult<GenerationId>;

    /// Persist an existing index definition through a statement
    /// [`Transaction`]: it commits, and replicates, with the statement. The
    /// name binding is not touched.
    ///
    /// # Errors
    ///
    /// An encoding failure.
    fn put_definition_txn(&self, txn: &mut Transaction, def: &IndexDefinition) -> StoreResult<()>;

    /// Delete a persisted index definition and its name binding through a
    /// statement [`Transaction`]. Tombstone semantics: no error when absent.
    /// The identities stay taken.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn delete_definition_txn(
        &self,
        txn: &mut Transaction,
        def: &IndexDefinition,
    ) -> StoreResult<()>;

    /// The namespace index policy and the version of its record (`None`
    /// before the first change: the RESOLVED default at revision 0).
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn index_policy(&self) -> StoreResult<(NamespaceIndexPolicy, Option<u64>)>;

    /// Stage `policy` through a statement [`Transaction`], only while its
    /// record is still at `version`: two concurrent changes cannot both
    /// build on one revision.
    ///
    /// # Errors
    ///
    /// A storage or encoding failure.
    fn put_index_policy_txn(
        &self,
        txn: &mut Transaction,
        policy: &NamespaceIndexPolicy,
        version: Option<u64>,
    ) -> StoreResult<()>;

    /// The version of the stored definition `id`, the value a writer binds
    /// its effects to so a transition between staging and commit refuses it.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn definition_version(&self, id: IndexId) -> StoreResult<Option<u64>>;

    /// The version of the stored definition of `def.id` while it is still
    /// exactly `def`, read with it in one step; `None` when it moved or is
    /// gone. What an executor holding a definition across many commits binds
    /// each of them to. The binding is by value: a definition that returns
    /// to an earlier value (a withdrawn selection change folded away) is a
    /// later write with its own version, yet serves exactly that
    /// interpretation again, over entries the fold brought back into its one
    /// scope, so effects derived from it hold.
    ///
    /// # Errors
    ///
    /// A storage or decoding failure.
    fn definition_version_as(&self, def: &IndexDefinition) -> StoreResult<Option<u64>>;

    /// The definition of `id` with the version of its record, read in one
    /// step: a change conditioned on the version acts on exactly this
    /// definition. `None` when there is none.
    ///
    /// # Errors
    ///
    /// A storage or decoding failure.
    fn definition_versioned(&self, id: IndexId) -> StoreResult<Option<(IndexDefinition, u64)>>;

    /// Write the transaction only while the definition record of `id` is at
    /// `version` when it commits, so DDL and builds act on the definition
    /// they inspected.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn expect_definition_txn(
        &self,
        txn: &mut Transaction,
        id: IndexId,
        version: Option<u64>,
    ) -> StoreResult<()>;

    /// The version of the binding of the name `name`.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn name_version(&self, name: &str) -> StoreResult<Option<u64>>;

    /// Write the transaction only while the binding of `name` is at
    /// `version` when it commits (`None`: while no index holds the name), so
    /// a statement that resolved a name acts on the index it resolved.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn expect_name_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        version: Option<u64>,
    ) -> StoreResult<()>;

    /// The record of the build of `generation` with the version of the same
    /// write, read together: an executor that moves the build conditions its
    /// commit on exactly the record it read.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn load_build(&self, generation: GenerationId) -> StoreResult<Option<(IndexBuildRecord, u64)>>;

    /// Every build record in generation order. A record whose bytes do not
    /// decode is skipped with a warning.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn list_builds(&self) -> StoreResult<Vec<IndexBuildRecord>>;

    /// The records [`Self::list_builds`] lists, handed to `visit` one at a
    /// time. Each is charged to the budget of `within` before it is decoded,
    /// until `visit` returns; what a visitor keeps longer it pays for itself.
    ///
    /// # Errors
    ///
    /// As [`Self::list_builds`]; [`StoreError::Budget`] when a record does
    /// not fit; whatever `visit` refuses with.
    fn visit_builds<E: From<StoreError>>(
        &self,
        within: &coordinode_core::budget::MemoryCharge<'_>,
        visit: impl FnMut(IndexBuildRecord) -> Result<(), E>,
    ) -> Result<(), E>;

    /// Stage `record` through a statement [`Transaction`], only while the
    /// stored record of its generation is at `version` when it commits
    /// (`None`: while there is none), so two movers of one build cannot
    /// both commit.
    ///
    /// # Errors
    ///
    /// A storage or encoding failure.
    fn put_build_txn(
        &self,
        txn: &mut Transaction,
        record: &IndexBuildRecord,
        version: Option<u64>,
    ) -> StoreResult<()>;

    /// [`Self::put_build_txn`] over the record [`Self::load_build`] read
    /// whole at `version`: the commit builds on it while it is still at
    /// `version`, even when that write is newer than the transaction's
    /// snapshot. Only for a move computed from that read.
    ///
    /// # Errors
    ///
    /// A storage or encoding failure.
    fn move_build_txn(
        &self,
        txn: &mut Transaction,
        record: &IndexBuildRecord,
        version: u64,
    ) -> StoreResult<()>;

    /// [`Self::expect_definition_txn`] for the definition of `id` read whole
    /// at `version` ([`Self::definition_version_as`]), which the transaction
    /// may write: it builds on that definition while it is still at
    /// `version`, even when that write is newer than its snapshot.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn build_on_definition_txn(
        &self,
        txn: &mut Transaction,
        id: IndexId,
        version: u64,
    ) -> StoreResult<()>;

    /// The record of the certification `generation` with the version of the
    /// same write, read together.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn load_certification(
        &self,
        generation: GenerationId,
    ) -> StoreResult<Option<(LabelCertificationRecord, u64)>>;

    /// Every certification record in generation order.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn list_certifications(&self) -> StoreResult<Vec<LabelCertificationRecord>>;

    /// Stage `record`, only while the stored record of its generation is at
    /// `version` when it commits (`None`: while there is none).
    ///
    /// # Errors
    ///
    /// A storage or encoding failure.
    fn put_certification_txn(
        &self,
        txn: &mut Transaction,
        record: &LabelCertificationRecord,
        version: Option<u64>,
    ) -> StoreResult<()>;

    /// Stage `repair` through the [`Transaction`] that makes the data change
    /// it records, so the record exists exactly when the change does.
    ///
    /// # Errors
    ///
    /// A storage or encoding failure.
    fn put_repair_txn(
        &self,
        txn: &mut Transaction,
        repair: &DuplicateRepairRecord,
    ) -> StoreResult<()>;

    /// The repairs the build of `generation` committed, in node order.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn list_repairs(&self, generation: GenerationId) -> StoreResult<Vec<DuplicateRepairRecord>>;

    /// Stage the removal of the finished build records of the index `index`,
    /// with the repairs they record, in the commit that drops it. A build
    /// still without an outcome is its executor's to end: it finds the index
    /// gone and removes the record itself, so the drop and the executor never
    /// write one record at once.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn delete_finished_builds_txn(&self, txn: &mut Transaction, index: IndexId) -> StoreResult<()>;

    /// Stage the removal of every build record of the index `index`,
    /// whatever its state, with the repairs they record, in the commit that
    /// drops it: for an index whose build records its outcome while it goes
    /// on filling the index. The removal conflicts with no move of the
    /// record, so a build moving it never has the drop refused; every
    /// executor takes a record that is gone for a cancelled build.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn delete_builds_txn(&self, txn: &mut Transaction, index: IndexId) -> StoreResult<()>;

    /// Stage the removal of the build record of `generation`, only while it
    /// is at `version` when the transaction commits: an executor removing
    /// the record of a build whose index is gone.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn delete_build_txn(
        &self,
        txn: &mut Transaction,
        generation: GenerationId,
        version: u64,
    ) -> StoreResult<()>;

    /// The integrity record of `generation` with the version of the same
    /// write, read together, so a move conditions its commit on exactly the
    /// record it read.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn load_integrity(
        &self,
        generation: GenerationId,
    ) -> StoreResult<Option<(IndexIntegrityRecord, u64)>>;

    /// Every integrity record in generation order.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn list_integrity(&self) -> StoreResult<Vec<IndexIntegrityRecord>>;

    /// The records [`Self::list_integrity`] lists, handed to `visit` and
    /// charged as [`Self::visit_builds`] does.
    ///
    /// # Errors
    ///
    /// As [`Self::list_integrity`]; [`StoreError::Budget`] when a record does
    /// not fit; whatever `visit` refuses with.
    fn visit_integrity<E: From<StoreError>>(
        &self,
        within: &coordinode_core::budget::MemoryCharge<'_>,
        visit: impl FnMut(IndexIntegrityRecord) -> Result<(), E>,
    ) -> Result<(), E>;

    /// What a member's registry takes from every integrity record, read
    /// without the evidence they keep.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn integrity_states(&self) -> StoreResult<Vec<crate::index_def::IntegrityState>>;

    /// Stage `record` through a statement [`Transaction`], only while the
    /// stored record of its generation is at `version` when it commits
    /// (`None`: while there is none).
    ///
    /// # Errors
    ///
    /// A storage or encoding failure.
    fn put_integrity_txn(
        &self,
        txn: &mut Transaction,
        record: &IndexIntegrityRecord,
        version: Option<u64>,
    ) -> StoreResult<()>;

    /// Commit `txn` only while the integrity record of `generation` is still
    /// at `version`: a check's repair is bound to the check its executor
    /// still holds, so one another executor took over commits nothing.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn expect_integrity_txn(
        &self,
        txn: &mut Transaction,
        generation: GenerationId,
        version: u64,
    ) -> StoreResult<()>;

    /// Stage the removal of the integrity records of the index `index`, in
    /// the commit that drops it.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn delete_integrity_txn(&self, txn: &mut Transaction, index: IndexId) -> StoreResult<()>;

    /// This member's copy of `generation` as reads resolve it now, `None`
    /// when it holds none.
    fn local_copy(&self, generation: GenerationId) -> Option<LocalCopy>;

    /// This member's copy of `generation`, its installation bound now when
    /// the generation has none yet (nothing written to it so far).
    ///
    /// # Errors
    ///
    /// The installation could not be bound.
    fn bind_local_copy(&self, generation: GenerationId) -> StoreResult<LocalCopy>;

    /// The copies this member found disagreeing with the records, as it
    /// stored them. Node-local: neither replicated nor carried by a snapshot
    /// or a partition copy.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable mark.
    fn list_unfit_here(&self) -> StoreResult<Vec<LocalCopy>>;

    /// Store that this member's copy `copy` disagrees with the records,
    /// durably before returning: a restart keeps answering from the records.
    /// Written whatever the free-space reserve says, which exists for this
    /// recovery state; one mark per generation bounds it.
    ///
    /// # Errors
    ///
    /// A storage failure: whether the mark reached the disk is unknown.
    fn mark_unfit_here(&self, copy: LocalCopy) -> StoreResult<()>;

    /// Remove the marks of `generations`, after a check verified this
    /// member's copy or the generation left the catalog.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn clear_unfit_here(&self, generations: &[GenerationId]) -> StoreResult<()>;

    /// The evidence this member keeps of its proved copies, by generation.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn list_qualified_here(&self) -> StoreResult<Vec<(GenerationId, CopyQualification)>>;

    /// A check proved this member's copy of `generation`: its mark, if it
    /// has one, is removed and `qualification` kept in its place, in one
    /// flush, durably before returning.
    ///
    /// # Errors
    ///
    /// A storage failure: the mark's state is unknown.
    fn record_verified_here(
        &self,
        generation: GenerationId,
        qualification: CopyQualification,
    ) -> StoreResult<()>;

    /// A transfer replaced this member's copies: keep the evidence of
    /// `qualified`, rebound to this member's installations, mark the copies
    /// `unfit`, drop every other evidence this member kept, and clear the
    /// transfer record, in one flush with the record removed last. The
    /// records may take `room`.
    ///
    /// # Errors
    ///
    /// A storage failure: the transfer record may stand, and the next open
    /// marks every copy.
    fn record_transfer(
        &self,
        qualified: &[(GenerationId, CopyQualification)],
        unfit: &[LocalCopy],
        room: &RecordRoom,
    ) -> StoreResult<()>;

    /// The use guards stored here: the copies used as evidence since this
    /// member last opened, or never closed by an earlier run.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable guard.
    fn list_armed_here(&self) -> StoreResult<Vec<LocalCopy>>;

    /// Store the use guards of `copies` in one flush, durably before
    /// returning. A copy is used as evidence only once its guard is stored:
    /// a run that ends without closing it leaves the copy to be verified
    /// before it is used again. Written whatever the free-space reserve
    /// says; one guard per copy per run bounds it.
    ///
    /// # Errors
    ///
    /// A storage failure: none of `copies` may be used.
    fn arm_here(&self, copies: &[LocalCopy]) -> StoreResult<()>;

    /// Remove the use guards of `copies` in one flush, once nothing uses
    /// them and every finding against them is stored.
    ///
    /// # Errors
    ///
    /// A storage failure: the guards may stand, and the next open verifies
    /// their copies.
    fn disarm_here(&self, copies: &[LocalCopy]) -> StoreResult<()>;

    /// At open, before any copy is used: every guard an earlier run left
    /// standing turns into a mark of its copy, as that run may have found
    /// damage it never stored; a guard or mark of a copy no longer installed
    /// here goes, as nothing reads that copy any more. One flush, the marks
    /// written before the guards are removed. Returns the copies marked.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable guard: the guards stand.
    fn recover_armed_here(&self) -> StoreResult<Vec<LocalCopy>>;

    /// One page of the stored entries of `index`'s generation after the
    /// entry key `after`, at most `limit`, in key order, as `txn` sees them.
    /// Untracked: a check reads, it does not claim.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn entries_page(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        after: Option<&[u8]>,
        limit: usize,
    ) -> StoreResult<StoredEntryPage>;

    /// The nodes with an entry holding `tuple` in `index`, as `txn` sees
    /// them, each once, in id order. Untracked. The entries are streamed, not
    /// copied; each growth of the list is charged to `held` before it is
    /// taken, and stays charged as long as the caller keeps `held`.
    ///
    /// # Errors
    ///
    /// A storage failure, or the budget's refusal.
    fn holders(
        &self,
        txn: &Transaction,
        index: &IndexDefinition,
        tuple: &[u8],
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Vec<NodeId>>;

    /// Whether `index` has the entry of `owner` under `tuple`, as `txn`
    /// sees it. Untracked.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn has_entry(
        &self,
        txn: &Transaction,
        index: &IndexDefinition,
        tuple: &[u8],
        owner: EntryOwner,
    ) -> StoreResult<bool>;

    /// The latest committed state of the entry `owner` holds under `tuple`
    /// in `index`, with the version of its write; `None` when there is none.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn latest_entry(
        &self,
        index: &IndexDefinition,
        tuple: &[u8],
        owner: EntryOwner,
    ) -> StoreResult<Option<LatestEntry>>;

    /// Stage a repair of one entry of `index` through a statement
    /// [`Transaction`]: `owner`'s entry under `tuple` put (`present`) or
    /// removed, only while the entry is still at `version` when the
    /// transaction commits (`None`: while there is none). The repair is an
    /// exact entry effect in either profile: every member applies the same
    /// key.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn repair_entry_txn(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        tuple: &[u8],
        owner: EntryOwner,
        present: bool,
        version: Option<u64>,
    ) -> StoreResult<()>;
}

/// CE implementation of [`IndexStore`].
///
/// # Examples
///
/// ```no_run
/// use coordinode_modality::{IndexDescriptor, IndexStore, LocalIndexStore};
/// use coordinode_core::graph::{node::NodeId, types::Value};
/// # use coordinode_storage::engine::{config::*, core::StorageEngine, transaction::Transaction};
/// # use coordinode_core::txn::timestamp::Timestamp;
/// # let cfg = StorageConfig::with_endpoints(vec![EndpointConfig::new(
/// #     "ep", std::path::Path::new("/tmp/x"),
/// #     Media::Hdd, Durability::Durable, Tier::Warm)]);
/// # let engine = StorageEngine::open(&cfg)?;
/// # let mut txn = Transaction::begin(&engine, None, Timestamp::from_raw(1));
/// let store = LocalIndexStore::new(&engine);
/// let index = store.publish_definition_txn(
///     &mut txn,
///     IndexDescriptor::btree("user_email", "User", "email").unique(),
/// )?;
/// let email = [Value::String("a@x".into())];
/// assert_eq!(store.unique_conflict(&mut txn, &index, &email, NodeId::from_raw(1))?, None);
/// let no_fields = |_: &str| None;
/// let owner = coordinode_core::index::derive::EntryOwner::node(1);
/// store.stage_membership(&mut txn, &index, &no_fields, owner, None, Some(&email))?;
/// assert_eq!(
///     store.unique_conflict(&mut txn, &index, &email, NodeId::from_raw(2))?,
///     Some(NodeId::from_raw(1))
/// );
/// # Ok::<_, Box<dyn std::error::Error>>(())
/// ```
pub struct LocalIndexStore<'a> {
    engine: &'a StorageEngine,
}

impl<'a> LocalIndexStore<'a> {
    /// Wrap a storage engine for index-store operations.
    pub fn new(engine: &'a StorageEngine) -> Self {
        Self { engine }
    }

    /// Every catalog record under `prefix` in key order, decoded and handed
    /// to `visit` one at a time. A record takes at most its encoded length
    /// and `beside` bytes, charged to the budget of `within` before it is
    /// decoded and returned once `visit` is done with it.
    fn visit_catalog<T: serde::de::DeserializeOwned, E: From<StoreError>>(
        &self,
        kind: &'static str,
        prefix: &[u8],
        beside: u64,
        within: &coordinode_core::budget::MemoryCharge<'_>,
        mut visit: impl FnMut(T) -> Result<(), E>,
    ) -> Result<(), E> {
        let scan = self
            .engine
            .prefix_scan(Partition::Schema, prefix)
            .map_err(StoreError::from)?;
        for guard in scan {
            let (key, value) = guard.into_inner().map_err(StoreError::from)?;
            let mut held = within.empty_like();
            held.grow(value.len() as u64 + beside)
                .map_err(StoreError::from)?;
            visit(decode_catalog(kind, &key, &value)?)?;
        }
        Ok(())
    }

    /// The catalog record at `key`, decoded once `held` has paid for what
    /// [`Self::visit_catalog`] charges a record it lists.
    fn read_catalog<T: serde::de::DeserializeOwned>(
        &self,
        kind: &'static str,
        key: &[u8],
        beside: u64,
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<T>> {
        let Some(value) = self.engine.get(Partition::Schema, key)? else {
            return Ok(None);
        };
        held.grow(value.len() as u64 + beside)?;
        decode(kind, &value).map(Some)
    }

    /// The build record of `generation`, charged to `held` before it is
    /// decoded: `held` is kept as long as the record is.
    ///
    /// # Errors
    ///
    /// As [`IndexStore::load_build`]; [`StoreError::Budget`] when it does not
    /// fit.
    pub fn build_within(
        &self,
        generation: GenerationId,
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<IndexBuildRecord>> {
        let key = IndexBuildRecord::key_of(generation);
        self.read_catalog("index build record", &key, 0, held)
    }

    /// The integrity record of `generation`, charged as
    /// [`Self::build_within`] charges a build's.
    ///
    /// # Errors
    ///
    /// As [`IndexStore::load_integrity`]; [`StoreError::Budget`] when it does
    /// not fit.
    pub fn integrity_within(
        &self,
        generation: GenerationId,
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<IndexIntegrityRecord>> {
        let key = IndexIntegrityRecord::key_of(generation);
        self.read_catalog("index integrity record", &key, EVIDENCE_LIST_BYTES, held)
    }

    /// The definition of index `id` read for placement
    /// ([`IndexDefinition::for_placement_from_msgpack`]), without its vector
    /// and text configurations. The encoded record and what is decoded from
    /// it are charged to `held` before the decode: `held` is kept as long as
    /// the definition, or a part of it, is.
    ///
    /// # Errors
    ///
    /// As [`IndexStore::load_definition`]; [`StoreError::Budget`] when it
    /// does not fit.
    pub fn definition_for_placement(
        &self,
        id: IndexId,
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<IndexDefinition>> {
        let unreadable = |e: rmp_serde::decode::Error| StoreError::Decode {
            kind: "index definition",
            message: e.to_string(),
        };
        let key = IndexDefinition::schema_key_of(id);
        let Some(value) = self.engine.get(Partition::Schema, &key)? else {
            return Ok(None);
        };
        let kept = IndexDefinition::for_placement_bound(&value).map_err(unreadable)?;
        held.grow((value.len() + kept) as u64)?;
        IndexDefinition::for_placement_from_msgpack(&value)
            .map(Some)
            .map_err(unreadable)
    }

    /// The whole definition of index `id`. `held` pays for the encoded record
    /// and what is decoded from it before the decode, and for the definition
    /// after it.
    ///
    /// # Errors
    ///
    /// As [`Self::definition_for_placement`].
    pub fn definition_within(
        &self,
        id: IndexId,
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<IndexDefinition>> {
        const KIND: &str = "index definition";
        let key = IndexDefinition::schema_key_of(id);
        self.engine
            .read_conditioned(Partition::Schema, &key, |found| {
                let Some((value, _)) = found else {
                    return Ok(None);
                };
                let bound =
                    IndexDefinition::decode_bound(value).map_err(|e| StoreError::Decode {
                        kind: KIND,
                        message: e.to_string(),
                    })?;
                let reserved = (core::mem::size_of::<IndexDefinition>() + bound) as u64;
                held.grow(reserved)?;
                let def: IndexDefinition = decode(KIND, value)?;
                held.shrink(reserved - def.held_bytes());
                Ok(Some(def))
            })?
    }
}

/// What the list of disagreements an integrity record keeps takes at most
/// beside its encoding, which holds the bytes and texts in it.
const EVIDENCE_LIST_BYTES: u64 = (IndexIntegrityRecord::MAX_EVIDENCE
    * core::mem::size_of::<crate::index_def::Mismatch>()) as u64;

/// Empty `buffer` and make room in it for `len` bytes, passing `charge`
/// exactly the bytes its capacity is about to grow by, before it grows: the
/// buffer is emptied first, so the room asked for is `len` itself and not
/// `len` past what it held.
fn fit_buffer<E>(
    buffer: &mut Vec<u8>,
    len: usize,
    charge: impl FnOnce(usize) -> Result<(), E>,
) -> Result<(), E> {
    buffer.clear();
    if let Some(more) = len.checked_sub(buffer.capacity()).filter(|m| *m > 0) {
        charge(more)?;
        buffer.reserve_exact(len);
    }
    Ok(())
}

/// Advance the ownership revision of every value of the unique `index` an
/// owner moving from `old` to `new` takes or leaves. The owners of one value
/// write different entry keys; this key is the one two transactions changing
/// who holds the value both write, so one of them is refused at its commit
/// whatever parts, generations or owners each wrote through.
///
/// Always a write, never a removal: the key stays as long as the index, so
/// no owner leaving can take away the revision another owner of the value
/// still depends on (another version of the node, or the entry another
/// interpretation keeps), and no removal of a key never written passes
/// unseen by a concurrent commit. Dropping the index takes every revision
/// with it.
fn advance_ownership(
    txn: &mut Transaction,
    index: &IndexDefinition,
    owner: EntryOwner,
    before: &[Vec<u8>],
    after: &[Vec<u8>],
) -> StoreResult<()> {
    for tuple in before {
        // An entry too long to store was never held, so leaving it changes
        // who holds nothing; its revision key would be too long as well.
        // Entering one was refused before this.
        let held = coordinode_core::index::encoding::entry_key_len(
            tuple.len(),
            owner.valid_from.is_some(),
        ) <= MAX_INDEX_KEY_LEN;
        if held && after.binary_search(tuple).is_err() {
            advance_revision(txn, index, tuple)?;
        }
    }
    for tuple in after {
        if before.binary_search(tuple).is_err() {
            advance_revision(txn, index, tuple)?;
        }
    }
    Ok(())
}

/// The budget a transaction's index work charges: its write budget, or one
/// without a limit when it has none.
pub enum WriteBudget {
    /// The transaction's write budget.
    Charged(std::sync::Arc<coordinode_core::budget::QueryBudget>),
    /// No budget: charges are counted against no limit.
    Unbounded(coordinode_core::budget::QueryBudget),
}

impl WriteBudget {
    /// `txn`'s write budget, or an unbounded one.
    pub fn of(txn: &Transaction) -> Self {
        match txn.write_budget() {
            Some(budget) => Self::Charged(budget),
            None => Self::Unbounded(coordinode_core::budget::QueryBudget::new(u64::MAX)),
        }
    }

    /// The budget to charge.
    pub fn get(&self) -> &coordinode_core::budget::QueryBudget {
        match self {
            Self::Charged(budget) => budget,
            Self::Unbounded(budget) => budget,
        }
    }
}

/// The tuples of `values`, every byte charged to `held` before it is
/// allocated; once they are made, `held` keeps exactly the bytes of the
/// tuples returned, for as long as the caller keeps it. Refused past the
/// fan-out.
///
/// # Errors
///
/// [`StoreError::IndexEntry`] past the fan-out, or the budget's refusal.
pub fn charged_tuples(
    values: &[Value],
    held: &mut coordinode_core::budget::MemoryCharge<'_>,
) -> StoreResult<Vec<Vec<u8>>> {
    coordinode_core::index::derive::tuples_held(values, held)
}

/// Write the ownership revision of `tuple` in the unique `index`.
fn advance_revision(
    txn: &mut Transaction,
    index: &IndexDefinition,
    tuple: &[u8],
) -> StoreResult<()> {
    txn.put(
        Partition::Idx,
        &encode_unique_claim_key(index.id.as_raw(), tuple),
        &[],
    )?;
    Ok(())
}

fn encode<T: serde::Serialize>(what: &'static str, value: &T) -> StoreResult<Vec<u8>> {
    rmp_serde::to_vec(value).map_err(|e| unencodable(what, &e))
}

fn unencodable(what: &'static str, e: &rmp_serde::encode::Error) -> StoreError {
    StoreError::Invariant(format!("{what} serialize: {e}"))
}

fn decode<T: serde::de::DeserializeOwned>(kind: &'static str, bytes: &[u8]) -> StoreResult<T> {
    rmp_serde::from_slice(bytes).map_err(|e| StoreError::Decode {
        kind,
        message: e.to_string(),
    })
}

/// The definition encoded in `bytes` read for placement, `charge` covering
/// it before it is decoded.
fn placement_charged(
    bytes: &[u8],
    charge: &mut coordinode_core::budget::MemoryCharge<'_>,
) -> StoreResult<IndexDefinition> {
    let undecodable = |e: rmp_serde::decode::Error| StoreError::Decode {
        kind: "index definition",
        message: e.to_string(),
    };
    let bound = IndexDefinition::for_placement_bound(bytes).map_err(undecodable)?;
    // Bytes of memory about to exist: fits in u64.
    charge.grow(bound as u64)?;
    IndexDefinition::for_placement_from_msgpack(bytes).map_err(undecodable)
}

/// Decode a catalog record listed at `key`. One that does not decode refuses
/// the listing: a catalog read without it would serve the database without
/// that index, or that build, as if it had never been created.
fn decode_catalog<T: serde::de::DeserializeOwned>(
    kind: &'static str,
    key: &[u8],
    bytes: &[u8],
) -> StoreResult<T> {
    rmp_serde::from_slice(bytes).map_err(|e| {
        StoreError::Storage(StorageError::UnreadableCatalog {
            kind,
            key: coordinode_storage::error::printable_key(key),
            detail: e.to_string(),
        })
    })
}

/// Postings read per scope per round when several scopes of one label are
/// merged: what a round may read past its frontier and read again.
const MERGE_PAGE: usize = 256;

/// What a test runs once a reader has read the first of a label's several
/// key scopes and before it reads the next, taken by the next reader to get
/// there: the window a commit moving postings between them lands in.
// no-std: spin::Mutex
#[cfg(any(test, feature = "test-hooks"))]
pub static BETWEEN_LABEL_SCOPES: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>> =
    std::sync::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn between_label_scopes() {
    let hook = BETWEEN_LABEL_SCOPES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    if let Some(hook) = hook {
        hook();
    }
}

/// The nodes holding `label` in shard `shard` under the key scope
/// `generation`, after `after`, in NodeId order, handed to `visit` until it
/// breaks.
fn read_label_range<E>(
    txn: &Transaction,
    generation: GenerationId,
    shard: u16,
    label: LabelId,
    after: Option<NodeId>,
    budget: &coordinode_core::budget::QueryBudget,
    mut visit: impl FnMut(NodeId) -> Result<core::ops::ControlFlow<()>, E>,
) -> Result<(), E>
where
    E: From<coordinode_storage::error::StorageError> + From<coordinode_core::budget::BudgetStop>,
{
    use coordinode_core::index::encoding::{
        decode_label_posting, encode_label_posting, label_range_prefix,
    };
    let range = label_range_prefix(generation, shard, label);
    let start = match after.map(NodeId::as_raw) {
        // The first posting after `after`: a resume past the last NodeId
        // has nothing left to read.
        Some(u64::MAX) => return Ok(()),
        Some(node) => encode_label_posting(generation, shard, label, node + 1).to_vec(),
        None => range.to_vec(),
    };
    let end = coordinode_core::index::encoding::prefix_end(&range);
    txn.range_for_each(Partition::Idx, &start, &end, budget, |key, _| {
        match decode_label_posting(generation, key) {
            Some((_, _, node)) => visit(NodeId::from_raw(node)),
            // A key of another shape inside the range is no posting.
            None => Ok(core::ops::ControlFlow::Continue(())),
        }
    })
}

/// Fill the empty `page` with the next postings of `label` in `generation`
/// after `after`, [`MERGE_PAGE`] at most. A full page answers its last node:
/// the range may hold more past it.
fn read_label_page<E>(
    txn: &Transaction,
    generation: GenerationId,
    (shard, label): (u16, LabelId),
    after: Option<NodeId>,
    budget: &coordinode_core::budget::QueryBudget,
    page: &mut Vec<NodeId>,
) -> Result<Option<NodeId>, E>
where
    E: From<coordinode_storage::error::StorageError> + From<coordinode_core::budget::BudgetStop>,
{
    use core::ops::ControlFlow;
    read_label_range::<E>(txn, generation, shard, label, after, budget, |node| {
        page.push(node);
        Ok(if page.len() == MERGE_PAGE {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        })
    })?;
    Ok(if page.len() == MERGE_PAGE {
        page.last().copied()
    } else {
        None
    })
}

/// `staged`, a rewrite of the definition `read` that only adds parts after
/// its own, moved over `standing` when `standing` is `read` moved on by the
/// index's own executors alone ([`IndexDefinition::is_upkeep_of`]): in the
/// state standing there, without the parts folded since and with the parts
/// `staged` adds. `None` for any other change on either side.
fn past_upkeep(
    read: &IndexDefinition,
    standing: &IndexDefinition,
    mut staged: IndexDefinition,
) -> Option<IndexDefinition> {
    if !standing.is_upkeep_of(read)
        || !staged.same_except_parts(read)
        || !staged.selection.starts_with(&read.selection)
    {
        return None;
    }
    staged.state = standing.state.clone();
    // The parts folded since are gone from the rewrite too. Those standing
    // are parts of `read` in its order, so one pass over both tells them.
    let mut kept = standing.selection.iter().peekable();
    let mut read_left = read.selection.len();
    staged.selection.retain(|part| {
        if read_left == 0 {
            return true;
        }
        read_left -= 1;
        kept.next_if(|standing| *standing == part).is_some()
    });
    Some(staged)
}

fn decode_index_id(bytes: &[u8]) -> StoreResult<IndexId> {
    match <[u8; 8]>::try_from(bytes) {
        Ok(raw) => Ok(IndexId::from_raw(u64::from_be_bytes(raw))),
        Err(_) => Err(StoreError::Decode {
            kind: "index name binding",
            message: format!("{} bytes, expected 8", bytes.len()),
        }),
    }
}

/// The dimension a vector index took, as [`LocalIndexStore::bound_dimension`]
/// reads it. No vector has none, so a record of zero is refused as well.
fn decode_dimension(bytes: &[u8]) -> StoreResult<u32> {
    match <[u8; 4]>::try_from(bytes).map(u32::from_be_bytes) {
        Ok(dimension) if dimension > 0 => Ok(dimension),
        _ => Err(StoreError::Decode {
            kind: "vector index dimension",
            message: format!("{bytes:?} is no dimension"),
        }),
    }
}

/// What the first part of an exact read of an index found.
pub enum ExactScanStep {
    /// The entries ran out within the part: the nodes holding the value.
    Done(Vec<NodeId>),
    /// Entries follow the part: the nodes found so far, and the read that
    /// goes on from the first entry not yet taken.
    More {
        /// The nodes the part found, in the index's order.
        found: Vec<NodeId>,
        /// The rest of the read.
        rest: ExactScanRest,
    },
}

/// The rest of an exact index read, on the iterator its first part took
/// entries from: it owns the snapshot's read, so it goes on from where the
/// part stopped on any thread, without a second search.
pub struct ExactScanRest {
    entries: coordinode_storage::engine::StorageIter,
    generation: GenerationId,
}

impl ExactScanRest {
    /// Read the remaining entries, appending their nodes to `found`, the
    /// nodes the first part found.
    ///
    /// # Errors
    ///
    /// A storage failure or the budget's refusal.
    pub fn finish(
        mut self,
        mut found: Vec<NodeId>,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<Vec<NodeId>> {
        let mut kept = budget.empty_charge();
        take_exact_entries(
            &mut self.entries,
            self.generation,
            usize::MAX,
            &mut found,
            &mut kept,
            budget,
        )?;
        kept.keep_until_query_ends();
        Ok(found)
    }
}

/// Take at most `limit` entries of `entries`, each counted to `budget` and
/// held against it while read, appending the node each names to `found`
/// once (a temporal node's versions holding the value are adjacent).
/// `true` once the entries ran out: the iterator is not asked again.
fn take_exact_entries(
    entries: &mut coordinode_storage::engine::StorageIter,
    generation: GenerationId,
    limit: usize,
    found: &mut Vec<NodeId>,
    kept: &mut coordinode_core::budget::MemoryCharge<'_>,
    budget: &coordinode_core::budget::QueryBudget,
) -> StoreResult<bool> {
    for _ in 0..limit {
        let Some(guard) = entries.next() else {
            return Ok(true);
        };
        let (key, value) = guard.into_inner().map_err(StorageError::from)?;
        budget.work(1)?;
        // Both are slices of memory that exists: the sum fits in u64.
        let _row = budget.reserve((key.len() + value.len()) as u64)?;
        let Some((id, _)) = decode_entry(generation, &key) else {
            continue;
        };
        let id = NodeId::from_raw(id);
        if found.last() == Some(&id) {
            continue;
        }
        push_charged(found, id, kept)?;
    }
    Ok(false)
}

/// Whether `def` is a vector index declared without a dimension: it takes
/// that of the first vector it accepts, kept beside its definition.
pub fn takes_first_dimension(def: &IndexDescriptor) -> bool {
    def.vector_config
        .as_ref()
        .is_some_and(|config| config.dimensions == 0)
}

/// The indexes whose stored definitions `txn` removes when it commits. What a
/// process keeps for them stays until then: a transaction rolled back or
/// refused drops nothing.
pub fn dropped_definitions(txn: &Transaction<'_>) -> Vec<IndexId> {
    if !txn.removes_definitions() {
        return Vec::new();
    }
    txn.write_buffer()
        .range((Partition::Schema, Vec::new())..)
        .take_while(|((part, _), _)| *part == Partition::Schema)
        .filter(|(_, value)| value.is_none())
        .filter_map(|((_, key), _)| {
            let id = key.strip_prefix(IndexDefinition::SCHEMA_PREFIX)?;
            Some(IndexId::from_raw(u64::from_be_bytes(id.try_into().ok()?)))
        })
        .collect()
}

impl LocalIndexStore<'_> {
    /// The dimension the vector index `id`, declared without one
    /// ([`takes_first_dimension`]), took, as the store has it now: `None`
    /// while it took none. It belongs to the index, not to a generation: once
    /// taken it stays through rebuilds and the removal of every vector.
    ///
    /// # Errors
    ///
    /// A storage failure, or a record that is no dimension.
    pub fn bound_dimension(&self, id: IndexId) -> StoreResult<Option<u32>> {
        self.engine
            .get(Partition::Idx, &encode_vector_dimension_key(id.as_raw()))?
            .map(|bytes| decode_dimension(&bytes))
            .transpose()
    }

    /// Take `dimension` for the index `def`, read with its record at
    /// `version`, with the first vector it accepts: in the unit of the
    /// transaction's writes, and only while the index has taken none and its
    /// definition stands as read ([`Transaction::settle_rule`]). A commit
    /// that is refused, or withdrawn, takes nothing.
    ///
    /// # Errors
    ///
    /// The statement's budget refused the record.
    pub fn settle_dimension_txn(
        &self,
        txn: &mut Transaction,
        def: &IndexDefinition,
        version: u64,
        dimension: u32,
    ) -> StoreResult<()> {
        let rule = coordinode_storage::engine::transaction::SettledRule {
            record: (
                Partition::Idx,
                encode_vector_dimension_key(def.id.as_raw()).to_vec(),
            ),
            value: dimension.to_be_bytes().to_vec(),
            rests_on: vec![(Partition::Schema, def.schema_key(), version)],
            scope: txn.label_schema_scope(&def.label),
        };
        txn.settle_rule(rule).map_err(StorageError::from)?;
        Ok(())
    }

    /// The dimension of the first vector written that only the change
    /// certified by `operation` brings the index `id`, with the version of
    /// its record; `None` while none was.
    ///
    /// # Errors
    ///
    /// As [`Self::bound_dimension`].
    pub fn proposed_dimension(
        &self,
        id: IndexId,
        operation: GenerationId,
    ) -> StoreResult<Option<(u32, u64)>> {
        self.engine
            .get_conditioned(
                Partition::Idx,
                &encode_proposed_dimension_key(id.as_raw(), operation),
            )?
            .map(|(bytes, version)| Ok((decode_dimension(&bytes)?, version)))
            .transpose()
    }

    /// Record, as [`Self::settle_dimension_txn`] does, that the first vector
    /// only the change certified by `operation` brings `def` has `dimension`:
    /// only while the change is proposed, which `lookup`, the label lookup
    /// with the version it was read at, says. The index takes nothing by it.
    ///
    /// # Errors
    ///
    /// The statement's budget refused the record.
    pub fn settle_proposed_dimension_txn(
        &self,
        txn: &mut Transaction,
        (def, version): (&IndexDefinition, u64),
        (lookup, lookup_version): (&IndexDefinition, u64),
        operation: GenerationId,
        dimension: u32,
    ) -> StoreResult<()> {
        let rule = coordinode_storage::engine::transaction::SettledRule {
            record: (
                Partition::Idx,
                encode_proposed_dimension_key(def.id.as_raw(), operation).to_vec(),
            ),
            value: dimension.to_be_bytes().to_vec(),
            rests_on: vec![
                (Partition::Schema, def.schema_key(), version),
                (Partition::Schema, lookup.schema_key(), lookup_version),
            ],
            scope: txn.label_schema_scope(&def.label),
        };
        txn.settle_rule(rule).map_err(StorageError::from)?;
        Ok(())
    }

    /// Remove what [`Self::proposed_dimension`] read, at `version` or absent,
    /// in the catalog commit that ends the change: refused at the commit when
    /// a first vector was written meanwhile.
    ///
    /// # Errors
    ///
    /// A storage failure.
    pub fn end_proposed_dimension_txn(
        &self,
        txn: &mut Transaction,
        id: IndexId,
        operation: GenerationId,
        version: Option<u64>,
    ) -> StoreResult<()> {
        let key = encode_proposed_dimension_key(id.as_raw(), operation);
        match version {
            Some(version) => {
                txn.accept_condition_written_at(Partition::Idx, &key, version)?;
                txn.delete(Partition::Idx, &key)?;
            }
            None => txn.expect_condition(Partition::Idx, &key, None)?,
        }
        Ok(())
    }

    /// Take `dimension` for the index `id` in the catalog commit of the
    /// build that read every vector stored before it: refused at the commit
    /// when a first vector took one meanwhile, and here when one stands that
    /// is another.
    ///
    /// # Errors
    ///
    /// A storage failure; [`StoreError::Invariant`] when the index took
    /// another dimension already.
    pub fn bind_dimension_txn(
        &self,
        txn: &mut Transaction,
        id: IndexId,
        dimension: u32,
    ) -> StoreResult<()> {
        match self.bound_dimension(id)? {
            Some(bound) if bound == dimension => Ok(()),
            Some(bound) => Err(StoreError::Invariant(format!(
                "the vector index took dimension {bound}, its stored vectors have {dimension}"
            ))),
            None => {
                let key = encode_vector_dimension_key(id.as_raw());
                txn.expect_condition(Partition::Idx, &key, None)?;
                txn.put(Partition::Idx, &key, &dimension.to_be_bytes())?;
                Ok(())
            }
        }
    }

    /// [`IndexStore::definition_versioned`] as a read at `snapshot` sees it:
    /// the definition of `id` visible there with the condition a write on
    /// it names, of one write. Work done at `snapshot` and bound to that
    /// condition is refused once the definition is written again, even back
    /// to the same value. `None` when no definition is visible there, which
    /// a snapshot taken before the definition was published sees too.
    ///
    /// # Errors
    ///
    /// A storage or decode failure; the snapshot is no longer retained.
    pub fn definition_versioned_at(
        &self,
        snapshot: coordinode_storage::engine::StorageSnapshot,
        id: IndexId,
    ) -> StoreResult<Option<(IndexDefinition, u64)>> {
        self.engine
            .get_conditioned_at(
                &snapshot,
                Partition::Schema,
                &IndexDefinition::schema_key_of(id),
            )?
            .map(|(bytes, version)| Ok((decode("index definition", &bytes)?, version)))
            .transpose()
    }

    /// [`IndexStore::definition_versioned`] of a label lookup or a B-tree
    /// index, read for placement
    /// ([`IndexDefinition::for_placement_from_msgpack`]), which for those is
    /// the definition whole. `charge` covers it before it is decoded, out of
    /// the store's own bytes.
    ///
    /// # Errors
    ///
    /// A storage or decode failure, or the refusal of the budget behind
    /// `charge`.
    pub fn definition_for_placement_versioned(
        &self,
        id: IndexId,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<(IndexDefinition, u64)>> {
        let key = IndexDefinition::schema_key_of(id);
        self.engine
            .read_conditioned(Partition::Schema, &key, |found| {
                let Some((bytes, version)) = found else {
                    return Ok(None);
                };
                Ok(Some((placement_charged(bytes, charge)?, version)))
            })?
    }

    /// [`IndexStore::build_on_definition_txn`] for a rewrite of `read`, the
    /// label lookup's definition as read whole at `version`, that its
    /// own executors may move on before this commit: a commit finding the
    /// definition published ready by its build, or without parts of concluded
    /// changes a fold took back ([`IndexDefinition::is_upkeep_of`]), writes
    /// its rewrite over the one standing, in its state, without the folded
    /// parts and with those it adds, instead of being refused. Any other
    /// change of the definition refuses it as the condition would. The budget
    /// `txn` charges its writes to pays for the copy of `read` kept until the
    /// commit, and for what the commit decodes to compare.
    ///
    /// # Errors
    ///
    /// A storage failure, or the budget's refusal.
    pub fn build_on_definition_past_upkeep_txn(
        &self,
        txn: &mut Transaction,
        read: &IndexDefinition,
        version: u64,
    ) -> StoreResult<()> {
        debug_assert_eq!(read.index_type, IndexType::Labels);
        let budget = WriteBudget::of(txn);
        // The lookup has no name, label or property: its parts are all it
        // holds. Bytes of memory about to exist: fits in u64.
        let parts = core::mem::size_of_val(read.selection.as_slice()) as u64;
        budget.get().reserve(parts)?.keep_until_query_ends();
        let read = read.clone();
        let key = IndexDefinition::schema_key_of(read.id);
        txn.accept_condition_rebasing(
            Partition::Schema,
            &key,
            version,
            Box::new(move |standing, staged| {
                let unreadable = |e: StoreError| match e {
                    StoreError::Budget(stop) => StorageError::Budget(stop),
                    e => StorageError::Serialization(e.to_string()),
                };
                // Both definitions decoded, given back once compared.
                let mut paid = budget.get().empty_charge();
                let standing = placement_charged(standing, &mut paid).map_err(unreadable)?;
                let rewrite = placement_charged(staged, &mut paid).map_err(unreadable)?;
                let Some(rewrite) = past_upkeep(&read, &standing, rewrite) else {
                    return Ok(false);
                };
                // Into the buffer paid for already: the rewrite only loses
                // parts, and a build's record when it was published ready.
                let room = staged.capacity();
                staged.clear();
                rmp_serde::encode::write(staged, &rewrite)
                    .map_err(|e| unreadable(unencodable("index definition", &e)))?;
                debug_assert_eq!(staged.capacity(), room, "the rewrite outgrew its buffer");
                Ok(true)
            }),
        )?;
        Ok(())
    }

    /// [`IndexStore::scan_exact`] read in parts: at most `first` entries now,
    /// counted before nodes repeat, and the rest, when there is more, left
    /// on the same iterator for [`ExactScanRest::finish`]. A transaction
    /// holding its own writes under the value reads it whole, as
    /// `scan_exact` does. `None` when the values have no key.
    ///
    /// # Errors
    ///
    /// As [`IndexStore::scan_exact`].
    pub fn scan_exact_first(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        values: &[Value],
        budget: &coordinode_core::budget::QueryBudget,
        first: usize,
    ) -> StoreResult<Option<ExactScanStep>> {
        let Ok(tuple) = encode_tuple(values) else {
            return Ok(None);
        };
        let prefix = entry_value_prefix(index.generation, &tuple);
        let Some(entries) = txn.owned_prefix_iter(Partition::Idx, &prefix)? else {
            return Ok(self
                .scan_exact(txn, index, values, budget)?
                .map(ExactScanStep::Done));
        };
        let mut entries = entries;
        let mut kept = budget.empty_charge();
        let mut found = Vec::new();
        let ran_out = take_exact_entries(
            &mut entries,
            index.generation,
            first,
            &mut found,
            &mut kept,
            budget,
        )?;
        kept.keep_until_query_ends();
        // A full part is not looked past: whether any entry follows is for
        // the rest to find, which takes it from the same iterator.
        Ok(Some(if ran_out {
            ExactScanStep::Done(found)
        } else {
            ExactScanStep::More {
                found,
                rest: ExactScanRest {
                    entries,
                    generation: index.generation,
                },
            }
        }))
    }

    /// The definitions holding a part that `wanted` picks, in identity
    /// order, read for placement
    /// ([`IndexDefinition::for_placement_from_msgpack`]): of every other
    /// definition only its parts are decoded. Every decode is charged to
    /// `budget` before it is made: a definition's parts with their measured
    /// bound, released once they are looked at, so the definitions passed
    /// over hold nothing; a definition kept, and the list, for as long as
    /// the budget lives.
    ///
    /// # Errors
    ///
    /// A storage or decode failure, or the budget's refusal.
    pub fn definitions_with_part(
        &self,
        wanted: impl Fn(&SelectionPart) -> bool,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<Vec<IndexDefinition>> {
        self.definitions_where(|head| head.parts.iter().any(&wanted), budget)
    }

    /// The definitions `pick` chooses by their kind, label and parts
    /// ([`crate::index_def::DefinitionHead`]), in identity order, read for
    /// placement ([`IndexDefinition::for_placement_from_msgpack`]): of every
    /// other definition only its kind, label and parts are decoded, the
    /// label borrowed. Charged as [`Self::definitions_with_part`] charges.
    /// Only a label lookup or a B-tree index, which have no vector or text
    /// configuration, is whole once read this way.
    ///
    /// # Errors
    ///
    /// A storage or decode failure, or the budget's refusal.
    pub fn definitions_where(
        &self,
        pick: impl Fn(&crate::index_def::DefinitionHead<'_>) -> bool,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<Vec<IndexDefinition>> {
        let unreadable = |key: &[u8], e: rmp_serde::decode::Error| {
            StoreError::Storage(StorageError::UnreadableCatalog {
                kind: "index definition",
                key: coordinode_storage::error::printable_key(key),
                detail: e.to_string(),
            })
        };
        let mut held = budget.empty_charge();
        let mut out: Vec<IndexDefinition> = Vec::new();
        for guard in self
            .engine
            .prefix_scan(Partition::Schema, IndexDefinition::SCHEMA_PREFIX)?
        {
            let (key, value) = guard.into_inner()?;
            let bound =
                IndexDefinition::selection_bound(&value).map_err(|e| unreadable(&key, e))?;
            // Bytes of memory about to exist: fits in u64.
            let looked_at = budget.reserve(bound as u64)?;
            let picked =
                IndexDefinition::with_head(&value, &pick).map_err(|e| unreadable(&key, e))?;
            drop(looked_at);
            if !picked {
                continue;
            }
            let kept =
                IndexDefinition::for_placement_bound(&value).map_err(|e| unreadable(&key, e))?;
            // Bytes of memory about to exist: fits in u64.
            held.grow(kept as u64)?;
            reserve_charged(&mut out, 1, &mut held)?;
            out.push(
                IndexDefinition::for_placement_from_msgpack(&value)
                    .map_err(|e| unreadable(&key, e))?,
            );
        }
        held.keep_until_query_ends();
        Ok(out)
    }

    /// The allocator as this transaction sees it, conditioning the
    /// transaction on the record it read. A transaction that already
    /// allocated reads its own staged record, which is conditioned already.
    fn allocator_txn(&self, txn: &mut Transaction) -> StoreResult<IdentityAllocator> {
        let key = IndexDefinition::ALLOCATOR_KEY;
        if let Some(Some(bytes)) = txn.buffered(Partition::Schema, key) {
            return decode("index identity allocator", bytes);
        }
        // The value and the version of one write, read together: a version
        // newer than the value would let the condition pass on a stale
        // allocator and hand out a number twice.
        match self.engine.get_conditioned(Partition::Schema, key)? {
            // Read whole as it stands now, not as of the snapshot: the commit
            // builds on it while its version stands, even when it was written
            // after the snapshot (a commit in flight elsewhere holds the
            // snapshot below this namespace's own last allocation).
            Some((bytes, version)) => {
                let allocator = decode("index identity allocator", &bytes)?;
                txn.accept_condition_written_at(Partition::Schema, key, version)?;
                Ok(allocator)
            }
            None => {
                txn.expect_condition(Partition::Schema, key, None)?;
                Ok(IdentityAllocator::default())
            }
        }
    }

    fn put_allocator_txn(
        &self,
        txn: &mut Transaction,
        allocator: &IdentityAllocator,
    ) -> StoreResult<()> {
        let value = encode("index identity allocator", allocator)?;
        txn.put(Partition::Schema, IndexDefinition::ALLOCATOR_KEY, &value)?;
        Ok(())
    }
}

/// The index definitions `records` yields.
fn decode_definitions(
    records: coordinode_storage::engine::StorageIter,
) -> StoreResult<Vec<IndexDefinition>> {
    records
        .map(|guard| {
            let (key, value) = guard.into_inner()?;
            decode_catalog("index definition", &key, &value)
        })
        .collect()
}

impl LocalIndexStore<'_> {
    /// [`IndexStore::list_definitions`] as the view at `view` holds the
    /// catalog. The caller holds the view.
    pub fn list_definitions_at(
        &self,
        view: coordinode_storage::engine::StorageSnapshot,
    ) -> StoreResult<Vec<IndexDefinition>> {
        decode_definitions(self.engine.snapshot_prefix_iter(
            &view,
            Partition::Schema,
            IndexDefinition::SCHEMA_PREFIX,
        )?)
    }

    /// Whether the view at `view` holds a build record of `generation`. The
    /// caller holds the view.
    ///
    /// # Errors
    ///
    /// A storage failure; the view is no longer retained.
    pub fn has_build_at(
        &self,
        view: coordinode_storage::engine::StorageSnapshot,
        generation: GenerationId,
    ) -> StoreResult<bool> {
        Ok(self
            .engine
            .snapshot_get(
                &view,
                Partition::Schema,
                &IndexBuildRecord::key_of(generation),
            )?
            .is_some())
    }

    /// [`IndexStore::list_repairs`] as the view at `view` holds the catalog:
    /// each repair committed with the change of the node it records, so the
    /// view holds both or neither. The caller holds the view.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record; the view is no longer
    /// retained.
    pub fn list_repairs_at(
        &self,
        view: coordinode_storage::engine::StorageSnapshot,
        generation: GenerationId,
    ) -> StoreResult<Vec<DuplicateRepairRecord>> {
        decode_repairs(self.engine.snapshot_prefix_iter(
            &view,
            Partition::Schema,
            &DuplicateRepairRecord::prefix_of(generation),
        )?)
    }

    /// The repairs [`Self::list_repairs_at`] lists, handed to `visit` one at
    /// a time. What a record allocates is charged to `paid` before it is
    /// decoded, and `visit` takes over both.
    ///
    /// # Errors
    ///
    /// As [`Self::list_repairs_at`]; [`StoreError::Budget`] when a record does
    /// not fit; whatever `visit` refuses with.
    pub fn visit_repairs_at<E: From<StoreError>>(
        &self,
        view: coordinode_storage::engine::StorageSnapshot,
        generation: GenerationId,
        paid: &mut coordinode_core::budget::MemoryCharge<'_>,
        mut visit: impl FnMut(
            DuplicateRepairRecord,
            &mut coordinode_core::budget::MemoryCharge<'_>,
        ) -> Result<(), E>,
    ) -> Result<(), E> {
        let records = self
            .engine
            .snapshot_prefix_iter(
                &view,
                Partition::Schema,
                &DuplicateRepairRecord::prefix_of(generation),
            )
            .map_err(StoreError::from)?;
        for guard in records {
            let (key, value) = guard.into_inner().map_err(StoreError::from)?;
            // The record's texts are parts of its encoding, so they take no
            // more than it does; the rest returns once they are known.
            let encoded = value.len() as u64;
            paid.grow(encoded).map_err(StoreError::from)?;
            let record: DuplicateRepairRecord = decode_catalog("index build repair", &key, &value)?;
            let texts = [&record.property, &record.old, &record.new];
            let held: u64 = texts.iter().map(|text| text.capacity() as u64).sum();
            paid.shrink(encoded - held);
            visit(record, paid)?;
        }
        Ok(())
    }
}

/// The repair records `records` yields.
fn decode_repairs(
    records: coordinode_storage::engine::StorageIter,
) -> StoreResult<Vec<DuplicateRepairRecord>> {
    records
        .map(|guard| {
            let (key, value) = guard.into_inner()?;
            decode_catalog("index build repair", &key, &value)
        })
        .collect()
}

impl IndexStore for LocalIndexStore<'_> {
    fn stage_membership(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        field_of: &dyn Fn(&str) -> Option<u32>,
        owner: EntryOwner,
        old: Option<&[Value]>,
        new: Option<&[Value]>,
    ) -> StoreResult<usize> {
        // The tuples and effects live while the writes are staged: charged
        // to the transaction's budget before each is built, and released
        // with them. The charge holds the budget's handle only when there is
        // a budget.
        let budget = txn.write_budget();
        let mut held = budget.as_deref().map(|b| b.empty_charge());
        let mut charge = |bytes: usize| -> StoreResult<()> {
            if let Some(held) = held.as_mut() {
                // Bytes of memory about to exist: fits in u64.
                held.grow(bytes as u64)?;
            }
            Ok(())
        };
        let before = old.map(|v| tuples_within(v, &mut charge)).transpose()?;
        let after = new.map(|v| tuples_within(v, &mut charge)).transpose()?;
        let before = before.as_deref().unwrap_or_default();
        let after = after.as_deref().unwrap_or_default();
        let effects = effects_of(index.generation, owner, before, after, &mut charge)?;
        if index.unique {
            advance_ownership(txn, index, owner, before, after)?;
        }
        let puts = effects.iter().filter(|e| e.value.is_some()).count();
        match index.maintenance.profile {
            IndexProfile::Resolved => {
                for effect in &effects {
                    match &effect.value {
                        Some(value) => txn.put(Partition::Idx, &effect.key, value)?,
                        None => txn.delete(Partition::Idx, &effect.key)?,
                    }
                }
            }
            IndexProfile::Derived => txn.stage_derived(
                &index.binding(field_of),
                owner,
                old.map(<[Value]>::to_vec),
                new.map(<[Value]>::to_vec),
                &effects,
            )?,
        }
        Ok(puts)
    }

    fn unique_conflict(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        values: &[Value],
        node_id: NodeId,
    ) -> StoreResult<Option<NodeId>> {
        // The tuples and each list of holders are charged for as long as
        // they live: released when this check returns.
        let budget = WriteBudget::of(txn);
        let mut held = budget.get().empty_charge();
        for tuple in charged_tuples(values, &mut held)? {
            let mut found = held.empty_like();
            if let Some(holder) = self
                .holders(txn, index, &tuple, &mut found)?
                .into_iter()
                .find(|holder| *holder != node_id)
            {
                return Ok(Some(holder));
            }
        }
        Ok(None)
    }

    fn committed_conflict(
        &self,
        index: &IndexDefinition,
        values: &[Value],
        node_id: NodeId,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<Option<NodeId>> {
        let mut held = budget.empty_charge();
        for tuple in charged_tuples(values, &mut held)? {
            let prefix = entry_value_prefix(index.generation, &tuple);
            for guard in self.engine.prefix_scan(Partition::Idx, &prefix)? {
                let (key, _) = guard.into_inner()?;
                if let Some((holder, _)) = decode_entry(index.generation, &key)
                    && holder != node_id.as_raw()
                {
                    return Ok(Some(NodeId::from_raw(holder)));
                }
            }
        }
        Ok(None)
    }

    fn scan_exact(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        values: &[Value],
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<Option<Vec<NodeId>>> {
        let Ok(tuple) = encode_tuple(values) else {
            return Ok(None);
        };
        let mut kept = budget.empty_charge();
        let prefix = entry_value_prefix(index.generation, &tuple);
        let mut out: Vec<NodeId> = Vec::new();
        txn.prefix_for_each(Partition::Idx, &prefix, budget, |key, _| {
            let Some((id, _)) = decode_entry(index.generation, key) else {
                return Ok(());
            };
            let id = NodeId::from_raw(id);
            // A temporal node's versions holding the value are one node.
            // Entries of one value come in key order, which orders them by
            // node, so its versions are adjacent.
            if out.last() == Some(&id) {
                return Ok(());
            }
            push_charged(&mut out, id, &mut kept)?;
            Ok::<(), StoreError>(())
        })?;
        kept.keep_until_query_ends();
        Ok(Some(out))
    }

    fn scan_exact_each(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        keys: &[&Value],
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<Vec<Option<Vec<NodeId>>>> {
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            out.push(self.scan_exact(txn, index, core::slice::from_ref(*key), budget)?);
        }
        Ok(out)
    }

    fn scan_entries_in(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        from: &Value,
        to: &Value,
        after: Option<&[u8]>,
        limit: usize,
    ) -> StoreResult<Option<EntryPage>> {
        let prefix = entries_prefix(index.generation);
        // An element is self-delimiting and sorts in value order, so every
        // entry holding a value in [from, to) lies between the generation
        // prefix followed by each bound.
        let mut start = prefix.to_vec();
        let mut end = prefix.to_vec();
        if encode_element(from, &mut start).is_err() || encode_element(to, &mut end).is_err() {
            return Ok(None);
        }
        let page = txn.range_scan_paged(&[Partition::Idx], &start, &end, after, limit)?;
        let mut entries = Vec::with_capacity(page.rows.len());
        for (key, _) in &page.rows {
            if let Some((id, valid_from)) = decode_entry(index.generation, key) {
                entries.push((NodeId::from_raw(id), valid_from));
            }
        }
        Ok(Some(EntryPage {
            entries,
            resume: page.last_key,
            exhausted: page.exhausted,
        }))
    }

    fn scan_entry_ids(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
    ) -> StoreResult<Vec<NodeId>> {
        let entries = txn.prefix_scan(Partition::Idx, &entries_prefix(index.generation))?;
        let mut out = Vec::with_capacity(entries.len());
        for (key, _) in entries {
            if let Some((id, _)) = decode_entry(index.generation, &key) {
                out.push(NodeId::from_raw(id));
            }
        }
        Ok(out)
    }

    fn clear_txn(&self, txn: &mut Transaction, generation: GenerationId) -> StoreResult<()> {
        for (start, end) in generation_ranges(generation) {
            txn.remove_range(Partition::Idx, &start, &end)?;
        }
        Ok(())
    }

    fn move_scope_page_txn(
        &self,
        txn: &mut Transaction,
        part: GenerationId,
        base: GenerationId,
        limit: usize,
    ) -> StoreResult<Option<usize>> {
        use coordinode_core::index::encoding::GENERATION_PREFIX_LEN;
        // Streamed from the step's view straight into its writes: the step
        // keeps no page of its own, only the one key it rewrites. The view
        // holds none of the step's own writes, which come after the read.
        let at = txn.snapshot().unwrap_or_else(|| self.engine.snapshot());
        let base = base.as_raw().to_be_bytes();
        let mut target: Vec<u8> = Vec::new();
        let mut moved = 0usize;
        // The entries are read without tracking, as the commit conflicts on
        // the keys it writes: every writer changing an entry of the label
        // after the change clears it from every scope, writing the source key
        // too, so a move read before that write is refused at whichever
        // commit comes second. The caller binds the definition version, which
        // every step of the change and every later one moves.
        for (prefix, _) in generation_ranges(part) {
            for guard in self
                .engine
                .snapshot_prefix_iter(&at, Partition::Idx, &prefix)?
            {
                // One entry past the limit tells the scope holds more.
                if moved == limit {
                    return Ok(None);
                }
                let (key, value) = guard.into_inner()?;
                txn.delete(Partition::Idx, &key)?;
                // The rewritten key's buffer grows only to the longest key,
                // each growth charged before it happens.
                fit_buffer(&mut target, key.len(), |more| txn.charge_scratch(more))?;
                target.extend_from_slice(&key);
                // The shape tag, then the generation: the rest names the same
                // entry.
                target[1..GENERATION_PREFIX_LEN].copy_from_slice(&base);
                txn.put(Partition::Idx, &target, &value)?;
                moved += 1;
            }
        }
        Ok(Some(moved))
    }

    fn apply_unreplicated(&self, mutations: &[Mutation]) -> StoreResult<()> {
        // One batch, as a proposal applies: commands decided, DERIVED work
        // derived, all effects visible together.
        Ok(self.engine.apply_proposal_at(mutations, 0)?)
    }

    fn load_definition(&self, id: IndexId) -> StoreResult<Option<IndexDefinition>> {
        self.engine
            .get(Partition::Schema, &IndexDefinition::schema_key_of(id))?
            .map(|bytes| decode("index definition", &bytes))
            .transpose()
    }
    fn definition_in(
        &self,
        txn: &mut Transaction,
        id: IndexId,
    ) -> StoreResult<Option<IndexDefinition>> {
        txn.get(Partition::Schema, &IndexDefinition::schema_key_of(id))?
            .map(|bytes| decode("index definition", &bytes))
            .transpose()
    }

    fn eligible_scopes_in(
        &self,
        txn: &mut Transaction,
        id: IndexId,
        label: coordinode_core::schema::label_id::LabelId,
        interpretation: crate::index_def::Interpretation,
    ) -> StoreResult<Option<(GenerationId, smallvec::SmallVec<[GenerationId; 2]>)>> {
        // Read where the stored definition is held: no copy of it is made.
        txn.read_with(
            Partition::Schema,
            &IndexDefinition::schema_key_of(id),
            |bytes| {
                bytes
                    .map(|bytes| {
                        IndexDefinition::eligible_scopes_from_msgpack(bytes, label, interpretation)
                            .map_err(|e| StoreError::Decode {
                                kind: "index definition",
                                message: e.to_string(),
                            })
                    })
                    .transpose()
            },
        )?
    }

    fn resolve_name(&self, name: &str) -> StoreResult<Option<IndexId>> {
        self.engine
            .get(Partition::Schema, &IndexDefinition::name_key_of(name))?
            .map(|bytes| decode_index_id(&bytes))
            .transpose()
    }

    fn list_definitions(&self) -> StoreResult<Vec<IndexDefinition>> {
        decode_definitions(
            self.engine
                .prefix_scan(Partition::Schema, IndexDefinition::SCHEMA_PREFIX)?,
        )
    }

    fn publish_definition_txn(
        &self,
        txn: &mut Transaction,
        descriptor: IndexDescriptor,
    ) -> StoreResult<IndexDefinition> {
        if let Some(name) = &descriptor.name {
            validate_name_len(name.len())?;
            let key = IndexDefinition::name_key_of(name);
            if txn.get(Partition::Schema, &key)?.is_some() {
                return Err(StoreError::IndexNameTaken(name.clone()));
            }
            // Bound only while it is free when the statement commits: two
            // publications of one name cannot both commit.
            txn.expect_condition(Partition::Schema, &key, None)?;
        }
        let mut allocator = self.allocator_txn(txn)?;
        let id = allocator.allocate_index()?;
        let generation = allocator.allocate_generation()?;
        self.put_allocator_txn(txn, &allocator)?;
        let def = descriptor.bind(id, generation);
        if let Some(name) = &def.name {
            txn.put(
                Partition::Schema,
                &IndexDefinition::name_key_of(name),
                &id.as_raw().to_be_bytes(),
            )?;
        }
        self.put_definition_txn(txn, &def)?;
        Ok(def)
    }

    fn label_lookup(&self) -> StoreResult<Option<IndexDefinition>> {
        let Some(bytes) = self.engine.get(Partition::Schema, LABEL_LOOKUP_KEY)? else {
            return Ok(None);
        };
        self.load_definition(decode_index_id(&bytes)?)
    }

    fn publish_label_lookup_txn(
        &self,
        txn: &mut Transaction,
        descriptor: IndexDescriptor,
    ) -> StoreResult<Option<IndexDefinition>> {
        if txn.get(Partition::Schema, LABEL_LOOKUP_KEY)?.is_some() {
            return Ok(None);
        }
        txn.expect_condition(Partition::Schema, LABEL_LOOKUP_KEY, None)?;
        let def = self.publish_definition_txn(txn, descriptor)?;
        txn.put(
            Partition::Schema,
            LABEL_LOOKUP_KEY,
            &def.id.as_raw().to_be_bytes(),
        )?;
        Ok(Some(def))
    }

    fn stage_label_postings_txn(
        &self,
        txn: &mut Transaction,
        def: &IndexDefinition,
        shard: u16,
        node: NodeId,
        before: LabelMembership<'_>,
        after: LabelMembership<'_>,
    ) -> StoreResult<()> {
        use coordinode_core::index::encoding::encode_label_posting;
        let mut stage = |label: LabelId| -> StoreResult<()> {
            let was = before.placement(def, label);
            let now = after.placement(def, label);
            if was == now {
                return Ok(());
            }
            pending_shift(txn, def, (shard, node, label), now)?;
            // The posting may sit in any scope of the label: a change being
            // certified or folded moves postings between them.
            for scope in def.scopes_of(label).into_iter().filter(|s| Some(*s) != now) {
                txn.delete(
                    Partition::Idx,
                    &encode_label_posting(scope, shard, label, node.as_raw()),
                )?;
            }
            if let Some(scope) = now {
                txn.put(
                    Partition::Idx,
                    &encode_label_posting(scope, shard, label, node.as_raw()),
                    &[],
                )?;
            }
            Ok(())
        };
        for label in before.labels() {
            stage(label)?;
        }
        for label in after
            .labels()
            .filter(|l| !before.in_force.contains(l) && !before.candidate.contains(l))
        {
            stage(label)?;
        }
        Ok(())
    }

    fn stage_label_presence_txn(
        &self,
        txn: &mut Transaction,
        def: &IndexDefinition,
        shard: u16,
        node: NodeId,
        held: LabelMembership<'_>,
    ) -> StoreResult<()> {
        use coordinode_core::index::encoding::encode_label_posting;
        'labels: for label in held.labels() {
            let Some(scope) = held.placement(def, label) else {
                continue;
            };
            // A posting already in any scope of the label stands: one not
            // moved yet is moved by the certification that owns its part,
            // and a second copy would count the node twice.
            for existing in def.scopes_of(label) {
                let key = encode_label_posting(existing, shard, label, node.as_raw());
                if txn.get(Partition::Idx, &key)?.is_some() {
                    continue 'labels;
                }
            }
            pending_shift(txn, def, (shard, node, label), Some(scope))?;
            txn.put(
                Partition::Idx,
                &encode_label_posting(scope, shard, label, node.as_raw()),
                &[],
            )?;
        }
        Ok(())
    }

    fn label_members<E>(
        &self,
        txn: &Transaction,
        LabelScope {
            lookup: def,
            shard,
            label,
            interpretation,
        }: LabelScope<'_>,
        after: Option<NodeId>,
        budget: &coordinode_core::budget::QueryBudget,
        mut visit: impl FnMut(NodeId) -> Result<core::ops::ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>,
    {
        let scopes = def.eligible_scopes(label, interpretation);
        if let [generation] = scopes.as_slice() {
            return read_label_range(txn, *generation, shard, label, after, budget, |node| {
                visit(node)
            });
        }
        // Several disjoint scopes: their postings are merged in NodeId order
        // a page at a time. Each round emits what lies at or below the
        // lowest last node of the scopes that may hold more, the frontier no
        // unread posting can precede, and resumes every scope after it.
        let mut cursor = after;
        let mut done = vec![false; scopes.len()];
        let mut pages: Vec<Vec<NodeId>> = vec![Vec::new(); scopes.len()];
        loop {
            let mut frontier: Option<NodeId> = None;
            for (at, &generation) in scopes.iter().enumerate() {
                pages[at].clear();
                if done[at] {
                    continue;
                }
                #[cfg(any(test, feature = "test-hooks"))]
                if at == 1 {
                    between_label_scopes();
                }
                let full = read_label_page::<E>(
                    txn,
                    generation,
                    (shard, label),
                    cursor,
                    budget,
                    &mut pages[at],
                )?;
                if let Some(last) = full {
                    frontier = Some(frontier.map_or(last, |f| f.min(last)));
                }
            }
            // A scope read to its end is done once nothing of it lies past
            // the frontier; what does is read again from the frontier.
            for (at, page) in pages.iter().enumerate() {
                if !done[at]
                    && page.len() < MERGE_PAGE
                    && frontier.is_none_or(|f| page.last().is_none_or(|last| *last <= f))
                {
                    done[at] = true;
                }
            }
            let mut merged: Vec<NodeId> = pages
                .iter()
                .flatten()
                .copied()
                .filter(|node| frontier.is_none_or(|f| *node <= f))
                .collect();
            merged.sort_unstable();
            merged.dedup();
            for node in merged {
                if visit(node)?.is_break() {
                    return Ok(());
                }
            }
            match frontier {
                Some(frontier) => cursor = Some(frontier),
                None => return Ok(()),
            }
        }
    }

    fn allocate_generation_txn(&self, txn: &mut Transaction) -> StoreResult<GenerationId> {
        let mut allocator = self.allocator_txn(txn)?;
        let generation = allocator.allocate_generation()?;
        self.put_allocator_txn(txn, &allocator)?;
        Ok(generation)
    }

    fn put_definition_txn(&self, txn: &mut Transaction, def: &IndexDefinition) -> StoreResult<()> {
        let failed = |e| unencodable("index definition", &e);
        let mut told = coordinode_core::graph::doc_delta::EncodedLen(0);
        rmp_serde::encode::write(&mut told, def).map_err(failed)?;
        // Encoded once, into the buffer the transaction keeps, after it is
        // paid for.
        txn.put_encoded(Partition::Schema, &def.schema_key(), told.0, |len| {
            let mut value = Vec::with_capacity(len);
            rmp_serde::encode::write(&mut value, def).map_err(failed)?;
            Ok(value)
        })
    }

    fn delete_definition_txn(
        &self,
        txn: &mut Transaction,
        def: &IndexDefinition,
    ) -> StoreResult<()> {
        txn.delete(Partition::Schema, &def.schema_key())?;
        txn.note_definition_removal();
        // The values' ownership revisions go with the index: an identity is
        // never handed out again, so no later index meets them.
        if def.unique {
            use coordinode_core::index::encoding::{prefix_end, unique_claims_prefix};
            let prefix = unique_claims_prefix(def.id.as_raw());
            txn.remove_range(Partition::Idx, &prefix, &prefix_end(&prefix))?;
        }
        // So does the dimension it took. Removed as a range: a first vector
        // binding it beside this commit rests on the definition deleted here,
        // so whichever is admitted first, none outlives the index.
        if takes_first_dimension(def) {
            use coordinode_core::index::encoding::prefix_end;
            let key = encode_vector_dimension_key(def.id.as_raw());
            txn.remove_range(Partition::Idx, &key, &prefix_end(&key))?;
        }
        if let Some(name) = &def.name {
            let key = IndexDefinition::name_key_of(name);
            // The binding goes only while it is this index's: a name it no
            // longer holds belongs to another index. A binding this
            // transaction wrote is judged as it wrote it.
            if txn.buffered(Partition::Schema, &key).is_some() {
                match txn.get(Partition::Schema, &key)? {
                    Some(bytes) if decode_index_id(&bytes)? == def.id => {
                        txn.delete(Partition::Schema, &key)?;
                    }
                    _ => {}
                }
            } else if let Some((bytes, version)) =
                self.engine.get_conditioned(Partition::Schema, &key)?
                && decode_index_id(&bytes)? == def.id
            {
                // The binding as it stands, which may be newer than this
                // transaction's view (a move of a build reading below a
                // commit in flight): removed with the definition, and only
                // while it is still that write. The condition comes first:
                // a transaction straight on the engine decides it when it is
                // stated and applies the removal as it is staged.
                txn.accept_condition_written_at(Partition::Schema, &key, version)?;
                txn.delete(Partition::Schema, &key)?;
            }
        }
        Ok(())
    }

    fn index_policy(&self) -> StoreResult<(NamespaceIndexPolicy, Option<u64>)> {
        // The value and the version of one write, read together, so a
        // change conditioned on the version builds on this value.
        match self
            .engine
            .get_conditioned(Partition::Schema, NamespaceIndexPolicy::KEY)?
        {
            Some((bytes, version)) => Ok((decode("index policy", &bytes)?, Some(version))),
            None => Ok((NamespaceIndexPolicy::default(), None)),
        }
    }

    fn put_index_policy_txn(
        &self,
        txn: &mut Transaction,
        policy: &NamespaceIndexPolicy,
        version: Option<u64>,
    ) -> StoreResult<()> {
        let value = encode("index policy", policy)?;
        txn.expect_condition(Partition::Schema, NamespaceIndexPolicy::KEY, version)?;
        txn.put(Partition::Schema, NamespaceIndexPolicy::KEY, &value)?;
        Ok(())
    }

    fn definition_version(&self, id: IndexId) -> StoreResult<Option<u64>> {
        Ok(self
            .engine
            .record_condition(Partition::Schema, &IndexDefinition::schema_key_of(id))?)
    }

    fn definition_version_as(&self, def: &IndexDefinition) -> StoreResult<Option<u64>> {
        let Some((bytes, version)) = self
            .engine
            .get_conditioned(Partition::Schema, &IndexDefinition::schema_key_of(def.id))?
        else {
            return Ok(None);
        };
        let stored: IndexDefinition = decode("index definition", &bytes)?;
        Ok((stored == *def).then_some(version))
    }

    fn definition_versioned(&self, id: IndexId) -> StoreResult<Option<(IndexDefinition, u64)>> {
        self.engine
            .get_conditioned(Partition::Schema, &IndexDefinition::schema_key_of(id))?
            .map(|(bytes, version)| Ok((decode("index definition", &bytes)?, version)))
            .transpose()
    }

    fn expect_definition_txn(
        &self,
        txn: &mut Transaction,
        id: IndexId,
        version: Option<u64>,
    ) -> StoreResult<()> {
        Ok(txn.expect_condition(
            Partition::Schema,
            &IndexDefinition::schema_key_of(id),
            version,
        )?)
    }

    fn name_version(&self, name: &str) -> StoreResult<Option<u64>> {
        Ok(self
            .engine
            .record_condition(Partition::Schema, &IndexDefinition::name_key_of(name))?)
    }

    fn expect_name_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        version: Option<u64>,
    ) -> StoreResult<()> {
        Ok(txn.expect_condition(
            Partition::Schema,
            &IndexDefinition::name_key_of(name),
            version,
        )?)
    }

    fn load_build(&self, generation: GenerationId) -> StoreResult<Option<(IndexBuildRecord, u64)>> {
        self.engine
            .get_conditioned(Partition::Schema, &IndexBuildRecord::key_of(generation))?
            .map(|(bytes, version)| Ok((decode("index build record", &bytes)?, version)))
            .transpose()
    }

    fn list_builds(&self) -> StoreResult<Vec<IndexBuildRecord>> {
        let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
        let mut out = Vec::new();
        self.visit_builds(&budget.empty_charge(), |record| {
            out.push(record);
            Ok::<_, StoreError>(())
        })?;
        Ok(out)
    }

    fn visit_builds<E: From<StoreError>>(
        &self,
        within: &coordinode_core::budget::MemoryCharge<'_>,
        visit: impl FnMut(IndexBuildRecord) -> Result<(), E>,
    ) -> Result<(), E> {
        // Its texts are parts of its encoding, so they take no more than it.
        self.visit_catalog(
            "index build record",
            IndexBuildRecord::PREFIX,
            0,
            within,
            visit,
        )
    }

    fn put_build_txn(
        &self,
        txn: &mut Transaction,
        record: &IndexBuildRecord,
        version: Option<u64>,
    ) -> StoreResult<()> {
        let key = IndexBuildRecord::key_of(record.generation);
        txn.expect_condition(Partition::Schema, &key, version)?;
        txn.put(
            Partition::Schema,
            &key,
            &encode("index build record", record)?,
        )?;
        Ok(())
    }

    fn move_build_txn(
        &self,
        txn: &mut Transaction,
        record: &IndexBuildRecord,
        version: u64,
    ) -> StoreResult<()> {
        let key = IndexBuildRecord::key_of(record.generation);
        txn.accept_condition_written_at(Partition::Schema, &key, version)?;
        txn.put(
            Partition::Schema,
            &key,
            &encode("index build record", record)?,
        )?;
        Ok(())
    }

    fn build_on_definition_txn(
        &self,
        txn: &mut Transaction,
        id: IndexId,
        version: u64,
    ) -> StoreResult<()> {
        Ok(txn.accept_condition_written_at(
            Partition::Schema,
            &IndexDefinition::schema_key_of(id),
            version,
        )?)
    }

    fn load_certification(
        &self,
        generation: GenerationId,
    ) -> StoreResult<Option<(LabelCertificationRecord, u64)>> {
        self.engine
            .get_conditioned(
                Partition::Schema,
                &LabelCertificationRecord::key_of(generation),
            )?
            .map(|(bytes, version)| Ok((decode("certification record", &bytes)?, version)))
            .transpose()
    }

    fn list_certifications(&self) -> StoreResult<Vec<LabelCertificationRecord>> {
        let mut out = Vec::new();
        for guard in self
            .engine
            .prefix_scan(Partition::Schema, LabelCertificationRecord::PREFIX)?
        {
            let (key, value) = guard.into_inner()?;
            out.push(decode_catalog("certification record", &key, &value)?);
        }
        Ok(out)
    }

    fn put_certification_txn(
        &self,
        txn: &mut Transaction,
        record: &LabelCertificationRecord,
        version: Option<u64>,
    ) -> StoreResult<()> {
        let key = LabelCertificationRecord::key_of(record.generation);
        txn.expect_condition(Partition::Schema, &key, version)?;
        txn.put(
            Partition::Schema,
            &key,
            &encode("certification record", record)?,
        )?;
        Ok(())
    }

    fn put_repair_txn(
        &self,
        txn: &mut Transaction,
        repair: &DuplicateRepairRecord,
    ) -> StoreResult<()> {
        txn.put(
            Partition::Schema,
            &repair.key(),
            &encode("index build repair", repair)?,
        )?;
        Ok(())
    }

    fn list_repairs(&self, generation: GenerationId) -> StoreResult<Vec<DuplicateRepairRecord>> {
        decode_repairs(self.engine.prefix_scan(
            Partition::Schema,
            &DuplicateRepairRecord::prefix_of(generation),
        )?)
    }

    fn delete_finished_builds_txn(&self, txn: &mut Transaction, index: IndexId) -> StoreResult<()> {
        for record in self.list_builds()? {
            if record.index == index && record.state.is_terminal() {
                txn.delete(
                    Partition::Schema,
                    &IndexBuildRecord::key_of(record.generation),
                )?;
                self.delete_repairs_txn(txn, record.generation)?;
            }
        }
        Ok(())
    }

    fn delete_builds_txn(&self, txn: &mut Transaction, index: IndexId) -> StoreResult<()> {
        use coordinode_core::index::encoding::prefix_end;
        for record in self.list_builds()? {
            if record.index == index {
                let key = IndexBuildRecord::key_of(record.generation);
                txn.remove_range(Partition::Schema, &key, &prefix_end(&key))?;
                self.delete_repairs_txn(txn, record.generation)?;
            }
        }
        Ok(())
    }

    fn delete_build_txn(
        &self,
        txn: &mut Transaction,
        generation: GenerationId,
        version: u64,
    ) -> StoreResult<()> {
        let key = IndexBuildRecord::key_of(generation);
        txn.expect_condition(Partition::Schema, &key, Some(version))?;
        txn.delete(Partition::Schema, &key)?;
        self.delete_repairs_txn(txn, generation)
    }

    fn load_integrity(
        &self,
        generation: GenerationId,
    ) -> StoreResult<Option<(IndexIntegrityRecord, u64)>> {
        self.engine
            .get_conditioned(Partition::Schema, &IndexIntegrityRecord::key_of(generation))?
            .map(|(bytes, version)| Ok((decode("index integrity record", &bytes)?, version)))
            .transpose()
    }

    fn list_integrity(&self) -> StoreResult<Vec<IndexIntegrityRecord>> {
        let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
        let mut out = Vec::new();
        self.visit_integrity(&budget.empty_charge(), |record| {
            out.push(record);
            Ok::<_, StoreError>(())
        })?;
        Ok(out)
    }

    fn visit_integrity<E: From<StoreError>>(
        &self,
        within: &coordinode_core::budget::MemoryCharge<'_>,
        visit: impl FnMut(IndexIntegrityRecord) -> Result<(), E>,
    ) -> Result<(), E> {
        self.visit_catalog(
            "index integrity record",
            IndexIntegrityRecord::PREFIX,
            EVIDENCE_LIST_BYTES,
            within,
            visit,
        )
    }

    fn integrity_states(&self) -> StoreResult<Vec<crate::index_def::IntegrityState>> {
        let mut out = Vec::new();
        for guard in self
            .engine
            .prefix_scan(Partition::Schema, IndexIntegrityRecord::PREFIX)?
        {
            let (key, value) = guard.into_inner()?;
            out.push(
                IndexIntegrityRecord::state_from_msgpack(&value).map_err(|e| {
                    StoreError::Storage(StorageError::UnreadableCatalog {
                        kind: "index integrity record",
                        key: coordinode_storage::error::printable_key(&key),
                        detail: e.to_string(),
                    })
                })?,
            );
        }
        Ok(out)
    }

    fn put_integrity_txn(
        &self,
        txn: &mut Transaction,
        record: &IndexIntegrityRecord,
        version: Option<u64>,
    ) -> StoreResult<()> {
        let key = IndexIntegrityRecord::key_of(record.generation);
        txn.expect_condition(Partition::Schema, &key, version)?;
        txn.put(
            Partition::Schema,
            &key,
            &encode("index integrity record", record)?,
        )?;
        Ok(())
    }

    fn expect_integrity_txn(
        &self,
        txn: &mut Transaction,
        generation: GenerationId,
        version: u64,
    ) -> StoreResult<()> {
        txn.expect_condition(
            Partition::Schema,
            &IndexIntegrityRecord::key_of(generation),
            Some(version),
        )?;
        Ok(())
    }

    fn delete_integrity_txn(&self, txn: &mut Transaction, index: IndexId) -> StoreResult<()> {
        for record in self.list_integrity()? {
            if record.index == index {
                txn.delete(
                    Partition::Schema,
                    &IndexIntegrityRecord::key_of(record.generation),
                )?;
            }
        }
        Ok(())
    }

    fn local_copy(&self, generation: GenerationId) -> Option<LocalCopy> {
        self.engine
            .installation_of(generation)
            .map(|installation| LocalCopy {
                generation,
                installation,
            })
    }

    fn bind_local_copy(&self, generation: GenerationId) -> StoreResult<LocalCopy> {
        Ok(LocalCopy {
            generation,
            installation: self.engine.bind_installation(generation)?,
        })
    }

    fn list_unfit_here(&self) -> StoreResult<Vec<LocalCopy>> {
        let mut out = Vec::new();
        for guard in self
            .engine
            .prefix_scan(Partition::Schema, UNFIT_HERE_PREFIX)?
        {
            let (key, value) = guard.into_inner()?;
            let generation = key
                .get(UNFIT_HERE_PREFIX.len()..)
                .and_then(|tail| <[u8; 8]>::try_from(tail).ok());
            let installation = <[u8; 8]>::try_from(&value[..]).ok();
            let (Some(generation), Some(installation)) = (generation, installation) else {
                return Err(StoreError::Decode {
                    kind: "unfit-here mark",
                    message: format!("malformed mark {key:?} = {value:?}"),
                });
            };
            out.push(LocalCopy {
                generation: GenerationId::from_raw(u64::from_be_bytes(generation)),
                installation: u64::from_be_bytes(installation),
            });
        }
        Ok(out)
    }

    fn mark_unfit_here(&self, copy: LocalCopy) -> StoreResult<()> {
        // Durable before the call returns, every time: a finding is rare, and
        // a copy whose mark a crash took and that no armed guard covers
        // would be trusted again on reopen.
        self.engine.commit_local(
            vec![LocalWrite::Put {
                partition: Partition::Schema,
                key: unfit_here_key(copy.generation),
                value: copy.installation.to_be_bytes().to_vec(),
            }],
            LocalSync::BeforeUse,
        )?;
        Ok(())
    }

    fn clear_unfit_here(&self, generations: &[GenerationId]) -> StoreResult<()> {
        // Deferred: a clearing a crash takes leaves the copy marked unfit, so
        // it is verified again; nothing comes to be trusted early.
        let writes = generations
            .iter()
            .map(|generation| LocalWrite::Delete {
                partition: Partition::Schema,
                key: unfit_here_key(*generation),
            })
            .collect();
        self.engine.commit_local(writes, LocalSync::Deferred)?;
        Ok(())
    }

    fn list_qualified_here(&self) -> StoreResult<Vec<(GenerationId, CopyQualification)>> {
        let mut out = Vec::new();
        for guard in self
            .engine
            .prefix_scan(Partition::Schema, QUALIFIED_HERE_PREFIX)?
        {
            let (key, value) = guard.into_inner()?;
            let generation = key
                .get(QUALIFIED_HERE_PREFIX.len()..)
                .and_then(|tail| <[u8; 8]>::try_from(tail).ok())
                .ok_or_else(|| StoreError::Decode {
                    kind: "copy qualification",
                    message: format!("malformed key {key:?}"),
                })?;
            out.push((
                GenerationId::from_raw(u64::from_be_bytes(generation)),
                decode("copy qualification", &value)?,
            ));
        }
        Ok(out)
    }

    fn record_verified_here(
        &self,
        generation: GenerationId,
        qualification: CopyQualification,
    ) -> StoreResult<()> {
        // Deferred: a qualification a crash takes leaves the copy unqualified
        // (and any old mark in place), so it is verified again on reopen.
        self.engine.commit_local(
            vec![
                LocalWrite::Delete {
                    partition: Partition::Schema,
                    key: unfit_here_key(generation),
                },
                LocalWrite::Put {
                    partition: Partition::Schema,
                    key: qualified_here_key(generation),
                    value: encode("copy qualification", &qualification)?,
                },
            ],
            LocalSync::Deferred,
        )?;
        Ok(())
    }

    fn record_transfer(
        &self,
        qualified: &[(GenerationId, CopyQualification)],
        unfit: &[LocalCopy],
        room: &RecordRoom,
    ) -> StoreResult<()> {
        let mut writes = Vec::new();
        for (generation, _) in self.list_qualified_here()? {
            if !qualified.iter().any(|(g, _)| *g == generation) {
                writes.push(LocalWrite::Delete {
                    partition: Partition::Schema,
                    key: qualified_here_key(generation),
                });
            }
        }
        for (generation, qualification) in qualified {
            writes.push(LocalWrite::Put {
                partition: Partition::Schema,
                key: qualified_here_key(*generation),
                value: encode("copy qualification", qualification)?,
            });
        }
        for copy in unfit {
            writes.push(LocalWrite::Delete {
                partition: Partition::Schema,
                key: qualified_here_key(copy.generation),
            });
            writes.push(LocalWrite::Put {
                partition: Partition::Schema,
                key: unfit_here_key(copy.generation),
                value: copy.installation.to_be_bytes().to_vec(),
            });
        }
        // One entry, so the record's removal reaches the disk with the rest
        // or not at all. Durable at once: transfers are rare, and the marks
        // it carries over are findings.
        writes.push(LocalWrite::Delete {
            partition: Partition::Schema,
            key: coordinode_storage::engine::index_copies::INDEX_TRANSFER_KEY.to_vec(),
        });
        self.engine
            .commit_local_taking(writes, LocalSync::BeforeUse, room)?;
        Ok(())
    }

    fn list_armed_here(&self) -> StoreResult<Vec<LocalCopy>> {
        let mut out = Vec::new();
        for guard in self
            .engine
            .prefix_scan(Partition::Schema, ARMED_HERE_PREFIX)?
        {
            let (key, _) = guard.into_inner()?;
            let tail = key
                .get(ARMED_HERE_PREFIX.len()..)
                .and_then(|tail| <[u8; 16]>::try_from(tail).ok())
                .ok_or_else(|| StoreError::Decode {
                    kind: "use guard",
                    message: format!("malformed key {key:?}"),
                })?;
            let mut generation = [0u8; 8];
            let mut installation = [0u8; 8];
            generation.copy_from_slice(&tail[..8]);
            installation.copy_from_slice(&tail[8..]);
            out.push(LocalCopy {
                generation: GenerationId::from_raw(u64::from_be_bytes(generation)),
                installation: u64::from_be_bytes(installation),
            });
        }
        Ok(out)
    }

    fn arm_here(&self, copies: &[LocalCopy]) -> StoreResult<()> {
        // Durable before the copies are used: a use whose finding a crash
        // takes must leave an armed guard behind.
        let writes = copies
            .iter()
            .map(|copy| LocalWrite::Put {
                partition: Partition::Schema,
                key: armed_here_key(*copy),
                value: Vec::new(),
            })
            .collect();
        self.engine.commit_local(writes, LocalSync::BeforeUse)?;
        Ok(())
    }

    fn disarm_here(&self, copies: &[LocalCopy]) -> StoreResult<()> {
        // Deferred: a clean shutdown syncs the journal, and a closure a crash
        // takes leaves the guard armed, so the copy is verified again.
        let writes = copies
            .iter()
            .map(|copy| LocalWrite::Delete {
                partition: Partition::Schema,
                key: armed_here_key(*copy),
            })
            .collect();
        self.engine.commit_local(writes, LocalSync::Deferred)?;
        Ok(())
    }

    fn recover_armed_here(&self) -> StoreResult<Vec<LocalCopy>> {
        let armed = self.list_armed_here()?;
        let unfit = self.list_unfit_here()?;
        let installed = |copy: &LocalCopy| self.local_copy(copy.generation) == Some(*copy);
        let stale_marks: Vec<GenerationId> = unfit
            .iter()
            .filter(|copy| !installed(copy))
            .map(|copy| copy.generation)
            .collect();
        if armed.is_empty() && stale_marks.is_empty() {
            return Ok(Vec::new());
        }
        let marked: Vec<LocalCopy> = armed.iter().copied().filter(installed).collect();
        let mut writes = Vec::new();
        for generation in &stale_marks {
            writes.push(LocalWrite::Delete {
                partition: Partition::Schema,
                key: unfit_here_key(*generation),
            });
        }
        for copy in &marked {
            writes.push(LocalWrite::Put {
                partition: Partition::Schema,
                key: unfit_here_key(copy.generation),
                value: copy.installation.to_be_bytes().to_vec(),
            });
        }
        for copy in &armed {
            writes.push(LocalWrite::Delete {
                partition: Partition::Schema,
                key: armed_here_key(*copy),
            });
        }
        // One entry: the guards go only with the marks that replace them.
        // Deferred: an entry a crash takes leaves the guards armed, and the
        // next open recovers them the same way.
        self.engine.commit_local(writes, LocalSync::Deferred)?;
        Ok(marked)
    }

    fn entries_page(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        after: Option<&[u8]>,
        limit: usize,
    ) -> StoreResult<StoredEntryPage> {
        let [(start, end), _] = generation_ranges(index.generation);
        let page = txn.range_scan_paged(&[Partition::Idx], &start, &end, after, limit)?;
        let mut entries = Vec::with_capacity(page.rows.len());
        for (key, _) in &page.rows {
            if let Some((tuple, node_id, valid_from)) = decode_entry_parts(index.generation, key) {
                entries.push(StoredEntry {
                    tuple: tuple.to_vec(),
                    owner: Some(EntryOwner {
                        node_id,
                        valid_from,
                    }),
                });
            }
        }
        Ok(StoredEntryPage {
            entries,
            resume: page.last_key,
            exhausted: page.exhausted,
        })
    }

    fn holders(
        &self,
        txn: &Transaction,
        index: &IndexDefinition,
        tuple: &[u8],
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Vec<NodeId>> {
        let prefix = entry_value_prefix(index.generation, tuple);
        // The scan's own buffers are charged to this budget for the scan
        // alone; the list it returns, to `held`.
        let budget = WriteBudget::of(txn);
        let mut out: Vec<NodeId> = Vec::new();
        txn.prefix_for_each(
            Partition::Idx,
            &prefix,
            budget.get(),
            |key, _| -> StoreResult<()> {
                // A node's versions sort together, so one node is one run.
                if let Some((id, _)) = decode_entry(index.generation, key)
                    && out.last().map(|n| n.as_raw()) != Some(id)
                {
                    push_charged(&mut out, NodeId::from_raw(id), held)?;
                }
                Ok(())
            },
        )?;
        Ok(out)
    }

    fn has_entry(
        &self,
        txn: &Transaction,
        index: &IndexDefinition,
        tuple: &[u8],
        owner: EntryOwner,
    ) -> StoreResult<bool> {
        let key = entry(index.generation, tuple, owner).0;
        Ok(txn.read_untracked(Partition::Idx, &key)?.is_some())
    }

    fn latest_entry(
        &self,
        index: &IndexDefinition,
        tuple: &[u8],
        owner: EntryOwner,
    ) -> StoreResult<Option<LatestEntry>> {
        let key = entry(index.generation, tuple, owner).0;
        Ok(self
            .engine
            .record_condition(Partition::Idx, &key)?
            .map(|version| LatestEntry { version }))
    }

    fn repair_entry_txn(
        &self,
        txn: &mut Transaction,
        index: &IndexDefinition,
        tuple: &[u8],
        owner: EntryOwner,
        present: bool,
        version: Option<u64>,
    ) -> StoreResult<()> {
        // An entry too long to store was never stored, and cannot be given
        // back: the record holding its value cannot be indexed. Measured
        // before the key is built.
        let len = coordinode_core::index::encoding::entry_key_len(
            tuple.len(),
            owner.valid_from.is_some(),
        );
        if len > MAX_INDEX_KEY_LEN {
            return Err(KeyTooLong { len }.into());
        }
        let (key, value) = entry(index.generation, tuple, owner);
        // The condition before the write it guards: a direct-mode engine
        // decides a condition when it is stated.
        txn.expect_condition(Partition::Idx, &key, version)?;
        if present {
            txn.put(Partition::Idx, &key, &value)?;
        } else {
            txn.delete(Partition::Idx, &key)?;
        }
        // An entry a repair gives back or takes out changes who holds the
        // value, as a writer's would: it meets a writer taking the value at
        // the value's ownership revision.
        if index.unique {
            advance_revision(txn, index, tuple)?;
        }
        Ok(())
    }
}

impl LocalIndexStore<'_> {
    /// Every entry `index`'s generation stores at `snapshot`, in key order,
    /// as its encoded key and value: shared slices of what the scan read.
    /// This member's own copy is read, wherever it is installed.
    ///
    /// # Errors
    ///
    /// The snapshot is no longer retained or the scan could not start; each
    /// item carries a read failure.
    pub fn stored_entries_at(
        &self,
        snapshot: u64,
        index: &IndexDefinition,
    ) -> StoreResult<
        impl Iterator<
            Item = StoreResult<(
                impl core::ops::Deref<Target = [u8]> + use<>,
                impl core::ops::Deref<Target = [u8]> + use<>,
            )>,
        > + use<>,
    > {
        let [(prefix, _), _] = generation_ranges(index.generation);
        let entries = self
            .engine
            .snapshot_prefix_iter(&snapshot, Partition::Idx, &prefix)?;
        Ok(entries.map(|guard| guard.into_inner().map_err(StoreError::from)))
    }

    /// Stage the removal of the repair records of the build of `generation`,
    /// which go with its build record. The data changes they record stay.
    fn delete_repairs_txn(
        &self,
        txn: &mut Transaction,
        generation: GenerationId,
    ) -> StoreResult<()> {
        for guard in self.engine.prefix_scan(
            Partition::Schema,
            &DuplicateRepairRecord::prefix_of(generation),
        )? {
            let (key, _) = guard.into_inner()?;
            txn.delete(Partition::Schema, &key)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;
