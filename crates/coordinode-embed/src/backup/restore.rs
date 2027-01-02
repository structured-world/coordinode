//! Restore graph data from backup files into CoordiNode storage.
//!
//! Every format keeps the node identifiers of its input. A restore reads the
//! input twice: the first pass checks that none of its identifiers is issued
//! in the target and finds the highest one, and only then, with the target's
//! identifier lease raised above them, the second pass writes. A record of the
//! load, kept until it is complete, lets a rerun of the same input finish a
//! load a crash interrupted instead of refusing it as its own collision.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Read};
use std::sync::Arc;

use coordinode_core::budget::QueryBudget;
use coordinode_core::graph::edge::{
    AdjDirection, EdgeProperties, MAX_EDGEPROP_KEY_LEN, PostingList, edgeprop_instance_key_len,
    split_adj_key,
};
use coordinode_core::graph::intern::{FieldInterner, FieldRegistrar};
use coordinode_core::graph::node::{
    NODE_KEY_PREFIX, NODE_LEASE_TOKEN_LEN, NodeId, decode_node_key, decode_temporal_node_key,
    encode_node_key,
};
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::{
    CURRENT_REVISION_KEY_PREFIX, EDGE_TYPE_CURRENT_REVISION_KEY_PREFIX,
    EDGE_TYPE_SCHEMA_KEY_PREFIX, LABEL_CURRENT_REVISION_KEY_PREFIX, LABEL_SCHEMA_KEY_PREFIX,
    LabelSchema, SchemaMode, TEMPORAL_ENGINE_FIELDS, decode_edge_type_record_name,
    encode_edge_type_schema_key, encode_label_schema_key,
};
use coordinode_core::schema::label_id::{IMPLIED_BY_KEY_PREFIX, LabelBinding, LabelId};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_modality::edge::{EdgeStore, LocalEdgeStore};
use coordinode_modality::{LocalSchemaStore, SchemaStore, StoreError, StoreResult};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::metadata::{node_lease_ceiling, node_lease_holder};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;
use coordinode_storage::error::StorageError;
use sha2::{Digest as _, Sha256};

use super::BackupFormat;
use super::definitions::{DumpedDefinitions, DumpedLabels};
use super::export::BackupEntry;
use super::incoming;
use super::text_value;

/// Errors during restore.
#[derive(Debug, thiserror::Error)]
pub enum RestoreError {
    #[error("storage error: {0}")]
    Storage(String),

    #[error("deserialization error: {0}")]
    Deserialization(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid backup format: {0}")]
    InvalidFormat(String),

    #[error("incompatible dump: {0}")]
    IncompatibleVersion(String),

    #[error("schema fingerprint mismatch: {0}")]
    SchemaMismatch(String),

    /// Identifiers of the input the target already issued: writing them would
    /// replace a live node or hand out an identifier twice. A restore goes to
    /// a new instance.
    #[error(
        "{count} node identifier(s) of the input are already issued in the target \
         (first: {first:?}); restore into a new database"
    )]
    IdentifiersIssued { count: u64, first: Vec<u64> },

    /// An earlier restore of a different input did not finish; the target
    /// holds part of it.
    #[error(
        "the target holds an unfinished restore of a different input; rerun that input \
         to finish it, or restore into a new database"
    )]
    UnfinishedLoad,

    /// The target's identifier lease could not be raised above the input's
    /// identifiers.
    #[error("raise the node identifier lease: {0}")]
    Lease(String),

    /// The records are in, but an index over them could not be built, for
    /// instance a unique index the restored data breaks. The load stays
    /// recorded; a rerun of the same input after the cause is removed
    /// finishes it.
    #[error("the restored nodes are in, but their indexes could not be built: {0}")]
    Indexes(String),

    /// The records are in, but a node breaks a constraint of its label, or
    /// a restored constraint's name is held by another label. The load
    /// stays recorded; a rerun of the same input after the cause is removed
    /// finishes it.
    #[error("the restored nodes are in, but they break a constraint: {0}")]
    Constraints(String),

    /// This member takes no writes: a restore runs on the leader of its
    /// group, which the error names when it is known. Nothing was written.
    #[error("not the leader; restore on the leader (node {leader_id:?})")]
    NotLeader { leader_id: Option<u64> },

    /// The load needs more memory at once than the database allows a
    /// statement. Met by the check of the input, it leaves the target as it
    /// was. Met later, by a label whose identity changes with many types
    /// implying it, or by a type that reaches many labels through `IMPLIES`,
    /// it leaves the load recorded and that label or type as it was: a rerun
    /// of the same input under a higher limit finishes it.
    #[error("the restore was stopped: {0}")]
    Budget(#[from] coordinode_core::budget::BudgetStop),

    /// The format has no logical restore through this path.
    #[error("{0:?} is not restored record by record; install it as a snapshot")]
    Unsupported(BackupFormat),
}

impl RestoreError {
    /// The definition of `edge_type` is not the one the input was checked
    /// against. The load stays recorded: its rerun checks the input again.
    pub(crate) fn definition_changed(edge_type: &str) -> Self {
        Self::SchemaMismatch(format!(
            "edge type '{edge_type}': its definition changed after the input was checked \
             against it; restore the same input again"
        ))
    }

    /// The definition the input gives `label` does not agree, for `reason`,
    /// with a definition the target has of a label or type linked to it by
    /// `IMPLIES`.
    pub(crate) fn implication_contradicted(label: &str, reason: &str) -> Self {
        Self::SchemaMismatch(format!(
            "label '{label}': {reason}; restore the same input again, once the target's \
             definition is changed unless the input brings its own"
        ))
    }

    /// The definitions the input brings close a cycle of `IMPLIES` with ones
    /// the target has.
    fn implication_cycle(cycle: &coordinode_core::schema::labels::LabelDeclarationError) -> Self {
        Self::SchemaMismatch(format!(
            "{cycle}; restore the same input again, once the target's definitions on the way \
             are changed"
        ))
    }
}

/// Statistics from a restore operation.
#[derive(Debug, Default, Clone)]
pub struct RestoreStats {
    pub nodes: u64,
    pub edges: u64,
    pub schema_entries: u64,
}

/// The input of a restore, opened once per pass.
pub trait RestoreSource {
    /// A reader positioned at the start of the input.
    ///
    /// # Errors
    ///
    /// The input cannot be opened.
    fn open(&self) -> std::io::Result<Box<dyn BufRead + '_>>;
}

impl RestoreSource for &[u8] {
    fn open(&self) -> std::io::Result<Box<dyn BufRead + '_>> {
        Ok(Box::new(*self))
    }
}

impl RestoreSource for Vec<u8> {
    fn open(&self) -> std::io::Result<Box<dyn BufRead + '_>> {
        Ok(Box::new(self.as_slice()))
    }
}

/// How a restore reads its input.
#[derive(Debug, Clone, Copy)]
pub struct RestoreOptions<'a> {
    /// The shard of the node keys a text format writes (CE: 1).
    pub shard_id: u16,
    /// Keep only nodes carrying one of these labels, and the edges between
    /// them (json, APOC json, Hetionet).
    pub only_labels: Option<&'a HashSet<String>>,
    /// Restore a binary dump whose manifest is missing, newer than this build,
    /// or made against a different schema. Never lets an issued identifier
    /// through.
    pub force: bool,
}

impl Default for RestoreOptions<'_> {
    fn default() -> Self {
        Self {
            shard_id: 1,
            only_labels: None,
            force: false,
        }
    }
}

/// What a restore writes into.
pub(crate) struct RestoreTarget<'a> {
    pub(crate) engine: &'a StorageEngine,
    /// Pays for what the check of a binary dump keeps of its catalog, for the
    /// implications a label takes along to another identity, and for the
    /// search of a batch's types for a cycle of them, with the labels the
    /// batch then depends on until it is committed.
    pub(crate) budget: &'a Arc<QueryBudget>,
    /// The clock the transactions a restore stages its writes in read at.
    pub(crate) oracle: &'a TimestampOracle,
    /// Commit a transaction of staged writes through the database's write
    /// pipeline: on a member of a group the log carries them to every
    /// member, and a member that is not the leader refuses them.
    pub(crate) commit: &'a CommitWrites<'a>,
    pub(crate) fields: &'a dyn FieldRegistrar,
    /// Registers the relationship types of the edges a text format writes.
    pub(crate) names: &'a dyn coordinode_core::schema::names::GraphNameRegistrar,
    /// Take the node identifier sequences `(base, target]` through the log
    /// under the given token, while the granted ceiling is still `base`, so
    /// no allocator of the group issues them. `false` when another grant
    /// moved the ceiling first.
    pub(crate) raise_lease: &'a RaiseLease<'a>,
    /// Build every declared index from the nodes in the store, once the
    /// records are in: the load writes them past index maintenance.
    pub(crate) build_indexes: &'a (dyn Fn() -> Result<(), String> + 'a),
    /// Check the nodes in the store against every constraint and record the
    /// name of each constraint the load brought, once the indexes are built:
    /// the load writes the records and schemas past every check.
    pub(crate) check_constraints: &'a (dyn Fn() -> Result<(), String> + 'a),
}

/// See [`RestoreTarget::raise_lease`].
pub(crate) type RaiseLease<'a> =
    dyn Fn(u64, u64, [u8; NODE_LEASE_TOKEN_LEN]) -> Result<bool, String> + 'a;

/// See [`RestoreTarget::commit`].
pub(crate) type CommitWrites<'a> = dyn Fn(Transaction<'a>) -> Result<(), RestoreError> + 'a;

impl<'a> RestoreTarget<'a> {
    /// A transaction to stage writes in, at the latest state.
    fn begin(&self) -> Transaction<'a> {
        Transaction::begin(self.engine, Some(self.oracle), self.oracle.next())
    }

    /// Stage what `stage` writes in a transaction of its own and commit it.
    fn commit_one(
        &self,
        stage: impl FnOnce(&mut Transaction<'a>) -> Result<(), RestoreError>,
    ) -> Result<(), RestoreError> {
        let mut txn = self.begin();
        stage(&mut txn)?;
        (self.commit)(txn)
    }
}

/// Records a commit of the write pass carries at most: one proposal stays a
/// bounded unit of log, apply and memory, whatever the size of the input.
pub(super) const BATCH_RECORDS: usize = 512;

/// Staged bytes past which a batch commits before it holds
/// [`BATCH_RECORDS`], so a batch of large records stays bounded too.
const BATCH_BYTES: usize = 4 << 20;

/// Records between two measurements of a batch's staged bytes: measuring
/// walks the batch, so it is not done per record.
const BATCH_MEASURE_EVERY: usize = 64;

/// The bytes `txn` has staged: its point writes and adjacency operands.
fn staged_bytes(txn: &Transaction<'_>) -> usize {
    let writes: usize = txn
        .write_buffer()
        .iter()
        .map(|((_, key), value)| key.len() + value.as_ref().map_or(0, Vec::len))
        .sum();
    // A key and the identifier it adds.
    let adjacency: usize = txn
        .merge_adj_ops()
        .iter()
        .map(|(key, _)| key.len() + 8)
        .sum();
    writes + adjacency
}

/// The record of a load in progress: the digest of its input and the
/// highest sequence of hint 0 it holds. Written through the log and outside
/// the node-local `meta:` keys, so every member holds it, a snapshot carries
/// it, and the member that leads after a failover resumes the load.
pub(crate) const LOAD_KEY: &[u8] = b"restore:load";

/// The value of [`LOAD_KEY`] for a load of the input with `digest`.
pub(crate) fn load_record(digest: &[u8; 32], max_sequence: u64) -> [u8; 40] {
    let mut record = [0u8; 40];
    record[..32].copy_from_slice(digest);
    record[32..].copy_from_slice(&max_sequence.to_be_bytes());
    record
}

/// The token a load's lease grant carries: the grant record then tells a
/// rerun whether that load took its sequences, since it writes nothing before.
fn lease_token(digest: &[u8; 32]) -> [u8; NODE_LEASE_TOKEN_LEN] {
    let mut token = [0u8; NODE_LEASE_TOKEN_LEN];
    token.copy_from_slice(&digest[..NODE_LEASE_TOKEN_LEN]);
    token
}

/// Surveys lost to other allocators before a restore gives up: each loss
/// means a lease was granted between the survey and its own grant.
const MAX_SURVEYS: u32 = 8;

/// Whether the load of the input `digest` goes on with the one recorded as
/// `value`: the same input, some of which may be in. Refused when that load
/// is of another input and may have written. One that stopped before taking
/// its sequences wrote nothing and holds nothing.
fn goes_on(engine: &StorageEngine, value: &[u8], digest: &[u8; 32]) -> Result<bool, RestoreError> {
    let (recorded, max_sequence) = value
        .split_first_chunk::<32>()
        .and_then(|(d, rest)| Some((*d, u64::from_be_bytes(rest.try_into().ok()?))))
        .ok_or(RestoreError::UnfinishedLoad)?;
    // A load may have written records once its sequences were taken, or at
    // once when it holds no identifier of hint 0.
    let wrote = max_sequence == 0
        || node_lease_holder(engine, max_sequence).map_err(storage_error)?
            == Some(lease_token(&recorded));
    if wrote && recorded != *digest {
        return Err(RestoreError::UnfinishedLoad);
    }
    Ok(wrote)
}

/// Restore `source` in `format` into `target`.
pub(crate) fn run(
    target: &RestoreTarget<'_>,
    format: BackupFormat,
    source: &dyn RestoreSource,
    options: &RestoreOptions<'_>,
) -> Result<RestoreStats, RestoreError> {
    let engine = target.engine;
    let storage = |e: coordinode_storage::error::StorageError| RestoreError::Storage(e.to_string());
    let record_load = |value: &[u8]| {
        target.commit_one(|txn| txn.put(Partition::Schema, LOAD_KEY, value).map_err(storage))?;
        engine.persist_partition(Partition::Schema).map_err(storage)
    };
    let forget_load = || {
        target.commit_one(|txn| txn.delete(Partition::Schema, LOAD_KEY).map_err(storage))?;
        engine.persist_partition(Partition::Schema).map_err(storage)
    };

    // Whole postings and records say nothing of each other as they are
    // written, so a binary dump is judged before them, and written only under
    // the definitions it was judged by. The commits of a text format judge
    // what it brings.
    let judge = || -> Result<(JudgedBy, Option<String>), RestoreError> {
        if format != BackupFormat::Binary {
            return Ok((JudgedBy::new(), None));
        }
        let defined = LocalSchemaStore::new(engine)
            .list_edge_types()
            .map_err(|e| RestoreError::Storage(e.to_string()))?;
        let broken = incoming::contradiction(engine, source, &defined)?;
        let judged_by = defined
            .into_iter()
            .map(|schema| (schema.name, schema.schema_revision))
            .collect();
        Ok((judged_by, broken))
    };

    let mut surveys = 0;
    let (judged_by, labels) = loop {
        surveys += 1;
        // Pass one: read only, so a refusal leaves the target as it was.
        let ceiling = node_lease_ceiling(engine).map_err(storage)?;
        let mut checked = Survey::new(engine, ceiling)?;
        let mut hasher = Sha256::new();
        read_input(
            format,
            source,
            options,
            &mut Load::survey(target, &mut checked),
            Some(&mut hasher),
        )?;
        let digest: [u8; 32] = hasher.finalize().into();

        let recorded = engine.get(Partition::Schema, LOAD_KEY).map_err(storage)?;
        let resume = match recorded.as_deref() {
            Some(value) => goes_on(engine, value, &digest)?,
            None => false,
        };
        if let Some(manifest) = &checked.manifest {
            // A rerun meets the schema its own interrupted load wrote.
            validate_manifest(engine, manifest, options.force || resume)?;
        }
        if resume {
            // A definition made while it stood interrupted binds what it has
            // yet to write. The load stays recorded: a part of it is in.
            let (judged_by, broken) = judge()?;
            if let Some(why) = broken {
                return Err(RestoreError::SchemaMismatch(why));
            }
            // Its own records are in the store and its sequences are taken.
            break (judged_by, checked.labels);
        }
        // A refusal leaves no record of a load that wrote nothing.
        let refuse = |refusal| {
            if recorded.is_some() {
                forget_load()?;
            }
            Err(refusal)
        };
        // Not asked of a rerun: what it would meet are its own relationships.
        if let Some(why) = checked.contradicted {
            return refuse(RestoreError::SchemaMismatch(why));
        }
        if checked.issued_count > 0 {
            return refuse(RestoreError::IdentifiersIssued {
                count: checked.issued_count,
                first: checked.issued,
            });
        }
        let (judged_by, broken) = judge()?;
        if let Some(why) = broken {
            return refuse(RestoreError::SchemaMismatch(why));
        }
        // Durable before the grant: a crash after it must find the load, or
        // the rerun would take the load's own sequences for issued ones.
        record_load(&load_record(&digest, checked.max_sequence))?;
        if checked.max_sequence == 0
            || (target.raise_lease)(ceiling, checked.max_sequence, lease_token(&digest))
                .map_err(RestoreError::Lease)?
        {
            break (judged_by, checked.labels);
        }
        // A lease was granted since the survey read the ceiling, and it may
        // hold identifiers of the input: check them again against it.
        if surveys >= MAX_SURVEYS {
            return Err(RestoreError::Lease(format!(
                "other allocators took a lease during each of {MAX_SURVEYS} surveys"
            )));
        }
    };

    // Pass two: write.
    let mut write = Load::write(target, judged_by, labels);
    read_input(format, source, options, &mut write, None)?;
    if write.owes_revisions {
        publish_owed_revisions(&mut write, source)?;
    }
    write.flush()?;
    let stats = write.stats;

    // The rows went in past the write executor, so the planner's counters
    // never saw them, and no index did. Both are built while the load is
    // still recorded: a crash before they are whole reruns it, which builds
    // them again.
    target.commit_one(|txn| {
        coordinode_storage::engine::stats::rebuild_node_counters(txn).map_err(storage)
    })?;
    (target.build_indexes)().map_err(RestoreError::Indexes)?;
    (target.check_constraints)().map_err(RestoreError::Constraints)?;
    // Every record durable before the load stops being unfinished.
    engine.persist().map_err(storage)?;
    forget_load()?;
    Ok(stats)
}

/// Read `source` in `format` through `load`, hashing the input into `digest`.
fn read_input(
    format: BackupFormat,
    source: &dyn RestoreSource,
    options: &RestoreOptions<'_>,
    load: &mut Load<'_, '_>,
    digest: Option<&mut Sha256>,
) -> Result<(), RestoreError> {
    let reader = source.open()?;
    let mut reader = HashingReader::new(reader, digest);
    match format {
        BackupFormat::Binary => restore_binary(load, &mut reader, options.force),
        BackupFormat::Json => restore_json(load, options, &mut reader),
        BackupFormat::Cypher => restore_cypher(load, options, &mut reader),
        BackupFormat::ApocJson => restore_apoc_json(load, options, &mut reader),
        BackupFormat::ApocCypher => restore_apoc_cypher(load, options, &mut reader),
        BackupFormat::HetioJson => restore_hetio_json(load, options, &mut reader),
        BackupFormat::RaftSnapshot => Err(RestoreError::Unsupported(format)),
    }
}

/// A reader that hashes every byte it hands out.
struct HashingReader<'h, R> {
    inner: R,
    digest: Option<&'h mut Sha256>,
}

impl<'h, R> HashingReader<'h, R> {
    fn new(inner: R, digest: Option<&'h mut Sha256>) -> Self {
        Self { inner, digest }
    }
}

impl<R: BufRead> Read for HashingReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let available = self.fill_buf()?;
        let n = available.len().min(buf.len());
        buf[..n].copy_from_slice(&available[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl<R: BufRead> BufRead for HashingReader<'_, R> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        self.inner.fill_buf()
    }

    fn consume(&mut self, amount: usize) {
        if let Some(digest) = self.digest.as_deref_mut() {
            // Consumed bytes come from the buffer the last fill_buf returned.
            if let Ok(buffered) = self.inner.fill_buf() {
                digest.update(&buffered[..amount.min(buffered.len())]);
            }
        }
        self.inner.consume(amount);
    }
}

/// What the first pass found.
struct Survey<'a> {
    /// The lease ceiling of the target: every sequence of hint 0 at or
    /// below it is issued.
    ceiling: u64,
    /// The highest sequence of hint 0 in the input.
    max_sequence: u64,
    /// The first identifiers found issued, for the error.
    issued: Vec<u64>,
    issued_count: u64,
    /// The node checked last: the versions of a temporal node follow one
    /// another in a dump and are one identifier.
    last_checked: Option<(u16, NodeId)>,
    /// Whether the target holds any node record: a restore into a new
    /// database then probes no key per node.
    holds_nodes: bool,
    manifest: Option<Manifest>,
    /// Why a relationship type of the input does not fit the relationships
    /// the target stores, the first one met.
    contradicted: Option<String>,
    /// The labels a binary dump binds.
    labels: DumpedLabels<'a>,
}

impl Survey<'_> {
    fn new(engine: &StorageEngine, ceiling: u64) -> Result<Self, RestoreError> {
        let storage = |e: &dyn std::fmt::Display| RestoreError::Storage(e.to_string());
        // Nodes' own records, or versions of temporal nodes.
        let mut holds_nodes = false;
        for part in [Partition::Node, Partition::NodeHistory] {
            if let Some(record) = engine
                .prefix_scan(part, NODE_KEY_PREFIX)
                .map_err(|e| storage(&e))?
                .next()
            {
                record.into_inner().map_err(|e| storage(&e))?;
                holds_nodes = true;
                break;
            }
        }
        Ok(Self {
            ceiling,
            max_sequence: 0,
            issued: Vec::new(),
            issued_count: 0,
            last_checked: None,
            holds_nodes,
            manifest: None,
            contradicted: None,
            labels: DumpedLabels::default(),
        })
    }
}

/// A binary dump's manifest, checked once the pass knows whether it resumes.
struct Manifest {
    format_version: u32,
    producer: String,
    schema_fingerprint: u64,
}

/// How many issued identifiers the error names.
const ISSUED_REPORTED: usize = 10;

/// One pass over the input: a survey that only checks identifiers, or the
/// write. The format parsers report every record to it and do not know which.
struct Load<'t, 'a> {
    target: &'t RestoreTarget<'a>,
    /// What the survey pass records into; absent in the write pass.
    survey: Option<&'t mut Survey<'a>>,
    stats: RestoreStats,
    /// The batch the write pass stages records in, committed whole.
    staged: Option<Transaction<'a>>,
    /// Records staged in the batch.
    staged_records: usize,
    /// What the batch's implications moved between identities are charged
    /// to, let go with the batch.
    moved: Option<Arc<QueryBudget>>,
    /// The relationship types the write pass made known.
    known_types: HashSet<String>,
    /// The definitions the nodes of the batch are written under.
    definitions: Definitions,
    /// The definitions the whole postings of a binary dump were judged by.
    judged_by: JudgedBy,
    /// The edge types whose definition the batch read as the judged one.
    confirmed: HashSet<String>,
    /// The labels the dump binds, as the survey found them.
    labels: DumpedLabels<'a>,
    /// Whether the write pass met a current revision ahead of its body and
    /// left it out: the input is then read again for those alone.
    owes_revisions: bool,
}

/// The revision of every edge type definition of the target, by name.
type JudgedBy = HashMap<String, u64>;

/// Label definitions as a batch read them, by name.
type Definitions = HashMap<String, Option<LabelSchema>>;

/// A node of a text format.
struct TextNode {
    shard_id: u16,
    id: u64,
    /// The instant a version of a temporal node is stored under.
    valid_from: Option<i64>,
    /// Its labels, its type first.
    labels: Vec<String>,
    props: Vec<(String, Value)>,
}

impl<'t, 'a> Load<'t, 'a> {
    fn survey(target: &'t RestoreTarget<'a>, survey: &'t mut Survey<'a>) -> Self {
        Self {
            target,
            survey: Some(survey),
            stats: RestoreStats::default(),
            staged: None,
            staged_records: 0,
            moved: None,
            known_types: HashSet::new(),
            definitions: Definitions::new(),
            judged_by: JudgedBy::new(),
            confirmed: HashSet::new(),
            labels: DumpedLabels::default(),
            owes_revisions: false,
        }
    }

    fn write(target: &'t RestoreTarget<'a>, judged_by: JudgedBy, labels: DumpedLabels<'a>) -> Self {
        Self {
            target,
            survey: None,
            stats: RestoreStats::default(),
            staged: None,
            staged_records: 0,
            moved: None,
            known_types: HashSet::new(),
            definitions: Definitions::new(),
            judged_by,
            confirmed: HashSet::new(),
            labels,
            owes_revisions: false,
        }
    }

    fn writes(&self) -> bool {
        self.survey.is_none()
    }

    /// Stage one record through `write` in the current batch, committing the
    /// batch once it is full.
    fn stage(
        &mut self,
        write: impl FnOnce(&RestoreTarget<'a>, &mut Transaction<'a>) -> Result<(), RestoreError>,
    ) -> Result<(), RestoreError> {
        // The record can be a definition.
        self.definitions.clear();
        let target = self.target;
        let txn = self.staged.get_or_insert_with(|| target.begin());
        write(target, txn)?;
        self.staged_records += 1;
        let full = self.staged_records >= BATCH_RECORDS
            || (self.staged_records.is_multiple_of(BATCH_MEASURE_EVERY)
                && staged_bytes(txn) >= BATCH_BYTES);
        if full {
            self.flush()?;
        }
        Ok(())
    }

    /// Commit the records staged so far.
    fn flush(&mut self) -> Result<(), RestoreError> {
        self.staged_records = 0;
        self.confirmed.clear();
        // Let go once the batch is committed.
        let _moved = self.moved.take();
        let mut depended = self.target.budget.empty_charge();
        let Some(mut txn) = self.staged.take() else {
            return Ok(());
        };
        // Definitions each at one with those next to it can close a cycle
        // with one the target came to have. The commit rests on the search:
        // it makes it again only over a definition changed since.
        let cycle = LocalSchemaStore::new(self.target.engine)
            .published_implication_cycle_txn(&mut txn, self.target.budget, &mut depended)
            .map_err(catalog_error)?;
        if let Some(cycle) = cycle {
            return Err(RestoreError::implication_cycle(&cycle));
        }
        // What the commit takes to decide the batch, given back with it.
        txn.charge_writes_to(Some(Arc::new(self.target.budget.part())));
        (self.target.commit)(txn)
    }

    /// Check a node about to be written on `shard_id` (survey pass).
    fn check_node(&mut self, shard_id: u16, id: NodeId) -> Result<(), RestoreError> {
        let engine = self.target.engine;
        let Some(survey) = self.survey.as_mut() else {
            return Ok(());
        };
        if survey.last_checked == Some((shard_id, id)) {
            return Ok(());
        }
        survey.last_checked = Some((shard_id, id));
        // The plain key prefixes every temporal version of the node, so one
        // probe finds a record of either kind.
        let holds_nodes = survey.holds_nodes;
        let recorded = || -> Result<bool, RestoreError> {
            if !holds_nodes {
                return Ok(false);
            }
            let storage = |e: &dyn std::fmt::Display| RestoreError::Storage(e.to_string());
            // The node's own record, or a version of it in the timeline.
            for part in [Partition::Node, Partition::NodeHistory] {
                let mut records = engine
                    .prefix_scan(part, &encode_node_key(shard_id, id))
                    .map_err(|e| storage(&e))?;
                if let Some(record) = records.next() {
                    record.into_inner().map_err(|e| storage(&e))?;
                    return Ok(true);
                }
            }
            Ok(false)
        };
        let issued = if id.origin_shard_hint() == 0 {
            let sequence = id.sequence();
            survey.max_sequence = survey.max_sequence.max(sequence);
            // Sequence 0 is never allocated, so only a record can hold it.
            (1..=survey.ceiling).contains(&sequence) || recorded()?
        } else {
            // CE allocates from hint 0 only: an identifier of another hint is
            // issued only as a record here.
            recorded()?
        };
        if issued {
            survey.issued_count += 1;
            if survey.issued.len() < ISSUED_REPORTED {
                survey.issued.push(id.as_raw());
            }
        }
        Ok(())
    }

    /// Record that `schema` does not fit the relationships the target stores
    /// under its type (survey pass): what identifies them and, when `rules`
    /// says so, its property rules.
    fn check_stored(
        &mut self,
        schema: &coordinode_core::schema::definition::EdgeTypeSchema,
        rules: bool,
    ) -> Result<(), RestoreError> {
        use coordinode_storage::engine::claims::evaluate::{
            definition_contradiction, identity_contradiction,
        };
        let engine = self.target.engine;
        let Some(survey) = self.survey.as_mut() else {
            return Ok(());
        };
        if survey.contradicted.is_none() {
            let found = if rules {
                definition_contradiction(engine, schema, None)
            } else {
                identity_contradiction(engine, schema, None)
            };
            survey.contradicted = found
                .map_err(storage_error)?
                .map(|why| format!("edge type '{}': {why}", schema.name));
        }
        Ok(())
    }

    /// Have the batch read the definition of `edge_type`, once, and refuse one
    /// the input was not judged by.
    fn confirm(&mut self, edge_type: &str) -> Result<(), RestoreError> {
        if self.confirmed.contains(edge_type) {
            return Ok(());
        }
        let target = self.target;
        let txn = self.staged.get_or_insert_with(|| target.begin());
        // Pays for the definition while its revision is read.
        let mut paid = target.budget.empty_charge();
        let now = LocalSchemaStore::new(target.engine)
            .load_edge_type_txn(txn, edge_type, Some(&mut paid))
            .map_err(catalog_error)?
            .map(|schema| schema.schema_revision);
        drop(paid);
        if now != self.judged_by.get(edge_type).copied() {
            return Err(RestoreError::definition_changed(edge_type));
        }
        self.confirmed.insert(edge_type.to_owned());
        Ok(())
    }

    /// Stage the whole posting `value` of `edge_type` at `key`, which
    /// replaces what the key held. The commit that writes it judges no edge of
    /// it, so it is written only under the definition the input was judged by.
    /// One published past the batch's view refuses the commit: by the
    /// dependence of every relationship on its definition or, when the batch
    /// makes the dump's own current, as a conflict over the pointer.
    fn posting(&mut self, edge_type: &str, key: &[u8], value: &[u8]) -> Result<(), RestoreError> {
        self.confirm(edge_type)?;
        self.stage(|_, txn| txn.put(Partition::Adj, key, value).map_err(storage_error))
    }

    /// Make a revision of a dump's definition the current one, by its record
    /// `value` at `key` (write pass). Only once its body is in: a load cut
    /// between the two would leave a definition nobody can read. A label's
    /// goes with which types imply which of its own, in one batch: a load cut
    /// after it leaves nothing for a definition made meanwhile to miss.
    /// `false` when the body is not there yet.
    fn current_revision(&mut self, key: &[u8], value: &[u8]) -> Result<bool, RestoreError> {
        let (edge_type, body) = match CurrentRevision::decode(key, value)? {
            CurrentRevision::EdgeType { name, body } => (name, body),
            CurrentRevision::Label { name, binding } => {
                let mut published = false;
                let target = self.target;
                let moved = Arc::clone(
                    self.moved
                        .get_or_insert_with(|| Arc::new(target.budget.part())),
                );
                self.stage_label(|store, txn, dumped| {
                    published =
                        store.restore_label_binding_txn(txn, name, binding, dumped, &moved)?;
                    Ok(())
                })?;
                // One label can bring more than a batch holds.
                if moved.memory_used() >= BATCH_BYTES as u64 {
                    self.flush()?;
                }
                return Ok(published);
            }
        };
        let target = self.target;
        let txn = self.staged.get_or_insert_with(|| target.begin());
        let mut stored = |key: &[u8]| txn.get(Partition::Schema, key).map_err(storage_error);
        // Current already: by an earlier batch, or an earlier run of the load.
        if stored(key)?.as_deref() == Some(value) {
            return Ok(true);
        }
        // An empty record only names an edge type.
        if stored(&body)?.is_none_or(|body| body.is_empty()) {
            return Ok(false);
        }
        self.confirm(edge_type)?;
        self.stage(|_, txn| {
            txn.put(Partition::Schema, key, value)
                .map_err(storage_error)?;
            txn.note_schema_change();
            Ok(())
        })?;
        Ok(true)
    }

    /// Stage one record of a label's catalog through `write`, which is told
    /// the identity the dump binds a name to.
    fn stage_label(
        &mut self,
        write: impl FnOnce(
            &LocalSchemaStore<'a>,
            &mut Transaction<'a>,
            &dyn Fn(&str) -> Option<LabelId>,
        ) -> StoreResult<()>,
    ) -> Result<(), RestoreError> {
        let labels = std::mem::take(&mut self.labels);
        let staged = self.stage(|target, txn| {
            write(&LocalSchemaStore::new(target.engine), txn, &|name| {
                labels.id(name)
            })
            .map_err(catalog_error)
        });
        self.labels = labels;
        staged
    }

    /// A node of a text format: checked in the survey, written in the write
    /// pass.
    fn node(&mut self, node: TextNode) -> Result<(), RestoreError> {
        if !self.writes() {
            return self.check_node(node.shard_id, NodeId::from_raw(node.id));
        }
        let mut definitions = std::mem::take(&mut self.definitions);
        self.stage(|target, txn| write_node(target, txn, &mut definitions, node))?;
        // Each commit answers for the definitions it was written under, so
        // the next batch reads its own.
        if self.staged.is_some() {
            self.definitions = definitions;
        }
        self.stats.nodes += 1;
        Ok(())
    }

    /// An edge of `edge_type`: written in the write pass only, its type made
    /// known first, as a statement writing one does.
    fn edge(
        &mut self,
        edge_type: &str,
        write: impl FnOnce(&RestoreTarget<'a>, &mut Transaction<'a>) -> Result<(), RestoreError>,
    ) -> Result<(), RestoreError> {
        if self.writes() {
            if !self.known_types.contains(edge_type) {
                self.target
                    .names
                    .register_relationship_types(&[edge_type], None)
                    .map_err(|e| RestoreError::Storage(e.to_string()))?;
                self.known_types.insert(edge_type.to_owned());
            }
            self.stage(write)?;
            self.stats.edges += 1;
        }
        Ok(())
    }
}

/// A failure of the schema store, a memory limit it met kept as that.
fn catalog_error(e: StoreError) -> RestoreError {
    match e {
        StoreError::Budget(stop) | StoreError::Storage(StorageError::Budget(stop)) => {
            RestoreError::Budget(stop)
        }
        e => RestoreError::Storage(e.to_string()),
    }
}

/// Refuse an edge instance whose full key would take `len` bytes, more than
/// the engine admits. The survey meets it, so neither the load's record nor
/// anything ahead of the edge is written.
fn check_instance_key(len: usize) -> Result<(), RestoreError> {
    if len > MAX_EDGEPROP_KEY_LEN {
        return Err(RestoreError::InvalidFormat(format!(
            "the dump holds an edge whose key takes {len} bytes, over the \
             {MAX_EDGEPROP_KEY_LEN} a key may take"
        )));
    }
    Ok(())
}

/// Restore from a binary (MessagePack) backup dump.
///
/// Reads length-prefixed MessagePack entries and writes their records as
/// they are, in batches committed through the write pipeline. Fastest
/// restore method.
///
/// The dump's records are encoded with its field dictionary, which it
/// carries ahead of them: those exact bindings are published through
/// `fields` before any record is written, and a dump whose bindings
/// contradict the target's is refused.
fn restore_binary<R: Read>(
    load: &mut Load<'_, '_>,
    reader: &mut R,
    force: bool,
) -> Result<(), RestoreError> {
    let mut adopted = false;
    let mut entries = 0u64;
    // Asked of the input alone, in the survey of every run: what an earlier
    // run of the load has written says nothing of what the input holds.
    let target = load.target;
    let mut dumped = (!load.writes()).then(|| DumpedDefinitions::new(target.budget));

    while let Some(entry) = read_binary_entry(reader)? {
        // The manifest must lead the dump. Any other first entry means a
        // pre-versioned or corrupt file; reject unless forced.
        let first_entry = entries == 0;
        entries += 1;
        if first_entry && !matches!(entry, BackupEntry::Manifest { .. }) && !force {
            return Err(missing_manifest());
        }

        restore_binary_entry(load, entry, &mut adopted, &mut dumped)?;
    }
    if let Some(dumped) = dumped {
        let labels = dumped.whole().map_err(|key| missing_definition(&key))?;
        if let Some(survey) = load.survey.as_mut() {
            survey.labels = labels;
        }
    }
    // Even an empty database exports its manifest and its dictionary: an
    // input with no entry is no dump. Forcing admits whole entries without a
    // manifest, not this. Refused in the survey, before anything is written.
    if entries == 0 {
        return Err(if force {
            RestoreError::InvalidFormat("the input holds no entry of a binary dump".into())
        } else {
            RestoreError::IncompatibleVersion(
                "the input is empty: a binary dump leads with its manifest".into(),
            )
        });
    }
    Ok(())
}

/// Restore one `entry` of a binary dump. `adopted` is set once its field
/// dictionary is in; `dumped` takes its definitions in the survey.
fn restore_binary_entry(
    load: &mut Load<'_, '_>,
    entry: BackupEntry,
    adopted: &mut bool,
    dumped: &mut Option<DumpedDefinitions<'_>>,
) -> Result<(), RestoreError> {
    match entry {
        BackupEntry::Manifest {
            format_version,
            producer,
            schema_fingerprint,
        } => restore_manifest(
            load,
            Manifest {
                format_version,
                producer,
                schema_fingerprint,
            },
        )?,
        BackupEntry::Interner(data) => {
            let bindings = FieldInterner::from_bytes(&data)
                .map_err(|e| RestoreError::Deserialization(e.to_string()))?;
            if load.writes() {
                load.target
                    .fields
                    .adopt(&bindings)
                    .map_err(|e| RestoreError::Storage(e.to_string()))?;
            }
            *adopted = true;
        }
        BackupEntry::Node { .. } | BackupEntry::EdgeProp { .. } if !*adopted => {
            return Err(RestoreError::InvalidFormat(
                "the dump holds property records before the field dictionary \
                 that encodes them"
                    .into(),
            ));
        }
        BackupEntry::Node { key, value } => restore_node(load, &key, &value)?,
        BackupEntry::Adj { key, value } => {
            // Read in the survey too: one that does not decode is refused
            // before anything is written.
            let posting = Posting::decode(&key, &value)?;
            let edges = match posting.direction {
                AdjDirection::Out => posting.neighbours.len() as u64,
                AdjDirection::In => 0,
            };
            if load.writes() {
                load.posting(&posting.edge_type, &key, &value)?;
                load.stats.edges += edges;
            }
        }
        BackupEntry::EdgeProp { key, value } => {
            check_instance_key(key.len())?;
            if load.writes() {
                load.stage(|_, txn| {
                    txn.put(Partition::EdgeProp, &key, &value)
                        .map_err(storage_error)
                })?;
            }
        }
        BackupEntry::Schema { key, value } if key.starts_with(CURRENT_REVISION_KEY_PREFIX) => {
            if let Some(dumped) = dumped {
                let body = match CurrentRevision::decode(&key, &value)? {
                    CurrentRevision::EdgeType { body, .. } => Some(body),
                    CurrentRevision::Label { name, binding } => {
                        if let Some(id) = binding.live_id() {
                            dumped.label(name, id)?;
                        }
                        let revision = binding.declared_revision();
                        (revision != 0).then(|| encode_label_schema_key(binding.id, revision))
                    }
                };
                if let Some(body) = body {
                    dumped.current(key, body)?;
                }
            } else {
                let published = load.current_revision(&key, &value)?;
                load.owes_revisions |= !published;
                load.stats.schema_entries += 1;
            }
        }
        BackupEntry::Schema { key, value } => {
            restore_schema_entry(load, &key, &value)?;
            if let Some(dumped) = dumped {
                dumped.record(key, &value)?;
            }
        }
    }
    Ok(())
}

/// What a dump's record of a current revision names.
enum CurrentRevision<'k> {
    /// The definition of edge type `name` stored at `body`.
    EdgeType { name: &'k str, body: Vec<u8> },
    /// What label `name` is bound to, its definition included.
    Label {
        name: &'k str,
        binding: LabelBinding,
    },
}

impl<'k> CurrentRevision<'k> {
    fn decode(key: &'k [u8], value: &[u8]) -> Result<Self, RestoreError> {
        let malformed = || {
            RestoreError::InvalidFormat(format!(
                "the dump's record {} names no revision",
                coordinode_storage::error::printable_key(key)
            ))
        };
        if let Some(name) = key.strip_prefix(EDGE_TYPE_CURRENT_REVISION_KEY_PREFIX) {
            let name = std::str::from_utf8(name).map_err(|_| malformed())?;
            let revision = u64::from_be_bytes(value.try_into().map_err(|_| malformed())?);
            return Ok(Self::EdgeType {
                name,
                body: encode_edge_type_schema_key(name, revision),
            });
        }
        let name = key
            .strip_prefix(LABEL_CURRENT_REVISION_KEY_PREFIX)
            .and_then(|name| std::str::from_utf8(name).ok())
            .ok_or_else(malformed)?;
        let binding = LabelBinding::decode(value).ok_or_else(malformed)?;
        Ok(Self::Label { name, binding })
    }
}

/// Make the revisions current that the binary dump in `source` lists ahead of
/// their bodies, all of which are in by now.
fn publish_owed_revisions(
    load: &mut Load<'_, '_>,
    source: &dyn RestoreSource,
) -> Result<(), RestoreError> {
    let mut reader = source.open()?;
    while let Some(entry) = read_binary_entry(&mut reader)? {
        if let BackupEntry::Schema { key, value } = entry
            && key.starts_with(CURRENT_REVISION_KEY_PREFIX)
            && !load.current_revision(&key, &value)?
        {
            // The survey found them all: the source changed since.
            return Err(missing_definition(&key));
        }
    }
    Ok(())
}

/// The refusal of a dump whose current revision at `key` names a definition
/// it does not hold.
fn missing_definition(key: &[u8]) -> RestoreError {
    RestoreError::InvalidFormat(format!(
        "the dump's record {} names a revision the dump does not hold",
        coordinode_storage::error::printable_key(key)
    ))
}

/// An adjacency entry of a dump: the neighbours of a node on one side of an
/// edge type.
pub(super) struct Posting<'k> {
    pub(super) edge_type: Cow<'k, str>,
    pub(super) direction: AdjDirection,
    pub(super) node: NodeId,
    pub(super) neighbours: PostingList,
}

impl<'k> Posting<'k> {
    pub(super) fn decode(key: &'k [u8], value: &[u8]) -> Result<Self, RestoreError> {
        let named = || coordinode_storage::error::printable_key(key);
        let (edge_type, direction, node) = split_adj_key(key).ok_or_else(|| {
            RestoreError::InvalidFormat(format!(
                "the dump's adjacency key {} names no edge type and node",
                named()
            ))
        })?;
        let neighbours = PostingList::from_bytes(value).map_err(|e| {
            RestoreError::InvalidFormat(format!("the dump's adjacency posting {}: {e}", named()))
        })?;
        Ok(Self {
            edge_type,
            direction,
            node,
            neighbours,
        })
    }
}

/// The refusal of a binary dump that does not lead with its manifest.
fn missing_manifest() -> RestoreError {
    RestoreError::IncompatibleVersion(
        "binary dump has no leading manifest (pre-versioned or corrupt); \
         re-export, or force to restore anyway"
            .to_string(),
    )
}

pub(super) fn storage_error(e: coordinode_storage::error::StorageError) -> RestoreError {
    RestoreError::Storage(e.to_string())
}

/// The next length-prefixed MessagePack entry of a binary dump, `None` at
/// its end.
pub(super) fn read_binary_entry<R: Read>(
    reader: &mut R,
) -> Result<Option<BackupEntry>, RestoreError> {
    let mut len_buf = [0u8; 4];
    let first = loop {
        match reader.read(&mut len_buf) {
            Ok(n) => break n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(RestoreError::Io(e)),
        }
    };
    // A dump ends only between entries: no byte is left before a length.
    if first == 0 {
        return Ok(None);
    }
    match reader.read_exact(&mut len_buf[first..]) {
        Ok(()) => {}
        // Some bytes of a length and then nothing: the dump was cut, which
        // no option makes readable.
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
            return Err(RestoreError::InvalidFormat(
                "the dump ends inside the length of an entry".into(),
            ));
        }
        Err(e) => return Err(RestoreError::Io(e)),
    }
    let entry_len = u32::from_le_bytes(len_buf) as usize;
    let mut entry_buf = vec![0u8; entry_len];
    reader.read_exact(&mut entry_buf)?;
    rmp_serde::from_slice(&entry_buf)
        .map(Some)
        .map_err(|e| RestoreError::Deserialization(e.to_string()))
}

/// A binary dump's manifest: an older format is refused here, the rest is
/// kept for the check after the survey.
fn restore_manifest(load: &mut Load<'_, '_>, manifest: Manifest) -> Result<(), RestoreError> {
    // An older dump is refused before any record of it is read: its records
    // are laid out for a format this build does not read, and no conversion
    // exists, so not even a forced restore may interpret them.
    if manifest.format_version < super::export::BINARY_FORMAT_VERSION {
        return Err(RestoreError::IncompatibleVersion(format!(
            "dump format v{} from {} is older than supported v{}; restore it with the release \
             that wrote it and export a logical dump (json or cypher), which this build reads",
            manifest.format_version,
            manifest.producer,
            super::export::BINARY_FORMAT_VERSION
        )));
    }
    // The rest is checked after the survey, once the load knows whether it
    // resumes its own interrupted run.
    if let Some(survey) = load.survey.as_mut() {
        survey.manifest = Some(manifest);
    }
    Ok(())
}

/// A node's own record, or a version of a temporal node into its timeline;
/// a survey checks its key instead.
fn restore_node(load: &mut Load<'_, '_>, key: &[u8], value: &[u8]) -> Result<(), RestoreError> {
    if load.writes() {
        load.stage(|_, txn| {
            txn.put(Partition::of_node_row(key), key, value)
                .map_err(storage_error)
        })?;
        load.stats.nodes += 1;
        return Ok(());
    }
    let (shard, id) = decode_node_key(key)
        .or_else(|| decode_temporal_node_key(key).map(|(shard, id, _)| (shard, id)))
        .ok_or_else(|| RestoreError::InvalidFormat("the dump holds a malformed node key".into()))?;
    load.check_node(shard, id)
}

/// Refuse an edge type of a dump whose resolved identity is not what its
/// properties resolve to; the survey meets it before anything is written.
fn check_edge_type(
    schema: &coordinode_core::schema::definition::EdgeTypeSchema,
) -> Result<(), RestoreError> {
    schema.check_identity().map_err(RestoreError::InvalidFormat)
}

/// A schema record of the dump: the source catalog's bookkeeping is left
/// out, an index is recreated in the target's catalog, and the rest is
/// written as it is, an edge type once its identity is checked.
fn restore_schema_entry(
    load: &mut Load<'_, '_>,
    key: &[u8],
    value: &[u8],
) -> Result<(), RestoreError> {
    use coordinode_core::schema::definition::EdgeTypeSchema;
    use coordinode_modality::{
        DuplicateRepairRecord, IndexBuildRecord, IndexDefinition, IndexIntegrityRecord, IndexType,
    };
    // The source catalog's bookkeeping names its own identities, builds and
    // checks: an index is recreated in the target's catalog instead, and the
    // built-in label lookup is the target's own. Which types imply a label is
    // recorded with each definition as it is made current.
    let bookkeeping = key.starts_with(IMPLIED_BY_KEY_PREFIX)
        || key == IndexDefinition::ALLOCATOR_KEY
        || key == IndexDefinition::LABEL_LOOKUP_KEY
        || key.starts_with(IndexDefinition::NAME_PREFIX)
        || key.starts_with(IndexBuildRecord::PREFIX)
        || key.starts_with(IndexIntegrityRecord::PREFIX)
        || key.starts_with(DuplicateRepairRecord::PREFIX);
    if bookkeeping {
        return Ok(());
    }
    if key.starts_with(IndexDefinition::SCHEMA_PREFIX) {
        let def: IndexDefinition = rmp_serde::from_slice(value)
            .map_err(|e| RestoreError::Deserialization(format!("index: {e}")))?;
        if def.index_type != IndexType::Labels && restore_index(load, def.descriptor)? {
            load.stats.schema_entries += 1;
        }
        return Ok(());
    }
    // An edge type's body, any revision of it; an empty one only names the
    // type.
    if key.starts_with(EDGE_TYPE_SCHEMA_KEY_PREFIX) && !value.is_empty() {
        let schema = EdgeTypeSchema::from_msgpack(value)
            .map_err(|e| RestoreError::Deserialization(format!("edge type: {e}")))?;
        check_edge_type(&schema)?;
        // Its rules were in force where the dump was made and a later
        // revision may have relaxed them; what identifies its relationships
        // is the same in every revision.
        load.check_stored(&schema, false)?;
    }
    // A label's body, any revision of it: read in the survey alone, which
    // refuses one nobody could read before anything is written.
    if !load.writes() && key.starts_with(LABEL_SCHEMA_KEY_PREFIX) {
        LabelSchema::from_msgpack(value)
            .map_err(|e| RestoreError::Deserialization(format!("label: {e}")))?;
    }
    if load.writes() {
        if key.starts_with(LABEL_SCHEMA_KEY_PREFIX) {
            load.stage_label(|store, txn, dumped| {
                store.restore_label_body_txn(txn, key, value, dumped)
            })?;
            load.stats.schema_entries += 1;
            return Ok(());
        }
        // A body takes the place of the one at its revision: not of one
        // published after the input was checked. The same body is in already
        // when a load is run again, which may have made it current itself.
        if key.starts_with(EDGE_TYPE_SCHEMA_KEY_PREFIX)
            && let Some(edge_type) = decode_edge_type_record_name(key)
        {
            let target = load.target;
            let txn = load.staged.get_or_insert_with(|| target.begin());
            let stored = txn.get(Partition::Schema, key).map_err(storage_error)?;
            if stored.as_deref() == Some(value) {
                load.stats.schema_entries += 1;
                return Ok(());
            }
            load.confirm(edge_type)?;
        }
        load.stage(|_, txn| {
            txn.put(Partition::Schema, key, value)
                .map_err(storage_error)?;
            // A definition changed: attempts that evaluated predicates under
            // the old one are judged again.
            txn.note_schema_change();
            Ok(())
        })?;
        load.stats.schema_entries += 1;
    }
    Ok(())
}

/// Validate a binary dump manifest against the target engine. An older
/// format never reaches here: it is refused as its manifest is read, before
/// any record is interpreted.
///
/// Two gates, both overridable with `force`:
/// 1. **Format version**: refuse a dump whose `format_version` is newer
///    than this build understands (a newer producer may use encodings we
///    cannot decode).
/// 2. **Schema fingerprint**: if the target database already holds schema
///    (non-empty fingerprint that differs from the dump's), merging risks
///    conflicting label / property-type definitions, so reject. Restoring
///    into a fresh database (fingerprint of an empty schema) always passes.
fn validate_manifest(
    engine: &StorageEngine,
    manifest: &Manifest,
    force: bool,
) -> Result<(), RestoreError> {
    use super::export::{BINARY_FORMAT_VERSION, schema_fingerprint};

    let Manifest {
        format_version,
        ref producer,
        schema_fingerprint: dump_fingerprint,
    } = *manifest;
    if format_version > BINARY_FORMAT_VERSION && !force {
        return Err(RestoreError::IncompatibleVersion(format!(
            "dump format v{format_version} from {producer} is newer than supported v{BINARY_FORMAT_VERSION}; \
             upgrade coordinode or force to attempt a best-effort restore"
        )));
    }

    let target_fingerprint =
        schema_fingerprint(engine).map_err(|e| RestoreError::Storage(e.to_string()))?;
    // Fingerprint of an empty schema partition is the FNV offset basis; a
    // fresh restore target matches it, so only a populated, differing target
    // trips the guard.
    let empty_fingerprint = schema_fingerprint_of_empty();
    let target_is_empty = target_fingerprint == empty_fingerprint;
    if !target_is_empty && target_fingerprint != dump_fingerprint && !force {
        return Err(RestoreError::SchemaMismatch(format!(
            "target schema fingerprint {target_fingerprint:#x} differs from dump {dump_fingerprint:#x}; \
             restoring would merge incompatible schemas, force to override"
        )));
    }

    Ok(())
}

/// FNV-1a fingerprint of an empty schema partition (no `(k,v)` pairs).
/// Equals the algorithm's offset basis since the mix loop never runs.
fn schema_fingerprint_of_empty() -> u64 {
    0xcbf2_9ce4_8422_2325
}

/// Restore from JSON Lines backup.
///
/// Each line is a JSON object with `"type": "node"` or `"type": "edge"`.
/// Nodes are created via direct storage writes; edges are created by
/// encoding the adjacency keys.
///
/// Property names are registered through `fields` before each record that
/// uses them. Writes go straight to the engine; the oracle stamps each seqno.
/// An edge instance of a `DISCRIMINATED BY` or temporal edge type carries its
/// encoded discriminator in hex under `"discriminator"`.
fn restore_json<R: BufRead>(
    load: &mut Load<'_, '_>,
    options: &RestoreOptions<'_>,
    reader: &mut R,
) -> Result<(), RestoreError> {
    let RestoreOptions {
        shard_id,
        only_labels,
        ..
    } = *options;
    // Selective restore: with `only_labels`, keep only nodes carrying a matching
    // label and drop edges whose endpoints were filtered out. Exports list nodes
    // before edges, so `kept` is complete by the time edges are read.
    let mut kept: HashSet<u64> = HashSet::new();

    for line_result in reader.lines() {
        let line = line_result?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let obj: serde_json::Value = serde_json::from_str(line)
            .map_err(|e| RestoreError::Deserialization(format!("invalid JSON: {e}")))?;

        let entity_type = obj
            .get("type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RestoreError::InvalidFormat("missing 'type' field".into()))?;

        match entity_type {
            "node" => {
                let id = obj
                    .get("id")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| RestoreError::InvalidFormat("node missing 'id'".into()))?;
                let labels = json_labels(obj.get("labels"));
                if let Some(filter) = only_labels {
                    if !labels.iter().any(|l| filter.contains(l)) {
                        continue;
                    }
                    kept.insert(id);
                }
                let valid_from = match obj.get("valid_from") {
                    None | Some(serde_json::Value::Null) => None,
                    Some(v) => Some(v.as_i64().ok_or_else(|| {
                        RestoreError::InvalidFormat(format!(
                            "node valid_from is not an integer: {v}"
                        ))
                    })?),
                };
                let props = json_props(&obj)?;
                load.node(TextNode {
                    shard_id,
                    id,
                    valid_from,
                    labels,
                    props,
                })?;
            }
            "edge" => {
                let source = obj
                    .get("source")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| RestoreError::InvalidFormat("edge missing 'source'".into()))?;
                let target = obj
                    .get("target")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| RestoreError::InvalidFormat("edge missing 'target'".into()))?;
                let edge_type = obj
                    .get("edge_type")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        RestoreError::InvalidFormat("edge missing 'edge_type'".into())
                    })?;
                let discriminator = match obj.get("discriminator") {
                    None | Some(serde_json::Value::Null) => None,
                    Some(serde_json::Value::String(hex)) => Some(decode_hex(hex)?),
                    Some(other) => {
                        return Err(RestoreError::InvalidFormat(format!(
                            "edge discriminator is not a hex string: {other}"
                        )));
                    }
                };
                if only_labels.is_some() && (!kept.contains(&source) || !kept.contains(&target)) {
                    continue;
                }
                if let Some(suffix) = &discriminator {
                    check_instance_key(edgeprop_instance_key_len(edge_type, suffix.len()))?;
                }
                let props = json_props(&obj)?;
                load.edge(edge_type, |t, txn| {
                    write_edge(
                        t,
                        txn,
                        source,
                        target,
                        edge_type,
                        discriminator.as_deref(),
                        props,
                    )
                })?;
            }
            kind @ ("label_schema" | "edge_type_schema" | "index") => {
                json_schema(load, kind, &obj, only_labels)?;
            }
            other => {
                return Err(RestoreError::InvalidFormat(format!(
                    "unknown entity type: {other}"
                )));
            }
        }
    }
    Ok(())
}

/// One schema declaration of a `json` dump. A target that declares the same
/// name otherwise is refused, in the survey, before anything is written; a
/// target that lacks it gets it in the write pass, and one that declares it
/// the same way is left as it is.
fn json_schema(
    load: &mut Load<'_, '_>,
    kind: &str,
    obj: &serde_json::Value,
    only_labels: Option<&HashSet<String>>,
) -> Result<(), RestoreError> {
    use coordinode_core::schema::definition::{EdgeTypeSchema, LabelSchema};
    use coordinode_query::index::IndexDescriptor;

    let engine = load.target.engine;
    let storage = |e: coordinode_modality::StoreError| RestoreError::Storage(e.to_string());
    let field = if kind == "index" {
        "definition"
    } else {
        "schema"
    };
    let body = obj
        .get(field)
        .cloned()
        .ok_or_else(|| RestoreError::InvalidFormat(format!("{kind} line without '{field}'")))?;
    let decode_error = |e: serde_json::Error| RestoreError::Deserialization(format!("{kind}: {e}"));
    let differs = |what: &str, name: &str| {
        RestoreError::SchemaMismatch(format!(
            "{what} '{name}' is declared differently in the target"
        ))
    };
    let kept = |label: &str| only_labels.is_none_or(|filter| filter.contains(label));
    let schemas = LocalSchemaStore::new(engine);

    let written = match kind {
        "label_schema" => {
            let schema: LabelSchema = serde_json::from_value(body).map_err(decode_error)?;
            if !kept(&schema.name) {
                return Ok(());
            }
            match schemas.load_label(&schema.name).map_err(storage)? {
                Some(current) if current == schema => false,
                Some(_) => return Err(differs("label", &schema.name)),
                None if load.writes() => {
                    // The loaded nodes are checked against it once they are
                    // all in, not at its commit, which holds it to the
                    // labels and types it is linked to by IMPLIES.
                    load.stage(|_, txn| {
                        schemas.publish_candidate_txn(txn, &schema).map_err(storage)
                    })?;
                    true
                }
                None => false,
            }
        }
        "edge_type_schema" => {
            let schema: EdgeTypeSchema = serde_json::from_value(body).map_err(decode_error)?;
            check_edge_type(&schema)?;
            match schemas.load_edge_type(&schema.name).map_err(storage)? {
                Some(current) if current == schema => false,
                Some(_) => return Err(differs("edge type", &schema.name)),
                None if load.writes() => {
                    load.stage(|_, txn| schemas.save_edge_type_txn(txn, &schema).map_err(storage))?;
                    true
                }
                None => {
                    load.check_stored(&schema, true)?;
                    false
                }
            }
        }
        _ => {
            let dumped: IndexDescriptor = serde_json::from_value(body).map_err(decode_error)?;
            if !kept(&dumped.label) {
                return Ok(());
            }
            restore_index(load, dumped)?
        }
    };
    if written {
        load.stats.schema_entries += 1;
    }
    Ok(())
}

/// One index declaration of a dump: a target that declares the same index
/// otherwise is refused; one that lacks it has it recreated in its own
/// catalog, which gives it identities of its own, its entries built from the
/// loaded nodes once they are in. Whether it was written.
fn restore_index(
    load: &mut Load<'_, '_>,
    dumped: coordinode_query::index::IndexDescriptor,
) -> Result<bool, RestoreError> {
    use coordinode_modality::{IndexStore as _, LocalIndexStore};
    let engine = load.target.engine;
    let storage = |e: coordinode_modality::StoreError| RestoreError::Storage(e.to_string());
    let indexes = LocalIndexStore::new(engine);
    // The index the target already has under the dumped one's name, or, for
    // an index without a name, one that declares the same.
    let current = match &dumped.name {
        Some(name) => match indexes.resolve_name(name).map_err(storage)? {
            Some(id) => indexes.load_definition(id).map_err(storage)?,
            None => None,
        },
        None => indexes
            .list_definitions()
            .map_err(storage)?
            .into_iter()
            .find(|current| same_index(current, &dumped)),
    };
    let shown = dumped.name.clone().unwrap_or_else(|| "(unnamed)".into());
    match current {
        Some(current) if same_index(&current, &dumped) => Ok(false),
        Some(_) => Err(RestoreError::SchemaMismatch(format!(
            "index '{shown}' is declared differently in the target"
        ))),
        None if load.writes() => {
            // An index resolves its label and properties through the field
            // dictionary, as its DDL registered them.
            let mut names: Vec<&str> = vec![dumped.label.as_str()];
            names.extend(dumped.properties.iter().map(String::as_str));
            field_ids(load.target.fields, &names)?;
            // A catalog change of its own, as its DDL commits it: what is
            // staged lands first, and the publication gives the index its
            // identities and binds its name.
            load.flush()?;
            load.target.commit_one(|txn| {
                indexes
                    .publish_definition_txn(txn, dumped)
                    .map_err(storage)?;
                txn.note_schema_change();
                Ok(())
            })?;
            Ok(true)
        }
        None => Ok(false),
    }
}

/// Whether an index of the target and a dumped one declare the same index:
/// its identities, build state, entry layout and the multikey flag its data
/// set are not part of the declaration.
fn same_index(
    current: &coordinode_query::index::IndexDefinition,
    dumped: &coordinode_query::index::IndexDescriptor,
) -> bool {
    let mut dumped = dumped.clone();
    dumped.state = current.state.clone();
    dumped.layout = current.layout;
    dumped.multikey = current.multikey;
    dumped.maintenance.epoch = current.maintenance.epoch;
    dumped.maintenance.source = current.maintenance.source;
    current.descriptor == dumped
}

/// Decode a lowercase or uppercase hex string.
fn decode_hex(text: &str) -> Result<Vec<u8>, RestoreError> {
    super::export::hex::decode(text)
        .ok_or_else(|| RestoreError::InvalidFormat(format!("not a hex string: {text}")))
}

/// Restore from a Neo4j APOC json-export dump (`apoc.export.json.all`).
///
/// APOC emits JSON Lines of `{"type":"node"|"relationship", ...}` where ids
/// are stringified Neo4j internal ids. This is the same on-disk path our own
/// json restore uses, modulo three mechanical differences handled here:
/// string ids, a `relationship` record (vs our `edge`) carrying nested
/// `start`/`end` objects, and `label` (vs `edge_type`). We never execute
/// APOC; this reads its portable output and writes straight to storage, the
/// same way [`restore_json`] does. Records of other types (graph metadata)
/// are skipped.
fn restore_apoc_json<R: BufRead>(
    load: &mut Load<'_, '_>,
    options: &RestoreOptions<'_>,
    reader: &mut R,
) -> Result<(), RestoreError> {
    let RestoreOptions {
        shard_id,
        only_labels,
        ..
    } = *options;
    // Selective restore: keep only label-matching nodes; drop edges to dropped
    // nodes (APOC lists nodes before relationships).
    let mut kept: HashSet<u64> = HashSet::new();

    for line_result in reader.lines() {
        let line = line_result?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let obj: serde_json::Value = serde_json::from_str(line)
            .map_err(|e| RestoreError::Deserialization(format!("invalid JSON: {e}")))?;

        match obj.get("type").and_then(|v| v.as_str()) {
            Some("node") => {
                let id = apoc_id(obj.get("id"), "node")?;
                let labels = json_labels(obj.get("labels"));
                if let Some(filter) = only_labels {
                    if !labels.iter().any(|l| filter.contains(l)) {
                        continue;
                    }
                    kept.insert(id);
                }
                let props = obj.get("properties").and_then(|v| v.as_object());
                load.node(imported_node(shard_id, id, labels, props))?;
            }
            Some("relationship") => {
                let source = apoc_id(
                    obj.get("start").and_then(|s| s.get("id")),
                    "relationship start",
                )?;
                let target = apoc_id(obj.get("end").and_then(|e| e.get("id")), "relationship end")?;
                let edge_type = obj.get("label").and_then(|v| v.as_str()).ok_or_else(|| {
                    RestoreError::InvalidFormat("relationship missing 'label'".into())
                })?;
                if only_labels.is_some() && (!kept.contains(&source) || !kept.contains(&target)) {
                    continue;
                }
                let props = obj.get("properties").and_then(|v| v.as_object());
                load.edge(edge_type, |t, txn| {
                    write_edge_record(t, txn, source, target, edge_type, props)
                })?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Collect a JSON labels array into owned strings.
fn json_labels(v: Option<&serde_json::Value>) -> Vec<String> {
    v.and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default()
}

/// Parse an APOC stringified internal id into a `u64`. Tolerates a raw
/// numeric id too, so non-standard exporters that skip the quoting still load.
fn apoc_id(v: Option<&serde_json::Value>, what: &str) -> Result<u64, RestoreError> {
    let v = v.ok_or_else(|| RestoreError::InvalidFormat(format!("{what} missing id")))?;
    if let Some(n) = v.as_u64() {
        return Ok(n);
    }
    v.as_str()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or_else(|| RestoreError::InvalidFormat(format!("{what} id is not a numeric string")))
}

/// The ids of `names`, registering the missing ones in one batch, durable
/// before the record that uses them is written.
fn field_ids(fields: &dyn FieldRegistrar, names: &[&str]) -> Result<Vec<u32>, RestoreError> {
    // A restore's own registration, made for no statement.
    fields
        .register(names, None)
        .map_err(|e| RestoreError::Storage(e.to_string()))
}

/// A node of an import.
fn imported_node(
    shard_id: u16,
    id: u64,
    labels: Vec<String>,
    props: Option<&serde_json::Map<String, serde_json::Value>>,
) -> TextNode {
    TextNode {
        shard_id,
        id,
        valid_from: None,
        labels,
        props: imported_props(props),
    }
}

/// The properties of a line of a `json` dump. Read in both passes: the survey
/// refuses one that is no value before anything is written.
fn json_props(line: &serde_json::Value) -> Result<Vec<(String, Value)>, RestoreError> {
    line.get("properties")
        .and_then(|v| v.as_object())
        .into_iter()
        .flatten()
        .map(|(name, value)| Ok((name.clone(), text_value::decode(value)?)))
        .collect()
}

/// The properties of an import, whose maps are maps.
fn imported_props(
    props: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Vec<(String, Value)> {
    props
        .into_iter()
        .flatten()
        .map(|(name, value)| (name.clone(), text_value::decode_import(value)))
        .collect()
}

/// Stage a single fully-built node record in `txn`, the batch it commits
/// with, registering the names it stores under an id first. Shared by every
/// text restore path. A `valid_from` makes it the version of a temporal node
/// stored under that instant.
fn write_node(
    target: &RestoreTarget<'_>,
    txn: &mut Transaction<'_>,
    definitions: &mut Definitions,
    node: TextNode,
) -> Result<(), RestoreError> {
    let TextNode {
        shard_id,
        id,
        valid_from,
        labels,
        props,
    } = node;
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_modality::{LocalNodeStore, NodeStore as _};

    // The dump names the labels a node stores, its type first. Each is bound
    // to this database's identity for the name, allocated on its first use,
    // and the auxiliary ones are stored in the order of those identities.
    let store = LocalSchemaStore::new(target.engine);
    let mut ids = Vec::with_capacity(labels.len());
    for label in &labels {
        ids.push(
            store
                .bind_label_txn(txn, label)
                .map_err(|e| RestoreError::Storage(e.to_string()))?,
        );
    }
    if let Some(auxiliary) = ids.get_mut(1..) {
        auxiliary.sort_unstable();
    }
    let mut record = NodeRecord::with_labels(ids);
    // The definition of the node's type, as the restored catalog has it.
    let definition = match labels.first() {
        Some(name) => {
            if !definitions.contains_key(name) {
                let read = store
                    .load_label_txn(txn, name, None)
                    .map_err(|e| RestoreError::Storage(e.to_string()))?;
                definitions.insert(name.clone(), read);
            }
            definitions.get(name).and_then(Option::as_ref)
        }
        None => None,
    };
    // A VALIDATED label keeps by name what it does not declare; the bounds
    // and marks of a version are read by their ids.
    let by_name = |name: &str| {
        definition
            .is_some_and(|d| d.mode == SchemaMode::Validated && d.get_property(name).is_none())
            && !(valid_from.is_some()
                && (matches!(name, "valid_from" | "valid_to")
                    || TEMPORAL_ENGINE_FIELDS.contains(&name)))
    };
    let (undeclared, props): (Vec<_>, Vec<_>) =
        props.into_iter().partition(|(name, _)| by_name(name));
    for (name, value) in undeclared {
        record.set_extra(name, value);
    }
    let names: Vec<&str> = props.iter().map(|(n, _)| n.as_str()).collect();
    let ids = field_ids(target.fields, &names)?;
    // The field ids of the version's valid end and deletion mark, by the
    // names a version stores them under, among those just registered.
    let id_of = |name: &str| {
        names
            .iter()
            .zip(&ids)
            .find_map(|(n, id)| (*n == name).then_some(*id))
    };
    let (valid_to, deleted) = (id_of("valid_to"), id_of("__deleted__"));
    for ((_, value), field_id) in props.into_iter().zip(ids.iter().copied()) {
        record.set(field_id, value);
    }
    let node_id = NodeId::from_raw(id);
    let key = match valid_from {
        None => {
            LocalNodeStore
                .put(txn, shard_id, node_id, &record)
                .map_err(|e| RestoreError::Storage(e.to_string()))?;
            coordinode_core::graph::node::encode_node_key(shard_id, node_id)
        }
        Some(valid_from) => {
            let bounds =
                coordinode_core::graph::node::VersionBounds::of(&record, valid_to, deleted);
            // The version's history goes to the layout of its type.
            let layout = definition
                .map(LabelSchema::history_layout)
                .unwrap_or_default();
            LocalNodeStore
                .put_temporal(
                    txn,
                    shard_id,
                    node_id,
                    valid_from,
                    coordinode_modality::VersionState::new(&record, bounds),
                    layout,
                )
                .map_err(|e| RestoreError::Storage(e.to_string()))?;
            coordinode_core::graph::node::encode_temporal_node_key(shard_id, node_id, valid_from)
        }
    };
    // What the node's type implies, before the write and after it, routes
    // the change in the feed: bound once per type and commit, under the
    // catalog the restore wrote before it.
    let before = txn
        .node_basis(&key)
        .and_then(|labels| labels.first().copied());
    for primary in [record.labels.first().copied(), before]
        .into_iter()
        .flatten()
    {
        note_restored_implication(target, &store, txn, primary)?;
    }
    Ok(())
}

/// Record what type `primary` implies for the change feed, unless this
/// commit has. A label first bound by this commit has no declaration, and
/// implies nothing.
fn note_restored_implication(
    target: &RestoreTarget<'_>,
    store: &LocalSchemaStore<'_>,
    txn: &mut Transaction<'_>,
    primary: coordinode_core::schema::label_id::LabelId,
) -> Result<(), RestoreError> {
    if txn.implication_noted(primary) {
        return Ok(());
    }
    let declared = store
        .label_name(primary)
        .map_err(|e| RestoreError::Storage(e.to_string()))?
        .is_some();
    let implied = if declared {
        coordinode_query::index::membership::CatalogMembership::current(target.engine)
            .implied_by(primary)
            .map_err(|e| RestoreError::Storage(e.to_string()))?
    } else {
        Vec::new()
    };
    txn.note_implication(primary, &implied);
    Ok(())
}

/// Stage one edge of an import.
fn write_edge_record(
    target: &RestoreTarget<'_>,
    txn: &mut Transaction<'_>,
    source: u64,
    target_id: u64,
    edge_type: &str,
    props: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<(), RestoreError> {
    write_edge(
        target,
        txn,
        source,
        target_id,
        edge_type,
        None,
        imported_props(props),
    )
}

/// Stage one edge: both adjacency directions (merge operands, raw keys) plus
/// its property body in executor-native shape. An instance of a discriminated
/// or temporal edge type is its body under the discriminator, so that body is
/// written even when it holds no property; a plain edge without properties
/// has none.
fn write_edge(
    target: &RestoreTarget<'_>,
    txn: &mut Transaction<'_>,
    source: u64,
    target_id: u64,
    edge_type: &str,
    discriminator: Option<&[u8]>,
    props: Vec<(String, Value)>,
) -> Result<(), RestoreError> {
    use coordinode_core::graph::edge::{encode_adj_key_forward, encode_adj_key_reverse};

    txn.merge_adj_add(
        &encode_adj_key_forward(edge_type, NodeId::from_raw(source)),
        target_id,
    );
    txn.merge_adj_add(
        &encode_adj_key_reverse(edge_type, NodeId::from_raw(target_id)),
        source,
    );

    if props.is_empty() && discriminator.is_none() {
        return Ok(());
    }
    // Staged through the typed EdgeStore helper so restore never hand-rolls
    // the edge-prop key. The body uses the single canonical codec, so
    // restored bytes match a transactional write exactly and stay readable
    // by queries.
    let mut edge_props = EdgeProperties::new();
    let names: Vec<&str> = props.iter().map(|(n, _)| n.as_str()).collect();
    let ids = field_ids(target.fields, &names)?;
    for ((_, value), field_id) in props.into_iter().zip(ids) {
        edge_props.set(field_id, value);
    }
    LocalEdgeStore
        .put_restored_props(
            txn,
            edge_type,
            NodeId::from_raw(source),
            NodeId::from_raw(target_id),
            discriminator,
            &edge_props,
        )
        .map_err(|e| RestoreError::Storage(e.to_string()))
}

/// Restore from a Cypher (OpenCypher `CREATE` statements) backup dump.
///
/// Parses the statement form emitted by [`super::export::export_cypher`], in
/// which a name that is no plain identifier stands in backticks:
///
/// ```text
/// CREATE (n<id>:<L1>:<L2> {<props>});
/// CREATE (n<src>)-[:<TYPE> {<props>}]->(n<tgt>);
/// ```
///
/// and writes directly to storage, preserving the original node ids so
/// edges link to their endpoints. Property values are the JSON of
/// [`text_value`].
///
/// This is the round-trip path for CoordiNode's own cypher dumps. It is
/// deliberately NOT a general OpenCypher importer: arbitrary external
/// cypher (foreign schemas, computed expressions, multi-statement scope)
/// must go through the query engine. An instance of a discriminated or
/// temporal edge type ends its line with [`CYPHER_DISCRIMINATOR`] and the
/// encoded discriminator in hex, a comment any other OpenCypher reader skips;
/// a version of a temporal node ends its line with [`CYPHER_VALID_FROM`] and
/// the instant it is stored under.
fn restore_cypher<R: BufRead>(
    load: &mut Load<'_, '_>,
    options: &RestoreOptions<'_>,
    reader: &mut R,
) -> Result<(), RestoreError> {
    let shard_id = options.shard_id;
    // One statement per line, each terminated by `;`. Export emits JSON
    // values, which escape newlines, so line-based splitting is safe.
    for line_result in reader.lines() {
        let line = line_result?;
        let (line, discriminator) = split_cypher_discriminator(line.trim())?;
        let (line, valid_from) = split_cypher_valid_from(line);
        let stmt = line.trim().trim_end_matches(';').trim();
        if stmt.is_empty() || stmt.starts_with("//") {
            continue;
        }
        let body = stmt
            .strip_prefix("CREATE ")
            .ok_or_else(|| {
                RestoreError::InvalidFormat(format!("expected CREATE statement: {stmt}"))
            })?
            .trim();

        if is_cypher_edge(body) {
            let (source, edge_type, target, props) = parse_cypher_edge(body)?;
            if let Some(suffix) = &discriminator {
                check_instance_key(edgeprop_instance_key_len(&edge_type, suffix.len()))?;
            }
            load.edge(&edge_type, |t, txn| {
                write_edge(
                    t,
                    txn,
                    source,
                    target,
                    &edge_type,
                    discriminator.as_deref(),
                    props,
                )
            })?;
        } else {
            let (id, labels, props) = parse_cypher_node(body)?;
            load.node(TextNode {
                shard_id,
                id,
                valid_from,
                labels,
                props,
            })?;
        }
    }
    Ok(())
}

/// The comment that carries an edge instance's discriminator on its line,
/// followed by a space and the discriminator in hex (nothing at all for an
/// empty one).
pub(crate) const CYPHER_DISCRIMINATOR: &str = "; // discriminator";

/// The comment that carries the valid_from a temporal node version is stored
/// under on its line, followed by a space and the instant in milliseconds.
pub(crate) const CYPHER_VALID_FROM: &str = "; // valid_from";

/// Split a trailing `marker` comment off `line`, returning the statement
/// with its `;` and the comment's value. The last occurrence counts, and only
/// when it ends the line (an empty value, if `accept` takes one) or a space
/// and an accepted value follow it to the end: a string value that happens to
/// hold the text is followed by more of the statement.
fn split_cypher_comment<'l>(
    line: &'l str,
    marker: &str,
    accept: impl Fn(&str) -> bool,
) -> (&'l str, Option<&'l str>) {
    let Some(at) = line.rfind(marker) else {
        return (line, None);
    };
    let rest = &line[at + marker.len()..];
    let value = if rest.is_empty() {
        ""
    } else {
        match rest.strip_prefix(' ') {
            Some(value) if !value.is_empty() => value,
            _ => return (line, None),
        }
    };
    if !accept(value) {
        return (line, None);
    }
    (&line[..=at], Some(value))
}

/// Split a trailing [`CYPHER_DISCRIMINATOR`] comment off `line`.
fn split_cypher_discriminator(line: &str) -> Result<(&str, Option<Vec<u8>>), RestoreError> {
    match split_cypher_comment(line, CYPHER_DISCRIMINATOR, |hex| {
        hex.bytes().all(|b| b.is_ascii_hexdigit())
    }) {
        (line, None) => Ok((line, None)),
        (line, Some(hex)) => Ok((line, Some(decode_hex(hex)?))),
    }
}

/// Split a trailing [`CYPHER_VALID_FROM`] comment off `line`.
fn split_cypher_valid_from(line: &str) -> (&str, Option<i64>) {
    match split_cypher_comment(line, CYPHER_VALID_FROM, |ms| ms.parse::<i64>().is_ok()) {
        (line, Some(ms)) => (line, ms.parse().ok()),
        (line, None) => (line, None),
    }
}

/// Decoded `(node_id, labels, properties)` from a cypher node statement.
type CypherNode = (u64, Vec<String>, Vec<(String, Value)>);
/// Decoded `(source_id, edge_type, target_id, properties)` from a cypher edge.
type CypherEdge = (u64, String, u64, Vec<(String, Value)>);

/// Whether a statement's pattern goes on past its first node.
fn is_cypher_edge(body: &str) -> bool {
    body.strip_prefix("(n")
        .map(|rest| rest.trim_start_matches(|c: char| c.is_ascii_digit()))
        .is_some_and(|rest| rest.starts_with(")-["))
}

/// The names `text` begins with, each after a ':' and in backticks where the
/// export quotes it, and what follows them.
fn cypher_names(text: &str) -> Result<(Vec<String>, &str), RestoreError> {
    let mut names = Vec::new();
    let mut rest = text.trim();
    while let Some(after) = rest.strip_prefix(':') {
        let after = after.trim_start();
        let (name, tail) = match after.strip_prefix('`') {
            Some(quoted) => backticked(quoted).ok_or_else(|| unterminated(text))?,
            None => {
                let end = after
                    .find(|c: char| c == ':' || c == '{' || c.is_whitespace())
                    .unwrap_or(after.len());
                (after[..end].to_owned(), &after[end..])
            }
        };
        if !name.is_empty() {
            names.push(name);
        }
        rest = tail.trim_start();
    }
    Ok((names, rest))
}

/// The name `quoted` begins with, past the backtick that opens it, and what
/// follows the one that closes it; `None` when none does. A backtick of the
/// name is written twice.
fn backticked(mut quoted: &str) -> Option<(String, &str)> {
    let mut name = String::new();
    loop {
        let (part, tail) = quoted.split_once('`')?;
        name.push_str(part);
        match tail.strip_prefix('`') {
            Some(more) => {
                name.push('`');
                quoted = more;
            }
            None => return Some((name, tail)),
        }
    }
}

fn unterminated(text: &str) -> RestoreError {
    RestoreError::InvalidFormat(format!("unterminated name: {text}"))
}

/// The properties that end a pattern's element: `{<props>}`, or nothing.
fn cypher_tail(rest: &str) -> Result<Vec<(String, Value)>, RestoreError> {
    if rest.is_empty() {
        return Ok(Vec::new());
    }
    let props = rest
        .strip_prefix('{')
        .and_then(|rest| rest.strip_suffix('}'))
        .ok_or_else(|| RestoreError::InvalidFormat(format!("malformed properties: {rest}")))?;
    parse_cypher_props(props)
}

/// Parse `(n<id>:<labels> {<props>})` or `(n<id>:<labels>)`.
fn parse_cypher_node(body: &str) -> Result<CypherNode, RestoreError> {
    let inner = body
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .ok_or_else(|| RestoreError::InvalidFormat(format!("malformed node: {body}")))?;
    let named = inner.trim().strip_prefix('n').ok_or_else(|| {
        RestoreError::InvalidFormat(format!("node var must start with n: {inner}"))
    })?;
    let id_end = named
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(named.len());
    let (id, rest) = named.split_at(id_end);
    let id: u64 = id
        .parse()
        .map_err(|_| RestoreError::InvalidFormat(format!("bad node id: {inner}")))?;
    // Labels may be absent.
    let (labels, rest) = cypher_names(rest)?;
    Ok((id, labels, cypher_tail(rest)?))
}

/// Parse `(n<src>)-[:<TYPE> {<props>}]->(n<tgt>)`.
fn parse_cypher_edge(body: &str) -> Result<CypherEdge, RestoreError> {
    let rel_open = body
        .find(")-[")
        .ok_or_else(|| RestoreError::InvalidFormat(format!("malformed edge: {body}")))?;
    // The last one: a name or a value may hold the text, the target does not.
    let rel_close = body
        .rfind("]->(")
        .ok_or_else(|| RestoreError::InvalidFormat(format!("malformed edge: {body}")))?;
    let src = parse_node_ref(&body[..rel_open + 1])?;
    let tgt_str = body[rel_close + 4..]
        .trim_end()
        .strip_suffix(')')
        .ok_or_else(|| RestoreError::InvalidFormat(format!("malformed edge target: {body}")))?;
    let tgt = parse_pid(tgt_str)?;
    // rel = `:<TYPE>` or `:<TYPE> {props}`.
    let rel = body.get(rel_open + 3..rel_close).unwrap_or_default();
    let (types, rest) = cypher_names(rel)?;
    let [edge_type] = <[String; 1]>::try_from(types)
        .map_err(|_| RestoreError::InvalidFormat(format!("edge without one type: {body}")))?;
    Ok((src, edge_type, tgt, cypher_tail(rest)?))
}

/// Parse `(n<id>)` -> id.
fn parse_node_ref(s: &str) -> Result<u64, RestoreError> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .ok_or_else(|| RestoreError::InvalidFormat(format!("malformed node ref: {s}")))?;
    parse_pid(inner.trim())
}

/// Parse `n<id>` -> id.
fn parse_pid(s: &str) -> Result<u64, RestoreError> {
    s.strip_prefix('n')
        .and_then(|d| d.trim().parse().ok())
        .ok_or_else(|| RestoreError::InvalidFormat(format!("bad node ref: {s}")))
}

/// Parse the properties `format_cypher_props` writes, `<name>: <json>` by
/// commas and without the braces: a name that is no plain identifier stands
/// in backticks, and a value is the JSON of a dump.
fn parse_cypher_props(text: &str) -> Result<Vec<(String, Value)>, RestoreError> {
    let bad = || RestoreError::InvalidFormat(format!("bad property: {text}"));
    let mut out = Vec::new();
    let mut rest = text.trim_start();
    if rest.is_empty() {
        return Ok(out);
    }
    loop {
        let (name, after) = match rest.strip_prefix('`') {
            Some(quoted) => {
                let (name, after) = backticked(quoted).ok_or_else(|| unterminated(text))?;
                (name, after.trim_start().strip_prefix(':').ok_or_else(bad)?)
            }
            None => {
                let (name, after) = rest.split_once(':').ok_or_else(bad)?;
                (name.trim_end().to_owned(), after)
            }
        };
        if name.is_empty() {
            return Err(bad());
        }
        let mut values = serde_json::Deserializer::from_str(after).into_iter::<serde_json::Value>();
        let json = match values.next() {
            Some(Ok(json)) => json,
            Some(Err(e)) => {
                return Err(RestoreError::Deserialization(format!(
                    "property value '{}': {e}",
                    after.trim_start()
                )));
            }
            None => return Err(bad()),
        };
        out.push((name, text_value::decode(&json)?));
        rest = after[values.byte_offset()..].trim_start();
        if rest.is_empty() {
            return Ok(out);
        }
        rest = rest.strip_prefix(',').ok_or_else(bad)?.trim_start();
    }
}

/// Restore from a Neo4j APOC cypher-export dump (`apoc.export.cypher.all`).
///
/// This is a structural parser, NOT a Cypher engine: it recognises the
/// statement shapes APOC emits and writes node/edge records straight to
/// storage, the same way [`restore_cypher`] does for our own dumps. APOC is
/// never executed (it is a Neo4j plugin that does not run correctly on a
/// sharded cluster).
///
/// Both APOC export modes are handled:
/// - **plain** (`useOptimizations: {type: "NONE"}`): one `CREATE (...)`
///   statement per node and a `MATCH (...), (...) CREATE (a)-[:T]->(b)`
///   per relationship. Node ids come from the `UNIQUE IMPORT ID` property.
/// - **unwind-batch** (APOC's default): `UNWIND [ {...}, ... ] AS row CREATE
///   (n{...: row._id}) SET n += row.properties` and the relationship variant.
///
/// Schema statements (`CREATE CONSTRAINT` / `CREATE INDEX` / `DROP ...`),
/// transaction markers (`:begin` / `:commit` / `BEGIN` / `COMMIT`), and the
/// `UNIQUE IMPORT LABEL` cleanup pass are skipped: CoordiNode rebuilds those
/// natively. Cypher functions / temporal literals in values are a hard error
/// (we import data, not evaluate Cypher).
fn restore_apoc_cypher<R: BufRead>(
    load: &mut Load<'_, '_>,
    options: &RestoreOptions<'_>,
    reader: &mut R,
) -> Result<(), RestoreError> {
    let shard_id = options.shard_id;
    let mut text = String::new();
    reader.read_to_string(&mut text)?;

    // Transaction markers sit on their own line with no `;`, so they would
    // otherwise glue onto the following statement and hide it. Drop them
    // before splitting; they carry no graph data.
    let filtered = text
        .lines()
        .filter(|l| {
            let u = l.trim().to_uppercase();
            !(matches!(u.as_str(), "BEGIN" | "COMMIT" | ":BEGIN" | ":COMMIT")
                || u.starts_with("SCHEMA AWAIT"))
        })
        .collect::<Vec<_>>()
        .join("\n");

    for stmt in split_statements(&filtered) {
        let stmt = stmt.trim();
        if stmt.is_empty() {
            continue;
        }
        apply_apoc_cypher_stmt(stmt, load, shard_id)?;
    }
    Ok(())
}

/// Classify and apply one APOC cypher statement.
fn apply_apoc_cypher_stmt(
    stmt: &str,
    load: &mut Load<'_, '_>,
    shard_id: u16,
) -> Result<(), RestoreError> {
    let upper = stmt.to_uppercase();

    // Transaction markers, schema DDL, and the import-label cleanup pass:
    // CoordiNode rebuilds schema natively, so these carry no graph data.
    let is_skippable = stmt.starts_with("//")
        || matches!(upper.as_str(), "BEGIN" | "COMMIT" | ":BEGIN" | ":COMMIT")
        || upper.starts_with("SCHEMA AWAIT")
        || upper.starts_with("CREATE CONSTRAINT")
        || upper.starts_with("DROP CONSTRAINT")
        || upper.starts_with("CREATE INDEX")
        || upper.starts_with("DROP INDEX")
        || upper.starts_with("CREATE RANGE INDEX")
        || upper.starts_with("CREATE TEXT INDEX")
        || upper.starts_with("CREATE POINT INDEX")
        || upper.starts_with("CREATE LOOKUP INDEX")
        || upper.starts_with("CREATE FULLTEXT INDEX")
        || upper.starts_with("CREATE VECTOR INDEX")
        || (upper.starts_with("MATCH (N:") && upper.contains("REMOVE"));
    if is_skippable {
        return Ok(());
    }

    if upper.starts_with("UNWIND") {
        apply_apoc_unwind(stmt, load, shard_id)
    } else if upper.starts_with("CREATE (") || upper.starts_with("CREATE(") {
        apply_apoc_plain_node(stmt, load, shard_id)
    } else if upper.starts_with("MATCH") && stmt.contains("]->") {
        apply_apoc_plain_rel(stmt, load)
    } else {
        // Unknown maintenance statement (e.g. a vendor-specific clause):
        // skip rather than fail; only CREATE/UNWIND carry graph data.
        Ok(())
    }
}

/// Apply an `UNWIND [...] AS row CREATE/MATCH ...` batch (node or relationship).
fn apply_apoc_unwind(
    stmt: &str,
    load: &mut Load<'_, '_>,
    shard_id: u16,
) -> Result<(), RestoreError> {
    let lb = stmt
        .find('[')
        .ok_or_else(|| RestoreError::InvalidFormat("UNWIND without a list".into()))?;
    let mut lit = CypherLit::new(&stmt[lb..]);
    let rows = lit.list()?;
    let rest = lit.rest();
    let rows = rows
        .as_array()
        .ok_or_else(|| RestoreError::InvalidFormat("UNWIND list is not an array".into()))?;

    if rest.contains("]->") {
        let edge_type = extract_reltype(&rest)?;
        for row in rows {
            let source = nested_id(row, "start")?;
            let target = nested_id(row, "end")?;
            let props = row.get("properties").and_then(|v| v.as_object());
            load.edge(&edge_type, |t, txn| {
                write_edge_record(t, txn, source, target, &edge_type, props)
            })?;
        }
    } else {
        let labels = extract_create_labels(&rest)?;
        for row in rows {
            let id = row
                .get("_id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| RestoreError::InvalidFormat("UNWIND node row missing _id".into()))?;
            let props = row.get("properties").and_then(|v| v.as_object());
            load.node(imported_node(shard_id, id, labels.clone(), props))?;
        }
    }
    Ok(())
}

/// `row["<side>"]["_id"]` as a `u64` (relationship endpoint).
fn nested_id(row: &serde_json::Value, side: &str) -> Result<u64, RestoreError> {
    row.get(side)
        .and_then(|s| s.get("_id"))
        .and_then(|v| v.as_u64())
        .ok_or_else(|| RestoreError::InvalidFormat(format!("UNWIND rel row missing {side}._id")))
}

/// Apply a plain `CREATE (:Labels {props, `UNIQUE IMPORT ID`: N});` node.
fn apply_apoc_plain_node(
    stmt: &str,
    load: &mut Load<'_, '_>,
    shard_id: u16,
) -> Result<(), RestoreError> {
    let body = stmt["CREATE".len()..].trim();
    let inner = body
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .ok_or_else(|| RestoreError::InvalidFormat(format!("malformed node: {stmt}")))?;
    let brace = first_brace(inner).ok_or_else(|| {
        RestoreError::InvalidFormat(format!("node without UNIQUE IMPORT ID props: {stmt}"))
    })?;
    let labels = parse_label_list(&inner[..brace]);
    let map = CypherLit::new(&inner[brace..]).map()?;
    let mut obj = map
        .as_object()
        .cloned()
        .ok_or_else(|| RestoreError::InvalidFormat("node props not a map".into()))?;
    let id = obj
        .remove("UNIQUE IMPORT ID")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| {
            RestoreError::InvalidFormat(
                "plain node missing `UNIQUE IMPORT ID` (constraint-keyed nodes are not supported)"
                    .into(),
            )
        })?;
    load.node(imported_node(shard_id, id, labels, Some(&obj)))
}

/// Apply a plain `MATCH (a{id:X}), (b{id:Y}) CREATE (a)-[:T {props}]->(b);`.
fn apply_apoc_plain_rel(stmt: &str, load: &mut Load<'_, '_>) -> Result<(), RestoreError> {
    let cpos = find_top_keyword(stmt, "CREATE")
        .ok_or_else(|| RestoreError::InvalidFormat(format!("rel without CREATE: {stmt}")))?;
    let (match_part, create_part) = stmt.split_at(cpos);
    let ids = extract_import_ids(match_part);
    if ids.len() != 2 {
        return Err(RestoreError::InvalidFormat(format!(
            "expected 2 UNIQUE IMPORT IDs in MATCH, got {}: {stmt}",
            ids.len()
        )));
    }
    let edge_type = extract_reltype(create_part)?;
    let props = extract_rel_props(create_part)?;
    let (source, target) = (ids[0], ids[1]);
    load.edge(&edge_type, |t, txn| {
        write_edge_record(t, txn, source, target, &edge_type, props.as_ref())
    })
}

/// Pull the relationship type out of a `-[var:`TYPE` {props}]->` pattern.
fn extract_reltype(s: &str) -> Result<String, RestoreError> {
    let open = s
        .find("-[")
        .ok_or_else(|| RestoreError::InvalidFormat("missing relationship pattern".into()))?;
    let close = s[open..]
        .find("]->")
        .map(|i| open + i)
        .ok_or_else(|| RestoreError::InvalidFormat("missing `]->`".into()))?;
    let inner = &s[open + 2..close];
    let colon = inner
        .find(':')
        .ok_or_else(|| RestoreError::InvalidFormat("relationship missing type".into()))?;
    Ok(strip_label_token(&inner[colon + 1..]))
}

/// Properties of a `-[var:`TYPE` {props}]->` pattern, if any.
fn extract_rel_props(
    s: &str,
) -> Result<Option<serde_json::Map<String, serde_json::Value>>, RestoreError> {
    let open = s
        .find("-[")
        .ok_or_else(|| RestoreError::InvalidFormat("missing relationship pattern".into()))?;
    let close = s[open..]
        .find("]->")
        .map(|i| open + i)
        .ok_or_else(|| RestoreError::InvalidFormat("missing `]->`".into()))?;
    let inner = &s[open + 2..close];
    match first_brace(inner) {
        Some(b) => Ok(CypherLit::new(&inner[b..]).map()?.as_object().cloned()),
        None => Ok(None),
    }
}

/// Labels of a `CREATE (var:`L1`:`L2` ...)` clause inside a larger statement.
fn extract_create_labels(s: &str) -> Result<Vec<String>, RestoreError> {
    let open = s
        .find("CREATE (")
        .map(|i| i + "CREATE (".len())
        .or_else(|| s.find("CREATE(").map(|i| i + "CREATE(".len()))
        .ok_or_else(|| RestoreError::InvalidFormat("UNWIND batch without CREATE".into()))?;
    let head_end = s[open..]
        .find(['{', ')'])
        .map(|i| open + i)
        .unwrap_or(s.len());
    Ok(parse_label_list(&s[open..head_end]))
}

/// Every integer following a `UNIQUE IMPORT ID` occurrence, in order. Used to
/// read both relationship endpoints out of a plain `MATCH ..., ...` head.
fn extract_import_ids(s: &str) -> Vec<u64> {
    const NEEDLE: &str = "UNIQUE IMPORT ID";
    let mut ids = Vec::new();
    let mut from = 0;
    while let Some(p) = s[from..].find(NEEDLE) {
        let after = from + p + NEEDLE.len();
        if let Some(colon) = s[after..].find(':') {
            let num: String = s[after + colon + 1..]
                .trim_start()
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            if let Ok(n) = num.parse::<u64>() {
                ids.push(n);
            }
        }
        from = after;
    }
    ids
}

/// Split `head` (`var:`L1`:`L2``) into labels, dropping the leading variable
/// and the synthetic `UNIQUE IMPORT LABEL`.
fn parse_label_list(head: &str) -> Vec<String> {
    let mut segs = Vec::new();
    let mut buf = String::new();
    let mut in_bt = false;
    for c in head.chars() {
        match c {
            '`' => {
                in_bt = !in_bt;
                buf.push(c);
            }
            ':' if !in_bt => segs.push(std::mem::take(&mut buf)),
            _ => buf.push(c),
        }
    }
    segs.push(buf);
    segs.into_iter()
        .skip(1) // first segment is the node variable, not a label
        .map(|s| s.trim().trim_matches('`').to_string())
        .filter(|s| !s.is_empty() && s != "UNIQUE IMPORT LABEL")
        .collect()
}

/// A single label/type token: backtick-quoted `` `Name` `` or bare, stopping
/// at whitespace or `{`.
fn strip_label_token(s: &str) -> String {
    let s = s.trim();
    if let Some(rest) = s.strip_prefix('`')
        && let Some(end) = rest.find('`')
    {
        return rest[..end].to_string();
    }
    s.split(|c: char| c.is_whitespace() || c == '{')
        .next()
        .unwrap_or("")
        .to_string()
}

/// Byte index of the first `{` not inside a quoted run, or None.
fn first_brace(s: &str) -> Option<usize> {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' | '`' => quote = Some(c),
            '{' => return Some(i),
            _ => {}
        }
    }
    None
}

/// Byte index of `kw` at bracket-depth 0 outside any quoted run, or None.
fn find_top_keyword(s: &str, kw: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' | '`' => quote = Some(c),
            '[' | '{' | '(' => depth += 1,
            ']' | '}' | ')' => depth -= 1,
            _ if depth == 0 && s[i..].starts_with(kw) => return Some(i),
            _ => {}
        }
    }
    None
}

/// Split a cypher script into statements on top-level `;`, honoring quoted
/// runs (`"`, `'`, `` ` ``) and `()` / `[]` / `{}` nesting.
fn split_statements(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for c in text.chars() {
        if let Some(q) = quote {
            buf.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' | '`' => {
                quote = Some(c);
                buf.push(c);
            }
            '[' | '{' | '(' => {
                depth += 1;
                buf.push(c);
            }
            ']' | '}' | ')' => {
                depth -= 1;
                buf.push(c);
            }
            ';' if depth == 0 => out.push(std::mem::take(&mut buf)),
            _ => buf.push(c),
        }
    }
    if !buf.trim().is_empty() {
        out.push(buf);
    }
    out
}

/// A minimal recursive parser for the Cypher literal subset APOC emits: maps
/// with backtick / bare / quoted keys, lists, double/single-quoted strings,
/// numbers, `true`/`false`/`null`, and arbitrary nesting. It does NOT evaluate
/// Cypher functions (`datetime(...)` etc.) — such a value is a hard error,
/// because this path imports data, it does not execute Cypher.
struct CypherLit {
    chars: Vec<char>,
    pos: usize,
}

impl CypherLit {
    fn new(s: &str) -> Self {
        Self {
            chars: s.chars().collect(),
            pos: 0,
        }
    }

    /// Remaining unconsumed input (after a `list`/`map` parse).
    fn rest(&self) -> String {
        self.chars[self.pos..].iter().collect()
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn advance(&mut self) -> Option<char> {
        let c = self.chars.get(self.pos).copied();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(c) if c.is_whitespace()) {
            self.pos += 1;
        }
    }

    fn err(msg: impl Into<String>) -> RestoreError {
        RestoreError::InvalidFormat(format!("cypher literal: {}", msg.into()))
    }

    fn expect(&mut self, c: char) -> Result<(), RestoreError> {
        self.skip_ws();
        if self.peek() == Some(c) {
            self.pos += 1;
            Ok(())
        } else {
            Err(Self::err(format!("expected '{c}'")))
        }
    }

    fn value(&mut self) -> Result<serde_json::Value, RestoreError> {
        self.skip_ws();
        match self.peek() {
            Some('{') => self.map(),
            Some('[') => self.list(),
            Some('"') | Some('\'') => Ok(serde_json::Value::String(self.string()?)),
            Some(c) if c == '-' || c == '+' || c.is_ascii_digit() => self.number(),
            Some(_) => self.bareword(),
            None => Err(Self::err("unexpected end")),
        }
    }

    fn map(&mut self) -> Result<serde_json::Value, RestoreError> {
        self.expect('{')?;
        let mut obj = serde_json::Map::new();
        loop {
            self.skip_ws();
            match self.peek() {
                Some('}') => {
                    self.pos += 1;
                    break;
                }
                None => return Err(Self::err("unterminated map")),
                _ => {}
            }
            let key = self.key()?;
            self.expect(':')?;
            let val = self.value()?;
            obj.insert(key, val);
            self.skip_ws();
            match self.advance() {
                Some(',') => {}
                Some('}') => break,
                _ => return Err(Self::err("expected ',' or '}'")),
            }
        }
        Ok(serde_json::Value::Object(obj))
    }

    fn list(&mut self) -> Result<serde_json::Value, RestoreError> {
        self.expect('[')?;
        let mut arr = Vec::new();
        loop {
            self.skip_ws();
            match self.peek() {
                Some(']') => {
                    self.pos += 1;
                    break;
                }
                None => return Err(Self::err("unterminated list")),
                _ => {}
            }
            arr.push(self.value()?);
            self.skip_ws();
            match self.advance() {
                Some(',') => {}
                Some(']') => break,
                _ => return Err(Self::err("expected ',' or ']'")),
            }
        }
        Ok(serde_json::Value::Array(arr))
    }

    /// A map key: backtick-quoted, string-quoted, or a bare identifier.
    fn key(&mut self) -> Result<String, RestoreError> {
        self.skip_ws();
        match self.peek() {
            Some('`') => self.backtick(),
            Some('"') | Some('\'') => self.string(),
            Some(_) => {
                let start = self.pos;
                while let Some(c) = self.peek() {
                    if c.is_whitespace() || c == ':' {
                        break;
                    }
                    self.pos += 1;
                }
                if self.pos == start {
                    return Err(Self::err("empty key"));
                }
                Ok(self.chars[start..self.pos].iter().collect())
            }
            None => Err(Self::err("expected key")),
        }
    }

    fn backtick(&mut self) -> Result<String, RestoreError> {
        self.expect('`')?;
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c == '`' {
                let s: String = self.chars[start..self.pos].iter().collect();
                self.pos += 1;
                return Ok(s);
            }
            self.pos += 1;
        }
        Err(Self::err("unterminated backtick"))
    }

    fn string(&mut self) -> Result<String, RestoreError> {
        let quote = self.advance().ok_or_else(|| Self::err("expected string"))?;
        let mut out = String::new();
        while let Some(c) = self.advance() {
            if c == '\\' {
                match self.advance() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some('b') => out.push('\u{8}'),
                    Some('f') => out.push('\u{c}'),
                    Some('u') => {
                        let mut code = 0u32;
                        for _ in 0..4 {
                            let h = self.advance().ok_or_else(|| Self::err("bad \\u escape"))?;
                            code = code * 16
                                + h.to_digit(16).ok_or_else(|| Self::err("bad \\u hex"))?;
                        }
                        out.push(char::from_u32(code).ok_or_else(|| Self::err("bad codepoint"))?);
                    }
                    Some(other) => out.push(other),
                    None => return Err(Self::err("dangling escape")),
                }
            } else if c == quote {
                return Ok(out);
            } else {
                out.push(c);
            }
        }
        Err(Self::err("unterminated string"))
    }

    fn number(&mut self) -> Result<serde_json::Value, RestoreError> {
        let start = self.pos;
        if matches!(self.peek(), Some('+') | Some('-')) {
            self.pos += 1;
        }
        let mut is_float = false;
        while let Some(c) = self.peek() {
            match c {
                '0'..='9' => self.pos += 1,
                '.' | 'e' | 'E' => {
                    is_float = true;
                    self.pos += 1;
                }
                '+' | '-' => self.pos += 1, // exponent sign
                _ => break,
            }
        }
        let s: String = self.chars[start..self.pos].iter().collect();
        if is_float {
            let f: f64 = s
                .parse()
                .map_err(|_| Self::err(format!("bad number '{s}'")))?;
            serde_json::Number::from_f64(f)
                .map(serde_json::Value::Number)
                .ok_or_else(|| Self::err("non-finite number"))
        } else {
            let i: i64 = s
                .parse()
                .map_err(|_| Self::err(format!("bad integer '{s}'")))?;
            Ok(serde_json::Value::Number(i.into()))
        }
    }

    fn bareword(&mut self) -> Result<serde_json::Value, RestoreError> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_alphanumeric() || c == '_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let word: String = self.chars[start..self.pos].iter().collect();
        match word.to_lowercase().as_str() {
            "true" => Ok(serde_json::Value::Bool(true)),
            "false" => Ok(serde_json::Value::Bool(false)),
            "null" => Ok(serde_json::Value::Null),
            _ => Err(Self::err(format!(
                "unsupported value '{word}' (cypher functions and temporals are not imported)"
            ))),
        }
    }
}

/// Restore from a Hetionet "hetnet" JSON document (the dhimmel/hetio source
/// format that the `hetnetpy` library turns into a Neo4j graph). The document
/// is a single object: `{nodes: [{kind, identifier, name, data}], edges:
/// [{source_id: [kind, id], target_id: [kind, id], kind, data}]}`.
///
/// Node identity is a `(kind, identifier)` pair (identifier may be a string or
/// an integer), so this mints a sequential node id per node and resolves edge
/// endpoints through that map. `kind` becomes the node label / relationship
/// type; `name` and `data` become properties. This mirrors what hetnetpy does
/// when it writes the hetnet into Neo4j, so the dataset loads straight from the
/// JSON with no Neo4j round trip.
fn restore_hetio_json<R: BufRead>(
    load: &mut Load<'_, '_>,
    options: &RestoreOptions<'_>,
    reader: &mut R,
) -> Result<(), RestoreError> {
    use serde::Deserialize;

    let RestoreOptions {
        shard_id,
        only_labels,
        ..
    } = *options;

    #[derive(Deserialize)]
    struct HetNode {
        kind: String,
        identifier: serde_json::Value,
        #[serde(default)]
        name: Option<serde_json::Value>,
        #[serde(default)]
        data: serde_json::Map<String, serde_json::Value>,
    }
    #[derive(Deserialize)]
    struct HetEdge {
        source_id: (String, serde_json::Value),
        target_id: (String, serde_json::Value),
        kind: String,
        #[serde(default)]
        data: serde_json::Map<String, serde_json::Value>,
    }
    #[derive(Deserialize)]
    struct HetnetDoc {
        nodes: Vec<HetNode>,
        edges: Vec<HetEdge>,
    }

    let doc: HetnetDoc = serde_json::from_reader(reader)
        .map_err(|e| RestoreError::Deserialization(format!("hetnet json: {e}")))?;

    let mut id_map: std::collections::HashMap<(String, String), u64> =
        std::collections::HashMap::with_capacity(doc.nodes.len());

    for (idx, n) in doc.nodes.iter().enumerate() {
        let id = idx as u64;
        // Selective restore: a node whose kind is filtered out is never added to
        // the id map, so edges referencing it resolve to None and drop below.
        if let Some(filter) = only_labels
            && !filter.contains(&n.kind)
        {
            continue;
        }
        id_map.insert((n.kind.clone(), ident_key(&n.identifier)), id);
        let mut props = n.data.clone();
        if let Some(name) = &n.name {
            props.insert("name".to_string(), name.clone());
        }
        props.insert("identifier".to_string(), n.identifier.clone());
        load.node(imported_node(
            shard_id,
            id,
            vec![n.kind.clone()],
            Some(&props),
        ))?;
    }

    for e in &doc.edges {
        let src = id_map.get(&(e.source_id.0.clone(), ident_key(&e.source_id.1)));
        let tgt = id_map.get(&(e.target_id.0.clone(), ident_key(&e.target_id.1)));
        let (Some(&src), Some(&tgt)) = (src, tgt) else {
            // Endpoint not present in the node set: skip the dangling edge.
            continue;
        };
        let props = if e.data.is_empty() {
            None
        } else {
            Some(&e.data)
        };
        load.edge(&e.kind, |t, txn| {
            write_edge_record(t, txn, src, tgt, &e.kind, props)
        })?;
    }
    Ok(())
}

/// Canonical string key for a hetnet identifier (string or integer) so a node
/// and the edge endpoints that reference it resolve to the same map entry.
fn ident_key(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
