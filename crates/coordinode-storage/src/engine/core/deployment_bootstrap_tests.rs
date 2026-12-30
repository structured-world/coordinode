//! The open settles the deployment's records before it reads the routes, the
//! closure ledger or anything else the rest of the open depends on: a tree
//! whose rebuild was cut short, or that an open salvaged with loss, is
//! rebuilt or its own records proved, and refused otherwise. An absent key in
//! such a tree is never read as a fresh store.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::{
    REBUILD_INTENT_DIR, RebuildTarget, StorageEngine, read_kept_rows, read_rebuild_intents,
};
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::partition::Partition;
use crate::engine::rebuild::{Rebuild, RebuildRefusal};
use crate::engine::routing::PartitionRouting;
use crate::engine::scope::TreeId;
use crate::error::{StorageError, StorageResult};
use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_core::txn::timestamp::TimestampOracle;
use lsm_tree::AbstractTree;

fn endpoint(id: &str, dir: &Path, tier: Tier) -> EndpointConfig {
    EndpointConfig::new(id, dir, Media::Hdd, Durability::Durable, tier)
}

/// A store over `endpoints`, with no background rewrite of its tables: the
/// faults below address tables on disk.
fn config_of(endpoints: Vec<EndpointConfig>) -> StorageConfig {
    let mut config = StorageConfig::with_endpoints(endpoints);
    config.compaction_workers = 0;
    config
}

fn open_journaled(config: &StorageConfig) -> StorageResult<StorageEngine> {
    StorageEngine::open_embedded(config, Arc::new(TimestampOracle::new()))
}

fn commit(engine: &StorageEngine, ts: u64, key: &[u8], value: &[u8]) {
    commit_to(engine, PartitionId::Node, ts, key, value);
}

fn commit_to(engine: &StorageEngine, partition: PartitionId, ts: u64, key: &[u8], value: &[u8]) {
    engine
        .commit_journaled(
            &crate::engine::scope::store_unit([Mutation::Put {
                partition,
                key: key.to_vec(),
                value: value.to_vec(),
            }]),
            ts,
        )
        .expect("commit");
}

fn routing_key(part: Partition) -> Vec<u8> {
    format!("meta:routing:{}", part.name()).into_bytes()
}

fn read(engine: &StorageEngine, part: Partition, key: &[u8]) -> Option<Vec<u8>> {
    engine
        .get(part, key)
        .expect("read")
        .map(|value| value.to_vec())
}

/// The directory of the deployment tree under an endpoint or a checkpoint.
fn records_dir() -> std::path::PathBuf {
    TreeId::system(Partition::Deployment).dir()
}

/// The ids of the tables the open deployment tree's version holds. A table's
/// file is named by its id; a file name alone is reused across opens.
fn records_table_ids(engine: &StorageEngine) -> HashSet<u64> {
    engine
        .tree(Partition::Deployment)
        .expect("the deployment tree")
        .current_version()
        .iter_tables()
        .map(lsm_tree::Table::id)
        .collect()
}

/// Flip a byte of the data section of each deployment table under
/// `endpoint` named in `victims`, writing a new file in its place, so a
/// checkpoint sharing the old one by a hard link keeps it whole.
pub(super) fn damage_records_tables(endpoint: &Path, victims: &HashSet<u64>) -> usize {
    let dir = endpoint.join(records_dir()).join("tables");
    let mut damaged = 0;
    for id in victims {
        let path = dir.join(id.to_string());
        let mut bytes = std::fs::read(&path).expect("read table");
        let archive = lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes))
            .expect("read the table layout");
        let data = archive.toc().section(b"data").expect("data section");
        assert!(data.len() > 0, "the victim holds a data block");
        let offset = usize::try_from(data.pos()).expect("data position");
        bytes[offset] ^= 0xFF;
        std::fs::remove_file(&path).expect("unlink the table");
        std::fs::write(&path, &bytes).expect("write the damaged table");
        damaged += 1;
    }
    damaged
}

/// Put the deployment tree's journal coverage record in a table that holds
/// nothing else and return the table's id: damaged, it takes the record and
/// leaves the store's own records readable.
pub(super) fn coverage_record_table(engine: &StorageEngine) -> HashSet<u64> {
    use crate::engine::coverage::{Domain, encode_base};
    engine
        .persist_partition(Partition::Deployment)
        .expect("flush the records");
    let others = records_table_ids(engine);
    engine
        .tree(Partition::Deployment)
        .expect("the deployment tree")
        .insert(
            Domain::Journal.base_key(),
            encode_base(0, &[]),
            engine.next_seqno(),
        );
    engine
        .persist_partition(Partition::Deployment)
        .expect("flush the coverage record");
    let own = &records_table_ids(engine) - &others;
    assert_eq!(own.len(), 1, "the record is in a table of its own");
    own
}

/// Remove the deployment tree's manifest snapshots and edit logs under
/// `endpoint`, its tables left in place: the next open repairs the tree.
fn lose_records_manifest(endpoint: &Path) {
    lose_manifest(&endpoint.join(records_dir()));
}

/// Remove the manifest snapshots and edit logs of the tree in `dir`.
pub(super) fn lose_manifest(dir: &Path) {
    let numbered = |rest: Option<&str>| {
        rest.is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()))
    };
    let mut lost = 0;
    for entry in std::fs::read_dir(dir)
        .expect("read the tree's dir")
        .flatten()
    {
        let name = entry.file_name().to_string_lossy().into_owned();
        if numbered(name.strip_prefix('v')) || numbered(name.strip_prefix("edits-")) {
            std::fs::remove_file(entry.path()).expect("remove a manifest file");
            lost += 1;
        }
    }
    assert!(lost > 0, "no manifest file in {}", dir.display());
}

/// A rebuild of the deployment's records cut short after its clear leaves
/// the routes of the other trees nowhere in the tree. The next open takes
/// them from what the rebuild kept before the clear, so every tree opens
/// where its tables are and the store's own records written last are there:
/// a store whose routes differ from the default for its endpoints (an
/// endpoint added after the store was created) finds its node row again.
/// Read from the cleared tree, the routes were absent and the open wrote the
/// default in their place.
#[test]
fn an_interrupted_records_rebuild_keeps_the_routes_of_the_other_trees() {
    let root = tempfile::TempDir::new().expect("tempdir");
    let (a, b) = (root.path().join("a"), root.path().join("b"));
    std::fs::create_dir_all(&a).expect("dir a");
    std::fs::create_dir_all(&b).expect("dir b");
    {
        let engine =
            open_journaled(&config_of(vec![endpoint("a", &a, Tier::Warm)])).expect("create");
        commit(&engine, 10, b"node:0:00000001", b"first");
        engine.persist().expect("persist");
    }
    let both = config_of(vec![
        endpoint("a", &a, Tier::Warm),
        endpoint("b", &b, Tier::Hot),
    ]);
    let routes = {
        let engine = open_journaled(&both).expect("open with an endpoint added");
        let routes = engine
            .get(Partition::Deployment, &routing_key(Partition::Node))
            .expect("read the node routes")
            .expect("the node routes are stored");
        let default = rmp_serde::to_vec(&PartitionRouting::default_for_endpoints(&both.endpoints))
            .expect("encode the default");
        assert_ne!(
            routes.as_ref(),
            default.as_slice(),
            "the store's routes must differ from the default for this to test anything"
        );
        engine
            .put(Partition::Deployment, b"meta:probe", b"written last")
            .expect("a record of the store's own");
        let records = engine
            .tree(Partition::Deployment)
            .expect("the deployment tree")
            .clone();
        assert!(
            engine
                .clear_partition_with(Partition::Deployment, &records, || {
                    Err(StorageError::Io("cut short".into()))
                })
                .is_err()
        );
        routes
    };

    let engine = open_journaled(&both).expect("reopen");
    assert_eq!(
        engine
            .get(Partition::Deployment, &routing_key(Partition::Node))
            .expect("read the node routes")
            .as_deref(),
        Some(routes.as_ref()),
        "the open replaced the store's routes"
    );
    assert_eq!(
        engine
            .get(Partition::Deployment, b"meta:probe")
            .expect("read the record")
            .as_deref(),
        Some(&b"written last"[..]),
        "the store's own record written last is gone"
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:00000001")
            .expect("read the node row")
            .as_deref(),
        Some(&b"first"[..]),
        "the node tree opened elsewhere than its tables"
    );
    assert_eq!(
        engine.pending_rebuilds().expect("intents"),
        [TreeId::system(Partition::Deployment)],
        "with no checkpoint the rebuild stays owed"
    );
}

/// Apply Raft entry `index` as the apply path does: its commit, the closure
/// records it plans with its coverage, then the plan installed.
fn closure_entry(engine: &StorageEngine, index: u64, commits: &[u64], below: u64) {
    for &ts in commits {
        engine.note_raft_effects(ts);
        engine.note_raft_applied(index, ts);
    }
    if let Some((records, at)) = engine
        .closure_record(below, index, false)
        .expect("plan the closure records")
    {
        engine
            .apply_raft_proposal(&records, at, index, 0, |_| false)
            .expect("write the closure records");
    }
    engine
        .raise_closure_frontier(below, index)
        .expect("install the plan");
}

/// An open whose salvage of the deployment tree lost the closure ledger's
/// records, the store's routes intact in an older table, is refused: the
/// ledger is not read as absent, and nothing the open would initialise is
/// written. Read from the salvaged tree, the head was absent and the store
/// opened as if no prefix of its log had a commit ceiling.
#[test]
fn a_salvage_that_lost_the_closure_ledger_refuses_the_open() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let config = config_of(vec![endpoint("default", dir.path(), Tier::Warm)]);
    {
        let engine = StorageEngine::open(&config).expect("create");
        engine.persist().expect("persist the routes");
    }
    let ledger_tables = {
        let engine = StorageEngine::open(&config).expect("open");
        let with_routes = records_table_ids(&engine);
        assert!(!with_routes.is_empty(), "the routes are in a table");
        for index in 1..=5 {
            closure_entry(&engine, index, &[index * 10], 0);
        }
        closure_entry(&engine, 6, &[], 51);
        assert_eq!(engine.closure_frontier(), 51, "the ledger closed the log");
        engine.persist().expect("persist the ledger");
        &records_table_ids(&engine) - &with_routes
    };
    assert_eq!(
        damage_records_tables(dir.path(), &ledger_tables),
        1,
        "the ledger is in a table of its own"
    );
    lose_records_manifest(dir.path());

    match StorageEngine::open(&config) {
        Ok(engine) => panic!(
            "opened without its closure ledger: frontier {}",
            engine.closure_frontier()
        ),
        Err(StorageError::DeploymentRecoveryRefused(RebuildRefusal::LocalStateLost)) => {}
        Err(e) => panic!("refused for another reason: {e}"),
    }
    // The salvage that ran before the refusal set the unreadable table
    // aside; the refusal itself writes nothing, so the next open finds the
    // tree's tables as this one left them (the tree rewrites only its own
    // manifest when it opens) and refuses again.
    let tables = dir.path().join(records_dir()).join("tables");
    let refused = tree_files(&tables);
    assert!(matches!(
        StorageEngine::open(&config),
        Err(StorageError::DeploymentRecoveryRefused(
            RebuildRefusal::LocalStateLost
        ))
    ));
    assert_eq!(
        tree_files(&tables),
        refused,
        "a refused open changed the deployment tree's tables"
    );
}

/// Every file under `dir` but its lock, with its bytes.
fn tree_files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(at) = stack.pop() {
        for entry in std::fs::read_dir(&at).expect("read dir").flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if entry.file_name() != "LOCK" {
                let bytes = std::fs::read(&path).expect("read file");
                files.insert(path, bytes);
            }
        }
    }
    files
}

/// A journaled store whose routes differ from the default for its endpoints
/// (a hot endpoint `b` added to a store created on a warm `a`), with a
/// checkpoint between two writes of the deployment's records, journaled
/// writes after it and, when `late_record`, a record of its own written after
/// it as well.
struct Checkpointed {
    root: tempfile::TempDir,
    config: StorageConfig,
    routes: Vec<u8>,
    checkpoint: PathBuf,
    /// Every row the store holds, by partition and key.
    rows: Vec<(Partition, &'static [u8], &'static [u8])>,
}

impl Checkpointed {
    fn new(late_record: bool) -> Self {
        let root = tempfile::TempDir::new().expect("tempdir");
        let (a, b) = (root.path().join("a"), root.path().join("b"));
        std::fs::create_dir_all(&a).expect("dir a");
        std::fs::create_dir_all(&b).expect("dir b");
        {
            let engine =
                open_journaled(&config_of(vec![endpoint("a", &a, Tier::Warm)])).expect("create");
            commit(&engine, 10, b"node:0:00000001", b"first");
            engine.persist().expect("persist");
        }
        let config = config_of(vec![
            endpoint("a", &a, Tier::Warm),
            endpoint("b", &b, Tier::Hot),
        ]);
        let checkpoint = crate::engine::rebuild::checkpoint_root(&a).join(format!(
            "{}{:020}",
            crate::engine::rebuild::CHECKPOINT_PREFIX,
            0
        ));
        let routes = {
            let engine = open_journaled(&config).expect("open with an endpoint added");
            let routes = read(
                &engine,
                Partition::Deployment,
                &routing_key(Partition::Node),
            )
            .expect("the node routes are stored");
            let default =
                rmp_serde::to_vec(&PartitionRouting::default_for_endpoints(&config.endpoints))
                    .expect("encode the default");
            assert_ne!(routes, default, "the routes must differ from the default");
            commit_to(
                &engine,
                PartitionId::Deployment,
                20,
                b"catalog:x",
                b"before",
            );
            engine.create_checkpoint(&checkpoint).expect("checkpoint");
            commit_to(&engine, PartitionId::Deployment, 30, b"catalog:x", b"after");
            commit_to(&engine, PartitionId::Deployment, 40, b"catalog:y", b"tail");
            commit(&engine, 50, b"node:0:00000002", b"second");
            if late_record {
                engine
                    .put(Partition::Deployment, b"meta:probe", b"written last")
                    .expect("a record of the store's own");
            }
            engine.persist().expect("persist");
            routes
        };
        let mut rows = vec![
            (Partition::Deployment, &b"catalog:x"[..], &b"after"[..]),
            (Partition::Deployment, b"catalog:y", b"tail"),
            (Partition::Node, b"node:0:00000001", b"first"),
            (Partition::Node, b"node:0:00000002", b"second"),
        ];
        if late_record {
            rows.push((Partition::Deployment, b"meta:probe", b"written last"));
        }
        Self {
            root,
            config,
            routes,
            checkpoint,
            rows,
        }
    }

    fn primary(&self) -> PathBuf {
        self.root.path().join("a")
    }

    /// Clear the deployment tree as a rebuild does, and stop right after.
    fn cut_a_records_rebuild_short(&self) {
        let engine = open_journaled(&self.config).expect("open");
        let records = engine
            .tree(Partition::Deployment)
            .expect("the deployment tree")
            .clone();
        assert!(
            engine
                .clear_partition_with(Partition::Deployment, &records, || {
                    Err(StorageError::Io("cut short".into()))
                })
                .is_err()
        );
    }

    /// The store, opened, holds its routes and every row, owes no rebuild
    /// and no repair, and left no staged copy behind.
    fn assert_whole(&self, engine: &StorageEngine) {
        assert_eq!(
            read(engine, Partition::Deployment, &routing_key(Partition::Node)).as_deref(),
            Some(self.routes.as_slice()),
            "the store's routes"
        );
        for &(part, key, value) in &self.rows {
            assert_eq!(
                read(engine, part, key).as_deref(),
                Some(value),
                "{} {}",
                part.name(),
                key.escape_ascii()
            );
        }
        assert!(engine.pending_rebuilds().expect("intents").is_empty());
        assert!(
            engine.open_repairs().is_empty(),
            "{:?}",
            engine.open_repairs()
        );
        assert!(!self.primary().join("deployment-source").exists());
    }
}

/// A rebuild of the deployment's records cut short after its clear is
/// finished by the next open from the latest checkpoint and the journal,
/// before anything reads the tree: the routes (which differ from the
/// default) and the record of its own written after the checkpoint come from
/// what the rebuild kept, the rows from the checkpoint and the journal. The
/// checkpoint is read, not opened: its files are as they were. A second open
/// finds a whole tree and nothing owed.
#[test]
fn a_cut_short_records_rebuild_is_finished_from_the_checkpoint() {
    let store = Checkpointed::new(true);
    let checkpoint = tree_files(&store.checkpoint);
    store.cut_a_records_rebuild_short();

    {
        let engine = open_journaled(&store.config).expect("reopen");
        store.assert_whole(&engine);
    }
    assert_eq!(
        tree_files(&store.checkpoint),
        checkpoint,
        "the open changed the checkpoint"
    );
    let engine = open_journaled(&store.config).expect("open again");
    store.assert_whole(&engine);
}

/// The next checkpoint got no further than its directory: the records are
/// rebuilt from the finished one before it. Bug prevented: the unfinished one
/// was taken for the latest, and the store did not open.
#[test]
fn a_records_rebuild_passes_over_a_checkpoint_cut_short() {
    let store = Checkpointed::new(true);
    store.cut_a_records_rebuild_short();
    let root = crate::engine::rebuild::checkpoint_root(&store.primary());
    let cut_short = format!("{}{:020}", crate::engine::rebuild::CHECKPOINT_PREFIX, 1);
    std::fs::create_dir(root.join(cut_short)).expect("cut short");

    for nth in 0..2 {
        let engine = open_journaled(&store.config)
            .unwrap_or_else(|e| unreachable!("open {nth}: refused: {e}"));
        store.assert_whole(&engine);
    }
}

/// A rebuild at the open that fails after its clear leaves the rebuild owed
/// with the records it keeps, and no copy of the checkpoint's tree; the next
/// open finishes it. A crash at the same point removes nothing: what it
/// leaves of the copy does not stop the next open either.
#[test]
fn a_rebuild_at_the_open_cut_short_is_finished_by_the_next_open() {
    let store = Checkpointed::new(true);
    store.cut_a_records_rebuild_short();

    super::deployment_bootstrap::CUT_AFTER_CLEAR.store(true, std::sync::atomic::Ordering::Release);
    assert!(
        open_journaled(&store.config).is_err(),
        "the cut did not stop the open"
    );
    assert_eq!(
        read_rebuild_intents(&store.primary())
            .expect("intents")
            .trees,
        [TreeId::system(Partition::Deployment)],
        "the rebuild is no longer owed"
    );
    let staging = store.primary().join("deployment-source");
    assert!(
        !staging.exists(),
        "the copy of the failed rebuild was left behind"
    );

    // What a crash leaves: a file of the copy, cut short, under the name the
    // next copy gives it.
    let copied = tree_files(&store.checkpoint.join(records_dir()))
        .into_keys()
        .next()
        .expect("a file of the checkpoint's deployment tree");
    let left = staging.join(
        copied
            .strip_prefix(&store.checkpoint)
            .expect("under the checkpoint"),
    );
    std::fs::create_dir_all(left.parent().expect("the file's dir")).expect("dir of the copy");
    std::fs::write(&left, b"cut").expect("write what a crash left");

    let engine = open_journaled(&store.config).expect("open after the cut");
    store.assert_whole(&engine);
}

/// A rebuild of the deployment's records owed when the journal no longer
/// holds entries the other trees hold (and the checkpoint lacks) is refused:
/// the tree is not rebuilt without them, and the rebuild stays owed with the
/// records it keeps, the checkpoint as it was.
#[test]
fn a_rebuild_the_journal_cannot_cover_is_refused() {
    let store = Checkpointed::new(true);
    {
        // Every other tree covers the whole journal: only the records'
        // rebuild needs what it loses.
        let engine = open_journaled(&store.config).expect("open");
        engine.persist_coverage_base().expect("cover every tree");
    }
    store.cut_a_records_rebuild_short();
    let checkpoint = tree_files(&store.checkpoint);
    let journal = store.primary().join("oplog").join("0");
    for entry in std::fs::read_dir(&journal).expect("journal").flatten() {
        std::fs::remove_file(entry.path()).expect("lose a journal segment");
    }

    match open_journaled(&store.config) {
        Err(StorageError::DeploymentRecoveryRefused(RebuildRefusal::UncoveredEntry { .. })) => {}
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("opened without the entries the deployment tree lacks"),
    }
    let kept = read_kept_rows(&store.primary(), TreeId::system(Partition::Deployment))
        .expect("read the intent")
        .expect("the rebuild keeps its records");
    // Kept as stored: the routes' payload, with its write's revision.
    assert!(
        kept.iter().any(
            |(key, value)| key.as_slice() == routing_key(Partition::Node).as_slice()
                && crate::engine::revision::payload_of(value).ok() == Some(&store.routes[..])
        ),
        "the routes are no longer kept"
    );
    assert_eq!(tree_files(&store.checkpoint), checkpoint);
}

/// The open finds the records tree's coverage record damaged and the journal
/// without entries the checkpoint lacks: it is refused before it records the
/// rebuild or repairs the journal, whose files stay as they were, and leaves
/// no copy of the checkpoint's tree. Before, the refusal left the rebuild
/// recorded and the journal repaired.
#[test]
fn a_rebuild_refused_at_its_proof_changes_nothing() {
    let store = Checkpointed::new(true);
    let coverage = {
        let engine = open_journaled(&store.config).expect("open");
        // Every other tree covers the whole journal: only the records'
        // rebuild needs what it loses.
        engine.persist_coverage_base().expect("cover every tree");
        coverage_record_table(&engine)
    };
    assert_eq!(damage_records_tables(&store.primary(), &coverage), 1);
    let journal = store.primary().join("oplog").join("0");
    let mut segments: Vec<PathBuf> = tree_files(&journal).into_keys().collect();
    assert!(segments.len() >= 2, "{segments:?}");
    // The newest holds the entries past the checkpoint; the one left ends
    // inside an entry, which an open that goes on cuts off.
    std::fs::remove_file(segments.pop().expect("a segment")).expect("lose a segment");
    let left = segments.pop().expect("a segment left");
    let mut bytes = std::fs::read(&left).expect("read");
    bytes.extend_from_slice(&[0xFF; 5]);
    std::fs::write(&left, bytes).expect("tear the tail");
    let before = tree_files(&journal);
    let checkpoint = tree_files(&store.checkpoint);

    for open in 0..2 {
        match open_journaled(&store.config) {
            Err(StorageError::DeploymentRecoveryRefused(RebuildRefusal::UncoveredEntry {
                ..
            })) => {}
            Err(e) => panic!("open {open} refused for another reason: {e}"),
            Ok(_) => panic!("open {open}: opened without entries the records lack"),
        }
        assert!(
            read_rebuild_intents(&store.primary())
                .expect("intents")
                .trees
                .is_empty(),
            "open {open} recorded a rebuild"
        );
        assert_eq!(tree_files(&journal), before, "open {open}: the journal");
        assert!(!store.primary().join("deployment-source").exists());
    }
    assert_eq!(tree_files(&store.checkpoint), checkpoint);
}

/// A rebuild of the deployment's records owed from a checkpoint whose own
/// deployment tree opens only by a salvage that drops data is refused, and
/// the checkpoint is left as it was.
#[test]
fn a_rebuild_from_a_damaged_checkpoint_is_refused() {
    let store = Checkpointed::new(true);
    store.cut_a_records_rebuild_short();
    let records = store.checkpoint.join(records_dir());
    // An empty file is one a tree created ahead for its next table, not a
    // table: the checkpoint's trees were opened where they were built.
    let tables: HashSet<u64> = std::fs::read_dir(records.join("tables"))
        .expect("checkpoint tables")
        .flatten()
        .filter(|entry| entry.metadata().is_ok_and(|meta| meta.len() > 0))
        .filter_map(|entry| entry.file_name().to_str()?.parse().ok())
        .collect();
    assert!(damage_records_tables(&store.checkpoint, &tables) > 0);
    lose_records_manifest(&store.checkpoint);
    let checkpoint = tree_files(&store.checkpoint);

    match open_journaled(&store.config) {
        Err(StorageError::DeploymentRecoveryRefused(RebuildRefusal::CheckpointDamaged)) => {}
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("rebuilt from a damaged checkpoint"),
    }
    assert_eq!(tree_files(&store.checkpoint), checkpoint);
}

/// A checkpoint damaged where nothing looks before the rebuild reads it from
/// end to end refuses the open each time, with the tree it was to replace
/// still there. Bug prevented: the tree was cleared first and the damage met
/// after, which left neither.
#[test]
fn a_rebuild_reads_all_of_the_checkpoint_before_the_tree_is_cleared() {
    let store = Checkpointed::new(false);
    let checkpoint = store.checkpoint.with_file_name(format!(
        "{}{:020}",
        crate::engine::rebuild::CHECKPOINT_PREFIX,
        1
    ));
    let last = {
        let engine = open_journaled(&store.config).expect("open");
        // Each fills a block: the last one is read by nothing but the rebuild.
        commit_record(&engine, b"zone:y", &[b'y'; 16 * 1024]);
        commit_record(&engine, b"zone:z", &[b'z'; 16 * 1024]);
        engine.persist().expect("persist");
        engine.create_checkpoint(&checkpoint).expect("checkpoint");
        let tables = store.primary().join(records_dir()).join("tables");
        let holds_last = |id: &u64| table_rows(&engine, *id).contains(&b"zone:z".to_vec());
        let id = records_table_ids(&engine).into_iter().find(holds_last);
        std::fs::read(tables.join(id.expect("the table").to_string())).expect("read the table")
    };
    owe_the_records(&store);

    let (path, _) = tree_files(&checkpoint.join(records_dir()).join("tables"))
        .into_iter()
        .find(|(_, bytes)| *bytes == last)
        .expect("the checkpoint shares the table");
    let mut bytes = last;
    let archive = lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes))
        .expect("read the table layout");
    let data = archive.toc().section(b"data").expect("data section");
    let end = usize::try_from(data.pos() + data.len()).expect("the end of the data");
    bytes[end - 1] ^= 0xFF;
    std::fs::remove_file(&path).expect("unlink the table");
    std::fs::write(&path, &bytes).expect("write the damaged table");

    let mut tables = tree_files(&store.primary().join(records_dir()).join("tables"));
    // Files made ahead of their tables are empty.
    tables.retain(|_, bytes| !bytes.is_empty());
    for open in 0..2 {
        match open_journaled(&store.config) {
            Err(StorageError::DeploymentRecoveryRefused(RebuildRefusal::CheckpointDamaged)) => {}
            Err(e) => panic!("open {open} refused for another reason: {e}"),
            Ok(_) => panic!("open {open}: rebuilt from a damaged checkpoint"),
        }
        let now = tree_files(&store.primary().join(records_dir()).join("tables"));
        for (path, bytes) in &tables {
            assert!(
                now.get(path) == Some(bytes),
                "open {open}: {} is not the file it was",
                path.display()
            );
        }
        assert!(!store.primary().join("deployment-source").exists());
    }
}

/// A salvage of the deployment tree that lost a table whose key range is not
/// known cannot show the store's own records survived: the open is refused
/// with a checkpoint at hand, since nothing but the tree holds the routes.
#[test]
fn a_salvage_with_an_unknown_loss_refuses_the_open() {
    let store = Checkpointed::new(false);
    let primary = store.primary();
    let newest = {
        let engine = open_journaled(&store.config).expect("open");
        records_table_ids(&engine)
            .into_iter()
            .max()
            .expect("a table of the deployment tree")
    };
    let path = primary
        .join(records_dir())
        .join("tables")
        .join(newest.to_string());
    let bytes = std::fs::read(&path).expect("read the table");
    std::fs::remove_file(&path).expect("unlink the table");
    std::fs::write(&path, &bytes[..bytes.len() / 2]).expect("write half of it");
    lose_records_manifest(&primary);

    match open_journaled(&store.config) {
        Err(StorageError::DeploymentRecoveryRefused(RebuildRefusal::LocalStateLost)) => {}
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(engine) => panic!("opened after an unknown loss: {:?}", engine.open_repairs()),
    }
}

/// A deployment tree whose tables the open finds damaged is rebuilt from the
/// checkpoint and the journal before anything reads it. A clean one is not
/// read in full at the open, checkpoint or not: a full pass is the scrub's.
#[test]
fn a_corrupt_records_tree_is_rebuilt_and_a_clean_one_is_not_read_in_full() {
    let store = Checkpointed::new(false);
    {
        let engine = open_journaled(&store.config).expect("open");
        assert!(
            !engine.verified_at_open(Partition::Deployment),
            "a clean tree was verified in full at the open"
        );
        // The tables written after the checkpoint: those whose bytes no file
        // of the checkpoint holds. Ids do not tell, since the checkpoint's
        // tree numbers the tables it builds itself.
        let held: HashSet<Vec<u8>> =
            tree_files(&store.checkpoint.join(records_dir()).join("tables"))
                .into_values()
                .collect();
        let tables = store.primary().join(records_dir()).join("tables");
        let after_checkpoint: HashSet<u64> = records_table_ids(&engine)
            .into_iter()
            .filter(|id| {
                let bytes = std::fs::read(tables.join(id.to_string())).expect("read a table");
                !held.contains(&bytes)
            })
            .collect();
        drop(engine);
        assert!(damage_records_tables(&store.primary(), &after_checkpoint) > 0);
    }

    let engine = open_journaled(&store.config).expect("reopen");
    store.assert_whole(&engine);
    assert!(
        !engine.verified_at_open(Partition::Deployment),
        "a rebuilt tree is verified again by the repair pass"
    );
}

/// Record that the deployment tree is known to be damaged, as a full check
/// does: nothing of the tree is touched, so the record keeps no rows.
fn owe_the_records(store: &Checkpointed) {
    let engine = open_journaled(&store.config).expect("open");
    let records = TreeId::system(Partition::Deployment);
    engine
        .deployment()
        .owe_rebuild(records)
        .expect("record the damage");
    assert_eq!(engine.pending_rebuilds().expect("intents"), [records]);
}

/// A deployment tree a full check found damaged is rebuilt by the next open,
/// and the records only the tree holds are taken from it, not from a rebuild
/// that never began. Bug prevented: the open took the check's record for a
/// rebuild cut short, found no records kept with it, and refused the store
/// for good.
#[test]
fn a_records_tree_found_damaged_by_a_check_is_rebuilt_by_the_next_open() {
    let store = Checkpointed::new(true);
    owe_the_records(&store);
    let engine = open_journaled(&store.config).expect("reopen");
    store.assert_whole(&engine);
}

/// With no checkpoint the open has nothing to rebuild from: it serves the
/// records it can read and leaves the rebuild owed, however often it is
/// opened, to the repair that follows.
#[test]
fn a_records_tree_found_damaged_stays_owed_without_a_checkpoint() {
    let store = Checkpointed::new(true);
    owe_the_records(&store);
    std::fs::remove_dir_all(&store.checkpoint).expect("lose the checkpoint");
    for open in 0..2 {
        let engine = open_journaled(&store.config).expect("reopen");
        for &(part, key, value) in &store.rows {
            assert_eq!(
                read(&engine, part, key).as_deref(),
                Some(value),
                "open {open}: {}",
                key.escape_ascii()
            );
        }
        assert_eq!(
            engine.pending_rebuilds().expect("intents"),
            [TreeId::system(Partition::Deployment)],
            "open {open}"
        );
    }
}

/// The open goes on to finish a rebuild of another tree, so it checks the
/// deployment's records, and the system refuses to read their files just then.
/// Nothing is known of the records: the open fails with that, replaces
/// nothing and leaves what was owed as it was, and the next one, the files
/// read again, opens the store. Bug prevented: every finding of the check was
/// taken for damage, and the tree replaced from the checkpoint.
#[test]
fn records_the_open_cannot_check_are_not_replaced() {
    use lsm_tree::fs::{Fault, FaultFs, FaultInjector, FaultOp, FaultRule, StdFs};

    let other = crate::engine::scope::store_tree(Partition::Node);
    let refused = lsm_tree::io::ErrorKind::PermissionDenied;
    let store = Checkpointed::new(true);
    {
        let engine = open_journaled(&store.config).expect("open");
        engine
            .deployment()
            .owe_rebuild(other)
            .expect("owe another tree");
    }
    let tables = store.primary().join(records_dir()).join("tables");
    let before = tree_files(&tables);
    let faults = Arc::new(FaultInjector::new());
    let fs = FaultFs::with_injector(StdFs, Arc::clone(&faults));
    let config = store.config.clone().with_fs(Arc::new(fs));
    // Refused once, to the check: a rebuild it wrongly led to would find
    // every file readable and go through.
    *super::deployment_bootstrap::BEFORE_RECORDS_CHECK.lock() = Some(Box::new({
        let (faults, tables) = (Arc::clone(&faults), tables.display().to_string());
        move || {
            faults.arm(
                FaultRule::new(FaultOp::Open, Fault::Error(refused))
                    .on_path(tables.as_str())
                    .times(1),
            );
        }
    }));

    let outcome = open_journaled(&config).map(|_| "opened");
    faults.clear();
    // What it left behind, before what it said.
    assert!(
        tree_files(&tables) == before,
        "the records' tables: {outcome:?}"
    );
    assert!(!store.primary().join("deployment-source").exists());
    let intents = read_rebuild_intents(&store.primary()).expect("intents");
    assert_eq!(Vec::from_iter(intents.trees), [other], "{outcome:?}");
    match outcome {
        Err(StorageError::Io(why)) if why.contains("could not be checked in full") => {}
        other => panic!("not told that the check could not read: {other:?}"),
    }

    let engine = open_journaled(&config).expect("the files read again");
    assert_eq!(engine.pending_rebuilds().expect("intents"), [other]);
    for &(part, key, value) in &store.rows {
        assert_eq!(
            read(&engine, part, key).as_deref(),
            Some(value),
            "{}",
            key.escape_ascii()
        );
    }
}

/// Bytes the files under `dir` hold, each name counted.
fn dir_len(dir: &Path) -> u64 {
    if !dir.exists() {
        return 0;
    }
    tree_files(dir)
        .values()
        .map(|bytes| bytes.len() as u64)
        .sum()
}

/// The copy of a checkpoint's deployment tree a rebuild at the open stages
/// is charged to the endpoint's footprint before it is written: an endpoint
/// with less room than the copy refuses the open, grows by nothing past its
/// allowance, keeps the checkpoint as it was and the rebuild owed, and the
/// next open with room finishes it. Copied unmetered, the open passed the
/// endpoint's limit.
#[test]
fn a_records_copy_that_does_not_fit_the_endpoint_is_refused() {
    let store = Checkpointed::new(true);
    let primary = store.primary();
    {
        // Rows that do not compress, kept in the checkpoint taken after them.
        let engine = open_journaled(&store.config).expect("open");
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for i in 0..6_000u32 {
            let value: Vec<u8> = (0..1024)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state.to_le_bytes()[0]
                })
                .collect();
            engine
                .put(
                    Partition::Deployment,
                    format!("catalog:big:{i:06}").as_bytes(),
                    &value,
                )
                .expect("a record of the deployment");
        }
        engine.persist().expect("persist");
        engine.create_rebuild_base(usize::MAX).expect("checkpoint");
    }
    store.cut_a_records_rebuild_short();
    let latest = crate::engine::rebuild::latest_checkpoint(
        &crate::engine::rebuild::checkpoint_root(&primary),
    )
    .expect("list")
    .expect("a checkpoint");
    let records_copy = dir_len(&latest.join(records_dir()));
    let checkpoint = tree_files(&latest);
    // A copy an earlier open left behind: removed right before the new copy
    // is made and by nothing earlier in the open, so it is gone only if the
    // refused open got as far as the copy.
    let stale = primary.join("deployment-source").join("stale");
    std::fs::create_dir_all(primary.join("deployment-source")).expect("dir of a stale copy");
    std::fs::write(&stale, b"stale").expect("write a stale copy");

    // Room for the manifests the open writes before the copy, not for the
    // copy: past what the open charges the endpoint with, the space its files
    // are allocated, which may be well over their lengths.
    let charged = |endpoint: &EndpointConfig| {
        crate::engine::footprint::Footprint::open(endpoint)
            .expect("measure the endpoint")
            .charged()
    };
    let held = charged(&store.config.endpoints[0]);
    let limit = crate::engine::config::MIN_HARD_LIMIT_BYTES
        .max(held + crate::engine::footprint::OVER_LIMIT_ALLOWANCE);
    assert!(
        records_copy > 2 * (limit - held),
        "the copy of the deployment tree ({records_copy} bytes) must not fit the room left \
         ({held} held, limit {limit})"
    );
    let mut tight = store.config.clone();
    tight.endpoints[0] = tight.endpoints[0].clone().with_hard_limit_bytes(limit);
    let opened = open_journaled(&tight);
    assert!(
        !stale.exists(),
        "the open was refused before the copy: {:?}",
        opened.err()
    );
    let after = charged(&store.config.endpoints[0]);
    assert!(
        after <= limit,
        "the refused open left {after} bytes, past the limit {limit}"
    );
    let staged = dir_len(&primary.join("deployment-source"));
    assert!(
        staged <= crate::engine::footprint::OVER_LIMIT_ALLOWANCE,
        "the refused open wrote {staged} bytes of the copy, past its allowance"
    );
    assert!(
        !primary.join("deployment-source").exists(),
        "the refused copy was left behind"
    );
    match opened {
        Err(StorageError::CapacityExhausted { .. }) => {}
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("the open copied the deployment tree past the endpoint's limit"),
    }
    assert_eq!(tree_files(&latest), checkpoint, "the checkpoint changed");
    assert_eq!(
        read_rebuild_intents(&primary).expect("intents").trees,
        [TreeId::system(Partition::Deployment)],
        "the rebuild is no longer owed"
    );

    let engine = open_journaled(&store.config).expect("open with room");
    store.assert_whole(&engine);
}

/// A copy of the checkpoint's deployment tree that is made whole but does not
/// open, the file system refusing the manifest its open writes, is removed
/// before the open is refused: it is of no use to the next open, which makes
/// its own, and until then would take room on the endpoint. The checkpoint
/// and the rebuild owed stay as they were, and the next open finishes the
/// rebuild.
#[test]
fn a_records_copy_that_does_not_open_is_removed() {
    use lsm_tree::fs::{Fault, FaultFs, FaultInjector, FaultOp, FaultRule, StdFs};

    let store = Checkpointed::new(true);
    store.cut_a_records_rebuild_short();
    let checkpoint = tree_files(&store.checkpoint);

    // The copy is asked of the file system file by file and writes nothing
    // through a handle, so the rule meets only the tree opened from it, once
    // the copy is whole.
    let faults = Arc::new(FaultInjector::new());
    faults.arm(
        FaultRule::new(
            FaultOp::Write,
            Fault::Error(lsm_tree::io::ErrorKind::StorageFull),
        )
        .on_path("deployment-source"),
    );
    let failing = store
        .config
        .clone()
        .with_fs(Arc::new(FaultFs::with_injector(StdFs, faults)));
    match open_journaled(&failing) {
        // No endpoint has a limit here: only the rule refuses for room.
        Err(StorageError::Engine(lsm_tree::Error::Io(e)))
            if e.kind() == lsm_tree::io::ErrorKind::StorageFull => {}
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("opened though the copy's manifest could not be written"),
    }
    assert!(
        !store.primary().join("deployment-source").exists(),
        "the copy that did not open was left behind"
    );
    assert_eq!(
        tree_files(&store.checkpoint),
        checkpoint,
        "the checkpoint changed"
    );
    assert_eq!(
        read_rebuild_intents(&store.primary())
            .expect("intents")
            .trees,
        [TreeId::system(Partition::Deployment)],
        "the rebuild is no longer owed"
    );

    let engine = open_journaled(&store.config).expect("open once writes succeed");
    store.assert_whole(&engine);
}

/// Flip one bit of every byte from `at` of the file at `path`, keeping its
/// length, or cut it to `at` bytes.
fn damage_file(path: &Path, at: usize, cut: bool) {
    let mut bytes = std::fs::read(path).expect("read");
    if cut {
        bytes.truncate(at);
    } else {
        for byte in &mut bytes[at..] {
            *byte ^= 0x01;
        }
    }
    std::fs::remove_file(path).expect("unlink");
    std::fs::write(path, &bytes).expect("write");
}

/// A checkpoint's replay floor that does not read back whole (a changed
/// byte, the same length, or a cut file) is refused, never taken as a
/// journal index: a higher one would let the journal purge entries a
/// rebuild from the checkpoint needs. Read as eight bare bytes, any eight
/// bytes were an index.
#[test]
fn a_damaged_replay_floor_is_refused() {
    let store = Checkpointed::new(false);
    let floor = store.checkpoint.join("replay-floor");
    let engine = open_journaled(&store.config).expect("open");
    let read = || engine.checkpoint_replay_floor(&store.checkpoint);
    let held = read().expect("the floor the checkpoint was sealed with");
    let whole = std::fs::read(&floor).expect("read the floor");

    damage_file(&floor, 0, false);
    assert!(
        read().is_err(),
        "a changed floor was read as {:?} (sealed {held})",
        read()
    );
    std::fs::write(&floor, &whole).expect("restore");
    damage_file(&floor, whole.len() / 2, true);
    assert!(read().is_err(), "a cut floor was read as {:?}", read());
}

/// A replay floor sealed in another store's checkpoint is refused by this
/// store, whose deployment it does not belong to: a floor of another
/// journal's index space would let this journal purge what its own
/// checkpoint's rebuild needs.
#[test]
fn a_replay_floor_of_another_store_is_refused() {
    use coordinode_core::group::{DEPLOYMENT_KEY, DeploymentId};
    let bound = |store: &Checkpointed, id: u8| {
        let engine = open_journaled(&store.config).expect("open");
        engine
            .put(
                Partition::Deployment,
                DEPLOYMENT_KEY,
                &DeploymentId([id; 16]).0,
            )
            .expect("bind the deployment");
        let checkpoint = store.checkpoint.with_file_name(format!(
            "{}{:020}",
            crate::engine::rebuild::CHECKPOINT_PREFIX,
            1
        ));
        engine.create_checkpoint(&checkpoint).expect("checkpoint");
        (engine, checkpoint)
    };
    let ours = Checkpointed::new(false);
    let theirs = Checkpointed::new(false);
    let (engine, checkpoint) = bound(&ours, 1);
    let (_, foreign) = bound(&theirs, 2);
    engine
        .checkpoint_replay_floor(&checkpoint)
        .expect("our own floor");
    std::fs::copy(
        foreign.join("replay-floor"),
        checkpoint.join("replay-floor"),
    )
    .expect("bring their floor");
    assert!(
        engine.checkpoint_replay_floor(&checkpoint).is_err(),
        "another store's floor was taken"
    );
}

/// A rebuild of the deployment's records owed with records naming this
/// store's deployment is refused from a checkpoint of another deployment's
/// store placed as the latest, rather than rebuilt from its rows.
#[test]
fn a_rebuild_from_another_stores_checkpoint_is_refused() {
    use coordinode_core::group::{DEPLOYMENT_KEY, DeploymentId};
    let ours = Checkpointed::new(true);
    {
        let engine = open_journaled(&ours.config).expect("open");
        engine
            .put(
                Partition::Deployment,
                DEPLOYMENT_KEY,
                &DeploymentId([1; 16]).0,
            )
            .expect("bind the deployment");
    }
    ours.cut_a_records_rebuild_short();
    let theirs = Checkpointed::new(false);
    let foreign = {
        let engine = open_journaled(&theirs.config).expect("open");
        engine
            .put(
                Partition::Deployment,
                DEPLOYMENT_KEY,
                &DeploymentId([2; 16]).0,
            )
            .expect("bind the deployment");
        let at = theirs.checkpoint.with_file_name(format!(
            "{}{:020}",
            crate::engine::rebuild::CHECKPOINT_PREFIX,
            1
        ));
        engine.create_checkpoint(&at).expect("checkpoint");
        at
    };
    let placed = ours.checkpoint.with_file_name(format!(
        "{}{:020}",
        crate::engine::rebuild::CHECKPOINT_PREFIX,
        9
    ));
    for (path, bytes) in tree_files(&foreign) {
        let to = placed.join(path.strip_prefix(&foreign).expect("under the checkpoint"));
        std::fs::create_dir_all(to.parent().expect("a parent")).expect("dir");
        std::fs::write(&to, bytes).expect("copy");
    }

    match open_journaled(&ours.config) {
        Err(StorageError::DeploymentRecoveryRefused(RebuildRefusal::OtherDeployment)) => {}
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("rebuilt from another store's checkpoint"),
    }
}

/// Commit `value` at `key` of the deployment's records.
fn commit_record(engine: &StorageEngine, key: &[u8], value: &[u8]) {
    commit_to(
        engine,
        PartitionId::Deployment,
        engine.next_seqno(),
        key,
        value,
    );
}

/// The rows the open deployment tree's table `id` holds, but for the engine's
/// own.
fn table_rows(engine: &StorageEngine, id: u64) -> Vec<Vec<u8>> {
    let version = engine
        .tree(Partition::Deployment)
        .expect("the deployment tree")
        .current_version();
    let table = version
        .iter_tables()
        .find(|table| table.id() == id)
        .expect("the table");
    table
        .iter()
        .map(|row| row.expect("read a row").key.user_key.to_vec())
        .filter(|key| !crate::engine::coverage::is_reserved(key))
        .collect()
}

/// A loss known to lie in one range is made good there alone: only the rows
/// that are wrong are written, a record still there is neither taken out nor
/// written again, and the neighbouring table stays the same file, with the
/// versions older snapshots read.
#[test]
fn a_range_repair_of_the_records_writes_only_what_was_lost() {
    let store = Checkpointed::new(false);
    let engine = open_journaled(&store.config).expect("open");
    commit_record(&engine, b"catalog:gone", b"dropped later");
    commit_record(&engine, b"catalog:kept", b"whole");
    commit_record(&engine, b"zone:a", b"old");
    let checkpoint = store.checkpoint.with_file_name(format!(
        "{}{:020}",
        crate::engine::rebuild::CHECKPOINT_PREFIX,
        1
    ));
    engine.create_checkpoint(&checkpoint).expect("checkpoint");
    let old = engine.current_seqno();
    commit_record(&engine, b"zone:a", b"new");
    commit_record(&engine, b"catalog:x", b"last");
    engine
        .commit_journaled(
            &crate::engine::scope::store_unit([Mutation::Delete {
                partition: PartitionId::Deployment,
                key: b"catalog:gone".to_vec(),
            }]),
            engine.next_seqno(),
        )
        .expect("commit");

    // The newest rows of the range are lost: one shows its older version, one
    // is not there at all, and a dropped one is back.
    let records = engine
        .tree(Partition::Deployment)
        .expect("the deployment tree")
        .clone();
    let stale = |value: &[u8]| {
        crate::engine::revision::stored(Partition::Deployment, b"catalog:x", value, 20)
            .as_ref()
            .to_vec()
    };
    records.insert(&b"catalog:x"[..], stale(b"before"), engine.next_seqno());
    records.remove(&b"catalog:y"[..], engine.next_seqno());
    records.insert(
        &b"catalog:gone"[..],
        stale(b"dropped later"),
        engine.next_seqno(),
    );
    engine.persist().expect("persist");
    assert_eq!(
        read(&engine, Partition::Deployment, b"catalog:y"),
        None,
        "the loss is in place"
    );
    let before = records_table_ids(&engine);
    let files = tree_files(&store.primary().join(records_dir()).join("tables"));

    let floor = engine.checkpoint_replay_floor(&checkpoint).expect("floor");
    let since = engine
        .oplog_read_since(floor)
        .expect("read the journal")
        .expect("a journal");
    let lost = [(b"catalog:gone".to_vec(), b"catalog:y".to_vec())];
    let rebuilt = engine
        .repair_partition_ranges_from_checkpoint(&checkpoint, &since, Partition::Deployment, &lost)
        .expect("repair");
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");

    for (key, value) in [
        (&b"catalog:x"[..], Some(&b"last"[..])),
        (b"catalog:y", Some(b"tail")),
        (b"catalog:gone", None),
        (b"catalog:kept", Some(b"whole")),
        (b"zone:a", Some(b"new")),
    ] {
        assert_eq!(
            read(&engine, Partition::Deployment, key).as_deref(),
            value,
            "{}",
            key.escape_ascii()
        );
    }
    let after = records_table_ids(&engine);
    assert!(before.is_subset(&after), "{before:?} of {after:?}");
    let mut written: Vec<Vec<u8>> = after
        .difference(&before)
        .flat_map(|id| table_rows(&engine, *id))
        .collect();
    written.sort();
    assert_eq!(
        written,
        [&b"catalog:gone"[..], b"catalog:x", b"catalog:y"],
        "the rows the repair wrote"
    );
    let now = tree_files(&store.primary().join(records_dir()).join("tables"));
    for (path, bytes) in files {
        // Files made ahead of their tables are empty.
        assert!(
            bytes.is_empty() || now.get(&path) == Some(&bytes),
            "{} changed",
            path.display()
        );
    }
    let at_old = engine
        .system_snapshot_get(&old, Partition::Deployment, b"zone:a")
        .expect("the old snapshot is served");
    assert_eq!(at_old.as_deref(), Some(&b"old"[..]));
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
}

/// Damage the deployment table `id` under `endpoint` so that no open reads it
/// and nothing of its rows is left, while the keys it covered are still told:
/// both copies of its index and its data, in a new file (see
/// [`damage_records_tables`]).
fn lose_a_records_table(endpoint: &Path, id: u64) {
    let tables = endpoint.join(records_dir()).join("tables");
    damage_sections(
        &tables.join(id.to_string()),
        &[b"data", b"tli", b"tli_tail"],
    );
}

/// Damage every byte of the `sections` of the table at `path`, in a new file.
fn damage_sections(path: &Path, sections: &[&[u8]]) {
    let mut bytes = std::fs::read(path).expect("read table");
    let archive = lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes))
        .expect("read the table layout");
    for name in sections {
        let section = archive.toc().section(name).expect("the table's section");
        let start = usize::try_from(section.pos()).expect("position");
        let len = usize::try_from(section.len()).expect("length");
        for byte in &mut bytes[start..start + len] {
            *byte ^= 0xFF;
        }
    }
    std::fs::remove_file(path).expect("unlink the table");
    std::fs::write(path, &bytes).expect("write the damaged table");
}

/// Remove the deployment's records from `start` up to `end` in one step.
fn remove_records(engine: &StorageEngine, start: &[u8], end: &[u8]) {
    engine
        .commit_journaled(
            &crate::engine::scope::store_unit([Mutation::RemoveRange {
                partition: PartitionId::Deployment,
                start: start.to_vec(),
                end: end.to_vec(),
            }]),
            engine.next_seqno(),
        )
        .expect("commit");
}

/// A store that lost one table of the deployment's records, written after the
/// latest checkpoint and lying between two others: it held the newest version
/// of one record, the only one of another and the removal of a third.
struct LostTable {
    store: Checkpointed,
    checkpoint: PathBuf,
    /// A snapshot from before the lost table's commits.
    old: lsm_tree::SeqNo,
    /// The tables' files but the lost one's, as the damage left them.
    others: BTreeMap<PathBuf, Vec<u8>>,
}

impl LostTable {
    fn new() -> Self {
        Self::with(|_| (), |_| (), |_| ())
    }

    /// With what `first` commits in the checkpoint, `then` in the table after
    /// the lost one, and `last` in the journal alone.
    fn with(
        first: impl FnOnce(&StorageEngine),
        then: impl FnOnce(&StorageEngine),
        last: impl FnOnce(&StorageEngine),
    ) -> Self {
        let store = Checkpointed::new(false);
        let checkpoint = store.checkpoint.with_file_name(format!(
            "{}{:020}",
            crate::engine::rebuild::CHECKPOINT_PREFIX,
            1
        ));
        let engine = open_journaled(&store.config).expect("open");
        commit_record(&engine, b"catalog:gone", b"dropped later");
        commit_record(&engine, b"zone:a", b"old");
        first(&engine);
        engine.create_checkpoint(&checkpoint).expect("checkpoint");
        engine.persist().expect("persist");
        let old = engine.current_seqno();
        let before = records_table_ids(&engine);

        // One flush takes the three commits: a store open for longer than a
        // memtable may age has the monitor write out the first of them alone.
        let held = engine.hold_flush_monitor().expect("the monitor runs");
        commit_record(&engine, b"catalog:x", b"last");
        commit_record(&engine, b"catalog:new", b"only here");
        engine
            .commit_journaled(
                &crate::engine::scope::store_unit([Mutation::Delete {
                    partition: PartitionId::Deployment,
                    key: b"catalog:gone".to_vec(),
                }]),
                engine.next_seqno(),
            )
            .expect("commit");
        engine.persist().expect("persist the table to lose");
        drop(held);
        let victim = &records_table_ids(&engine) - &before;
        assert_eq!(victim.len(), 1, "the commits are in a table of their own");
        let victim = victim.into_iter().next().expect("the table");
        commit_record(&engine, b"zone:a", b"new");
        then(&engine);
        engine.persist().expect("persist the table after it");
        last(&engine);
        drop(engine);

        lose_a_records_table(&store.primary(), victim);
        let tables = store.primary().join(records_dir()).join("tables");
        let mut others = tree_files(&tables);
        others.remove(&tables.join(victim.to_string()));
        // Files made ahead of their tables are empty.
        others.retain(|_, bytes| !bytes.is_empty());
        assert!(others.len() >= 2, "a table on each side of the lost one");
        Self {
            store,
            checkpoint,
            old,
            others,
        }
    }

    /// Every record is as committed, nothing is owed, and the tables that were
    /// not damaged are the files they were.
    fn assert_restored(&self, engine: &StorageEngine) {
        assert_eq!(
            read(engine, Partition::Deployment, &routing_key(Partition::Node)).as_deref(),
            Some(self.store.routes.as_slice()),
            "the store's routes"
        );
        for (key, value) in [
            (&b"catalog:x"[..], Some(&b"last"[..])),
            (b"catalog:new", Some(b"only here")),
            (b"catalog:gone", None),
            (b"catalog:y", Some(b"tail")),
            (b"zone:a", Some(b"new")),
        ] {
            assert_eq!(
                read(engine, Partition::Deployment, key).as_deref(),
                value,
                "{}",
                key.escape_ascii()
            );
        }
        for (key, value) in [
            (&b"catalog:x"[..], Some(&b"after"[..])),
            (b"catalog:new", None),
            (b"catalog:gone", Some(b"dropped later")),
            (b"zone:a", Some(b"old")),
        ] {
            let at_old = engine
                .system_snapshot_get(&self.old, Partition::Deployment, key)
                .expect("the old snapshot is served");
            assert_eq!(at_old.as_deref(), value, "before: {}", key.escape_ascii());
        }
        assert_eq!(
            read(engine, Partition::Node, b"node:0:00000002").as_deref(),
            Some(&b"second"[..])
        );
        assert!(engine.pending_rebuilds().expect("intents").is_empty());
        assert!(
            engine.open_repairs().is_empty(),
            "{:?}",
            engine.open_repairs()
        );
        self.assert_others_untouched();
    }

    fn assert_others_untouched(&self) {
        let now = tree_files(&self.store.primary().join(records_dir()).join("tables"));
        for (path, bytes) in &self.others {
            assert!(
                now.get(path) == Some(bytes),
                "{} is not the file it was",
                path.display()
            );
        }
    }
}

/// An open that finds one table of the deployment's records lost restores what
/// that table held, from the checkpoint and the journal, and nothing else: the
/// tables around it stay the files they were, and the checkpoint is read, not
/// changed. The next open finds a whole tree. Bug prevented: any loss copied
/// the checkpoint's whole tree and wrote the live one anew from it.
#[test]
fn an_open_restores_only_the_records_a_lost_table_held() {
    let lost = LostTable::new();
    let checkpoint = tree_files(&lost.checkpoint);
    for open in 0..2 {
        let engine =
            open_journaled(&lost.store.config).unwrap_or_else(|e| panic!("open {open}: {e}"));
        lost.assert_restored(&engine);
    }
    assert!(
        tree_files(&lost.checkpoint) == checkpoint,
        "the open changed the checkpoint"
    );
}

/// A restoration that fails once its records are on disk is made again by the
/// next open, still of the lost table alone. Bug prevented: a mark that the
/// tree is owed a whole rebuild, left by the first open, widens the second.
#[test]
fn a_restoration_cut_short_is_made_again_and_stays_narrow() {
    let lost = LostTable::new();
    super::deployment_bootstrap::CUT_BEFORE_DISCHARGE
        .store(true, std::sync::atomic::Ordering::Release);
    match open_journaled(&lost.store.config) {
        Err(StorageError::Io(why)) if why.contains("before the discharge") => {}
        Err(e) => panic!("failed for another reason: {e}"),
        Ok(_) => panic!("the cut did not stop the open"),
    }
    assert!(
        read_rebuild_intents(&lost.store.primary())
            .expect("intents")
            .trees
            .is_empty(),
        "a whole rebuild is owed for a known range"
    );
    lost.assert_others_untouched();

    let engine = open_journaled(&lost.store.config).expect("open after the cut");
    lost.assert_restored(&engine);
}

/// History collected before a table was lost stays collected once its records
/// are restored: a snapshot from before the collection is refused, now and
/// after another open, and every later one is answered. Bug prevented: the
/// repaired tree forgot what had been collected and answered such a snapshot
/// from rows that no longer say what it saw.
#[test]
fn a_restoration_does_not_serve_history_collected_before_the_loss() {
    use lsm_tree::AbstractTree as _;
    let mut floor = 0;
    let lost = LostTable::with(
        |engine| {
            commit_record(engine, b"catalog:gone", b"dropped later");
            engine.persist().expect("persist");
            let records = engine.tree(Partition::Deployment).expect("the records");
            records
                .major_compact(u64::MAX, engine.current_seqno())
                .expect("collect history");
            floor = records.retention_floor();
        },
        |_| (),
        |_| (),
    );
    assert!(floor > 0 && floor < lost.old, "collected up to {floor}");
    for open in 0..2 {
        let engine =
            open_journaled(&lost.store.config).unwrap_or_else(|e| panic!("open {open}: {e}"));
        lost.assert_restored(&engine);
        let read = engine.system_snapshot_get(&floor, Partition::Deployment, b"zone:a");
        assert!(
            matches!(&read, Err(StorageError::SnapshotOutsideRetention { .. })),
            "open {open}: a snapshot at {floor} is answered {read:?}"
        );
    }
}

/// Ranges of records removed in one step since the checkpoint, none of them
/// near the lost table's keys, leave the restoration as narrow as it is
/// without them: the removal a table holds and the one the journal alone
/// tells are both in force, what the lost table held is back, and the other
/// tables stay the files they were. Bug prevented: any such removal in the
/// journal had the whole tree written anew.
#[test]
fn a_removed_range_apart_from_the_lost_table_leaves_the_restoration_narrow() {
    let lost = LostTable::with(
        |engine| {
            commit_record(engine, b"region:b", b"taken");
            commit_record(engine, b"region:n", b"taken last");
            commit_record(engine, b"region:z", b"kept");
        },
        |engine| remove_records(engine, b"region:a", b"region:m"),
        |engine| remove_records(engine, b"region:m", b"region:p"),
    );
    for open in 0..2 {
        let engine =
            open_journaled(&lost.store.config).unwrap_or_else(|e| panic!("open {open}: {e}"));
        lost.assert_restored(&engine);
        for (key, now, before) in [
            (&b"region:b"[..], None, &b"taken"[..]),
            (b"region:n", None, b"taken last"),
            (b"region:z", Some(&b"kept"[..]), b"kept"),
        ] {
            let case = format!("open {open}: {}", key.escape_ascii());
            assert_eq!(
                read(&engine, Partition::Deployment, key).as_deref(),
                now,
                "{case}"
            );
            let at_old = engine
                .system_snapshot_get(&lost.old, Partition::Deployment, key)
                .expect("the old snapshot is served");
            assert_eq!(at_old.as_deref(), Some(before), "{case}, before");
        }
    }
}

/// What a restoration wrote before it was cut short is checked whole by the
/// open that follows, not taken because its records read: damaged where no
/// read looks, it is refused each time and stays owed, and put right it is
/// met. Bug prevented: the second open counted those files among the ones it
/// found and met the obligation without looking at them.
#[test]
fn what_a_cut_restoration_wrote_is_checked_by_the_next_open() {
    let lost = LostTable::new();
    let tables = lost.store.primary().join(records_dir()).join("tables");
    let before = tree_files(&tables);
    super::deployment_bootstrap::CUT_BEFORE_DISCHARGE
        .store(true, std::sync::atomic::Ordering::Release);
    match open_journaled(&lost.store.config) {
        Err(StorageError::Io(why)) if why.contains("before the discharge") => {}
        Err(e) => panic!("failed for another reason: {e}"),
        Ok(_) => panic!("the cut did not stop the open"),
    }
    let written: Vec<(PathBuf, Vec<u8>)> = tree_files(&tables)
        .into_iter()
        .filter(|(path, bytes)| !bytes.is_empty() && before.get(path) != Some(bytes))
        .collect();
    assert!(!written.is_empty(), "the cut restoration wrote no table");
    for (path, _) in &written {
        // The first copy of the index: the last one is read before it.
        damage_sections(path, &[b"tli"]);
    }

    for open in 0..2 {
        match open_journaled(&lost.store.config) {
            Err(StorageError::RebuildDamaged { tree, .. }) => {
                assert_eq!(tree, TreeId::system(Partition::Deployment).to_string());
            }
            Err(e) => panic!("open {open} failed for another reason: {e}"),
            Ok(_) => panic!("open {open}: a damaged file was taken for restored records"),
        }
        lost.assert_others_untouched();
    }

    for (path, bytes) in &written {
        std::fs::write(path, bytes).expect("put the table right");
    }
    let engine = open_journaled(&lost.store.config).expect("open");
    lost.assert_restored(&engine);
}

/// The checkpoint's copy of the lost records is damaged as well: the open is
/// refused each time, no rebuild is recorded and the tables that were not
/// damaged stay as they were.
#[test]
fn lost_records_are_not_restored_from_a_damaged_checkpoint() {
    let lost = LostTable::new();
    let tables: HashSet<u64> = tree_files(&lost.checkpoint.join(records_dir()).join("tables"))
        .into_iter()
        .filter(|(_, bytes)| !bytes.is_empty())
        .filter_map(|(path, _)| path.file_name()?.to_str()?.parse().ok())
        .collect();
    assert!(damage_records_tables(&lost.checkpoint, &tables) > 0);
    let checkpoint = tree_files(&lost.checkpoint);

    for open in 0..2 {
        match open_journaled(&lost.store.config) {
            Err(StorageError::DeploymentRecoveryRefused(RebuildRefusal::CheckpointDamaged)) => {}
            Err(e) => panic!("open {open} refused for another reason: {e}"),
            Ok(_) => panic!("open {open}: restored from a damaged checkpoint"),
        }
        assert!(
            read_rebuild_intents(&lost.store.primary())
                .expect("intents")
                .trees
                .is_empty()
        );
        lost.assert_others_untouched();
    }
    assert!(tree_files(&lost.checkpoint) == checkpoint);
}

/// When, beside a repair of a range, the tree is found to have lost more.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Found {
    /// The repair has read its source and not taken the tree yet.
    BeforeItBegins,
    /// The repair has written the range.
    BeforeItEnds,
}

/// Lose the rows at `lost` and `beside` of `part`, the second only once the
/// first's repair is under way, where another check of the store finds it and
/// records the tree as damaged.
fn assert_damage_found_beside_a_range_is_not_forgotten(
    part: Partition,
    lost: &'static [u8],
    beside: &'static [u8],
    found: Found,
) {
    let store = Checkpointed::new(false);
    let engine = open_journaled(&store.config).expect("open");
    let id = engine.tree_id(part);
    let tree = engine.tree(part).expect("the tree").clone();
    tree.remove(lost, engine.next_seqno());
    engine.persist().expect("persist");

    let deployment = Arc::downgrade(engine.deployment());
    let at = engine.next_seqno();
    let lose_more = move || {
        tree.remove(beside, at);
        let deployment = deployment.upgrade().expect("the repair runs on it");
        deployment.owe_rebuild(id).expect("record the damage");
    };
    match found {
        Found::BeforeItBegins => *engine.on_ranges_read.lock() = Some(Box::new(lose_more)),
        Found::BeforeItEnds => {
            let mut once = Some(lose_more);
            engine.set_rebuilt_hook(Some(Box::new(move || {
                if let Some(lose_more) = once.take() {
                    lose_more();
                }
            })));
        }
    }
    let floor = engine
        .checkpoint_replay_floor(&store.checkpoint)
        .expect("floor");
    let since = engine
        .oplog_read_since(floor)
        .expect("read the journal")
        .expect("a journal");
    let range = [(lost.to_vec(), lost.to_vec())];
    let repaired = engine
        .repair_partition_ranges_from_checkpoint(&store.checkpoint, &since, part, &range)
        .expect("repair the range");
    assert!(
        matches!(repaired, Rebuild::Rebuilt { .. }),
        "{part:?} {found:?}: {repaired:?}"
    );

    if found == Found::BeforeItEnds {
        assert_eq!(
            engine.pending_rebuilds().expect("intents"),
            [id],
            "{part:?}: the repair of the range answered for what it did not repair"
        );
        assert_eq!(read(&engine, part, beside), None, "{part:?}: still lost");
        let rebuilt = engine
            .repair_partition_from_checkpoint(&store.checkpoint, &since, part)
            .expect("rebuild the tree");
        assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");
    }
    store.assert_whole(&engine);
}

fn assert_damaged_records_are_not_forgotten(found: Found) {
    let (lost, beside) = (b"catalog:x", b"catalog:y");
    assert_damage_found_beside_a_range_is_not_forgotten(Partition::Deployment, lost, beside, found);
}

fn assert_damaged_nodes_are_not_forgotten(found: Found) {
    let (lost, beside) = (b"node:0:00000001", b"node:0:00000002");
    assert_damage_found_beside_a_range_is_not_forgotten(Partition::Node, lost, beside, found);
}

/// Bug prevented: whether the tree was owed a whole rebuild was looked at
/// before the repair had it. Damage recorded in between was left out of the
/// repair, which then removed its record: the tree passed for whole.
#[test]
fn records_found_damaged_before_a_range_repair_begins_are_repaired_with_it() {
    assert_damaged_records_are_not_forgotten(Found::BeforeItBegins);
}

/// As above for a tree whose lost range is cleared and written anew.
#[test]
fn nodes_found_damaged_before_a_range_repair_begins_are_repaired_with_it() {
    assert_damaged_nodes_are_not_forgotten(Found::BeforeItBegins);
}

/// Bug prevented: a repair of a range removed the record of damage found
/// elsewhere in the tree while it ran.
#[test]
fn damage_found_in_the_records_during_a_range_repair_outlives_it() {
    assert_damaged_records_are_not_forgotten(Found::BeforeItEnds);
}

/// As above for a tree whose lost range is cleared and written anew.
#[test]
fn damage_found_in_the_nodes_during_a_range_repair_outlives_it() {
    assert_damaged_nodes_are_not_forgotten(Found::BeforeItEnds);
}

/// A loss that can have taken a record of the store's own is not made good
/// from a checkpoint, which tells what that record was.
#[test]
fn a_range_repair_does_not_take_the_stores_own_records_from_a_checkpoint() {
    let store = Checkpointed::new(true);
    let engine = open_journaled(&store.config).expect("open");
    let lost = [(b"catalog:x".to_vec(), b"meta:probe".to_vec())];
    let refused = engine
        .repair_partition_ranges_from_checkpoint(
            &store.checkpoint,
            &[],
            Partition::Deployment,
            &lost,
        )
        .expect("a refusal");
    assert!(
        matches!(refused, Rebuild::Refused(RebuildRefusal::LocalStateLost)),
        "{refused:?}"
    );
    store.assert_whole(&engine);
}

/// The records under a checkpoint sealed by this store are another store's,
/// whose journal stands at the same positions: neither the seal nor the
/// positions tell them apart, the deployment they name does. Bug prevented:
/// the catalog was replaced with the other store's.
#[test]
fn the_records_of_another_store_under_our_seal_are_refused() {
    use coordinode_core::group::{DEPLOYMENT_KEY, DeploymentId};
    let bound = |store: &Checkpointed, id: u8, value: &[u8]| {
        let engine = open_journaled(&store.config).expect("open");
        engine
            .put(
                Partition::Deployment,
                DEPLOYMENT_KEY,
                &DeploymentId([id; 16]).0,
            )
            .expect("bind the deployment");
        commit_record(&engine, b"catalog:whose", value);
        let checkpoint = store.checkpoint.with_file_name(format!(
            "{}{:020}",
            crate::engine::rebuild::CHECKPOINT_PREFIX,
            1
        ));
        engine.create_checkpoint(&checkpoint).expect("checkpoint");
        commit_record(&engine, b"catalog:after", value);
        (engine, checkpoint)
    };
    let (ours, theirs) = (Checkpointed::new(false), Checkpointed::new(false));
    let (engine, checkpoint) = bound(&ours, 1, b"ours");
    let (other, foreign) = bound(&theirs, 2, b"theirs");
    let floor = engine.checkpoint_replay_floor(&checkpoint).expect("floor");
    assert_eq!(
        floor,
        other.checkpoint_replay_floor(&foreign).expect("floor"),
        "the journals stand at the same position"
    );

    let copied = checkpoint.join(records_dir());
    std::fs::remove_dir_all(&copied).expect("take our records out");
    let theirs_dir = foreign.join(records_dir());
    for (path, bytes) in tree_files(&theirs_dir) {
        let to = copied.join(path.strip_prefix(&theirs_dir).expect("under the tree"));
        std::fs::create_dir_all(to.parent().expect("a parent")).expect("dir");
        std::fs::write(&to, bytes).expect("copy");
    }
    let since = engine
        .oplog_read_since(floor)
        .expect("read the journal")
        .expect("a journal");
    assert!(!since.is_empty(), "the journal goes on past the checkpoint");
    engine.persist().expect("persist");
    let tables = records_table_ids(&engine);

    let whole = engine.repair_partition_from_checkpoint(&checkpoint, &since, Partition::Deployment);
    assert_eq!(
        read(&engine, Partition::Deployment, b"catalog:whose").as_deref(),
        Some(&b"ours"[..]),
        "the catalog after the whole repair, which gave {whole:?}"
    );
    let range = [(b"catalog:a".to_vec(), b"catalog:z".to_vec())];
    let ranged = engine.repair_partition_ranges_from_checkpoint(
        &checkpoint,
        &since,
        Partition::Deployment,
        &range,
    );
    for (way, refused) in [("whole", whole), ("range", ranged)] {
        assert!(
            matches!(
                refused,
                Ok(Rebuild::Refused(RebuildRefusal::OtherDeployment))
            ),
            "{way}: {refused:?}"
        );
    }
    for key in [&b"catalog:whose"[..], b"catalog:after"] {
        assert_eq!(
            read(&engine, Partition::Deployment, key).as_deref(),
            Some(&b"ours"[..])
        );
    }
    assert_eq!(records_table_ids(&engine), tables);
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
}

/// The records a cut-short rebuild of the deployment's records keeps in its
/// intent are refused when they do not read back whole, and the open with
/// them: a changed byte would otherwise put a route the store never had in
/// place of its own.
#[test]
fn damaged_kept_records_refuse_the_open() {
    let store = Checkpointed::new(true);
    store.cut_a_records_rebuild_short();
    let intent = store
        .primary()
        .join(REBUILD_INTENT_DIR)
        .join(RebuildTarget::Tree(TreeId::system(Partition::Deployment)).file_name());
    let whole = std::fs::read(&intent).expect("read the intent");
    assert!(!whole.is_empty(), "the intent keeps the records");

    // A change inside the last record's value keeps the encoding decodable.
    damage_file(&intent, whole.len() - 1, false);
    match open_journaled(&store.config) {
        Err(StorageError::DeploymentRecoveryRefused(RebuildRefusal::LocalStateLost)) => {}
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(engine) => panic!(
            "opened with changed records: routes {:?}",
            read(
                &engine,
                Partition::Deployment,
                &routing_key(Partition::Node)
            )
        ),
    }
    std::fs::write(&intent, &whole[..whole.len() / 2]).expect("cut the intent");
    assert!(
        matches!(
            open_journaled(&store.config),
            Err(StorageError::DeploymentRecoveryRefused(
                RebuildRefusal::LocalStateLost
            ))
        ),
        "opened with a cut intent"
    );
}

/// A namespace's Schema tree keeps this node's records about its indexes
/// (`meta:`) through a rebuild a crash cut short after its clear: the redo
/// takes them from the intent the clear left, never from the cleared tree.
/// Read from the cleared tree, they were gone.
#[test]
fn a_cut_short_schema_rebuild_keeps_the_nodes_index_records() {
    let store = Checkpointed::new(false);
    {
        let engine = open_journaled(&store.config).expect("open");
        engine
            .put(Partition::Schema, b"meta:idxarmed:probe", b"armed")
            .expect("a record of this node about an index");
        engine.persist().expect("persist");
        let schema = engine.tree(Partition::Schema).expect("schema").clone();
        assert!(
            engine
                .clear_partition_with(Partition::Schema, &schema, || {
                    Err(StorageError::Io("cut short".into()))
                })
                .is_err()
        );
    }
    let engine = open_journaled(&store.config).expect("reopen");
    assert_eq!(
        engine.pending_rebuilds().expect("intents"),
        [engine.tree_id(Partition::Schema)],
        "the cut-short rebuild is owed"
    );
    let journal = engine
        .oplog_read_since(0)
        .expect("read the journal")
        .expect("a journal");
    match engine
        .repair_partition_from_checkpoint(&store.checkpoint, &journal, Partition::Schema)
        .expect("the redo")
    {
        Rebuild::Rebuilt { .. } => {}
        other => panic!("the redo was refused: {other:?}"),
    }
    assert_eq!(
        read(&engine, Partition::Schema, b"meta:idxarmed:probe").as_deref(),
        Some(&b"armed"[..]),
        "the node's record about an index was lost"
    );
}
