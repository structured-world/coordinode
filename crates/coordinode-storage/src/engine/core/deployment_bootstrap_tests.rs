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
    let dir = endpoint.join(records_dir());
    let numbered = |rest: Option<&str>| {
        rest.is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()))
    };
    let mut lost = 0;
    for entry in std::fs::read_dir(&dir)
        .expect("read the deployment tree's dir")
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
        engine
            .create_checkpoint(
                &crate::engine::rebuild::checkpoint_root(&primary).join(format!(
                    "{}{:020}",
                    crate::engine::rebuild::CHECKPOINT_PREFIX,
                    1
                )),
            )
            .expect("checkpoint");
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
