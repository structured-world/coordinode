use std::sync::Arc;

use super::{
    StorageEngine, capture_journal, capture_journal_tail, claim_checkpoint_dir, journal_lengths,
};
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::partition::Partition;
use crate::engine::rebuild::RebuildRefusal;
use crate::error::{StorageError, StorageResult};
use tempfile::TempDir;

fn disk_engine(dir: &std::path::Path) -> StorageEngine {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    StorageEngine::open(&config).expect("open engine")
}

/// A store of its own, with its journal, in `dir`.
fn journaled_engine(dir: &std::path::Path) -> Arc<StorageEngine> {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    Arc::new(StorageEngine::open_embedded(&config, oracle).expect("open engine"))
}

/// The deployment the trees of the checkpoint in `dir` record.
fn recorded_in(dir: &std::path::Path) -> Option<coordinode_core::group::DeploymentId> {
    let copy = StorageEngine::open_checkpoint(dir).expect("open the checkpoint");
    crate::engine::metadata::bound_deployment(&copy).expect("its binding")
}

/// A base a rebuild starts from names its store from the first one on, in its
/// seal and in its trees alike. A copy taken before the store had a name is
/// no such base: two stores that have none look the same.
#[test]
fn a_rebuild_base_names_its_store_and_an_unnamed_copy_proves_nothing() {
    let dir = TempDir::new().expect("tempdir");
    let engine = journaled_engine(dir.path());
    engine.put(Partition::Node, b"k", b"v").expect("put");
    let copies = TempDir::new().expect("tempdir");
    let unnamed = copies.path().join("unnamed");
    engine.create_checkpoint(&unnamed).expect("a copy");
    assert_eq!(
        engine.replay_floor_of_own(&unnamed).expect("read"),
        Err(RebuildRefusal::UnnamedCheckpoint),
        "while the store has no name either"
    );

    let base = engine.create_rebuild_base(2).expect("the base");
    let bound = crate::engine::metadata::bound_deployment(&engine).expect("read");
    assert!(
        bound.is_some(),
        "the base was taken of a store with no name"
    );
    engine
        .replay_floor_of_own(&base)
        .expect("read")
        .expect("the store's own base");
    assert_eq!(recorded_in(&base), bound);
    assert_eq!(
        engine.replay_floor_of_own(&unnamed).expect("read"),
        Err(RebuildRefusal::UnnamedCheckpoint)
    );

    let second = engine.create_rebuild_base(2).expect("the next base");
    assert_eq!(recorded_in(&second), bound, "the name stands");
}

/// A store named while a checkpoint of it is copied: the copy is sealed with
/// what its trees record, which is no name. Sealed with the one the store has
/// by then, it would vouch for records it does not hold.
#[test]
fn a_store_named_behind_the_pins_leaves_the_copy_unnamed() {
    let dir = TempDir::new().expect("tempdir");
    let engine = journaled_engine(dir.path());
    engine.put(Partition::Node, b"k", b"v").expect("put");
    let named = Arc::clone(&engine);
    engine.set_trees_pinned_hook(Some(Box::new(move || {
        named.found_deployment().expect("name the store");
    })));
    let copies = TempDir::new().expect("tempdir");
    let copy = copies.path().join("copy");
    let taken = engine.create_checkpoint(&copy);
    engine.set_trees_pinned_hook(None);
    taken.expect("a copy");

    let bound = crate::engine::metadata::bound_deployment(&engine).expect("read");
    assert!(bound.is_some(), "named meanwhile");
    assert_eq!(
        engine.replay_floor_of_own(&copy).expect("read"),
        Err(RebuildRefusal::UnnamedCheckpoint)
    );
    assert_eq!(recorded_in(&copy), None);
}

/// A base taken while others found the store's name: one name is recorded, and
/// the base carries that one, never a candidate that lost.
#[test]
fn a_base_taken_while_the_store_is_named_carries_the_recorded_name() {
    for _ in 0..5 {
        let dir = TempDir::new().expect("tempdir");
        let engine = journaled_engine(dir.path());
        let barrier = std::sync::Barrier::new(3);
        let base = std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    barrier.wait();
                    engine.found_deployment().expect("name the store");
                });
            }
            barrier.wait();
            engine.create_rebuild_base(1).expect("the base")
        });
        let bound = crate::engine::metadata::bound_deployment(&engine).expect("read");
        assert!(bound.is_some());
        assert_eq!(recorded_in(&base), bound);
        engine
            .replay_floor_of_own(&base)
            .expect("read")
            .expect("the store's own base");
    }
}

/// A store that holds history and has lost its name gets no new one for a
/// base: the history would pass for another store's. No base is left behind.
#[test]
fn a_store_that_lost_its_name_gets_no_base() {
    let dir = TempDir::new().expect("tempdir");
    let engine = journaled_engine(dir.path());
    engine
        .put(Partition::NodeHistory, b"version", b"v")
        .expect("history");
    for _ in 0..2 {
        assert!(matches!(
            engine.create_rebuild_base(1),
            Err(StorageError::HistoryDomainMissing)
        ));
    }
    assert_eq!(
        crate::engine::metadata::bound_deployment(&engine).expect("read"),
        None
    );
    let bases = crate::engine::rebuild::checkpoint_dirs(&engine.checkpoint_root()).expect("list");
    assert!(bases.is_empty(), "{bases:?}");
}

/// A `page_ecc = ForceOn` endpoint makes
/// `to_tree_config_with_routing` request `Config::page_ecc(true)`.
/// Verify the engine opens (no `PageEccUnsupported`), and a value
/// survives a flush-to-SST + reopen — i.e. it round-trips through
/// the Reed-Solomon-trailered block codec. Only meaningful with the
/// `page_ecc` feature compiled, so the test is gated on it.
#[cfg(feature = "page_ecc")]
#[test]
fn page_ecc_force_on_round_trips_through_sst() {
    use crate::engine::config::PageEccPolicy;

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "ecc",
            dir.path(),
            Media::Hdd,
            Durability::Durable, // ForceOn overrides Durable's Auto-off
            Tier::Warm,
        )
        .with_page_ecc(PageEccPolicy::ForceOn),
    ]);

    let engine = StorageEngine::open(&config).expect("open engine with page_ecc");
    engine
        .put(Partition::Node, b"k-ecc", b"v-ecc")
        .expect("put");
    // Flush memtable → SST so the page-ECC block codec runs on disk.
    engine.persist().expect("persist to SST");
    drop(engine);

    // Reopen and read back through the ECC-decoded SST block path.
    let reopened = StorageEngine::open(&config).expect("reopen engine with page_ecc");
    assert_eq!(
        reopened
            .get(Partition::Node, b"k-ecc")
            .expect("get")
            .as_deref(),
        Some(b"v-ecc".as_ref()),
        "value must round-trip through page-ECC SST blocks",
    );
}

/// A checkpoint is documented as a complete database: `STORAGE COLUMNAR`
/// tables live outside the partition trees, so they must be captured too, or
/// a store served from the checkpoint silently loses every columnar row.
#[cfg(feature = "columnar")]
#[test]
fn checkpoint_carries_the_columnar_tables() {
    let src_dir = TempDir::new().expect("src tempdir");
    let engine = disk_engine(src_dir.path());
    let at = engine.next_seqno();
    engine
        .columnar_insert("metrics", b"row-1".to_vec(), b"v1".to_vec(), at)
        .expect("insert");

    let ckpt_parent = TempDir::new().expect("ckpt parent");
    let target = ckpt_parent.path().join("snap");
    engine.create_checkpoint(&target).expect("checkpoint");
    drop(engine);

    let restored = disk_engine(&target);
    assert_eq!(
        restored
            .columnar_scan("metrics", restored.snapshot())
            .expect("scan"),
        vec![(b"row-1".to_vec(), b"v1".to_vec())]
    );
}

/// A checkpoint is a repair base and is opened as one: nothing compacts it,
/// so the versions it holds are all still there however long it is open. A
/// compaction there would collect superseded versions under a watermark the
/// checkpoint's own clock never set, and a rebuild reading the copy would
/// lose the history the copy was taken to keep.
#[cfg(feature = "columnar")]
#[test]
fn an_open_checkpoint_keeps_every_version_it_holds() {
    let src_dir = TempDir::new().expect("src tempdir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        src_dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.compaction_workers = 0;
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open");
    // Overlapping runs past the level-0 trigger: a compaction is due.
    const RUNS: usize = 8;
    for round in 0..RUNS {
        engine
            .columnar_insert(
                "t",
                b"k".to_vec(),
                (round as u64).to_le_bytes().to_vec(),
                oracle.next().as_raw(),
            )
            .expect("insert");
        engine.flush_columnar_table("t").expect("flush");
    }
    let ckpt_parent = TempDir::new().expect("ckpt parent");
    let target = ckpt_parent.path().join("snap");
    engine.create_checkpoint(&target).expect("checkpoint");
    drop(engine);

    let checkpoint = StorageEngine::open_checkpoint(&target).expect("open the checkpoint");
    let tree = checkpoint.columnar_table_tree("t").expect("the copy");
    let versions = || {
        crate::engine::rebuild::tree_history(&tree)
            .expect("history")
            .filter(|e| e.key().as_ref() == b"k")
            .count()
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while std::time::Instant::now() < deadline {
        assert_eq!(versions(), RUNS, "an open checkpoint lost versions");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// A store spread over several endpoints checkpoints into one directory, and
/// the checkpoint opens there: its persisted per-level routing names
/// endpoints the checkpoint does not have.
#[test]
fn checkpoint_of_a_multi_endpoint_store_opens_in_one_directory() {
    let hot = TempDir::new().expect("hot");
    let cold = TempDir::new().expect("cold");
    let config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "hot",
            hot.path(),
            Media::Nvme,
            Durability::Durable,
            Tier::Hot,
        ),
        EndpointConfig::new(
            "cold",
            cold.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Cold,
        ),
    ]);
    let engine = StorageEngine::open(&config).expect("open");
    for i in 0..64u32 {
        engine
            .put(Partition::Node, format!("node:0:{i:04}").as_bytes(), b"v")
            .expect("put");
    }
    engine.persist().expect("persist");
    engine
        .force_compaction(Partition::Node)
        .expect("compact to the cold level");

    let ckpt_parent = TempDir::new().expect("ckpt parent");
    let target = ckpt_parent.path().join("snap");
    engine.create_checkpoint(&target).expect("checkpoint");
    drop(engine);

    let restored = StorageEngine::open_checkpoint(&target).expect("open checkpoint");
    assert_eq!(
        restored
            .prefix_scan(Partition::Node, b"node:0:")
            .expect("scan")
            .count(),
        64
    );
}

#[test]
fn checkpoint_round_trips_all_partitions() {
    let src_dir = TempDir::new().expect("src tempdir");
    let engine = disk_engine(src_dir.path());

    // Seed a couple of partitions, including Schema (which carries the
    // interner) and Node (the main data partition).
    engine
        .put(Partition::Node, b"k-node", b"v-node")
        .expect("put node");
    engine
        .put(Partition::Schema, b"k-schema", b"v-schema")
        .expect("put schema");
    engine
        .put(Partition::Adj, b"adj:T:out:x", b"posting")
        .expect("put adj");

    // Checkpoint into a fresh sibling dir.
    let ckpt_parent = TempDir::new().expect("ckpt parent");
    let target = ckpt_parent.path().join("snap1");
    let summary = engine.create_checkpoint(&target).expect("checkpoint");
    assert_eq!(
        summary.partitions,
        Partition::all().len(),
        "every partition tree must be checkpointed"
    );
    // A checkpoint lays its trees out as the store does: the deployment's
    // own under `system`, the data's under its namespace's directory. Assert
    // the exact lower-case paths: a capitalised path silently passes on
    // case-insensitive filesystems (macOS) and fails on case-sensitive ones
    // (Linux CI).
    assert!(
        target.join("ns/0000000000000001/node").exists(),
        "Node partition dir in checkpoint"
    );
    assert!(
        target.join("ns/0000000000000001/schema").exists(),
        "Schema partition dir in checkpoint"
    );
    assert!(
        target.join("system/raft").exists(),
        "Raft partition dir in checkpoint"
    );
    assert!(
        target.join("system/deployment").exists(),
        "the deployment's records in checkpoint"
    );
    assert!(
        !target.join("system/schema").exists(),
        "no namespace Schema tree in the system set"
    );
    assert!(
        !target.join(Partition::Node.name()).exists(),
        "no tree at the checkpoint's root"
    );

    // Drop the source engine, then open a brand-new engine against the
    // checkpoint and confirm every written key is present and correct.
    drop(engine);
    let restored = disk_engine(&target);
    assert_eq!(
        restored
            .get(Partition::Node, b"k-node")
            .expect("get node")
            .as_deref(),
        Some(b"v-node".as_ref()),
        "node value must survive the checkpoint"
    );
    assert_eq!(
        restored
            .get(Partition::Schema, b"k-schema")
            .expect("get schema")
            .as_deref(),
        Some(b"v-schema".as_ref()),
        "schema value must survive the checkpoint"
    );
    assert_eq!(
        restored
            .get(Partition::Adj, b"adj:T:out:x")
            .expect("get adj")
            .as_deref(),
        Some(b"posting".as_ref()),
        "adjacency value must survive the checkpoint"
    );
}

/// A sealed journal segment never changes again, so a checkpoint shares it
/// with the store instead of copying it: every checkpoint used to carry a
/// full copy of the journal. The active segment is still being written and
/// is copied. Both read back whole from the checkpoint.
#[test]
fn checkpoint_links_sealed_journal_segments_and_copies_the_active_one() {
    use crate::engine::config::SyncMethod;
    use crate::oplog::entry::{OplogEntry, OplogOp};
    use crate::oplog::segment::{SegmentReader, SegmentWriter};

    let entry = |index: u64| OplogEntry {
        ts: 1000 + index,
        term: 1,
        index,
        shard: 0,
        ops: vec![OplogOp::Insert {
            partition: 1,
            key: format!("node:k{index}").into_bytes(),
            value: vec![7u8; 512],
        }],
        is_migration: false,
        pre_images: None,
    };

    let src_dir = TempDir::new().expect("src tempdir");
    let engine = disk_engine(src_dir.path());
    let journal = src_dir.path().join("oplog").join("0");
    std::fs::create_dir_all(&journal).expect("journal dir");
    let sealed_name = "oplog-00000000000000000001.bin";
    let active_name = "oplog-00000000000000000009.bin";
    let mut sealed =
        SegmentWriter::create(&journal.join(sealed_name), 0, 1, SyncMethod::Full).expect("sealed");
    for i in 1..9 {
        sealed.append(&entry(i)).expect("append");
    }
    sealed.seal().expect("seal");
    let mut active =
        SegmentWriter::create(&journal.join(active_name), 0, 9, SyncMethod::Full).expect("active");
    active.append(&entry(9)).expect("append");
    active.flush_and_sync().expect("sync");

    let ckpt_parent = TempDir::new().expect("ckpt parent");
    let target = ckpt_parent.path().join("snap");
    let summary = engine.create_checkpoint(&target).expect("checkpoint");
    let captured = target.join("oplog").join("0");

    let active_len = std::fs::metadata(journal.join(active_name))
        .expect("active len")
        .len();
    assert_eq!(
        summary.oplog_bytes, active_len,
        "only the active segment is copied"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let ino = |p: &std::path::Path| std::fs::metadata(p).expect("metadata").ino();
        assert_eq!(
            ino(&captured.join(sealed_name)),
            ino(&journal.join(sealed_name)),
            "the sealed segment is the same file"
        );
        assert_ne!(
            ino(&captured.join(active_name)),
            ino(&journal.join(active_name)),
            "the active segment is a copy"
        );
    }

    // Appending to the store's active segment does not reach the copy.
    active.append(&entry(10)).expect("append");
    active.flush_and_sync().expect("sync");
    drop(active);
    let read = SegmentReader::open(&captured.join(sealed_name)).expect("read sealed");
    assert_eq!(read.entries().len(), 8);
    let tail = SegmentReader::open_active(&captured.join(active_name)).expect("read active");
    assert_eq!(tail.entries().len(), 1);
}

#[test]
fn checkpoint_refuses_existing_target() {
    let src_dir = TempDir::new().expect("src tempdir");
    let engine = disk_engine(src_dir.path());
    let existing = TempDir::new().expect("existing target");
    match engine.create_checkpoint(existing.path()) {
        Err(e) => assert!(
            format!("{e}").contains("already exists"),
            "must refuse to overwrite an existing target, got: {e}"
        ),
        Ok(_) => panic!("checkpoint must refuse an existing target"),
    }
}

/// Flushes that outpace compaction leave more than 255 runs in L0 (the L0
/// backpressure wall only rejects client writes, and an operator may raise
/// it). The storage engine used to write such a level into a manifest
/// snapshot with its run count wrapped to a byte, so a checkpoint of it did
/// not open. Both the checkpoint and the source must open with every run.
#[test]
fn checkpoint_of_more_than_255_l0_runs_opens_with_every_run() {
    use lsm_tree::AbstractTree;

    const RUNS: usize = 300;

    let src_dir = TempDir::new().expect("src tempdir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        src_dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    // No compaction worker, so nothing folds L0 while it grows.
    config.compaction_workers = 0;
    let engine = StorageEngine::open(&config).expect("open engine");

    for i in 0..RUNS {
        let key = format!("k{i:05}");
        engine
            .put(Partition::Node, key.as_bytes(), key.as_bytes())
            .expect("put key");
        // Every flush also rewrites `zzz`, so each table overlaps every other
        // one and each flush stays a run of its own.
        engine
            .put(Partition::Node, b"zzz", key.as_bytes())
            .expect("put zzz");
        engine
            .tree(Partition::Node)
            .expect("node tree")
            .flush_active_memtable(0)
            .expect("flush");
    }
    assert!(
        engine
            .tree(Partition::Node)
            .expect("node tree")
            .l0_run_count()
            > 255,
        "the scenario needs a level wider than a byte can count",
    );

    let ckpt_parent = TempDir::new().expect("ckpt parent");
    let target = ckpt_parent.path().join("wide");
    engine.create_checkpoint(&target).expect("checkpoint");
    drop(engine);

    let newest = format!("k{:05}", RUNS - 1);
    for (what, dir) in [("checkpoint", target.as_path()), ("source", src_dir.path())] {
        let reopened = disk_engine(dir);
        for i in 0..RUNS {
            let key = format!("k{i:05}");
            assert_eq!(
                reopened
                    .get(Partition::Node, key.as_bytes())
                    .expect("get")
                    .as_deref(),
                Some(key.as_bytes()),
                "{key} must read back from the {what}",
            );
        }
        // The newest run still shadows the older ones: run order survived.
        assert_eq!(
            reopened
                .get(Partition::Node, b"zzz")
                .expect("get zzz")
                .as_deref(),
            Some(newest.as_bytes()),
            "run order must survive in the {what}",
        );
    }
}

/// A journal directory holding one synthetic sealed segment; returns the
/// directory and the segment's path.
fn sealed_journal(root: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
    use crate::oplog::entry::{OplogEntry, OplogOp};
    let src = root.join("oplog");
    let mut log = crate::oplog::OplogManager::open(&src, 0, 64 * 1024 * 1024, 1000, 3600)
        .expect("open journal");
    for index in 1..=8u64 {
        log.append(&OplogEntry {
            ts: index,
            term: 1,
            index,
            shard: 0,
            ops: vec![OplogOp::Insert {
                partition: 1,
                key: format!("k{index}").into_bytes(),
                value: vec![b'v'; 64],
            }],
            is_migration: false,
            pre_images: None,
        })
        .expect("append");
    }
    log.rotate().expect("seal");
    drop(log);
    let segment = std::fs::read_dir(&src)
        .expect("journal dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| crate::oplog::segment::is_sealed(p).unwrap_or(false))
        .expect("a sealed segment");
    (src, segment)
}

/// A second capture of the journal into a directory that already holds the
/// first one is refused, and never writes into a sealed segment: there the
/// target file is a hard link to the live segment, so a copy onto it would
/// truncate the journal's own bytes.
#[test]
fn a_second_journal_capture_into_the_same_directory_leaves_the_segment_intact() {
    let dir = TempDir::new().expect("tempdir");
    let (src, segment) = sealed_journal(dir.path());
    let before = std::fs::read(&segment).expect("read segment");
    let target = dir.path().join("ckpt");
    claim_checkpoint_dir(&target).expect("claim");
    let dst = target.join("oplog");
    let footprints = Default::default();
    capture_journal(&src, &dst, &footprints).expect("first capture");
    assert!(
        capture_journal(&src, &dst, &footprints).is_err(),
        "a capture over an existing one was accepted"
    );
    assert_eq!(
        std::fs::read(&segment).expect("read segment"),
        before,
        "the live sealed segment changed"
    );
}

/// Entries appended after the first capture of the journal reach the copy
/// through the tail capture: a new segment is added, the grown active one
/// is captured again, and the copy reads every entry in order. A sealed
/// segment the copy already links stays the same file.
#[test]
fn the_tail_capture_brings_the_journal_copy_up_to_the_journal() {
    use crate::oplog::entry::{OplogEntry, OplogOp};
    let entry = |index: u64| OplogEntry {
        ts: index,
        term: 1,
        index,
        shard: 0,
        ops: vec![OplogOp::Insert {
            partition: 1,
            key: format!("k{index}").into_bytes(),
            value: vec![b'v'; 64],
        }],
        is_migration: false,
        pre_images: None,
    };
    let dir = TempDir::new().expect("tempdir");
    let (src, segment) = sealed_journal(dir.path());
    let target = dir.path().join("ckpt");
    claim_checkpoint_dir(&target).expect("claim");
    let dst = target.join("oplog");
    let footprints = Default::default();
    capture_journal(&src, &dst, &footprints).expect("first capture");

    let mut log = crate::oplog::OplogManager::open(&src, 0, 64 * 1024 * 1024, 1000, 3600)
        .expect("reopen journal");
    for index in 9..=12u64 {
        log.append(&entry(index)).expect("append");
    }
    log.flush().expect("flush");
    let end = journal_lengths(&src).expect("the journal's end");
    capture_journal_tail(&src, &dst, &end, &footprints).expect("tail capture");
    // Grown again: the active segment's copy is replaced, not appended to.
    log.append(&entry(13)).expect("append");
    log.flush().expect("flush");
    drop(log);
    let end = journal_lengths(&src).expect("the journal's end");
    capture_journal_tail(&src, &dst, &end, &footprints).expect("second tail capture");

    let mut copy = crate::oplog::OplogManager::open(&dst, 0, 64 * 1024 * 1024, 1000, 3600)
        .expect("open the copy");
    let indices: Vec<u64> = copy
        .read_range(0, u64::MAX)
        .expect("read the copy")
        .iter()
        .map(|e| e.index)
        .collect();
    assert_eq!(indices, (1..=13).collect::<Vec<_>>());
    let name = segment.file_name().expect("segment name");
    assert_eq!(
        std::fs::read(dst.join(name)).expect("read the copy's segment"),
        std::fs::read(&segment).expect("read the segment"),
        "the sealed segment's copy is unchanged"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let ino = |p: &std::path::Path| std::fs::metadata(p).expect("metadata").ino();
        assert_eq!(
            ino(&dst.join(name)),
            ino(&segment),
            "the sealed segment is still the same file"
        );
    }
}

/// Two checkpoints into the same directory at once: exactly one gets the
/// directory, the other is refused as `TargetExists`, and the journal's
/// sealed segment keeps its bytes.
#[test]
fn concurrent_checkpoints_into_one_directory_claim_it_once() {
    for _ in 0..50 {
        let dir = TempDir::new().expect("tempdir");
        let (src, segment) = sealed_journal(dir.path());
        let before = std::fs::read(&segment).expect("read segment");
        let target = dir.path().join("ckpt");
        let barrier = std::sync::Barrier::new(2);
        let outcomes: Vec<StorageResult<u64>> = std::thread::scope(|s| {
            let racers: Vec<_> = (0..2)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        claim_checkpoint_dir(&target)?;
                        capture_journal(&src, &target.join("oplog"), &Default::default())
                    })
                })
                .collect();
            racers
                .into_iter()
                .map(|r| r.join().expect("racer"))
                .collect()
        });
        let won = outcomes.iter().filter(|o| o.is_ok()).count();
        assert_eq!(won, 1, "claims granted: {outcomes:?}");
        assert!(
            outcomes
                .iter()
                .any(|o| matches!(o, Err(StorageError::TargetExists { .. }))),
            "the loser was not refused as an existing target: {outcomes:?}"
        );
        assert_eq!(
            std::fs::read(&segment).expect("read segment"),
            before,
            "the live sealed segment changed"
        );
    }
}
