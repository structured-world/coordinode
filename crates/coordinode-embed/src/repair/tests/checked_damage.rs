//! An open reads no tree in full, so what a full check found is known to the
//! next open only if the check recorded it; and a check that could not read a
//! file has found nothing out about it.

use std::collections::BTreeSet;
use std::path::PathBuf;

use coordinode_storage::scrub::{ScrubConfig, scrub_partition};
use lsm_tree::fs::{Fault, FaultFs, FaultInjector, FaultOp, FaultRule, StdFs};

use super::*;

/// The files under `dir` of the tables `part`'s tree consists of. Beside them
/// lie files made ahead for the next ones, and for a while the replaced ones.
fn tables(engine: &StorageEngine, dir: &Path, part: Partition) -> BTreeSet<PathBuf> {
    use lsm_tree::AbstractTree as _;
    let version = engine.tree(part).expect("the tree").current_version();
    let dir = tree_dir(dir, part).join("tables");
    version
        .iter_tables()
        .map(|table| dir.join(table.id().to_string()))
        .inspect(|file| assert!(file.is_file(), "no such table: {}", file.display()))
        .collect()
}

/// Rows enough, of values long enough, for a table of them to take many
/// blocks: its last then holds rows alone and none of the engine's own
/// records, which sort first and which every open reads.
const ROWS: u64 = 64;

fn padded(value: &str) -> String {
    format!("{value:.<900}")
}

/// The one table `part`'s tree consists of, whose last block holds rows alone.
fn only_table(engine: &StorageEngine, dir: &Path, part: Partition) -> PathBuf {
    use lsm_tree::AbstractTree as _;
    let version = engine.tree(part).expect("the tree").current_version();
    let blocks: Vec<_> = version
        .iter_tables()
        .map(|table| (table.id(), table.metadata.data_block_count))
        .collect();
    let [(id, 2..)] = blocks[..] else {
        unreachable!("tables and their blocks: {blocks:?}");
    };
    let file = tree_dir(dir, part).join("tables").join(id.to_string());
    assert!(file.is_file(), "no such table: {}", file.display());
    file
}

/// Flip a byte of the last data block of the table at `path`, which leaves
/// the tree one that opens whole.
fn rot(path: &Path) {
    let mut bytes = std::fs::read(path).expect("read the table");
    let archive =
        lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes)).expect("layout");
    let data = archive.toc().section(b"data").expect("data section");
    let at = usize::try_from(data.pos() + data.len() - 16).expect("offset");
    bytes[at] ^= 0xFF;
    std::fs::remove_file(path).expect("unlink the table");
    std::fs::write(path, &bytes).expect("write the damaged table");
}

/// A node tree in two tables, whose only source, the journal, was cleaned of
/// its beginning: one table rots, a full check finds it and nothing makes it
/// good. Bug prevented: only trees written past the journal had the refusal
/// recorded, so the next open owed nothing for this one, and whether it
/// noticed the loss was up to what it happened to read.
#[test]
fn an_open_does_not_forget_nodes_a_full_check_found_lost() {
    let dir = TempDir::new().expect("tempdir");
    let mut config = durable_cfg(&dir);
    config.oplog_segment_max_entries = 2;
    config.oplog_retention_secs = 1;
    let part = Partition::Node;
    let write = |engine: &StorageEngine, numbers: std::ops::RangeInclusive<u64>, value: &str| {
        for ts in numbers {
            let key = format!("node:0:{ts:08}");
            let value = padded(value);
            put(
                engine,
                ts * 10,
                PartitionId::Node,
                key.as_bytes(),
                value.as_bytes(),
            );
        }
        engine.persist().expect("persist");
    };
    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&config, oracle).expect("open");
        write(&engine, 1..=ROWS, "old");
        engine.force_compaction(part).expect("one table");
        let first = only_table(&engine, dir.path(), part);
        write(&engine, ROWS + 1..=2 * ROWS, "new");
        let removed = engine
            .oplog_purge_expired(4_000_000_000, u64::MAX)
            .expect("purge");
        assert!(removed > 0, "the cleanup removed nothing");
        drop(engine);
        rot(&first);
    }
    let id = coordinode_storage::engine::scope::store_tree(part);
    let root = checkpoint_root(dir.path());
    let survivors = |when: &str| {
        let engine = open(&dir);
        for ts in ROWS + 1..=2 * ROWS {
            let key = format!("node:0:{ts:08}");
            let read = engine.get(part, key.as_bytes()).expect("a whole table");
            let written = padded("new");
            assert_eq!(read.as_deref(), Some(written.as_bytes()), "{when}: {key}");
        }
        engine.pending_rebuilds().expect("intents")
    };

    assert_eq!(survivors("before the check"), [], "nothing is known");
    let reason = {
        let engine = open(&dir);
        assert!(engine.open_repairs().is_empty(), "the tree opened whole");
        let report = verify_and_repair(&engine, &root).expect("a refusal is no failure");
        assert!(!report.is_clean(), "{report:?}");
        let [(tree, reason)] = report.refused_trees.as_slice() else {
            unreachable!("one tree is lost: {report:?}");
        };
        assert_eq!(*tree, id);
        *reason
    };
    // What the check left on disk, before how the database words its refusal.
    assert_eq!(survivors("after the check"), [id], "what is owed");
    for when in ["first open", "second open"] {
        assert_eq!(refused_open(dir.path()), (id.to_string(), reason), "{when}");
        assert_eq!(survivors(when), [id], "{when}: what is owed");
    }
}

/// One tree has a rotten table and the system refuses to read another's. The
/// check fails: it replaces neither, records what it proved, and owes nothing
/// for the tree it knows nothing of. Bug prevented: the tree that could not be
/// read was replaced whole, or the store reported clean.
#[test]
fn a_check_that_cannot_read_a_file_replaces_nothing() {
    let dir = TempDir::new().expect("tempdir");
    let faults = Arc::new(FaultInjector::new());
    let config =
        durable_cfg(&dir).with_fs(Arc::new(FaultFs::with_injector(StdFs, Arc::clone(&faults))));
    let (rotten, unread) = (Partition::Node, Partition::EdgeProp);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&config, oracle).expect("open");
    let (node, edge) = (padded("n"), padded("e"));
    for ts in 1..=ROWS {
        let key = format!("node:0:{ts:08}");
        let (part, value) = (PartitionId::Node, node.as_bytes());
        put(&engine, ts * 10, part, key.as_bytes(), value);
        let key = format!("edgeprop:T:{ts:08}");
        let (part, value) = (PartitionId::EdgeProp, edge.as_bytes());
        put(&engine, ts * 10 + 1, part, key.as_bytes(), value);
    }
    engine.persist().expect("persist");
    let root = checkpoint_root(dir.path());
    create_checkpoint(&engine, &root).expect("checkpoint");
    engine.force_compaction(rotten).expect("one table");
    engine.force_compaction(unread).expect("one table");
    rot(&only_table(&engine, dir.path(), rotten));
    let before = [rotten, unread].map(|part| tables(&engine, dir.path(), part));

    let refused_dir = tree_dir(dir.path(), unread).join("tables");
    for op in [FaultOp::Open, FaultOp::Read, FaultOp::ReadAt] {
        let refused = Fault::Error(lsm_tree::io::ErrorKind::PermissionDenied);
        faults.arm(FaultRule::new(op, refused).on_path(refused_dir.display().to_string()));
    }
    // The refusal takes: a scrub of the tree reads none of its files.
    let (blocks, _, unreadable) =
        scrub_partition(&engine, unread, &ScrubConfig::default()).expect("scrub");
    let refused_files: BTreeSet<PathBuf> = unreadable
        .into_iter()
        .filter_map(|error| error.file)
        .collect();
    assert_eq!((blocks, &refused_files), (0, &before[1]), "not refused");
    let outcome = verify_and_repair(&engine, &root);
    // What it left behind, before what it said.
    let after = [rotten, unread].map(|part| tables(&engine, dir.path(), part));
    let owed = engine.pending_rebuilds().expect("intents");
    faults.clear();
    assert!(
        !owed.contains(&engine.tree_id(unread)),
        "a rebuild of the tree nothing is known of was begun: {owed:?}, {outcome:?}"
    );
    assert_eq!(after[1], before[1], "the unread tree: {outcome:?}");
    assert_eq!(after[0], before[0], "the rotten tree: {outcome:?}");
    let damaged = engine.tree_id(rotten);
    assert_eq!(owed, [damaged], "{outcome:?}");
    assert!(outcome.is_err(), "the check was not completed: {outcome:?}");

    let report = verify_and_repair(&engine, &root).expect("every file reads");
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(report.repaired, [damaged], "{report:?}");
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
    for ts in 1..=ROWS {
        for (part, key, value) in [
            (rotten, format!("node:0:{ts:08}"), &node),
            (unread, format!("edgeprop:T:{ts:08}"), &edge),
        ] {
            let read = engine.get(part, key.as_bytes()).expect("read");
            assert_eq!(read.as_deref(), Some(value.as_bytes()), "{key}");
        }
    }
}
