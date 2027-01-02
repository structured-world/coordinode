//! A loss known to lie in some key ranges is repaired in them alone, from
//! whichever source has them: the rest of the tree, which may be terabytes,
//! is neither read nor written, and every record keeps its revision.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use coordinode_core::graph::types::Value;
use coordinode_storage::error::StorageError;
use lsm_tree::AbstractTree as _;
use lsm_tree::fs::{Fault, FaultFs, FaultInjector, FaultOp, FaultRule, StdFs};

use super::*;
use crate::Database;

/// Rows written to each half of the tree.
const ROWS: u32 = 64;

/// What the lost range is rebuilt from.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Basis {
    ACheckpoint,
    TheJournal,
    /// The journal, the checkpoint's copy of the range being damaged.
    TheJournalPastACheckpoint,
    /// The journal, the checkpoint's copy having the range whole and only the
    /// record of what it covers damaged.
    TheJournalPastACoverage,
}

/// Records by key, each with its value and its revision.
type Records = BTreeMap<Vec<u8>, (Vec<u8>, u64)>;

/// The files of the tables `engine`'s Node tree consists of. Its directory
/// tells less: it has empty files made ahead for tables to come.
fn node_tables(engine: &StorageEngine) -> BTreeSet<PathBuf> {
    engine
        .tree(Partition::Node)
        .expect("the tree")
        .current_version()
        .iter_tables()
        .map(|table| table.path.to_path_buf())
        .collect()
}

/// A row's value: long enough for a table of them to take many blocks, short
/// enough to stay in the table.
fn padded(value: &str) -> String {
    format!("{value:.<900}")
}

/// The tables of `engine`'s Node tree holding rows of `half` and none of the
/// other: each begins with the engine's own rows, which sort below all.
fn tables_of(engine: &StorageEngine, half: &[u8]) -> Vec<PathBuf> {
    let version = engine
        .tree(Partition::Node)
        .expect("the tree")
        .current_version();
    let tables: Vec<PathBuf> = version
        .iter_tables()
        .filter(|table| {
            let min = table.metadata.key_range.min();
            table.metadata.key_range.max().starts_with(half)
                && (min.starts_with(half) || min.starts_with(b"\0"))
                && table.metadata.data_block_count > 1
        })
        .map(|table| table.path.to_path_buf())
        .collect();
    assert!(
        !tables.is_empty(),
        "no table of the half alone: {:?}",
        version
            .iter_tables()
            .map(|table| {
                let keys = &table.metadata.key_range;
                (
                    table.id(),
                    keys.min().escape_ascii().to_string(),
                    keys.max().escape_ascii().to_string(),
                    table.metadata.item_count,
                    table.metadata.data_block_count,
                )
            })
            .collect::<Vec<_>>()
    );
    tables
}

/// Which data block of a table to damage.
#[derive(Debug, Clone, Copy)]
enum Block {
    /// The only one, of a table of the engine's own rows.
    Coverage,
    /// The last, holding rows and none of the engine's own.
    Rows,
}

/// Flip a byte in the `block` of the table at `path`, in place: whoever has
/// it open, or linked, sees the damage.
fn damage(path: &Path, block: Block) {
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("open the table");
    let archive = lsm_tree::sfa::Reader::from_reader(&mut file).expect("layout");
    let data = archive.toc().section(b"data").expect("data section");
    let at = match block {
        Block::Coverage => data.pos() + data.len() / 2,
        Block::Rows => data.pos() + data.len() - 16,
    };
    let mut byte = [0];
    file.seek(SeekFrom::Start(at)).expect("seek");
    file.read_exact(&mut byte).expect("read");
    file.seek(SeekFrom::Start(at)).expect("seek");
    file.write_all(&[byte[0] ^ 0xFF]).expect("damage");
}

/// The records the Node tree holds in its `m` half.
fn records(engine: &StorageEngine) -> Records {
    engine
        .prefix_scan(Partition::Node, b"m:")
        .expect("scan")
        .map(|guard| {
            let (key, value) = guard.into_owned().expect("row");
            let (read, revision) = engine
                .read_versioned(Partition::Node, &key, |found| {
                    found.map(|(read, revision)| (read.to_vec(), revision))
                })
                .expect("get")
                .expect("the scan gave it");
            assert_eq!(read[..], value[..], "one record, read two ways");
            (key, (value.to_vec(), revision))
        })
        .collect()
}

/// Where the Node tree keeps the first journal entry it may lack: all that is
/// read of its record of what it covers when no later entry is marked, as in
/// a checkpoint, which writes it anew in a table of its own.
const COVERED_TO: &[u8] = b"\0cjb";

/// The tables of `engine`'s Node tree that may hold the row at
/// [`COVERED_TO`].
fn coverage_tables(engine: &StorageEngine) -> Vec<PathBuf> {
    let version = engine
        .tree(Partition::Node)
        .expect("the tree")
        .current_version();
    version
        .iter_tables()
        .filter(|table| {
            let keys = &table.metadata.key_range;
            keys.min()[..] <= *COVERED_TO && *COVERED_TO <= keys.max()[..]
        })
        .inspect(|table| {
            let last = table.metadata.key_range.max();
            assert!(last.starts_with(b"\0"), "rows beside it: {last:?}");
        })
        .map(|table| table.path.to_path_buf())
        .collect()
}

/// Damage the checkpoint's own copy of what `basis` has it damaged in.
fn damage_the_copy(checkpoint: &Path, basis: Basis) {
    let copy = StorageEngine::open_checkpoint(checkpoint).expect("open the checkpoint");
    let (block, tables) = match basis {
        Basis::TheJournalPastACheckpoint => (Block::Rows, tables_of(&copy, b"m:")),
        Basis::TheJournalPastACoverage => (Block::Coverage, coverage_tables(&copy)),
        Basis::ACheckpoint | Basis::TheJournal => return,
    };
    drop(copy);
    assert!(!tables.is_empty(), "nothing to damage for {basis:?}");
    for table in tables {
        assert!(table.starts_with(checkpoint), "{}", table.display());
        // Its own file, not the one the live tree links.
        let copy = table.with_extension("copy");
        std::fs::copy(&table, &copy).expect("copy");
        std::fs::rename(&copy, &table).expect("replace the link");
        damage(&table, block);
    }
    if basis == Basis::TheJournalPastACoverage {
        let copy = StorageEngine::open_checkpoint(checkpoint).expect("open the checkpoint");
        assert_eq!(records(&copy).len(), ROWS as usize, "the range reads whole");
        let covered = copy
            .tree(Partition::Node)
            .expect("the tree")
            .get(COVERED_TO, lsm_tree::SeqNo::MAX);
        assert!(covered.is_err(), "its coverage does not: {covered:?}");
    }
}

/// A store whose Node tree lost every row of its `m` half, the other half's
/// table being damaged, which nothing has read yet.
struct Lost {
    dir: TempDir,
    engine: Arc<StorageEngine>,
    /// The `m` records as they were read before the loss.
    acknowledged: Records,
    /// The damaged table of the other half, and what it holds now.
    neighbour: (PathBuf, Vec<u8>),
}

impl Lost {
    fn new(basis: Basis) -> Self {
        Self::over(basis, |config| config)
    }

    /// As [`Self::new`], in a store opened with what `configure` makes of the
    /// configuration.
    fn over(basis: Basis, configure: impl FnOnce(StorageConfig) -> StorageConfig) -> Self {
        let dir = TempDir::new().expect("tempdir");
        let oracle = Arc::new(TimestampOracle::new());
        let config = configure(durable_cfg(&dir));
        let engine = Arc::new(StorageEngine::open_embedded(&config, oracle).expect("open"));
        let mut ts = 0;
        let mut write = |half: &str, i: u32, value: &str| {
            ts += 1;
            let key = format!("{half}:{i:08}");
            put(
                &engine,
                ts,
                PartitionId::Node,
                key.as_bytes(),
                padded(value).as_bytes(),
            );
        };

        (0..ROWS).for_each(|i| write("a", i, "healthy"));
        engine.persist().expect("persist");
        (0..ROWS).for_each(|i| write("m", i, "first"));
        engine.persist().expect("persist");

        if basis != Basis::TheJournal {
            let checkpoint =
                create_checkpoint(&engine, &checkpoint_root(dir.path())).expect("checkpoint");
            damage_the_copy(&checkpoint, basis);
        }
        // Newer than the checkpoint: a row changed and a row added.
        write("m", 0, "second");
        write("m", ROWS, "added");
        let acknowledged = records(&engine);
        assert_eq!(acknowledged.len(), ROWS as usize + 1);
        let revisions: BTreeSet<u64> = acknowledged.values().map(|(_, at)| *at).collect();
        assert_eq!(revisions.len(), acknowledged.len(), "a commit each");

        let path = tables_of(&engine, b"a:").swap_remove(0);
        damage(&path, Block::Rows);
        let held = std::fs::read(&path).expect("read");
        engine
            .remove_range(Partition::Node, b"m", b"n")
            .expect("lose the range");
        assert!(records(&engine).is_empty(), "the range is lost");
        Self {
            dir,
            engine,
            acknowledged,
            neighbour: (path, held),
        }
    }

    fn repair(&self) -> StorageResult<Source> {
        repair_range(&self.engine, self.dir.path(), b"m:", b"m:99999999")
    }
}

/// Repair the keys `min..=max` of the Node tree, as an open that found them
/// lost does.
fn repair_range(
    engine: &StorageEngine,
    dir: &Path,
    min: &[u8],
    max: &[u8],
) -> StorageResult<Source> {
    let mut sources = Sources::find(engine, &checkpoint_root(dir))?;
    let job = TreeJob {
        tree: engine.tree_id(Partition::Node),
        ranges: Some(vec![(min.to_vec(), max.to_vec())]),
        damaged: false,
    };
    sources.rebuild_tree(engine, &job, &[])
}

/// Repair the range on `basis` beside a damaged table of the other half: a
/// repair that read the whole tree would find that damage, one that wrote the
/// tree anew would lose the table.
fn assert_only_the_range_is_repaired(basis: Basis) {
    let lost = Lost::new(basis);
    let source = lost.repair().expect("the damage beside is not looked at");
    let (journal, extent) = match source {
        Source::Journal(extent) => (true, extent),
        Source::Checkpoint(extent) => (false, extent),
        Source::Records(_) | Source::Neither(_) => unreachable!("neither has the range"),
    };
    assert_eq!(extent, RebuildExtent::Ranges);
    assert_eq!(journal, basis != Basis::ACheckpoint);

    let Lost {
        dir,
        engine,
        acknowledged,
        neighbour: (path, held),
    } = lost;
    assert_eq!(records(&engine), acknowledged, "repaired");
    let node = engine.tree_id(Partition::Node);
    let owed = engine.pending_rebuilds().expect("intents");
    assert!(!owed.contains(&node), "nothing is owed");
    drop(engine);
    assert_eq!(records(&open(&dir)), acknowledged, "after a reopen");
    assert!(
        std::fs::read(path).expect("the table stays") == held,
        "the table beside was written"
    );
}

/// Bugs prevented: the check of a repaired range read the whole tree, and
/// every restored record took the revision of the repair.
#[test]
fn a_range_is_repaired_from_a_checkpoint_leaving_the_rest() {
    assert_only_the_range_is_repaired(Basis::ACheckpoint);
}

/// Bug prevented: without a checkpoint a lost range had the whole tree
/// cleared and written anew from the journal.
#[test]
fn a_range_is_repaired_from_the_journal_leaving_the_rest() {
    assert_only_the_range_is_repaired(Basis::TheJournal);
}

/// Bug prevented: damage in the checkpoint's copy of the range ended the
/// repair with a read error, though the journal held every row.
#[test]
fn a_range_damaged_in_the_checkpoint_is_repaired_from_the_journal() {
    assert_only_the_range_is_repaired(Basis::TheJournalPastACheckpoint);
}

/// Bug prevented: a checkpoint whose rows read but whose record of what they
/// cover does not ended the repair with a read error. How far the journal must
/// carry its rows is then not known, so the journal alone is the source.
#[test]
fn a_range_is_repaired_from_the_journal_past_a_damaged_coverage_record() {
    assert_only_the_range_is_repaired(Basis::TheJournalPastACoverage);
}

/// The narrower check still reads what the repair wrote: damage there leaves
/// the rebuild owed.
#[test]
fn a_damaged_repair_of_a_range_is_not_taken() {
    let lost = Lost::new(Basis::ACheckpoint);
    let before = node_tables(&lost.engine);
    let damaged = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&damaged);
    // The engine owns the hook, so the hook does not own the engine.
    let engine = Arc::downgrade(&lost.engine);
    lost.engine.set_rebuilt_hook(Some(Box::new(move || {
        let engine = engine.upgrade().expect("the engine runs the hook");
        for table in node_tables(&engine).difference(&before) {
            damage(table, Block::Rows);
            count.fetch_add(1, Ordering::Relaxed);
        }
    })));
    let node = lost.engine.tree_id(Partition::Node);
    let repaired = lost.repair();
    assert!(damaged.load(Ordering::Relaxed) > 0, "the repair wrote");
    match repaired {
        Err(StorageError::RebuildDamaged { tree, .. }) => {
            assert_eq!(tree, format!("the {node} tree"));
        }
        Err(other) => unreachable!("{other}"),
        Ok(_) => unreachable!("the damaged result was taken"),
    }
    assert_eq!(lost.engine.pending_rebuilds().expect("intents"), [node]);
}

/// A full check finds the rotten table beside the range while the repair of the
/// range has its own record of the tree on disk, and ends early, unable to
/// read a file of another tree. The repair does not look for that damage, so
/// it stays known, and the next open makes it good. Bug prevented: the check
/// took the record for one of the damage it found, and the repair removed it.
#[test]
fn damage_a_check_finds_beside_a_range_being_repaired_stays_known() {
    let faults = Arc::new(FaultInjector::new());
    let lost = Lost::over(Basis::ACheckpoint, |config| {
        config.with_fs(Arc::new(FaultFs::with_injector(StdFs, Arc::clone(&faults))))
    });
    let root = checkpoint_root(lost.dir.path());
    let node = lost.engine.tree_id(Partition::Node);
    put(
        &lost.engine,
        10_000,
        PartitionId::EdgeProp,
        b"edgeprop:T:1",
        b"unread",
    );
    lost.engine.persist().expect("persist");

    let (tell, told) = std::sync::mpsc::channel();
    let engine = Arc::downgrade(&lost.engine);
    let unread = tree_dir(lost.dir.path(), Partition::EdgeProp).join("tables");
    let checks_in = root.clone();
    lost.engine.set_rebuilt_hook(Some(Box::new(move || {
        let engine = engine.upgrade().expect("the engine runs the hook");
        let owed = engine.pending_rebuilds().expect("intents");
        for op in [FaultOp::Open, FaultOp::Read, FaultOp::ReadAt] {
            let refused = Fault::Error(lsm_tree::io::ErrorKind::PermissionDenied);
            faults.arm(FaultRule::new(op, refused).on_path(unread.display().to_string()));
        }
        let checked = verify_and_repair(&engine, &checks_in);
        faults.clear();
        tell.send((owed, checked)).expect("the test waits for it");
    })));
    let source = lost.repair().expect("the range is whole");
    lost.engine.set_rebuilt_hook(None);
    let (during, checked) = told.try_recv().expect("the check ran");
    let after = lost.engine.pending_rebuilds().expect("intents");
    assert_eq!(during, [node], "the repair's own record");
    assert_eq!(after, [node], "what the check found: {checked:?}");
    assert!(matches!(checked, Err(StorageError::Io(_))), "{checked:?}");
    assert!(matches!(source, Source::Checkpoint(RebuildExtent::Ranges)));

    let Lost {
        dir,
        engine,
        acknowledged,
        ..
    } = lost;
    assert_eq!(records(&engine), acknowledged, "the range is repaired");
    drop(engine);
    let engine = open(&dir);
    let report = repair_owed_on_open(&engine, &root).expect("repair");
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(report.repaired, [node], "{report:?}");
    assert!(report.scoped.is_empty(), "{report:?}");
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
    assert_eq!(records(&engine), acknowledged, "the range");
    for i in 0..ROWS {
        let key = format!("a:{i:08}");
        let read = engine.get(Partition::Node, key.as_bytes()).expect("read");
        assert_eq!(read.as_deref(), Some(padded("healthy").as_bytes()), "{key}");
    }
}

/// The vectors of two nodes are known to be lost, each in a range of its own,
/// and by the time their repair has the tree a check has found damage in it.
/// The tree is replaced then, by the vectors of every node. Bug prevented: by
/// those of the two ranges alone.
#[test]
fn a_range_repair_of_vectors_found_damaged_since_gives_every_vector() {
    use coordinode_core::graph::types::VectorMetric;
    use coordinode_query::index::{VectorIndexConfig, vector_repair::repair_vectors};
    use coordinode_storage::engine::vector_keys::encode_f32_value;

    let part = Partition::VectorF32;
    let stored = |engine: &StorageEngine| -> BTreeMap<Vec<u8>, Vec<u8>> {
        engine
            .prefix_scan(part, b"")
            .expect("scan")
            .map(|guard| {
                let (key, value) = guard.into_owned().expect("row");
                (key, value.to_vec())
            })
            .collect()
    };
    let dir = TempDir::new().expect("tempdir");
    let before = {
        let mut db = Database::open_with_config(durable_cfg(&dir)).expect("open");
        let vectors = (1..=5_u8).map(|key| vec![f32::from(key), 0.5, -1.25]);
        for vector in vectors.clone() {
            db.execute_cypher_with_params(
                "CREATE (:Item {embedding: $vector})",
                std::collections::HashMap::from([("vector".to_owned(), Value::Vector(vector))]),
            )
            .expect("create");
        }
        // Returns once every stored vector is in the tree.
        db.create_vector_index(
            "item_embedding",
            "Item",
            "embedding",
            VectorIndexConfig {
                dimensions: 3,
                metric: VectorMetric::L2,
                ..VectorIndexConfig::default()
            },
        )
        .expect("create index");
        let engine = db.engine_shared();
        let before = stored(&engine);
        let held: BTreeSet<Vec<u8>> = before.values().cloned().collect();
        let written: BTreeSet<Vec<u8>> = vectors
            .map(|vector| encode_f32_value(&vector).to_vec())
            .collect();
        assert_eq!(held, written, "the coordinates of every node");

        let keys: Vec<&Vec<u8>> = before.keys().collect();
        let lost = [keys[1], keys[3]];
        for key in lost {
            engine.delete(part, key).expect("lose it");
        }
        let ranges = lost.map(|key| (key.clone(), key.clone()));
        engine
            .owe_rebuild(engine.tree_id(part))
            .expect("a check found it");
        let repaired =
            repair_vectors(&engine, NODE_SHARD, Some(&ranges), false).expect("no failure");
        assert_eq!(stored(&engine), before, "{repaired:?}");
        assert!(
            matches!(
                repaired,
                Rebuild::Rebuilt {
                    extent: RebuildExtent::Whole,
                    ..
                }
            ),
            "{repaired:?}"
        );
        assert!(engine.pending_rebuilds().expect("intents").is_empty());
        before
    };
    // Without the database, which writes the coordinates again as it opens
    // its index.
    assert_eq!(stored(&open(&dir)), before, "after a reopen");
}

/// Every item with its value and the version a caller conditions a write on.
fn items(db: &mut Database) -> Vec<(Value, Value, Value)> {
    db.execute_cypher(
        "MATCH (n:Item) RETURN n.id AS id, n.qty AS qty, recordVersion(n) AS version ORDER BY id",
    )
    .expect("read the items")
    .iter()
    .map(|row| {
        let field = |name: &str| row.get(name).expect("a column").clone();
        (field("id"), field("qty"), field("version"))
    })
    .collect()
}

/// Lose the node records of a store and repair them on `basis`: a client
/// holding a version from before the loss can still write with it.
fn assert_record_versions_survive(basis: Basis) {
    let dir = TempDir::new().expect("tempdir");
    let before = {
        let mut db = Database::open(dir.path()).expect("open");
        for id in 1..=2 {
            db.execute_cypher(&format!("CREATE (:Item {{id: {id}, qty: 1}})"))
                .expect("create");
        }
        if basis == Basis::ACheckpoint {
            db.checkpoint(1).expect("checkpoint");
        }
        // The first stays as the checkpoint has it, the second does not.
        db.execute_cypher("MATCH (n:Item {id: 2}) SET n.qty = 2")
            .expect("update");
        let before = items(&mut db);
        assert_eq!(before.len(), 2);
        assert_eq!(before[1].1, Value::Int(2), "the update is acknowledged");
        assert_ne!(before[0].2, before[1].2, "two commits");

        let engine = db.engine_shared();
        engine
            .remove_range(Partition::Node, b"node:", b"node;")
            .expect("lose the nodes");
        assert!(items(&mut db).is_empty(), "the nodes are lost");
        let source =
            repair_range(&engine, dir.path(), b"node:", b"node:\xff").expect("the source is whole");
        assert_eq!(
            matches!(source, Source::Checkpoint(_)),
            basis == Basis::ACheckpoint
        );
        assert!(!matches!(source, Source::Neither(_)), "refused");
        assert_eq!(items(&mut db), before, "repaired");
        before
    };
    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(items(&mut db), before, "after a reopen");
}

/// Bug prevented: a repair gave every record it restored a new version, so a
/// write conditioned on the one the client had read was refused.
#[test]
fn record_versions_survive_a_range_repair_from_a_checkpoint() {
    assert_record_versions_survive(Basis::ACheckpoint);
}

/// Bug prevented: as above, with the journal as the only source.
#[test]
fn record_versions_survive_a_range_repair_from_the_journal() {
    assert_record_versions_survive(Basis::TheJournal);
}
