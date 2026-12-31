//! What a rebuild writes can be damaged as anything else on the device. A
//! rebuild whose result does not read back is not done: it stays owed, what it
//! was made from stays, and the next open gives the exact rows.

use std::collections::BTreeMap;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::PathBuf;

use coordinode_storage::error::StorageError;

use super::*;

/// Rows written, and how many of them before the checkpoint.
const ROWS: u32 = 64;
const CHECKPOINTED: u32 = 32;

/// What is rebuilt, and what from.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Rebuilt {
    TreeFromACheckpoint,
    TreeFromTheJournal,
    TableFromACheckpoint,
}

impl Rebuilt {
    fn is_table(self) -> bool {
        self == Self::TableFromACheckpoint
    }

    /// The directory of the damaged tree in the store at `dir`.
    fn dir(self, dir: &Path) -> PathBuf {
        if self.is_table() {
            table_dir(dir, "trades")
        } else {
            tree_dir(dir, Partition::Node)
        }
    }

    /// The tree itself, as `engine` has it now.
    fn tree(self, engine: &StorageEngine) -> lsm_tree::AnyTree {
        if self.is_table() {
            engine.columnar_table_tree("trades").expect("the table")
        } else {
            engine.tree(Partition::Node).expect("the tree").clone()
        }
    }

    fn write(self, engine: &StorageEngine, oracle: &TimestampOracle, i: u32) {
        let at = oracle.next().as_raw();
        let (key, value) = row(i);
        if self.is_table() {
            engine
                .columnar_insert("trades", key, value, at)
                .expect("columnar insert");
        } else {
            put(engine, at, PartitionId::Node, &key, &value);
        }
    }

    /// Every row the damaged tree answers with.
    fn rows(self, engine: &StorageEngine) -> BTreeMap<Vec<u8>, Vec<u8>> {
        if self.is_table() {
            engine
                .columnar_scan("trades", u64::MAX)
                .expect("scan the table")
                .into_iter()
                .collect()
        } else {
            engine
                .prefix_scan(Partition::Node, b"node:")
                .expect("scan")
                .map(|guard| {
                    let (key, value) = guard.into_owned().expect("row");
                    (key, value.to_vec())
                })
                .collect()
        }
    }

    /// Whether the store still records that it owes the rebuild.
    fn is_owed(self, engine: &StorageEngine) -> bool {
        if self.is_table() {
            let owed = engine.pending_table_rebuilds().expect("intents");
            owed == [(engine.namespace(), "trades".to_string())]
        } else {
            let owed = engine.pending_rebuilds().expect("intents");
            owed == [engine.tree_id(Partition::Node)]
        }
    }
}

fn row(i: u32) -> (Vec<u8>, Vec<u8>) {
    (
        format!("node:0:{i:08}").into_bytes(),
        format!("value-{i}").into_bytes(),
    )
}

/// Flip a byte of the middle data block of every table `tree` consists of, in
/// place: the tree under rebuild has them open. Returns how many. Its
/// directory, `dir`, also has files made ahead for later tables, and replaced
/// ones, which go at any moment; those of a version held do not.
fn damage_the_tables(tree: &lsm_tree::AnyTree, dir: &Path) -> usize {
    use lsm_tree::AbstractTree as _;
    let version = tree.current_version();
    let mut damaged = 0;
    for table in version.iter_tables() {
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(dir.join("tables").join(table.id().to_string()))
            .expect("open a table of the version held");
        let archive = lsm_tree::sfa::Reader::from_reader(&mut file).expect("layout");
        let data = archive.toc().section(b"data").expect("data section");
        let at = data.pos() + data.len() / 2;
        let mut byte = [0];
        file.seek(SeekFrom::Start(at)).expect("seek");
        file.read_exact(&mut byte).expect("read");
        file.seek(SeekFrom::Start(at)).expect("seek");
        file.write_all(&[byte[0] ^ 0xFF]).expect("damage");
        damaged += 1;
    }
    damaged
}

/// Damage the result of the rebuild `what` before the rebuild ends, on two
/// opens in a row, then let the device be: the third gives every row.
fn assert_a_damaged_result_is_not_taken(what: Rebuilt) {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let open = || {
        StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded")
    };
    let acknowledged: BTreeMap<Vec<u8>, Vec<u8>> = (0..ROWS).map(row).collect();
    {
        let engine = open();
        for i in 0..CHECKPOINTED {
            what.write(&engine, &oracle, i);
        }
        if what != Rebuilt::TreeFromTheJournal {
            create_checkpoint(&engine, &root).expect("checkpoint");
        }
        for i in CHECKPOINTED..ROWS {
            what.write(&engine, &oracle, i);
        }
        engine.persist().expect("persist");
        assert_eq!(what.rows(&engine), acknowledged, "written");
    }
    let live = what.dir(dir.path());
    assert!(corrupt_post_checkpoint_tables(&live.join("tables"), &root) > 0);
    lose_manifest(&live);

    let damaged = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for nth in 1..=2 {
        let engine = open();
        let (tree_dir, count) = (live.clone(), Arc::clone(&damaged));
        let rebuilt = engine.clone();
        engine.set_rebuilt_hook(Some(Box::new(move || {
            assert!(
                damage_the_tables(&what.tree(&rebuilt), &tree_dir) > 0,
                "the result has a table"
            );
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        })));
        let outcome = repair_owed_on_open(&engine, &root);
        // It holds the engine, which the next open needs closed.
        engine.set_rebuilt_hook(None);
        assert_eq!(
            damaged.load(std::sync::atomic::Ordering::Relaxed),
            nth,
            "each open runs the rebuild it owes"
        );
        match outcome {
            Err(StorageError::RebuildDamaged { tree, .. }) => {
                let name = if what.is_table() {
                    format!("the trades columnar table of {}", engine.namespace())
                } else {
                    format!("the {} tree", engine.tree_id(Partition::Node))
                };
                assert_eq!(tree, name, "open {nth}");
            }
            other => unreachable!("open {nth}: the damaged result was taken: {other:?}"),
        }
        assert!(what.is_owed(&engine), "open {nth}: the rebuild is owed");
    }

    let engine = open();
    let report = repair_owed_on_open(&engine, &root).expect("repair");
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(what.rows(&engine), acknowledged, "rebuilt");
    assert!(!what.is_owed(&engine), "nothing is owed any more");
    drop(engine);
    let engine = open();
    let report = repair_owed_on_open(&engine, &root).expect("repair");
    assert_eq!(report.checkpoint_used, None, "nothing left to rebuild");
    assert_eq!(what.rows(&engine), acknowledged, "after a reopen");
}

/// Bug prevented: the rebuild was declared done before anything read its
/// result, and the store opened over the damage with nothing owed.
#[test]
fn a_damaged_rebuild_from_a_checkpoint_is_not_taken() {
    assert_a_damaged_result_is_not_taken(Rebuilt::TreeFromACheckpoint);
}

/// Bug prevented: as above, for a tree rebuilt from the journal alone.
#[test]
fn a_damaged_rebuild_from_the_journal_is_not_taken() {
    assert_a_damaged_result_is_not_taken(Rebuilt::TreeFromTheJournal);
}

/// Bug prevented: as above, for a columnar table, whose rebuild nothing read
/// back at all.
#[test]
fn a_damaged_table_rebuild_is_not_taken() {
    assert_a_damaged_result_is_not_taken(Rebuilt::TableFromACheckpoint);
}
