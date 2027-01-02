//! Tests for embedded checkpoint + WAL-replay-repair.

use std::path::Path;
use std::sync::Arc;

use coordinode_core::schema::label_id::{BindingState, LabelBinding, LabelId};
use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use tempfile::TempDir;

use super::*;

mod after_checkpoint;
mod checked_damage;
mod damaged_result;
mod no_checkpoint;
mod ranges;

/// Write a checkpoint under `root`, where `engine` keeps its own, and drop
/// none.
fn create_checkpoint(engine: &StorageEngine, root: &Path) -> StorageResult<PathBuf> {
    assert_eq!(engine.checkpoint_root(), root);
    engine.create_rebuild_base(usize::MAX)
}

/// The directory of `part`'s tree under the endpoint or checkpoint `root`.
fn tree_dir(root: &Path, part: Partition) -> std::path::PathBuf {
    root.join(coordinode_storage::engine::scope::store_tree(part).dir())
}

/// The directory of table `id`'s tree under the endpoint or checkpoint
/// `root`: in its namespace's directory of tables.
fn table_dir(root: &Path, id: &str) -> std::path::PathBuf {
    use coordinode_storage::engine::scope::{STORE_NAMESPACE, Scope};
    root.join(Scope::Namespace(STORE_NAMESPACE).dir())
        .join("tables")
        .join(id)
}

/// Whether the file `entry` names holds anything: an empty one is made ahead
/// for a table to come, and an open store may have removed it, or a table it
/// has replaced, since the directory was listed.
fn holds_bytes(entry: &std::fs::DirEntry) -> bool {
    match entry.metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        meta => meta.expect("a file's metadata").len() > 0,
    }
}

/// Remove every manifest snapshot (`v{id}`) and edit log (`edits-{id}`) of
/// the tree at `tree_dir`, its tables left in place: the structural damage
/// that makes the next open repair the tree.
fn lose_manifest(tree_dir: &Path) {
    let numbered = |rest: Option<&str>| {
        rest.is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()))
    };
    let mut lost = 0;
    for entry in std::fs::read_dir(tree_dir).expect("read tree dir") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name().to_string_lossy().into_owned();
        if numbered(name.strip_prefix('v')) || numbered(name.strip_prefix("edits-")) {
            std::fs::remove_file(entry.path()).expect("remove manifest file");
            lost += 1;
        }
    }
    assert!(
        lost > 0,
        "layout changed: no manifest file in {}",
        tree_dir.display()
    );
}

fn durable_cfg(dir: &TempDir) -> StorageConfig {
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    // Fault injection addresses on-disk tables; a background rewrite must not
    // replace the victim between its selection, corruption and verification.
    config.compaction_workers = 0;
    config
}

fn open(dir: &TempDir) -> Arc<StorageEngine> {
    let oracle = Arc::new(TimestampOracle::new());
    Arc::new(StorageEngine::open_embedded(&durable_cfg(dir), oracle).expect("open_embedded"))
}

/// Journal a Put at `commit_ts`, then apply it at that ts (the embedded
/// pipeline's single call). The explicit ts lets a test tell entries apart by
/// the ts it gave them.
fn put(engine: &StorageEngine, commit_ts: u64, part: PartitionId, key: &[u8], value: &[u8]) {
    engine
        .commit_journaled(
            &coordinode_storage::engine::scope::store_unit([Mutation::Put {
                partition: part,
                key: key.to_vec(),
                value: value.to_vec(),
            }]),
            commit_ts,
        )
        .expect("commit_journaled");
}

/// Damage every non-checkpoint table's first data-block header, located through
/// its archive directory. Blob files are checked by their whole-file digest.
fn corrupt_post_checkpoint_tables(tables_dir: &Path, checkpoint_root: &Path) -> usize {
    let ckpt_tables = checkpoint_table_names(tables_dir, checkpoint_root);

    let mut corrupted = 0;
    let mut stack = vec![tables_dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            let meta = entry.metadata().expect("metadata");
            if meta.is_dir() {
                stack.push(p);
                continue;
            }
            if tables_dir.file_name().is_some_and(|name| name == "tables")
                && !matches!(
                    lsm_tree::file::TableDirEntry::classify(&entry.file_name().to_string_lossy()),
                    lsm_tree::file::TableDirEntry::Table(_)
                )
            {
                continue;
            }
            if in_checkpoint(&p, &ckpt_tables) {
                continue;
            }
            let mut bytes = std::fs::read(&p).expect("read table");
            let n = bytes.len();
            if n < 16 {
                continue;
            }
            let offset = if tables_dir.file_name().is_some_and(|name| name == "tables") {
                let archive = lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes))
                    .expect("read table layout before corruption");
                let data = archive.toc().section(b"data").expect("table data section");
                assert!(data.len() > 0, "the victim contains a data block");
                usize::try_from(data.pos()).expect("data position")
            } else {
                n / 2
            };
            bytes[offset] ^= 0xFF;
            std::fs::write(&p, &bytes).expect("corrupt table");
            corrupted += 1;
        }
    }
    corrupted
}

/// The tables some checkpoint under `checkpoint_root` holds for a partition
/// like the one whose live tables are in `tables_dir`, by file name, every
/// file of a name kept. A name alone does not tie a live table to one of
/// these: a checkpoint links the tables it pinned under their live names, but
/// writes its own tables for the memtable contents it carried, numbered in
/// the checkpoint, which a table the live tree writes later can share; and
/// the same partition of another namespace numbers its tables from the same
/// start. [`in_checkpoint`] decides.
fn checkpoint_table_names(
    tables_dir: &Path,
    checkpoint_root: &Path,
) -> std::collections::HashMap<std::ffi::OsString, Vec<std::path::PathBuf>> {
    let partition = tables_dir
        .parent()
        .and_then(Path::file_name)
        .expect("tables dir inside a partition dir")
        .to_os_string();
    // `tables` or `blobs`: a checkpoint links both under their live names.
    let folder = tables_dir
        .file_name()
        .expect("a named files dir")
        .to_os_string();
    let mut names = std::collections::HashMap::new();
    let mut stack = vec![checkpoint_root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        let in_tables = d.file_name().is_some_and(|n| n == folder)
            && d.parent()
                .and_then(Path::file_name)
                .is_some_and(|n| n == partition);
        for entry in rd.flatten() {
            if entry.file_type().expect("file type").is_dir() {
                stack.push(entry.path());
            } else if in_tables {
                names
                    .entry(entry.file_name())
                    .or_insert_with(Vec::new)
                    .push(entry.path());
            }
        }
    }
    names
}

/// Whether the live table file `live` is one a checkpoint holds: a file of
/// the same name there with the same bytes, linked or copied. Portable where
/// inode numbers are not, and independent of the order a directory lists
/// same-named tables of other trees in.
fn in_checkpoint(
    live: &Path,
    checkpoint: &std::collections::HashMap<std::ffi::OsString, Vec<std::path::PathBuf>>,
) -> bool {
    let Some(name) = live.file_name() else {
        return false;
    };
    let Some(held) = checkpoint.get(name) else {
        return false;
    };
    let live = std::fs::read(live).expect("read live table");
    held.iter()
        .any(|held| std::fs::read(held).expect("read checkpoint table") == live)
}

/// Even a tiny SST must receive damage in its data section, rather than only
/// in unrelated metadata whose size dominates the file.
#[test]
fn the_corruption_fixture_hits_data_in_a_small_table() {
    use lsm_tree::AbstractTree;

    let dir = TempDir::new().expect("tempdir");
    let engine = open(&dir);
    put(&engine, 1, PartitionId::Node, b"node:0:0001", b"v");
    engine.persist().expect("persist");
    let tables = tree_dir(dir.path(), Partition::Node).join("tables");
    let version = engine
        .tree(Partition::Node)
        .expect("node tree")
        .current_version();
    let before: Vec<_> = version
        .iter_tables()
        .map(|table| {
            let path = tables.join(table.id().to_string());
            let bytes = std::fs::read(&path).expect("read published table");
            (path, bytes)
        })
        .collect();
    assert!(!before.is_empty(), "a durable row must produce a table");
    corrupt_post_checkpoint_tables(&tables, &checkpoint_root(dir.path()));
    for (path, bytes) in before {
        let archive = lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes))
            .expect("read published table layout");
        let data = archive.toc().section(b"data").expect("table data section");
        let start = usize::try_from(data.pos()).expect("data position");
        let end = start + usize::try_from(data.len()).expect("data length");
        assert!(end > start, "the table contains a data block");
        let after = std::fs::read(path).expect("read damaged table");
        assert_ne!(
            &bytes[start..end],
            &after[start..end],
            "the fault injector must damage data even when metadata dominates"
        );
    }
    let report = coordinode_storage::scrub::scrub_all(
        &engine,
        &coordinode_storage::scrub::ScrubConfig::default(),
    )
    .expect("scrub damaged data");
    assert!(
        report
            .errors
            .iter()
            .any(|error| error.tree == engine.tree_id(Partition::Node)),
        "the injected data fault must be reported: {report:?}"
    );
}

/// A full check walks every namespace's trees: damage in one namespace's
/// tree is found, reported as that namespace's, and rebuilt from that
/// namespace's copy in the checkpoint and its own journalled writes, while
/// another namespace holding the same keys keeps its own rows.
#[test]
fn a_full_check_repairs_the_namespace_whose_tree_is_damaged() {
    use coordinode_core::txn::proposal::in_namespace;
    use coordinode_storage::engine::core::Deployment;
    use coordinode_storage::engine::scope::TreeId;

    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let deployment =
        Deployment::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle)).expect("open");
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    let write = |engine: &StorageEngine, range: std::ops::Range<u32>, value: &[u8]| {
        for i in range {
            engine
                .commit_journaled(
                    &in_namespace(
                        engine.namespace(),
                        [Mutation::Put {
                            partition: PartitionId::Node,
                            key: format!("node:0:{i:08}").into_bytes(),
                            value: value.to_vec(),
                        }],
                    ),
                    oracle.next().as_raw(),
                )
                .expect("commit");
        }
        engine.persist().expect("persist");
    };
    write(&a, 0..100, b"a-base");
    write(&b, 0..100, b"b-base");
    create_checkpoint(&b, &root).expect("checkpoint");
    write(&a, 100..150, b"a-tail");
    write(&b, 100..150, b"b-tail");

    let b_node = TreeId::namespace(b.namespace(), Partition::Node);
    let corrupted =
        corrupt_post_checkpoint_tables(&dir.path().join(b_node.dir()).join("tables"), &root);
    assert!(corrupted > 0, "a post-checkpoint table of b is damaged");

    let report = verify_and_repair(&a, &root).expect("full check");
    assert_eq!(report.corrupt_trees, vec![b_node], "{report:?}");
    assert_eq!(report.repaired, vec![b_node], "{report:?}");
    assert!(report.is_clean(), "{report:?}");
    let read = |engine: &StorageEngine, i: u32| {
        engine
            .get(Partition::Node, format!("node:0:{i:08}").as_bytes())
            .expect("read")
            .map(|v| v.to_vec())
    };
    assert_eq!(read(&b, 42).as_deref(), Some(&b"b-base"[..]));
    assert_eq!(read(&b, 142).as_deref(), Some(&b"b-tail"[..]));
    assert_eq!(read(&a, 42).as_deref(), Some(&b"a-base"[..]));
    assert_eq!(read(&a, 142).as_deref(), Some(&b"a-tail"[..]));
}

#[test]
fn checkpoint_create_latest_and_prune() {
    let dir = TempDir::new().expect("tempdir");
    let engine = open(&dir);
    put(&engine, 1, PartitionId::Node, b"node:0:0001", b"a");
    let root = checkpoint_root(dir.path());

    let c0 = create_checkpoint(&engine, &root).expect("checkpoint 0");
    let c1 = create_checkpoint(&engine, &root).expect("checkpoint 1");
    assert_ne!(c0, c1);
    assert_eq!(latest_checkpoint(&root).expect("list"), Some(c1.clone()));

    // One a crash left unfinished counts for none of the two kept.
    let unfinished = root.join(format!(
        "{}{:020}",
        coordinode_storage::engine::rebuild::CHECKPOINT_PREFIX,
        2
    ));
    std::fs::create_dir(&unfinished).expect("mkdir");
    let c3 = engine.create_rebuild_base(2).expect("checkpoint 3");
    assert!(!c0.exists());
    assert!(c1.exists(), "the unfinished one took its place");
    assert_eq!(latest_checkpoint(&root).expect("list"), Some(c3.clone()));

    // Nor does one that cannot be looked into: here a file of its name.
    let unread = root.join(format!(
        "{}{:020}",
        coordinode_storage::engine::rebuild::CHECKPOINT_PREFIX,
        4
    ));
    std::fs::write(&unread, b"").expect("write");
    engine.create_rebuild_base(2).expect("checkpoint 5");
    assert!(c3.exists(), "the unread one took its place");
    std::fs::remove_file(&unread).expect("remove");

    // The one just written stays whatever is asked for.
    let last = engine.create_rebuild_base(0).expect("checkpoint 6");
    let left: Vec<_> = coordinode_storage::engine::rebuild::checkpoint_dirs(&root)
        .expect("list")
        .into_iter()
        .map(|(_, dir)| dir)
        .collect();
    assert_eq!(left, [last]);
}

/// Every file under `dir` with its bytes, by path.
fn files_with_bytes(dir: &Path) -> std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).expect("read dir").flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.insert(p.clone(), std::fs::read(&p).expect("read"));
            }
        }
    }
    out
}

/// Opening a database that keeps a checkpoint reads the checkpoint, never
/// writes to it: a repair base that changes on every open is not the state
/// it was taken at. Opened as a store to read its replay floor, it took the
/// default routes of its one directory and new tables each time.
#[test]
fn opening_a_database_leaves_its_checkpoint_as_it_was() {
    let dir = TempDir::new().expect("tempdir");
    let checkpoint = {
        let mut db = crate::Database::open(dir.path()).expect("create");
        db.execute_cypher("CREATE (:Kept {k: 1})").expect("a node");
        db.checkpoint(1).expect("checkpoint")
    };
    let taken = files_with_bytes(&checkpoint);
    for _ in 0..2 {
        let mut db = crate::Database::open(dir.path()).expect("open");
        assert_eq!(
            db.execute_cypher("MATCH (n:Kept) RETURN n")
                .expect("read")
                .len(),
            1
        );
    }
    assert_eq!(
        files_with_bytes(&checkpoint),
        taken,
        "an open changed the checkpoint"
    );
}

/// Two checkpoints taken at once under one root each get a directory of
/// their own, and neither writes into the live journal: both name the next
/// checkpoint the same way, and the second used to copy its sealed segments
/// onto the first one's hard links, truncating the journal itself.
#[test]
fn concurrent_checkpoints_under_one_root_each_get_their_own() {
    use coordinode_storage::engine::oplog_journal::OplogJournalConfig;
    let dir = TempDir::new().expect("tempdir");
    let journal = OplogJournalConfig {
        max_segment_entries: 2,
        ..OplogJournalConfig::default()
    };
    let engine = StorageEngine::open_embedded_with_journal(
        &durable_cfg(&dir),
        Arc::new(TimestampOracle::new()),
        journal,
    )
    .expect("open");
    for i in 0..9u64 {
        put(
            &engine,
            i + 1,
            PartitionId::Node,
            format!("node:0:{i:04}").as_bytes(),
            b"v",
        );
    }
    engine.sync_applied().expect("sync");
    let oplog = dir.path().join("oplog");
    let before = files_with_bytes(&oplog);
    let root = checkpoint_root(dir.path());
    let barrier = std::sync::Barrier::new(2);
    let taken: Vec<std::path::PathBuf> = std::thread::scope(|s| {
        let racers: Vec<_> = (0..2)
            .map(|_| {
                s.spawn(|| {
                    barrier.wait();
                    create_checkpoint(&engine, &root)
                })
            })
            .collect();
        racers
            .into_iter()
            .map(|r| r.join().expect("racer").expect("checkpoint"))
            .collect()
    });
    assert_ne!(taken[0], taken[1], "both checkpoints took one directory");
    let after = files_with_bytes(&oplog);
    for (path, bytes) in &before {
        if let Some(now) = after.get(path) {
            assert!(
                now.starts_with(bytes),
                "{} lost bytes to a checkpoint",
                path.display()
            );
        }
    }
}

#[test]
fn verify_and_repair_is_clean_on_healthy_engine() {
    let dir = TempDir::new().expect("tempdir");
    let engine = open(&dir);
    put(&engine, 1, PartitionId::Node, b"node:0:0001", b"a");
    engine.persist().expect("persist");
    let root = checkpoint_root(dir.path());

    let report = verify_and_repair(&engine, &root).expect("verify");
    assert!(report.is_clean(), "healthy engine must report clean");
    assert!(report.repaired.is_empty());
    assert!(report.corrupt_trees.is_empty());
}

#[test]
fn repair_rebuilds_corrupt_partition_from_checkpoint_plus_oplog() {
    let dir = TempDir::new().expect("tempdir");
    let engine = open(&dir);
    let root = checkpoint_root(dir.path());

    // A: 100 Node rows, durable BEFORE the checkpoint — they land in the
    // checkpoint base and make the Node SST the largest on-disk file.
    for i in 0..100u32 {
        let key = format!("node:0:{i:08}");
        put(
            &engine,
            u64::from(i) + 1,
            PartitionId::Node,
            key.as_bytes(),
            b"base-A",
        );
    }
    engine.persist().expect("persist A");
    create_checkpoint(&engine, &root).expect("checkpoint");

    // B: durable AFTER the checkpoint — only in the live SSTs + the retained
    // oplog (the checkpoint's oplog copy stops before it). A bulk of rows makes
    // the post-checkpoint table large enough that a corrupted byte reliably lands
    // in a data block; the sentinel key is asserted on after repair.
    for i in 0..64u32 {
        let key = format!("node:0:5000{i:04}");
        put(
            &engine,
            1000 + u64::from(i),
            PartitionId::Node,
            key.as_bytes(),
            b"bulk-B",
        );
    }
    put(
        &engine,
        2000,
        PartitionId::Node,
        b"node:0:99999999",
        b"tail-B",
    );
    engine.persist().expect("persist B");

    // Corrupt every post-checkpoint Node table (not the checkpoint-shared base),
    // so the scrub flags Node while the repair base A stays a clean source.
    let corrupted = corrupt_post_checkpoint_tables(
        &tree_dir(dir.path(), Partition::Node).join("tables"),
        &root,
    );
    assert!(
        corrupted > 0,
        "test must corrupt a post-checkpoint Node table"
    );

    // Repair: base A from the checkpoint + replay B from the oplog.
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert!(
        report
            .corrupt_trees
            .contains(&engine.tree_id(Partition::Node)),
        "scrub must flag the corrupt Node partition"
    );
    assert!(
        report.repaired.contains(&engine.tree_id(Partition::Node)),
        "Node must be rebuilt: {report:?}"
    );
    assert!(
        report.is_clean(),
        "re-scrub after repair must be clean: {report:?}"
    );

    // Both the checkpoint base (A) and the post-checkpoint oplog tail (B) are
    // present — proving the rebuild used checkpoint + oplog replay, not just one.
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:00000042")
            .expect("get A")
            .as_deref(),
        Some(b"base-A".as_slice()),
        "checkpoint base row must be restored"
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:99999999")
            .expect("get B")
            .as_deref(),
        Some(b"tail-B".as_slice()),
        "post-checkpoint oplog tail must be replayed"
    );
}

#[test]
fn database_open_auto_repairs_corrupt_partition() {
    use crate::Database;
    let dir = TempDir::new().expect("tempdir");

    // Step 1: 100 rows checkpointed (the repair base), then a bulk of
    // post-checkpoint rows flushed to their own SSTs (recorded in the oplog past
    // the checkpoint cursor), then close. Those post-checkpoint tables are what we
    // corrupt: not hard-linked into the checkpoint, so the base stays clean.
    {
        let mut db = Database::open(dir.path()).expect("open");
        for i in 0..100u32 {
            db.execute_cypher(&format!("CREATE (n:Big {{k: {i}}})"))
                .expect("create");
        }
        db.checkpoint(3).expect("checkpoint");
        for k in 100..150u32 {
            db.execute_cypher(&format!("CREATE (n:Big {{k: {k}}})"))
                .expect("create post-checkpoint");
        }
        db.persist()
            .expect("flush post-checkpoint rows to their own SSTs");
    }

    // Step 2: corrupt every post-checkpoint Node table (excluding the
    // checkpoint-shared base), so the scrub flags Node while the repair base
    // stays a clean source for the rebuild.
    let root = checkpoint_root(dir.path());
    let corrupted = corrupt_post_checkpoint_tables(
        &tree_dir(dir.path(), Partition::Node).join("tables"),
        &root,
    );
    assert!(
        corrupted > 0,
        "test must corrupt a post-checkpoint Node table"
    );

    // Step 3: reopen via Database::open — auto-on-open repair must heal the
    // partition from the checkpoint base (100 rows) plus oplog replay (the
    // post-checkpoint rows) before serving, with no explicit call.
    let mut db = Database::open(dir.path()).expect("reopen auto-repairs");
    let rows = db
        .execute_cypher("MATCH (n:Big) RETURN n.k")
        .expect("match after auto-repair");
    assert_eq!(
        rows.len(),
        150,
        "every row (checkpoint base + post-checkpoint oplog) must survive auto-repair"
    );
    assert!(
        db.verify_and_repair().expect("verify").is_clean(),
        "a re-scrub after auto-repair must be clean"
    );
}

/// A healthy store with a checkpoint opens without reading itself in full:
/// the Schema tree is not verified block by block, and the open's repair
/// rebuilds and reads nothing when nothing is owed. Before, a checkpoint on
/// disk made every open scrub the whole store.
#[test]
fn a_healthy_open_with_a_checkpoint_reads_nothing_in_full() {
    use crate::Database;
    let dir = TempDir::new().expect("tempdir");
    {
        let mut db = Database::open(dir.path()).expect("open");
        for i in 0..50u32 {
            db.execute_cypher(&format!("CREATE (n:Healthy {{k: {i}}})"))
                .expect("create");
        }
        db.checkpoint(3).expect("checkpoint");
        db.persist().expect("persist");
    }
    let full_checks = FULL_CHECKS.load(std::sync::atomic::Ordering::Relaxed);
    let db = Database::open(dir.path()).expect("reopen");
    assert!(
        !db.engine().verified_at_open(Partition::Schema),
        "the open verified the Schema tree in full"
    );
    assert_eq!(
        FULL_CHECKS.load(std::sync::atomic::Ordering::Relaxed),
        full_checks,
        "the open scrubbed the store in full"
    );
    let report = repair_owed_on_open(db.engine(), &checkpoint_root(dir.path())).expect("repair");
    assert!(report.is_clean());
    assert_eq!(report.checked, CheckedScope::Repaired);
    assert!(report.corrupt_trees.is_empty() && report.repaired.is_empty());
}

/// Damage in a block nothing has read is not owed: the open's repair leaves
/// it, saying it checked only what it rebuilt, and a full check finds and
/// rebuilds it from the checkpoint and the journal.
#[test]
fn only_a_full_check_finds_damage_nothing_has_read() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    {
        let engine = open(&dir);
        for i in 0..100u32 {
            put(
                &engine,
                u64::from(i) + 1,
                PartitionId::Node,
                format!("node:0:{i:08}").as_bytes(),
                b"base",
            );
        }
        create_checkpoint(&engine, &root).expect("checkpoint");
        for i in 100..150u32 {
            put(
                &engine,
                u64::from(i) + 1,
                PartitionId::Node,
                format!("node:0:{i:08}").as_bytes(),
                b"later",
            );
        }
        engine
            .persist()
            .expect("flush the later rows to their own tables");
    }
    // Damaged once the store is open, so the open read none of it.
    let engine = open(&dir);
    let corrupted = corrupt_post_checkpoint_tables(
        &tree_dir(dir.path(), Partition::Node).join("tables"),
        &root,
    );
    assert!(corrupted > 0, "a post-checkpoint Node table is damaged");

    let owed = repair_owed_on_open(&engine, &root).expect("repair owed");
    assert_eq!(owed.checked, CheckedScope::Repaired);
    assert!(
        owed.repaired.is_empty() && owed.corrupt_trees.is_empty(),
        "nothing was owed: {owed:?}"
    );
    let full = verify_and_repair(&engine, &root).expect("full check");
    assert_eq!(full.checked, CheckedScope::Store);
    assert_eq!(
        full.repaired,
        vec![engine.tree_id(Partition::Node)],
        "{full:?}"
    );
    assert!(full.is_clean(), "{full:?}");
}

/// The operation records are rebuilt with the rest of the Schema partition:
/// a repair from the checkpoint base plus the journal keeps every outcome and
/// fence, those written after the checkpoint included, so a retry after the
/// repair still runs nothing and an excluded number still admits nothing.
#[test]
fn a_repaired_schema_keeps_operation_outcomes_and_fences() {
    use crate::Database;
    use crate::db::StatementOptions;
    use crate::operation::{IssuerId, OperationOutcome, Resolve};

    let dir = TempDir::new().expect("tempdir");
    let bound = |op| StatementOptions {
        operation: Some(op),
        ..StatementOptions::default()
    };
    let (before, after, excluded) = {
        let db = Database::open(dir.path()).expect("open");
        let issuer = db.enroll_issuer(IssuerId([0x33; 16])).expect("enroll");
        let before = issuer.next().expect("number");
        db.execute_cypher_shared_with("CREATE (:Op {k: 1})", None, None, &bound(before))
            .expect("bound write");
        // Flushed first, so the tables written after the checkpoint hold
        // only what came after it: a checkpoint captures the memtables
        // without flushing them, and the store's own later flush of what it
        // held would mix the records written before into those tables.
        db.persist().expect("flush the records written before");
        db.checkpoint(3).expect("checkpoint");
        let after = issuer.next().expect("number");
        db.execute_cypher_shared_with("CREATE (:Op {k: 2})", None, None, &bound(after))
            .expect("bound write after the checkpoint");
        let excluded = issuer.next().expect("number");
        assert_eq!(
            db.resolve_operation(&excluded, Resolve::Exclude)
                .expect("exclude"),
            OperationOutcome::Aborted
        );
        db.persist()
            .expect("flush the records written after the checkpoint");
        (before, after, excluded)
    };

    let root = checkpoint_root(dir.path());
    let corrupted = corrupt_post_checkpoint_tables(
        &tree_dir(dir.path(), Partition::Schema).join("tables"),
        &root,
    );
    assert!(
        corrupted > 0,
        "test must corrupt a post-checkpoint Schema table"
    );

    let mut db = Database::open(dir.path()).expect("reopen auto-repairs");
    for op in [&before, &after] {
        assert!(matches!(
            db.resolve_operation(op, Resolve::Lookup).expect("lookup"),
            OperationOutcome::Committed { .. }
        ));
    }
    assert_eq!(
        db.resolve_operation(&excluded, Resolve::Lookup)
            .expect("lookup"),
        OperationOutcome::Aborted
    );
    for (op, k) in [(after, 2), (excluded, 3)] {
        assert!(matches!(
            db.execute_cypher_shared_with(
                &format!("CREATE (:Op {{k: {k}}})"),
                None,
                None,
                &bound(op)
            ),
            Err(crate::DatabaseError::OperationSettled { .. })
        ));
    }
    assert_eq!(
        db.execute_cypher("MATCH (n:Op) RETURN n")
            .expect("count")
            .len(),
        2
    );
}

#[test]
fn scheduler_starts_and_stops_cleanly() {
    let dir = TempDir::new().expect("tempdir");
    let engine = open(&dir);
    put(&engine, 1, PartitionId::Node, b"node:0:0001", b"a");
    let scheduler = CheckpointScheduler::start(
        Arc::clone(&engine),
        CheckpointSchedulerConfig {
            interval: Duration::from_millis(50),
            keep: 2,
        },
    );
    // Give the scheduler a couple of ticks to take at least one checkpoint.
    std::thread::sleep(Duration::from_millis(400));
    drop(scheduler); // Drop joins the thread without hanging.
    assert!(
        latest_checkpoint(&checkpoint_root(dir.path()))
            .expect("list")
            .is_some(),
        "scheduler should have produced a checkpoint"
    );
}

/// A partition tree that was structurally repaired AT OPEN with data loss
/// (lost `current` pointer + corrupt blocks the salvage had to drop) reads
/// checksum-clean afterwards, so the scrub cannot see the loss. The
/// open-repair record is the only evidence: `verify_and_repair` must treat a
/// lossy open repair as corruption and rebuild the partition from the
/// checkpoint plus oplog replay.
#[test]
fn lossy_open_repair_forces_checkpoint_rebuild() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());

    // Base A before the checkpoint, tail B after it (same shape as
    // repair_rebuilds_corrupt_partition_from_checkpoint_plus_oplog).
    {
        let engine = open(&dir);
        for i in 0..100u32 {
            let key = format!("node:0:{i:08}");
            put(
                &engine,
                u64::from(i) + 1,
                PartitionId::Node,
                key.as_bytes(),
                b"base-A",
            );
        }
        engine.persist().expect("persist A");
        create_checkpoint(&engine, &root).expect("checkpoint");
        for i in 0..64u32 {
            let key = format!("node:0:5000{i:04}");
            put(
                &engine,
                1000 + u64::from(i),
                PartitionId::Node,
                key.as_bytes(),
                b"bulk-B",
            );
        }
        put(
            &engine,
            2000,
            PartitionId::Node,
            b"node:0:99999999",
            b"tail-B",
        );
        engine.persist().expect("persist B");
    } // engine closed: the damage below must hit a quiesced tree

    // Structural damage + content damage: the lost manifest makes the next
    // open run a repair, and the corrupt post-checkpoint tables force that
    // repair's salvage to drop blocks (a lossy replay scope).
    let node_dir = tree_dir(dir.path(), Partition::Node);
    let corrupted = corrupt_post_checkpoint_tables(&node_dir.join("tables"), &root);
    assert!(corrupted > 0, "test must corrupt a post-checkpoint table");
    lose_manifest(&node_dir);

    // Reopen: open succeeds by structural repair, and the repair is lossy.
    let engine = open(&dir);
    let lossy = engine
        .open_repairs()
        .iter()
        .find(|r| r.tree == engine.tree_id(Partition::Node))
        .expect("Node open repair must be recorded");
    assert!(
        lossy.is_lossy(),
        "salvage over corrupt tables must report a lossy scope: {:?}",
        lossy.replay_scope
    );

    // The orchestrator must rebuild Node even though the salvaged tree now
    // scrubs clean, and the rebuild must restore both A and B in full.
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert!(
        report.repaired.contains(&engine.tree_id(Partition::Node)),
        "lossy open repair must force a rebuild: {report:?}"
    );
    assert!(report.is_clean(), "post-rebuild re-scrub: {report:?}");
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:00000042")
            .expect("get A")
            .as_deref(),
        Some(b"base-A".as_slice()),
        "checkpoint base row must be restored"
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:99999999")
            .expect("get B")
            .as_deref(),
        Some(b"tail-B".as_slice()),
        "post-checkpoint oplog tail must be replayed"
    );

    // The rebuild settled the repair: the tree no longer reports it.
    drop(engine);
    let engine = open(&dir);
    assert!(
        engine.open_repairs().is_empty(),
        "a rebuilt partition is not reported again: {:?}",
        engine.open_repairs()
    );
}

/// A columnar table whose tree an open repaired with loss (a lost manifest
/// over corrupt post-checkpoint tables) is rebuilt as a partition is: the
/// orchestrator restores the checkpoint's rows and replays the journal's,
/// the table reads whole, and neither the repair nor a rebuild is owed after.
#[test]
fn a_lossy_table_repair_rebuilds_the_table_from_the_checkpoint() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let open = || {
        StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded")
    };
    let row = |engine: &StorageEngine, i: u32, value: &[u8]| {
        engine
            .columnar_insert(
                "trades",
                format!("row:{i:06}").into_bytes(),
                value.to_vec(),
                oracle.next().as_raw(),
            )
            .expect("columnar insert");
    };
    {
        let engine = open();
        for i in 0..50 {
            row(&engine, i, b"base-A");
        }
        create_checkpoint(&engine, &root).expect("checkpoint");
        for i in 50..80 {
            row(&engine, i, b"tail-B");
        }
        engine.persist().expect("persist");
    }

    let table_dir = table_dir(dir.path(), "trades");
    let corrupted = corrupt_post_checkpoint_tables(&table_dir.join("tables"), &root);
    assert!(corrupted > 0, "test must corrupt a post-checkpoint table");
    lose_manifest(&table_dir);

    let engine = open();
    assert_eq!(engine.lossy_table_repairs(), vec!["trades".to_string()]);
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    let trades = vec![(engine.namespace(), "trades".to_string())];
    assert_eq!(report.corrupt_tables, trades, "{report:?}");
    assert_eq!(report.repaired_tables, trades, "{report:?}");
    assert!(report.is_clean(), "{report:?}");
    let rows = engine
        .columnar_scan("trades", u64::MAX)
        .expect("scan the rebuilt table");
    assert_eq!(rows.len(), 80);
    assert!(rows[..50].iter().all(|(_, v)| v == b"base-A"));
    assert!(rows[50..].iter().all(|(_, v)| v == b"tail-B"));
    assert!(engine.lossy_table_repairs().is_empty());
    assert!(engine.pending_table_rebuilds().expect("intents").is_empty());

    drop(engine);
    let engine = open();
    assert!(engine.lossy_table_repairs().is_empty());
    assert_eq!(
        engine
            .columnar_scan("trades", u64::MAX)
            .expect("scan")
            .len(),
        80
    );
}

/// A table rebuild a crash cut short leaves its intent, and only that says
/// the table holds an unknown part of its rows: the next pass rebuilds it
/// again from the checkpoint and the journal, and drops the intent. The
/// table's name may be a partition's without being taken for it.
#[test]
fn a_table_rebuild_cut_short_is_rebuilt_again() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let open = || {
        StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded")
    };
    {
        let engine = open();
        for i in 0..10u32 {
            engine
                .columnar_insert(
                    "node",
                    format!("row:{i:06}").into_bytes(),
                    b"kept".to_vec(),
                    oracle.next().as_raw(),
                )
                .expect("columnar insert");
        }
        create_checkpoint(&engine, &root).expect("checkpoint");
    }
    // The intent a rebuild writes before it clears the table.
    let intents = dir.path().join("rebuild");
    std::fs::create_dir_all(&intents).expect("intent dir");
    let namespace = coordinode_storage::engine::scope::STORE_NAMESPACE;
    std::fs::write(
        intents.join(format!("table.{}.node", namespace.dir_name())),
        b"",
    )
    .expect("intent");

    let engine = open();
    let node = vec![(namespace, "node".to_string())];
    assert_eq!(engine.pending_table_rebuilds().expect("intents"), node);
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert_eq!(report.repaired_tables, node, "{report:?}");
    assert!(report.repaired.is_empty(), "{report:?}");
    assert!(report.is_clean(), "{report:?}");
    assert!(engine.pending_table_rebuilds().expect("intents").is_empty());
    assert_eq!(
        engine.columnar_scan("node", u64::MAX).expect("scan").len(),
        10
    );
}

/// The database open finishes a table rebuild a crash cut short, as it does a
/// partition's, before it serves anything: the intent alone says the table is
/// incomplete.
#[test]
fn database_open_finishes_an_interrupted_table_rebuild() {
    let dir = TempDir::new().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::new());
    let data_dir = {
        let engine = StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded");
        for i in 0..4u32 {
            engine
                .columnar_insert(
                    "trades",
                    format!("row:{i:06}").into_bytes(),
                    b"kept".to_vec(),
                    oracle.next().as_raw(),
                )
                .expect("columnar insert");
        }
        let root = checkpoint_root(engine.data_dir());
        create_checkpoint(&engine, &root).expect("checkpoint");
        engine.data_dir().to_path_buf()
    };
    let intents = data_dir.join("rebuild");
    std::fs::create_dir_all(&intents).expect("intent dir");
    std::fs::write(
        intents.join(format!(
            "table.{}.trades",
            coordinode_storage::engine::scope::STORE_NAMESPACE.dir_name()
        )),
        b"",
    )
    .expect("intent");

    let db = crate::Database::open(&data_dir).expect("open repairs");
    assert!(
        db.engine()
            .pending_table_rebuilds()
            .expect("intents")
            .is_empty()
    );
    assert_eq!(
        db.engine()
            .columnar_scan("trades", u64::MAX)
            .expect("scan")
            .len(),
        4
    );
}

/// What the database open of the store at `dir`, which must refuse it, says it
/// cannot rebuild, and why.
fn refused_open(dir: &Path) -> (String, RebuildRefusal) {
    let Err(error) = crate::Database::open(dir) else {
        unreachable!("the open served a store it cannot prove whole");
    };
    match error.storage_cause() {
        Some(StorageError::TreeUnrecoverable { tree, reason, .. }) => (tree.clone(), *reason),
        _ => unreachable!("refused for another reason: {error}"),
    }
}

/// A table rebuild cut short with nothing to finish it from refuses the
/// database open, which names the table: its tree may hold any part of the
/// rows. Rows whose table no journalled declaration names are not guessed to
/// be the table's. The intent stays, so the next open refuses too.
#[test]
fn database_open_refuses_a_table_rebuild_it_cannot_finish() {
    let dir = TempDir::new().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::new());
    let data_dir = {
        let engine = StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded");
        engine
            .columnar_insert(
                "trades",
                b"row:000000".to_vec(),
                b"kept".to_vec(),
                oracle.next().as_raw(),
            )
            .expect("columnar insert");
        engine.data_dir().to_path_buf()
    };
    let intents = data_dir.join("rebuild");
    std::fs::create_dir_all(&intents).expect("intent dir");
    let namespace = coordinode_storage::engine::scope::STORE_NAMESPACE;
    std::fs::write(
        intents.join(format!("table.{}.trades", namespace.dir_name())),
        b"",
    )
    .expect("intent");

    for nth in 0..2 {
        let (tree, reason) = refused_open(&data_dir);
        assert!(tree.contains("trades"), "open {nth}: {tree}");
        assert_eq!(reason, RebuildRefusal::TableUndeclared, "open {nth}");
    }
    assert_eq!(
        open(&dir).pending_table_rebuilds().expect("intents"),
        vec![(namespace, "trades".to_string())],
        "the intent is kept until a restore finishes it"
    );
}

/// A store with no checkpoint whose table `Trade`, declared by a statement,
/// holds the rows 1 to 3 on disk, beside a table `Other` with row 9. With it,
/// the name of the tree of `Trade`, which tells the declaration it is of.
fn with_a_declared_table() -> (TempDir, String) {
    let dir = TempDir::new().expect("tempdir");
    let mut db = crate::Database::open(dir.path()).expect("create");
    for statement in [
        "CREATE TABLE Other (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
        "CREATE (:Other {id: 9, qty: 90})",
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
        "UNWIND [1, 2, 3] AS i CREATE (:Trade {id: i, qty: i * 10})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    db.engine().persist().expect("persist");
    let tree = db.engine().table_tree_id("Trade").expect("the catalog");
    drop(db);
    (dir, tree)
}

/// The rows of `table`, by id.
fn declared_rows(db: &mut crate::Database, table: &str) -> Vec<(i64, i64)> {
    use coordinode_core::graph::types::Value;

    let mut rows: Vec<(i64, i64)> = db
        .execute_cypher(&format!(
            "MATCH (t:{table}) RETURN t.id AS id, t.qty AS qty"
        ))
        .expect("read the table")
        .iter()
        .map(|row| match (row.get("id"), row.get("qty")) {
            (Some(Value::Int(id)), Some(Value::Int(qty))) => (*id, *qty),
            other => unreachable!("{table} holds {other:?}"),
        })
        .collect();
    rows.sort_unstable();
    rows
}

/// With no checkpoint, a damaged table a statement declared is rebuilt at the
/// open from the journal alone, which holds it from its declaration on. The
/// table beside it keeps its rows, and the next open owes nothing.
#[test]
fn database_open_rebuilds_a_declared_table_from_the_journal_alone() {
    let (dir, tree) = with_a_declared_table();
    let trade = table_dir(dir.path(), &tree);
    let root = checkpoint_root(dir.path());
    assert!(corrupt_post_checkpoint_tables(&trade.join("tables"), &root) > 0);
    lose_manifest(&trade);

    for nth in 0..2 {
        let mut db = crate::Database::open(dir.path()).expect("open");
        assert_eq!(
            declared_rows(&mut db, "Trade"),
            [(1, 10), (2, 20), (3, 30)],
            "open {nth}"
        );
        assert_eq!(declared_rows(&mut db, "Other"), [(9, 90)], "open {nth}");
        let engine = db.engine();
        assert!(engine.lossy_table_repairs().is_empty(), "open {nth}");
        let owed = engine.pending_table_rebuilds().expect("intents");
        assert!(owed.is_empty(), "open {nth}: {owed:?}");
    }
}

/// The same table owed a rebuild once the journal no longer reaches back to
/// its declaration: what is left of the journal is not taken for all of its
/// rows, and each open is refused with the rebuild still owed.
#[test]
fn database_open_refuses_a_declared_table_behind_a_purged_journal() {
    let (dir, trade) = with_a_declared_table();
    {
        // The close finished the segment that holds the rows.
        let db = crate::Database::open(dir.path()).expect("open");
        let removed = db
            .engine()
            .oplog_purge_expired(4_000_000_000, u64::MAX)
            .expect("purge");
        assert!(removed > 0, "the purge took nothing");
    }
    let namespace = coordinode_storage::engine::scope::STORE_NAMESPACE;
    let intents = dir.path().join("rebuild");
    let intent = intents.join(format!("table.{}.{trade}", namespace.dir_name()));
    std::fs::create_dir_all(&intents).expect("intent dir");
    std::fs::write(&intent, b"").expect("intent");

    for nth in 0..2 {
        let (tree, reason) = refused_open(dir.path());
        assert!(tree.contains("Trade"), "open {nth}: {tree}");
        assert_eq!(reason, RebuildRefusal::BeginningLost, "open {nth}");
        assert!(intent.exists(), "open {nth}: the rebuild is forgotten");
    }
}

/// A lossy table repair with no checkpoint to rebuild from is reported, not
/// absorbed: the table is listed, nothing claims a rebuild, and the next open
/// reports the same loss.
#[test]
fn a_lossy_table_repair_without_a_checkpoint_reports_not_clean() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let open = || {
        StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded")
    };
    {
        let engine = open();
        for i in 0..40u32 {
            engine
                .columnar_insert(
                    "trades",
                    format!("row:{i:06}").into_bytes(),
                    b"unbacked".to_vec(),
                    oracle.next().as_raw(),
                )
                .expect("columnar insert");
        }
        engine.persist().expect("persist");
    }
    let table_dir = table_dir(dir.path(), "trades");
    assert!(corrupt_post_checkpoint_tables(&table_dir.join("tables"), &root) > 0);
    lose_manifest(&table_dir);

    let engine = open();
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert_eq!(
        report.corrupt_tables,
        vec![(engine.namespace(), "trades".to_string())],
        "{report:?}"
    );
    assert!(report.repaired_tables.is_empty(), "{report:?}");
    assert!(!report.is_clean(), "{report:?}");
    drop(engine);
    assert_eq!(open().lossy_table_repairs(), vec!["trades".to_string()]);
}

/// A table rebuilt from a checkpoint keeps the history the checkpoint's copy
/// holds, each version at its own seqno: a snapshot taken before an overwrite,
/// a point deletion or a range deletion reads the table as it read before the
/// loss. Rewriting the copy's current rows at fresh seqnos would answer every
/// older snapshot with nothing.
#[test]
fn a_table_rebuild_keeps_the_checkpoints_history() {
    use lsm_tree::AbstractTree as _;

    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let open = || {
        StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded")
    };
    let row = |engine: &StorageEngine, key: &[u8], value: &[u8]| -> u64 {
        let ts = oracle.next().as_raw();
        engine
            .columnar_insert("trades", key.to_vec(), value.to_vec(), ts)
            .expect("columnar insert");
        ts
    };
    // Snapshot seqnos to read at: each sees the versions strictly below it.
    let mut snapshots = Vec::new();
    let expected = {
        let engine = open();
        row(&engine, b"row:a", b"a-v1");
        row(&engine, b"row:b", b"b-live");
        row(&engine, b"row:c", b"c-live");
        row(&engine, b"row:d", b"d-live");
        snapshots.push(row(&engine, b"row:a", b"a-v2"));
        let tree = engine.columnar_table_tree("trades").expect("table tree");
        let deleted = oracle.next().as_raw();
        snapshots.push(deleted);
        tree.remove(b"row:b".to_vec(), deleted);
        let ranged = oracle.next().as_raw();
        snapshots.push(ranged);
        tree.remove_range(b"row:c".to_vec(), b"row:e".to_vec(), ranged);
        snapshots.push(oracle.next().as_raw());
        engine.persist().expect("persist");
        create_checkpoint(&engine, &root).expect("checkpoint");
        for i in 0..30u32 {
            row(&engine, format!("tail:{i:06}").as_bytes(), b"tail");
        }
        engine.persist().expect("persist");
        snapshots.push(u64::MAX);
        snapshots
            .iter()
            .map(|&at| engine.columnar_scan("trades", at).expect("scan before"))
            .collect::<Vec<_>>()
    };
    // The reads differ, or the test would not tell history from the latest.
    assert_ne!(expected[0], expected[1]);
    assert_ne!(expected[1], expected[2]);
    assert_ne!(expected[2], expected[3]);

    let table_dir = table_dir(dir.path(), "trades");
    assert!(corrupt_post_checkpoint_tables(&table_dir.join("tables"), &root) > 0);
    lose_manifest(&table_dir);

    let engine = open();
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert_eq!(
        report.repaired_tables,
        vec![(engine.namespace(), "trades".to_string())],
        "{report:?}"
    );
    assert!(report.is_clean(), "{report:?}");
    // What the checkpoint's copy itself reads, to tell a wrong copy from a
    // wrong rebuild when the comparison fails.
    let checkpoint_reads = || {
        let checkpoint = latest_checkpoint(&root)
            .expect("list")
            .expect("a checkpoint");
        let copy = StorageEngine::open_checkpoint(&checkpoint).expect("open the checkpoint");
        snapshots
            .iter()
            .map(|&at| copy.columnar_scan("trades", at).expect("scan the copy"))
            .collect::<Vec<_>>()
    };
    for (at, before) in snapshots.iter().zip(&expected) {
        let after = engine.columnar_scan("trades", *at).expect("scan after");
        assert_eq!(
            &after,
            before,
            "the rebuilt table reads differently at snapshot {at}; snapshots {snapshots:?}, \
             the checkpoint's copy reads {:?}",
            checkpoint_reads()
        );
    }
}

/// A checkpoint whose copy of the table opens only by a repair that dropped
/// data is no base to rebuild from: the rebuild refuses rather than install
/// what survived of the copy as the table.
#[test]
fn a_table_rebuild_from_a_damaged_checkpoint_copy_is_refused() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let open = || {
        StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded")
    };
    let checkpoint = {
        let engine = open();
        for i in 0..40u32 {
            engine
                .columnar_insert(
                    "trades",
                    format!("row:{i:06}").into_bytes(),
                    b"base".to_vec(),
                    oracle.next().as_raw(),
                )
                .expect("columnar insert");
        }
        engine.persist().expect("persist");
        let checkpoint = create_checkpoint(&engine, &root).expect("checkpoint");
        for i in 40..80u32 {
            engine
                .columnar_insert(
                    "trades",
                    format!("row:{i:06}").into_bytes(),
                    b"tail".to_vec(),
                    oracle.next().as_raw(),
                )
                .expect("columnar insert");
        }
        engine.persist().expect("persist");
        checkpoint
    };
    // The checkpoint's copy loses its manifest over a damaged table, so it
    // opens only by salvage; the live tree is damaged the same way.
    let no_checkpoint = TempDir::new().expect("tempdir");
    let copy_dir = table_dir(&checkpoint, "trades");
    assert!(corrupt_post_checkpoint_tables(&copy_dir.join("tables"), no_checkpoint.path()) > 0);
    lose_manifest(&copy_dir);
    let table_dir = table_dir(dir.path(), "trades");
    corrupt_post_checkpoint_tables(&table_dir.join("tables"), &root);
    lose_manifest(&table_dir);

    let engine = open();
    assert_eq!(engine.lossy_table_repairs(), vec!["trades".to_string()]);
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert_eq!(
        report.refused_tables,
        vec![(
            (engine.namespace(), "trades".to_string()),
            RebuildRefusal::CheckpointDamaged
        )],
        "{report:?}"
    );
    assert!(!report.is_clean(), "{report:?}");
}

/// A table the checkpoint holds no copy of is not rebuilt as an empty table.
/// No declaration tells when this one was made, so one created after the
/// checkpoint and one whose section went missing look the same: the rebuild
/// refuses and changes nothing, and the loss stays reported.
#[test]
fn a_table_missing_from_the_checkpoint_is_refused() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let open = || {
        StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded")
    };
    {
        let engine = open();
        create_checkpoint(&engine, &root).expect("checkpoint");
        for i in 0..40u32 {
            engine
                .columnar_insert(
                    "late",
                    format!("row:{i:06}").into_bytes(),
                    b"after".to_vec(),
                    oracle.next().as_raw(),
                )
                .expect("columnar insert");
        }
        engine.persist().expect("persist");
    }
    let table_dir = table_dir(dir.path(), "late");
    assert!(corrupt_post_checkpoint_tables(&table_dir.join("tables"), &root) > 0);
    lose_manifest(&table_dir);

    let engine = open();
    let salvaged = engine.columnar_scan("late", u64::MAX).expect("scan");
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert_eq!(
        report.refused_tables,
        vec![(
            (engine.namespace(), "late".to_string()),
            RebuildRefusal::TableUndeclared
        )],
        "{report:?}"
    );
    assert!(report.repaired_tables.is_empty(), "{report:?}");
    assert!(!report.is_clean(), "{report:?}");
    assert_eq!(
        engine.columnar_scan("late", u64::MAX).expect("scan"),
        salvaged,
        "a refused rebuild changes nothing"
    );
    drop(engine);
    assert_eq!(open().lossy_table_repairs(), vec!["late".to_string()]);
}

/// A catalog change to the table after the checkpoint may be a DROP and a
/// re-create under the same name: the checkpoint's rows then belong to a
/// table that no longer exists, so the rebuild refuses rather than bring them
/// back.
#[test]
fn a_table_rebuild_across_a_catalog_change_is_refused() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let open = || {
        StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded")
    };
    let pointer = encode_label_current_revision_key("trades");
    let bound = LabelBinding {
        id: LabelId::new(1).expect("an identity"),
        revision: 0,
        state: BindingState::Implicit,
    };
    {
        let engine = open();
        put(
            &engine,
            oracle.next().as_raw(),
            PartitionId::Schema,
            &pointer,
            &bound.encode(),
        );
        for i in 0..20u32 {
            engine
                .columnar_insert(
                    "trades",
                    format!("row:{i:06}").into_bytes(),
                    b"dropped".to_vec(),
                    oracle.next().as_raw(),
                )
                .expect("columnar insert");
        }
        create_checkpoint(&engine, &root).expect("checkpoint");
        // The table is dropped, its catalog entry with it, and rows are
        // written under its name again. No entry is bound for them: one that
        // says the name is no table's would make the tree a left-over.
        engine.drop_columnar_table("trades").expect("drop");
        engine
            .commit_journaled(
                &coordinode_storage::engine::scope::store_unit([Mutation::Delete {
                    partition: PartitionId::Schema,
                    key: pointer.clone(),
                }]),
                oracle.next().as_raw(),
            )
            .expect("drop the catalog entry");
        for i in 0..40u32 {
            engine
                .columnar_insert(
                    "trades",
                    format!("new:{i:06}").into_bytes(),
                    b"current".to_vec(),
                    oracle.next().as_raw(),
                )
                .expect("columnar insert");
        }
        engine.persist().expect("persist");
    }
    // The re-created tree numbers its tables from the start again, under the
    // names the checkpoint's copy has: every one of them is the new table's.
    let no_checkpoint = TempDir::new().expect("tempdir");
    let table_dir = table_dir(dir.path(), "trades");
    assert!(corrupt_post_checkpoint_tables(&table_dir.join("tables"), no_checkpoint.path()) > 0);
    lose_manifest(&table_dir);

    let engine = open();
    let salvaged = engine.columnar_scan("trades", u64::MAX).expect("scan");
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert!(
        matches!(
            report.refused_tables.as_slice(),
            [((_, table), RebuildRefusal::CatalogChanged { .. })] if table == "trades"
        ),
        "{report:?}"
    );
    assert!(!report.is_clean(), "{report:?}");
    assert_eq!(
        engine.columnar_scan("trades", u64::MAX).expect("scan"),
        salvaged,
        "a refused rebuild brings no row of the checkpoint's table back"
    );
}

/// An applied journal entry that neither the checkpoint's copy nor the
/// journal suffix holds is lost data: the rebuild refuses instead of binding
/// the table's coverage past it.
#[test]
fn a_table_rebuild_missing_part_of_the_journal_is_refused() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
        .expect("open_embedded");
    let row = |key: String| {
        engine
            .columnar_insert(
                "trades",
                key.into_bytes(),
                b"v".to_vec(),
                oracle.next().as_raw(),
            )
            .expect("columnar insert");
    };
    for i in 0..10u32 {
        row(format!("row:{i:06}"));
    }
    let checkpoint = create_checkpoint(&engine, &root).expect("checkpoint");
    for i in 10..20u32 {
        row(format!("row:{i:06}"));
    }
    let from = engine.checkpoint_replay_floor(&checkpoint).expect("floor");
    let mut suffix = engine
        .oplog_read_since(from)
        .expect("read journal")
        .expect("journal");
    let lost = suffix.pop().expect("an entry after the checkpoint").index;
    let before = engine.columnar_scan("trades", u64::MAX).expect("scan");

    let outcome = engine
        .repair_table_from_checkpoint(&checkpoint, &suffix, "trades", &[])
        .expect("rebuild");
    assert_eq!(
        outcome,
        Rebuild::Refused(RebuildRefusal::UncoveredEntry { index: lost })
    );
    assert_eq!(
        engine.columnar_scan("trades", u64::MAX).expect("scan"),
        before,
        "a refused rebuild changes nothing"
    );
}

/// A checkpoint taken while a table's rebuild has cleared the live tree and
/// not yet filled it again waits for the rebuild, or is refused: it never
/// holds the table half rebuilt. Before, it held the cleared tree, and its
/// copy opened with only the rows its journal copy replayed.
#[test]
fn a_checkpoint_never_takes_a_table_half_rebuilt() {
    let dir = TempDir::new().expect("tempdir");
    let backups = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded"),
    );
    let row = |key: String| {
        engine
            .columnar_insert(
                "trades",
                key.into_bytes(),
                b"v".to_vec(),
                oracle.next().as_raw(),
            )
            .expect("columnar insert");
    };
    for i in 0..10u32 {
        row(format!("row:{i:06}"));
    }
    let checkpoint = create_checkpoint(&engine, &root).expect("checkpoint");
    for i in 10..20u32 {
        row(format!("row:{i:06}"));
    }
    let from = engine.checkpoint_replay_floor(&checkpoint).expect("floor");
    let suffix = engine
        .oplog_read_since(from)
        .expect("read journal")
        .expect("journal");
    let rows = engine
        .columnar_scan("trades", u64::MAX)
        .expect("scan")
        .len();
    assert_eq!(rows, 20);

    let (cleared, started) = std::sync::mpsc::channel();
    // The rebuild stays at its cleared tree until the checkpoint waits for
    // the set of trees, or is over without having waited.
    let (met, checkpoint_met) = std::sync::mpsc::channel();
    engine.set_rebuild_cleared_hook(Some(Box::new(move || {
        cleared.send(()).expect("the backup thread is up");
        checkpoint_met.recv().expect("the checkpoint ran");
    })));
    let target = backups.path().join("b");
    let backup = {
        let engine = Arc::clone(&engine);
        let target = target.clone();
        std::thread::spawn(move || {
            // However long the rebuild takes to get there: one that never
            // does fails the test through its own result.
            started.recv().expect("the rebuild cleared the tree");
            // Only from here on: a wait of the rebuild's own, before it had
            // the set, must not release it.
            engine.tell_on_tree_set_wait(met.clone());
            let taken = engine.create_checkpoint(&target);
            let _told = met.send(()).is_ok();
            taken
        })
    };
    let rebuilt = engine
        .repair_table_from_checkpoint(&checkpoint, &suffix, "trades", &[])
        .expect("rebuild");
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");
    let taken = backup.join().expect("backup");
    engine.set_rebuild_cleared_hook(None);
    if let Err(refused) = taken {
        // The one refusal allowed is of a rebuild that outlasted the
        // checkpoint's wait; the checkpoint is taken once it is over.
        assert!(
            matches!(
                refused,
                coordinode_storage::error::StorageError::TreeSetBusy {
                    operation: "checkpoint",
                    ..
                }
            ),
            "{refused:?}"
        );
        engine
            .create_checkpoint(&target)
            .expect("checkpoint after the rebuild");
    }
    drop(engine);
    let copy = StorageEngine::open_checkpoint(&target).expect("the copy opens");
    assert_eq!(
        copy.columnar_scan("trades", u64::MAX).expect("scan").len(),
        rows,
        "the checkpoint holds the table whole"
    );
}

/// A table created again under its name and then rebuilt from a checkpoint
/// keeps the stamp of its creation: a transaction that read the table before
/// that creation is still refused a row, whether of the table it read, gone
/// with its drop, or of the new one. Before, the rebuilt tree was stamped as
/// one the store held at its open, and the row went in.
#[test]
fn a_rebuilt_table_keeps_refusing_a_transaction_older_than_it() {
    use crate::Database;
    use crate::db::id_lease::NODE_LEASE_SIZE;
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_core::txn::timestamp::Timestamp;
    use coordinode_storage::engine::metadata::node_lease_ceiling;
    use coordinode_storage::engine::transaction::Transaction;
    use coordinode_storage::error::StorageError;

    let dir = TempDir::new().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let run = |query: &str| {
        db.execute_cypher_shared(query, None, None, None, None)
            .map(drop)
    };
    run("CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR").expect("create");

    let old = db.begin_transaction().expect("begin");
    db.execute_in_transaction(old, "MATCH (t:Trade) RETURN t.id AS id", None)
        .expect("the old transaction reads the table");
    let before = db.engine().snapshot();
    run("DROP TABLE Trade").expect("drop");
    run("CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR")
        .expect("create again");
    run("CREATE (:Trade {id: 7, qty: 70})").expect("row of the new table");

    let engine = db.engine();
    // That row drew the first range of identifiers, and the next one is
    // granted in the background, once: here, so that the grant does not land
    // between the read of the journal and the repair below.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let granted = || node_lease_ceiling(engine).expect("read the granted ranges");
    while granted() < 2 * NODE_LEASE_SIZE {
        assert!(std::time::Instant::now() < deadline, "no second range");
        std::thread::yield_now();
    }
    let root = checkpoint_root(dir.path());
    let checkpoint = create_checkpoint(engine, &root).expect("checkpoint");
    let from = engine.checkpoint_replay_floor(&checkpoint).expect("floor");
    let suffix = engine
        .oplog_read_since(from)
        .expect("read journal")
        .expect("journal");
    let tree = engine.table_tree_id("Trade").expect("the tree's id");
    let rebuilt = engine
        .repair_table_from_checkpoint(&checkpoint, &suffix, &tree, &[])
        .expect("rebuild");
    assert!(matches!(rebuilt, Rebuild::Rebuilt { .. }), "{rebuilt:?}");

    let stale = db
        .execute_in_transaction(old, "CREATE (:Trade {id: 1, qty: 10})", None)
        .expect_err("the old transaction's row is refused");
    assert!(
        matches!(
            stale.storage_cause(),
            Some(StorageError::TableTreeMissing { table }) if table == "Trade"
        ),
        "{stale:?}"
    );
    let (_, label) = tree
        .rsplit_once('@')
        .expect("the tree names its declaration");
    let label = LabelId::new(label.parse().expect("a number")).expect("a label id");
    let mut stale = Transaction::new(engine, None, Timestamp::from_raw(before), Some(before));
    let refused = stale
        .put_table_row(("Trade", label), b"k".to_vec(), b"v".to_vec())
        .expect_err("the table was created after the view");
    assert!(
        matches!(&refused, StorageError::TableCreatedSinceRead { table } if table == "Trade"),
        "{refused:?}"
    );
    drop(stale);
    assert_eq!(
        engine.columnar_scan(&tree, u64::MAX).expect("scan").len(),
        1,
        "the rebuilt table holds its own row only"
    );
}

/// A table rebuild cut short after its clear leaves its intent behind and
/// gives the set of trees back; a checkpoint taken then is refused on the
/// intent rather than taking the table cleared. Before, it took it.
#[test]
// The hook cuts the rebuild short after its clear, as a crash there would.
#[allow(clippy::panic)]
fn a_checkpoint_after_a_rebuild_cut_short_is_refused() {
    let dir = TempDir::new().expect("tempdir");
    let backups = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
            .expect("open_embedded"),
    );
    for i in 0..10u32 {
        engine
            .columnar_insert(
                "trades",
                format!("row:{i:06}").into_bytes(),
                b"v".to_vec(),
                oracle.next().as_raw(),
            )
            .expect("columnar insert");
    }
    let checkpoint = create_checkpoint(&engine, &root).expect("checkpoint");
    let from = engine.checkpoint_replay_floor(&checkpoint).expect("floor");
    let suffix = engine
        .oplog_read_since(from)
        .expect("read journal")
        .expect("journal");

    engine.set_rebuild_cleared_hook(Some(Box::new(|| {
        panic!("the rebuild is cut short after its clear");
    })));
    let rebuild = {
        let engine = Arc::clone(&engine);
        std::thread::spawn(move || {
            engine.repair_table_from_checkpoint(&checkpoint, &suffix, "trades", &[])
        })
    };
    assert!(rebuild.join().is_err(), "the rebuild was cut short");
    engine.set_rebuild_cleared_hook(None);
    assert_eq!(
        engine.pending_table_rebuilds().expect("intents"),
        vec![(engine.namespace(), "trades".to_owned())],
        "its intent stays"
    );

    let target = backups.path().join("b");
    let refused = engine
        .create_checkpoint(&target)
        .expect_err("no checkpoint of a table a rebuild left cleared");
    assert!(
        refused.to_string().contains("repair of table trades"),
        "{refused}"
    );
    assert!(!target.exists(), "the refused checkpoint left nothing");
}

/// A lossy open repair with no checkpoint: the journal still holds every
/// entry since the namespace was created, so every value the salvage dropped
/// comes back from it, and the restored loss is not reported again.
#[test]
fn a_lossy_open_repair_without_a_checkpoint_is_restored_from_a_whole_journal() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());

    {
        let engine = open(&dir);
        assert!(
            engine.open_repairs().is_empty(),
            "a clean open must record no repairs"
        );
        for i in 0..64u32 {
            let key = format!("node:0:{i:08}");
            put(
                &engine,
                u64::from(i) + 1,
                PartitionId::Node,
                key.as_bytes(),
                format!("value-{i}").as_bytes(),
            );
        }
        engine.persist().expect("persist");
    }

    // No checkpoint exists; damage the tree structurally + corrupt its
    // tables so the open-time salvage is lossy.
    let node_dir = tree_dir(dir.path(), Partition::Node);
    let corrupted = corrupt_post_checkpoint_tables(&node_dir.join("tables"), &root);
    assert!(corrupted > 0, "test must corrupt a table");
    lose_manifest(&node_dir);

    let engine = open(&dir);
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert!(
        report
            .corrupt_trees
            .contains(&engine.tree_id(Partition::Node)),
        "the loss must be reported: {report:?}"
    );
    assert_eq!(
        report.repaired,
        vec![engine.tree_id(Partition::Node)],
        "{report:?}"
    );
    assert!(report.is_clean(), "{report:?}");
    assert!(report.checkpoint_used.is_none());
    let assert_whole = |engine: &StorageEngine, when: &str| {
        for i in 0..64u32 {
            let key = format!("node:0:{i:08}");
            let value = engine.get(Partition::Node, key.as_bytes()).expect("get");
            assert_eq!(
                value.as_deref(),
                Some(format!("value-{i}").as_bytes()),
                "{when}: {key}"
            );
        }
    };
    assert_whole(&engine, "after the rebuild");
    // A later pass does not take the restored loss for one still owed.
    let again = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert!(again.corrupt_trees.is_empty(), "{again:?}");

    drop(engine);
    let engine = open(&dir);
    assert!(
        engine.open_repairs().is_empty(),
        "{:?}",
        engine.open_repairs()
    );
    assert_whole(&engine, "after a reopen");
}

/// The records of the nodes and the indexes say which exact vectors the store
/// must hold. While those records are refused themselves, a loss among the
/// vectors is neither made good nor forgiven; once they are whole and name
/// none of the lost ones, nothing is missing. Either way the vectors that
/// survived the damage stay, exact.
#[test]
fn a_loss_of_vectors_is_judged_by_whole_records_and_keeps_the_survivors() {
    let key = |i: u32| format!("vec:1:1:{i:08}").into_bytes();
    let coordinates = |i: u32| -> Vec<u8> {
        (0..8u32)
            .flat_map(|d| (i as f32 + d as f32 / 7.0).to_le_bytes())
            .collect()
    };
    let dir = TempDir::new().expect("tempdir");
    let tables = tree_dir(dir.path(), Partition::VectorF32).join("tables");
    let names = || -> std::collections::BTreeSet<std::path::PathBuf> {
        std::fs::read_dir(&tables)
            .expect("tables")
            .map(|entry| entry.expect("entry"))
            .filter(holds_bytes)
            .map(|entry| entry.path())
            .collect()
    };
    let surviving = {
        let engine = open(&dir);
        for i in 0..16 {
            engine
                .put(Partition::VectorF32, &key(i), &coordinates(i))
                .expect("put");
        }
        engine.persist().expect("persist");
        let surviving = names();
        for i in 16..32 {
            engine
                .put(Partition::VectorF32, &key(i), &coordinates(i))
                .expect("put");
        }
        engine.persist().expect("persist");
        surviving
    };
    let mut damaged = 0;
    for path in names().difference(&surviving) {
        let mut bytes = std::fs::read(path).expect("read table");
        if bytes.is_empty() {
            continue;
        }
        let archive =
            lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes)).expect("layout");
        let data = archive.toc().section(b"data").expect("data section");
        let at = usize::try_from(data.pos()).expect("offset");
        bytes[at] ^= 0xFF;
        std::fs::write(path, &bytes).expect("damage the table");
        damaged += 1;
    }
    assert!(damaged > 0, "no table of the later vectors");
    lose_manifest(&tree_dir(dir.path(), Partition::VectorF32));

    let assert_survivors = |engine: &StorageEngine, when: &str| {
        for i in 0..16 {
            let value = engine.get(Partition::VectorF32, &key(i)).expect("get");
            assert_eq!(
                value.as_deref(),
                Some(coordinates(i).as_slice()),
                "vector {i} {when}"
            );
        }
    };
    {
        let engine = open(&dir);
        let job = TreeJob {
            tree: engine.tree_id(Partition::VectorF32),
            ranges: None,
            damaged: false,
        };
        let mut sources =
            Sources::find(&engine, &checkpoint_root(dir.path())).expect("the sources");
        for records in [Partition::Node, Partition::Schema] {
            let refused = [(engine.tree_id(records), RebuildRefusal::BeginningLost)];
            let source = sources
                .rebuild_tree(&engine, &job, &refused)
                .expect("a refusal is no failure");
            assert!(
                matches!(source, Source::Neither(RebuildRefusal::RecordsLost)),
                "judged by the lost {} records",
                records.name()
            );
        }
        assert!(engine.owes_a_rebuild().expect("owed"), "still owed");
        assert_survivors(&engine, "after the refusal");
    }
    drop(crate::Database::open(dir.path()).expect("no index names a lost vector"));
    let engine = open(&dir);
    assert!(!engine.owes_a_rebuild().expect("owed"), "settled");
    assert_survivors(&engine, "after the open");
}

/// A checkpoint cut short by the end of the process is no base: damaged nodes
/// come back from the finished one before it, which alone holds the first
/// rows, and the journal since. Bug prevented: the later one was taken for
/// the latest, and the store did not open.
#[test]
fn nodes_come_back_past_a_checkpoint_only_claimed() {
    nodes_come_back_past(Cut::Claimed, NodeLoss::Recorded);
}

/// As the above, the later one cut short at its last step.
#[test]
fn nodes_come_back_past_a_checkpoint_without_its_marker() {
    nodes_come_back_past(Cut::Unmarked, NodeLoss::Recorded);
}

/// The tree of the nodes lost its manifest, and with it the word of what it
/// holds of the journal; nothing recorded a rebuild before the open. The
/// checkpoint and the journal since hold every row, and the open brings them
/// back. Bug prevented: the open refused the store for the journal's purged
/// beginning, which the checkpoint holds.
#[test]
fn nodes_come_back_when_their_manifest_is_lost() {
    for cut in [Cut::Claimed, Cut::Unmarked] {
        nodes_come_back_past(cut, NodeLoss::Manifest);
    }
}

/// As above, where nothing proves the nodes: the checkpoint is another
/// store's, holds no nodes or damaged ones, or the journal since lacks an
/// entry. Every open refuses, and leaves the whole tables and the journal as
/// they are. The other store's checkpoint stands at the same positions, and
/// neither store was named before its own: it is refused as well when the
/// rebuild was recorded before the checkpoints were exchanged. Bugs
/// prevented: two stores without a name passed for one, and the open served
/// the other's rows; a copy with a damaged block passed for a proof, and the
/// open sealed the journal before it was refused.
#[test]
fn lost_nodes_nothing_proves_are_refused_at_every_open() {
    use coordinode_storage::error::StorageError;

    /// What keeps the checkpoint and the journal from proving the nodes.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Unproved {
        Foreign(NodeLoss),
        WithoutNodes,
        /// Its copy tells what it covers and has a block that does not read,
        /// and an unclean end left the journal's last segment unsealed.
        DamagedCopy,
        Gap,
    }
    for unproved in [
        Unproved::Foreign(NodeLoss::Manifest),
        Unproved::Foreign(NodeLoss::Recorded),
        Unproved::WithoutNodes,
        Unproved::DamagedCopy,
        Unproved::Gap,
    ] {
        let recorded = unproved == Unproved::Foreign(NodeLoss::Recorded);
        let dir = TempDir::new().expect("tempdir");
        let row = |i: u32| {
            let (key, mut record) = node_row(i);
            if unproved == Unproved::DamagedCopy {
                // The largest table of the copy is the one with the nodes, not
                // the one that tells what it covers.
                record.resize(8 * 1024, 0);
            }
            (key, record)
        };
        let base = store_past_a_checkpoint_of(&dir, row, |engine| {
            if recorded {
                let nodes = engine.tree_id(Partition::Node);
                engine.owe_rebuild(nodes).expect("owe the rebuild");
            }
        });
        let nodes = tree_dir(dir.path(), Partition::Node);
        let root = checkpoint_root(dir.path());
        assert!(corrupt_post_checkpoint_tables(&nodes.join("tables"), &root) > 0);
        let held = checkpoint_table_names(&nodes.join("tables"), &root);
        let mut intact = files_under(&nodes.join("tables"));
        intact.retain(|(path, bytes)| !bytes.is_empty() && in_checkpoint(path, &held));
        assert!(!intact.is_empty(), "no table of the tree is whole");
        if !recorded {
            lose_manifest(&nodes);
        }
        let journal = dir.path().join("oplog").join("0");
        match unproved {
            Unproved::Foreign(_) => {
                let other = TempDir::new().expect("tempdir");
                let theirs = store_past_a_checkpoint_of(&other, their_node_row, |_| ());
                std::fs::remove_dir_all(&base).expect("remove ours");
                std::fs::rename(theirs, &base).expect("put theirs in its place");
            }
            Unproved::WithoutNodes => {
                std::fs::remove_dir_all(tree_dir(&base, Partition::Node)).expect("remove");
            }
            Unproved::DamagedCopy => {
                let (table, _) = files_under(&tree_dir(&base, Partition::Node).join("tables"))
                    .into_iter()
                    .max_by_key(|(_, bytes)| bytes.len())
                    .expect("a table");
                after_checkpoint::damage(&table, after_checkpoint::Found::ByAFullCheck);
                let (last, bytes) = files_under(&journal).pop().expect("a segment");
                let cut = bytes.len().checked_sub(1).expect("a written segment");
                std::fs::write(last, &bytes[..cut]).expect("cut the seal");
            }
            Unproved::Gap => {
                let mut segments = files_under(&journal);
                // Neither the first one left nor the one written last.
                let at = segments.len() / 2;
                let (lost, _) = segments.swap_remove(at);
                std::fs::remove_file(lost).expect("lose a segment");
            }
        }
        let entries = files_under(&journal);
        let mut left = None;
        for nth in 0..2 {
            let refused = crate::Database::open(dir.path())
                .err()
                .unwrap_or_else(|| unreachable!("{unproved:?}, open {nth}: served"));
            assert!(
                files_under(&journal) == entries,
                "{unproved:?}, open {nth}: the journal changed"
            );
            assert!(
                matches!(
                    &refused,
                    crate::DatabaseError::Storage(failure) if match failure.cause() {
                        Some(StorageError::CoverageUnprovable { .. }) => !recorded,
                        Some(StorageError::TreeUnrecoverable { reason, .. }) =>
                            recorded && *reason == RebuildRefusal::OtherDeployment,
                        _ => false,
                    }
                ),
                "{unproved:?}, open {nth}: {refused:?}"
            );
            let tables = files_under(&nodes.join("tables"));
            for (path, bytes) in &intact {
                assert!(
                    tables.iter().any(|(_, left)| left == bytes),
                    "{unproved:?}, open {nth}: the whole table {path:?} is gone"
                );
            }
            // The first open repairs the tree's structure; a refusal after
            // it finds nothing more to change.
            let first = left.get_or_insert_with(|| tables.clone());
            assert!(*first == tables, "{unproved:?}, open {nth}: tables changed");
        }
    }
}

/// The latest checkpoint is not shown to be this store's, and the journal
/// holds the whole history: damaged nodes come back from the journal alone.
/// Bug prevented: the checkpoint's refusal ended the repair, though another
/// source was whole.
#[test]
fn a_checkpoint_not_shown_to_be_ours_leaves_the_journal_to_rebuild_from() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    {
        let engine = open(&dir);
        for i in 1..=4 {
            let (key, record) = node_row(i);
            put(&engine, u64::from(i), PartitionId::Node, &key, &record);
        }
        engine.persist().expect("persist");
        // Taken of a store that has no name yet, as an older release left it.
        let unnamed = root.join(format!(
            "{}{:020}",
            coordinode_storage::engine::rebuild::CHECKPOINT_PREFIX,
            0
        ));
        engine.create_checkpoint(&unnamed).expect("checkpoint");
        for i in 5..=8 {
            let (key, record) = node_row(i);
            let at = engine.current_seqno();
            put(&engine, at, PartitionId::Node, &key, &record);
        }
        engine.persist().expect("persist");
        let nodes = engine.tree_id(Partition::Node);
        engine.owe_rebuild(nodes).expect("owe the rebuild");
    }
    let tables = tree_dir(dir.path(), Partition::Node).join("tables");
    assert!(corrupt_post_checkpoint_tables(&tables, &root) > 0);

    let db = crate::Database::open(dir.path()).expect("the journal holds all of it");
    for i in 1..=8 {
        let (key, record) = node_row(i);
        let read = db.engine().get(Partition::Node, &key).expect("get");
        assert_eq!(read.as_deref(), Some(record.as_slice()), "node {i}");
    }
}

/// Every file under `dir` with its bytes, in name order.
fn files_under(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut files = Vec::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("read dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else {
                let bytes = std::fs::read(&path).expect("read");
                files.push((path, bytes));
            }
        }
    }
    files.sort();
    files
}

/// How the nodes written past a checkpoint are lost.
#[derive(Debug, Clone, Copy, PartialEq)]
enum NodeLoss {
    /// A check found the damage and recorded the rebuild.
    Recorded,
    /// The tree's manifest is gone too, and nothing recorded a rebuild.
    Manifest,
}

/// How far a later checkpoint got.
#[derive(Debug, Clone, Copy)]
enum Cut {
    /// Its directory was made.
    Claimed,
    /// All of it is there but the marker that names it a store.
    Unmarked,
}

/// The key and record of node `i`, whose label is of its number: a node an
/// open reads, told from every other by either.
fn node_row(i: u32) -> (Vec<u8>, Vec<u8>) {
    use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key};

    let label = LabelId::new(i).expect("numbered from one");
    let record = NodeRecord::with_labels(vec![label]);
    (
        encode_node_key(1, NodeId::from_raw(u64::from(i))),
        record.to_msgpack().expect("encode"),
    )
}

/// The node [`node_row`] numbers `i`, as another store holds it: the same key
/// with another record.
fn their_node_row(i: u32) -> (Vec<u8>, Vec<u8>) {
    (node_row(i).0, node_row(i + 100).1)
}

/// Eight nodes in `dir`, a checkpoint after the fourth and the journal purged
/// up to what that one needs: it alone holds the first rows. `then` runs on
/// the open store last. Returns the checkpoint. Nothing names the store's
/// deployment before the checkpoint, and two stores made so stand at the same
/// journal positions.
fn store_past_a_checkpoint(dir: &TempDir, then: impl FnOnce(&StorageEngine)) -> PathBuf {
    store_past_a_checkpoint_of(dir, node_row, then)
}

/// [`store_past_a_checkpoint`] with the nodes `row` gives.
fn store_past_a_checkpoint_of(
    dir: &TempDir,
    row: impl Fn(u32) -> (Vec<u8>, Vec<u8>),
    then: impl FnOnce(&StorageEngine),
) -> PathBuf {
    use coordinode_storage::engine::oplog_journal::OplogJournalConfig;

    let root = checkpoint_root(dir.path());
    // An entry a segment, so the purge ends where the checkpoint's need does.
    let journal = OplogJournalConfig {
        retention_secs: 1,
        max_segment_entries: 1,
        ..OplogJournalConfig::default()
    };
    let oracle = Arc::new(TimestampOracle::new());
    let engine =
        StorageEngine::open_embedded_with_journal(&durable_cfg(dir), Arc::clone(&oracle), journal)
            .expect("open_embedded_with_journal");
    let put_node = |i: u32| {
        let (key, record) = row(i);
        let ts = oracle.next().as_raw();
        put(&engine, ts, PartitionId::Node, &key, &record);
        ts
    };
    let first: Vec<u64> = (1..=4).map(put_node).collect();
    engine.persist().expect("persist");
    let base = create_checkpoint(&engine, &root).expect("checkpoint");
    for i in 5..=8 {
        put_node(i);
    }
    engine.persist().expect("persist");
    let floor = engine.checkpoint_replay_floor(&base).expect("floor");
    engine
        .oplog_purge_expired(4_000_000_000, floor)
        .expect("purge");
    let held = engine.oplog_read_since(0).expect("read").expect("journal");
    assert!(
        held.iter().all(|entry| !first.contains(&entry.ts)),
        "the journal still has the first rows"
    );
    then(&engine);
    base
}

fn nodes_come_back_past(cut: Cut, loss: NodeLoss) {
    let dir = TempDir::new().expect("tempdir");
    let aside = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let later = aside.path().join("later");
    store_past_a_checkpoint(&dir, |engine| {
        match cut {
            Cut::Claimed => std::fs::create_dir(&later).expect("mkdir"),
            Cut::Unmarked => {
                engine.create_checkpoint(&later).expect("the later one");
                std::fs::remove_file(later.join(coordinode_storage::format::MARKER_FILE))
                    .expect("unmark");
            }
        }
        if loss == NodeLoss::Recorded {
            // As a check that found the damage below leaves it.
            let nodes = engine.tree_id(Partition::Node);
            engine.owe_rebuild(nodes).expect("owe the rebuild");
        }
    });
    let nodes = tree_dir(dir.path(), Partition::Node);
    assert!(corrupt_post_checkpoint_tables(&nodes.join("tables"), &root) > 0);
    if loss == NodeLoss::Manifest {
        lose_manifest(&nodes);
    }
    let named = format!(
        "{}{:020}",
        coordinode_storage::engine::rebuild::CHECKPOINT_PREFIX,
        1
    );
    std::fs::rename(&later, root.join(named)).expect("under its name");

    for nth in 0..2 {
        let db = crate::Database::open(dir.path())
            .unwrap_or_else(|e| unreachable!("open {nth}: refused: {e}"));
        for i in 1..=8 {
            let (key, record) = node_row(i);
            assert_eq!(
                db.engine()
                    .get(Partition::Node, &key)
                    .expect("get")
                    .as_deref(),
                Some(record.as_slice()),
                "open {nth}: node {i}"
            );
        }
    }
}

/// The repair floor: sealed, durable, time-expired oplog segments that lie at
/// or above the latest checkpoint's replay cursor must survive the purge:
/// dropping them would leave the checkpoint base with nothing to roll
/// forward, silently breaking WAL-replay-repair.
#[test]
fn oplog_purge_keeps_entries_needed_by_checkpoint_replay() {
    use coordinode_storage::engine::oplog_journal::OplogJournalConfig;

    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    // Rotate every 2 entries (sealed segments) and expire immediately.
    let journal = OplogJournalConfig {
        retention_secs: 1,
        max_segment_entries: 2,
        ..OplogJournalConfig::default()
    };
    let engine = Arc::new(
        StorageEngine::open_embedded_with_journal(&durable_cfg(&dir), oracle, journal)
            .expect("open_embedded_with_journal"),
    );

    // Base before the checkpoint.
    for i in 0..4u32 {
        let key = format!("node:0:{i:04}");
        put(
            &engine,
            u64::from(i) + 1,
            PartitionId::Node,
            key.as_bytes(),
            b"base",
        );
    }
    engine.persist().expect("persist base");
    create_checkpoint(&engine, &root).expect("checkpoint");
    let cursor = engine
        .checkpoint_replay_floor(
            &latest_checkpoint(&root)
                .expect("list")
                .expect("checkpoint exists"),
        )
        .expect("cursor");

    // Post-checkpoint tail: durable in the trees AND sealed in the journal.
    for i in 0..4u32 {
        let key = format!("node:0:9{i:03}");
        put(
            &engine,
            100 + u64::from(i),
            PartitionId::Node,
            key.as_bytes(),
            b"tail",
        );
    }
    engine.persist().expect("persist tail");

    // Aggressive purge with the checkpoint floor (what the scheduler passes):
    // everything is durable and time-expired, but entries at or above the
    // cursor must stay replayable.
    engine
        .oplog_purge_expired(4_000_000_000, cursor)
        .expect("purge");
    let replayable = engine
        .oplog_read_since(cursor)
        .expect("read_since")
        .expect("journal active");
    assert!(
        replayable.iter().any(|e| e.ts >= 100),
        "post-checkpoint tail must survive the purge for replay; got {} entries",
        replayable.len()
    );
}

/// Copy the directory tree at `from` to `to`.
fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("create dir");
    for entry in std::fs::read_dir(from).expect("read dir").flatten() {
        let target = to.join(entry.file_name());
        if entry.file_type().expect("file type").is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).expect("copy");
        }
    }
}

/// A full rebuild of the index partition reinstalls every family the
/// checkpoint holds there (index generation entries, table keys, spatial
/// points), not only keys spelled after the partition's name, and replays the
/// entries the checkpoint lacks.
#[test]
fn a_rebuild_of_the_index_partition_keeps_every_family() {
    use coordinode_core::index::encoding::encode_entry_key;
    use coordinode_core::index::identity::GenerationId;
    let dir = TempDir::new().expect("tempdir");
    let engine = open(&dir);
    let root = checkpoint_root(dir.path());
    let entry = encode_entry_key(GenerationId::from_raw(7), b"\x40a\x00", 1);
    let late = encode_entry_key(GenerationId::from_raw(7), b"\x40b\x00", 2);
    put(&engine, 1, PartitionId::Idx, &entry, b"holder");
    put(&engine, 2, PartitionId::Idx, b"tkey:1", b"table");
    put(&engine, 3, PartitionId::Idx, b"idx:spatial:1", b"point");
    engine.persist().expect("persist");
    let ckpt = create_checkpoint(&engine, &root).expect("checkpoint");
    put(&engine, 50, PartitionId::Idx, &late, b"late");

    let from = engine.checkpoint_replay_floor(&ckpt).expect("floor");
    let since = engine
        .oplog_read_since(from)
        .expect("read")
        .expect("journal");
    let outcome = engine
        .repair_partition_from_checkpoint(&ckpt, &since, Partition::Idx)
        .expect("rebuild");
    assert!(matches!(outcome, Rebuild::Rebuilt { .. }), "{outcome:?}");
    for (key, value) in [
        (entry.as_slice(), &b"holder"[..]),
        (b"tkey:1", b"table"),
        (b"idx:spatial:1", b"point"),
        (late.as_slice(), b"late"),
    ] {
        assert_eq!(
            engine.get(Partition::Idx, key).expect("get").as_deref(),
            Some(value),
            "{key:?}"
        );
    }
}

/// The node's own record in `partition` at `key`, written as the member-local
/// records are.
fn local_put(engine: &StorageEngine, partition: Partition, key: &[u8], value: &[u8]) {
    engine
        .commit_local(
            vec![coordinode_storage::engine::core::LocalWrite::Put {
                partition,
                key: key.to_vec(),
                value: value.to_vec(),
            }],
            coordinode_storage::engine::core::LocalSync::BeforeUse,
        )
        .expect("local record");
}

/// A checkpoint rebuild can never bring a consensus promise back older than
/// the one given, because the two never meet: a store with a journal of its
/// own, the only kind a checkpoint rebuild runs on, refuses a consensus
/// record, and a member's store, which keeps its promise, refuses both
/// rebuilds and is left as it was.
#[test]
fn a_checkpoint_rebuild_never_meets_a_consensus_promise() {
    let dir = TempDir::new().expect("tempdir");
    let engine = open(&dir);
    let refused = engine.commit_local(
        vec![coordinode_storage::engine::core::LocalWrite::Put {
            partition: Partition::Raft,
            key: b"raft:vote".to_vec(),
            value: b"promise".to_vec(),
        }],
        coordinode_storage::engine::core::LocalSync::BeforeUse,
    );
    assert!(
        matches!(
            &refused,
            Err(coordinode_storage::error::StorageError::InvalidConfig(why))
                if why.contains("node-local record of raft")
        ),
        "a store with its own journal must refuse a consensus promise as such, got {refused:?}"
    );
    let root = checkpoint_root(dir.path());
    let ckpt = create_checkpoint(&engine, &root).expect("checkpoint");
    drop(engine);

    // The same directory taken as a member's store: no journal of its own.
    let member = Arc::new(
        StorageEngine::open_with_oracle(&durable_cfg(&dir), Arc::new(TimestampOracle::new()))
            .expect("open as a member's store"),
    );
    local_put(&member, Partition::Raft, b"raft:vote", b"promise");
    for outcome in [
        member
            .repair_partition_from_checkpoint(&ckpt, &[], Partition::Raft)
            .expect("full rebuild"),
        member
            .repair_partition_ranges_from_checkpoint(
                &ckpt,
                &[],
                Partition::Raft,
                &[(b"raft:vote".to_vec(), b"raft:vote".to_vec())],
            )
            .expect("range rebuild"),
    ] {
        assert!(
            matches!(
                outcome,
                Rebuild::Refused(coordinode_storage::engine::rebuild::RebuildRefusal::NoJournal)
            ),
            "{outcome:?}"
        );
    }
    assert_eq!(
        member
            .get(Partition::Raft, b"raft:vote")
            .expect("get")
            .as_deref(),
        Some(&b"promise"[..]),
        "the refused rebuilds left the promise as it was"
    );
}

/// A commit that lands while a checkpoint is being taken can reach the
/// checkpoint's journal copy without reaching its trees. The rebuild must
/// replay what the checkpoint's tree lacks, not start after the last entry
/// its journal copy happens to hold.
#[test]
fn a_rebuild_replays_what_the_checkpoint_tree_lacks() {
    let dir = TempDir::new().expect("tempdir");
    let engine = open(&dir);
    let root = checkpoint_root(dir.path());
    for i in 0..4u32 {
        let key = format!("node:0:{i:04}");
        put(
            &engine,
            u64::from(i) + 1,
            PartitionId::Node,
            key.as_bytes(),
            b"base",
        );
    }
    engine.persist().expect("persist");
    let ckpt = create_checkpoint(&engine, &root).expect("checkpoint");
    // Committed after the Node tree was captured, before the journal was.
    put(&engine, 50, PartitionId::Node, b"node:0:late", b"late");
    std::fs::remove_dir_all(ckpt.join("oplog")).expect("drop journal copy");
    copy_tree(&dir.path().join("oplog"), &ckpt.join("oplog"));

    let from = engine.checkpoint_replay_floor(&ckpt).expect("floor");
    let since = engine
        .oplog_read_since(from)
        .expect("read")
        .expect("journal");
    let outcome = engine
        .repair_partition_from_checkpoint(&ckpt, &since, Partition::Node)
        .expect("rebuild");
    assert!(matches!(outcome, Rebuild::Rebuilt { .. }), "{outcome:?}");
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:late")
            .expect("get")
            .as_deref(),
        Some(b"late".as_slice())
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:0002")
            .expect("get")
            .as_deref(),
        Some(b"base".as_slice())
    );
}

/// A rebuilt partition keeps every version at the seqno it was committed at:
/// the checkpoint's copy is reinstalled version by version and the journal
/// replayed at each entry's commit timestamp. A change-feed cursor past the
/// last commit sees nothing new, and one just before the post-checkpoint
/// commit sees exactly its key; rewriting the rows at fresh seqnos would hand
/// every consumer the whole partition again as changed.
#[test]
fn a_rebuilt_partition_keeps_its_commit_timestamps() {
    let dir = TempDir::new().expect("tempdir");
    let engine = open(&dir);
    let root = checkpoint_root(dir.path());
    put(&engine, 10, PartitionId::Node, b"node:0:a", b"a-v1");
    put(&engine, 20, PartitionId::Node, b"node:0:a", b"a-v2");
    put(&engine, 30, PartitionId::Node, b"node:0:b", b"b");
    engine.persist().expect("persist");
    let ckpt = create_checkpoint(&engine, &root).expect("checkpoint");
    put(&engine, 40, PartitionId::Node, b"node:0:c", b"c");

    let from = engine.checkpoint_replay_floor(&ckpt).expect("floor");
    let since = engine
        .oplog_read_since(from)
        .expect("read")
        .expect("journal");
    let outcome = engine
        .repair_partition_from_checkpoint(&ckpt, &since, Partition::Node)
        .expect("rebuild");
    assert!(matches!(outcome, Rebuild::Rebuilt { .. }), "{outcome:?}");

    assert_eq!(
        engine
            .changed_keys_since(Partition::Node, 41)
            .expect("changed since the last commit"),
        Vec::<Vec<u8>>::new()
    );
    assert_eq!(
        engine
            .changed_keys_since(Partition::Node, 31)
            .expect("changed since the checkpoint"),
        vec![b"node:0:c".to_vec()]
    );
    assert_eq!(
        engine
            .changed_keys_since(Partition::Node, 11)
            .expect("changed since the first commit"),
        vec![
            b"node:0:a".to_vec(),
            b"node:0:b".to_vec(),
            b"node:0:c".to_vec()
        ]
    );
    for (key, value) in [
        (&b"node:0:a"[..], &b"a-v2"[..]),
        (b"node:0:b", b"b"),
        (b"node:0:c", b"c"),
    ] {
        assert_eq!(
            engine.get(Partition::Node, key).expect("get").as_deref(),
            Some(value)
        );
    }
}

/// A rebuilt partition serves the history it reinstalled: a snapshot inside
/// the retention window, taken before an overwrite, reads the version it read
/// before the rebuild instead of being refused at the rebuild's clear.
#[test]
fn a_rebuilt_partition_serves_its_history() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&durable_cfg(&dir), Arc::clone(&oracle))
        .expect("open_embedded");
    put(
        &engine,
        oracle.next().as_raw(),
        PartitionId::Node,
        b"node:0:a",
        b"a-v1",
    );
    let before_overwrite = oracle.next().as_raw();
    put(
        &engine,
        before_overwrite,
        PartitionId::Node,
        b"node:0:a",
        b"a-v2",
    );
    engine.persist().expect("persist");
    let ckpt = create_checkpoint(&engine, &root).expect("checkpoint");
    put(
        &engine,
        oracle.next().as_raw(),
        PartitionId::Node,
        b"node:0:b",
        b"b",
    );

    let read_at = |at: u64| -> Vec<(Vec<u8>, Vec<u8>)> {
        engine
            .prefix_scan_at(Partition::Node, b"node:0:", at)
            .expect("a snapshot inside the window")
            .map(|guard| {
                let (k, v) = guard.into_owned().expect("entry");
                (k, v.to_vec())
            })
            .collect()
    };
    let before = read_at(before_overwrite);
    assert_eq!(before, vec![(b"node:0:a".to_vec(), b"a-v1".to_vec())]);

    let from = engine.checkpoint_replay_floor(&ckpt).expect("floor");
    let since = engine
        .oplog_read_since(from)
        .expect("read")
        .expect("journal");
    let outcome = engine
        .repair_partition_from_checkpoint(&ckpt, &since, Partition::Node)
        .expect("rebuild");
    assert!(matches!(outcome, Rebuild::Rebuilt { .. }), "{outcome:?}");
    assert_eq!(read_at(before_overwrite), before);
}

/// A partition rebuild whose journal suffix misses an applied entry is
/// refused and leaves the partition as it was: binding its coverage past the
/// entry would certify data the rebuild never had.
#[test]
fn a_partition_rebuild_missing_part_of_the_journal_is_refused() {
    let dir = TempDir::new().expect("tempdir");
    let engine = open(&dir);
    let root = checkpoint_root(dir.path());
    put(&engine, 10, PartitionId::Node, b"node:0:a", b"a");
    engine.persist().expect("persist");
    let ckpt = create_checkpoint(&engine, &root).expect("checkpoint");
    put(&engine, 20, PartitionId::Node, b"node:0:b", b"b");
    put(&engine, 30, PartitionId::Node, b"node:0:c", b"c");

    let from = engine.checkpoint_replay_floor(&ckpt).expect("floor");
    let mut since = engine
        .oplog_read_since(from)
        .expect("read")
        .expect("journal");
    let lost = since.pop().expect("an entry after the checkpoint").index;
    let outcome = engine
        .repair_partition_from_checkpoint(&ckpt, &since, Partition::Node)
        .expect("rebuild");
    assert_eq!(
        outcome,
        Rebuild::Refused(RebuildRefusal::UncoveredEntry { index: lost })
    );
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:c")
            .expect("get")
            .as_deref(),
        Some(b"c".as_slice()),
        "a refused rebuild changes nothing"
    );
}

/// Run a full rebuild of Node with the disk refusing `op` after the first
/// `skip` of them, cut the power, reopen and repair. Returns whether the
/// fault stopped the rebuild; once it does not, every point inside the
/// rebuild has been cut.
///
/// The journal below the checkpoint is purged first, as the scheduler does,
/// so the checkpoint is the only copy of the base: a reopen that replayed the
/// journal into a half-rebuilt tree could not bring it back.
fn rebuild_cut_at(op: lsm_tree::fs::FaultOp, skip: u64) -> bool {
    use coordinode_storage::engine::oplog_journal::OplogJournalConfig;
    use coordinode_test_fixtures::PowerRig;

    let journal = OplogJournalConfig {
        retention_secs: 1,
        max_segment_entries: 2,
        ..OplogJournalConfig::default()
    };
    let open_rig = |rig: &PowerRig| {
        Arc::new(
            StorageEngine::open_embedded_with_journal(
                &rig.config(),
                Arc::new(TimestampOracle::new()),
                journal.clone(),
            )
            .expect("open"),
        )
    };
    let base = |i: u32| format!("node:0:{i:04}");
    let tail = |i: u32| format!("node:0:9{i:03}");

    let rig = PowerRig::new();
    let engine = open_rig(&rig);
    let root = checkpoint_root(engine.data_dir());
    for i in 0..8u32 {
        put(
            &engine,
            u64::from(i) + 1,
            PartitionId::Node,
            base(i).as_bytes(),
            b"base",
        );
    }
    engine.persist().expect("persist base");
    let ckpt = create_checkpoint(&engine, &root).expect("checkpoint");
    let cursor = engine.checkpoint_replay_floor(&ckpt).expect("floor");
    for i in 0..4u32 {
        put(
            &engine,
            100 + u64::from(i),
            PartitionId::Node,
            tail(i).as_bytes(),
            b"tail",
        );
    }
    engine.persist().expect("persist tail");
    engine
        .oplog_purge_expired(4_000_000_000, cursor)
        .expect("purge");
    let since = engine
        .oplog_read_since(cursor)
        .expect("read")
        .expect("journal");

    rig.fail_from(op, skip);
    let stopped = engine
        .repair_partition_from_checkpoint(&ckpt, &since, Partition::Node)
        .is_err();
    rig.cut(engine);

    let engine = open_rig(&rig);
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    assert!(report.is_clean(), "{op:?} after {skip}: {report:?}");
    for (key, value) in (0..8u32)
        .map(|i| (base(i), b"base"))
        .chain((0..4u32).map(|i| (tail(i), b"tail")))
    {
        assert_eq!(
            engine
                .get(Partition::Node, key.as_bytes())
                .expect("get")
                .as_deref(),
            Some(value.as_slice()),
            "{key} after a cut at {op:?} {skip}"
        );
    }
    stopped
}

/// The database open finishes a rebuild a crash cut short, before it serves
/// anything: the intent alone says the tree is incomplete.
#[test]
fn database_open_finishes_an_interrupted_rebuild() {
    use coordinode_storage::engine::oplog_journal::OplogJournalConfig;
    use coordinode_test_fixtures::PowerRig;

    let rig = PowerRig::new();
    let engine = Arc::new(
        StorageEngine::open_embedded_with_journal(
            &rig.config(),
            Arc::new(TimestampOracle::new()),
            OplogJournalConfig::default(),
        )
        .expect("open"),
    );
    let data_dir = engine.data_dir().to_path_buf();
    let root = checkpoint_root(&data_dir);
    let (base, tail) = (node_row(1), node_row(2));
    put(&engine, 1, PartitionId::Node, &base.0, &base.1);
    engine.persist().expect("persist");
    let ckpt = create_checkpoint(&engine, &root).expect("checkpoint");
    put(&engine, 2, PartitionId::Node, &tail.0, &tail.1);
    engine.persist().expect("persist");
    let since = engine.oplog_read_since(0).expect("read").expect("journal");

    // The first write of the rebuild fails: the tree is cleared, nothing
    // rebuilt reaches the disk.
    rig.fail_from(lsm_tree::fs::FaultOp::Write, 0);
    engine
        .repair_partition_from_checkpoint(&ckpt, &since, Partition::Node)
        .expect_err("the cut stops the rebuild");
    rig.cut(engine);

    let db = crate::Database::open(&data_dir).expect("open repairs");
    for (key, record) in [&base, &tail] {
        assert_eq!(
            db.engine()
                .get(Partition::Node, key)
                .expect("get")
                .as_deref(),
            Some(record.as_slice())
        );
    }
    let pending = db.engine().pending_rebuilds().expect("intents");
    assert!(
        pending.is_empty(),
        "the open left {pending:?} unrebuilt; a repair now gives {:?}",
        db.verify_and_repair()
    );
}

/// A full rebuild clears the tree on disk before the rebuilt data reaches
/// it. A power cut in between must not leave a tree the next open fills
/// from the journal alone: the base lives only in the checkpoint, and the
/// cleared tree scrubs clean, so nothing else would bring it back.
#[test]
fn a_power_cut_inside_a_full_rebuild_loses_nothing() {
    use lsm_tree::fs::FaultOp;
    for op in [FaultOp::Write, FaultOp::SyncAll, FaultOp::SyncData] {
        let mut skip = 0;
        while rebuild_cut_at(op, skip) {
            skip += 1;
        }
    }
}

/// A lossy open repair whose lost span reaches the partition's apply-coverage
/// record must take the FULL rebuild, even though the span is known. Every
/// table a journalled commit flushes starts with its coverage markers, so a
/// lost table takes some of them with it; the open then cannot tell which
/// journal entries the surviving tables still hold, and replaying on a guess
/// can apply a merge twice outside the lost span. Only clearing the partition
/// and rebuilding it from checkpoint + oplog is exact. The full rebuild
/// clears the partition's history, so the original-snapshot read below is
/// refused where a scoped repair would still serve it.
#[test]
fn lossy_open_repair_losing_the_coverage_record_rebuilds_in_full() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());

    // The MVCC snapshot covering everything written below, captured before
    // the engine closed: the scoped-vs-full discriminator at the bottom.
    let snap_before_damage = {
        let engine = open(&dir);
        // Base A at ts 1..=100, checkpointed: lives in a checkpoint-shared
        // SST that the corruption below never touches.
        for i in 0..100u32 {
            let key = format!("node:0:{i:08}");
            put(
                &engine,
                u64::from(i) + 1,
                PartitionId::Node,
                key.as_bytes(),
                b"base-A",
            );
        }
        engine.persist().expect("persist A");
        create_checkpoint(&engine, &root).expect("checkpoint");
        // Tail B after the checkpoint: this table gets corrupted, so the
        // lost coverage spans only B's key range.
        for i in 0..64u32 {
            let key = format!("node:0:5000{i:04}");
            put(
                &engine,
                1000 + u64::from(i),
                PartitionId::Node,
                key.as_bytes(),
                b"bulk-B",
            );
        }
        put(
            &engine,
            2000,
            PartitionId::Node,
            b"node:0:99999999",
            b"tail-B",
        );
        engine.persist().expect("persist B");
        engine.snapshot()
    };

    let node_dir = tree_dir(dir.path(), Partition::Node);
    let corrupted = corrupt_post_checkpoint_tables(&node_dir.join("tables"), &root);
    assert!(corrupted > 0, "test must corrupt a post-checkpoint table");
    lose_manifest(&node_dir);

    let engine = open(&dir);
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    let node = engine.tree_id(Partition::Node);
    assert!(
        report.repaired.contains(&node),
        "lossy open repair must be repaired: {report:?}"
    );
    assert!(
        !report.scoped.contains(&node),
        "a span that lost coverage markers must not be repaired range-scoped: {report:?}"
    );
    assert!(report.is_clean(), "{report:?}");

    // Current values: both halves fully restored.
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:00000042")
            .expect("get A")
            .as_deref(),
        Some(b"base-A".as_slice())
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:99999999")
            .expect("get B")
            .as_deref(),
        Some(b"tail-B".as_slice())
    );

    // The full rebuild (not the range-scoped one, asserted above) reinstalls
    // the partition's history: the pre-damage snapshot reads what it read.
    let probe: Vec<(Vec<u8>, Vec<u8>)> = engine
        .prefix_scan_at(Partition::Node, b"node:0:00000042", snap_before_damage)
        .expect("the pre-damage snapshot is served")
        .map(|guard| {
            let (k, v) = guard.into_owned().expect("entry");
            (k, v.to_vec())
        })
        .collect();
    assert_eq!(
        probe,
        vec![(b"node:0:00000042".to_vec(), b"base-A".to_vec())]
    );
}

/// The scoped-repair fallback: when a lost table's coverage is unknowable
/// (its metadata never parsed), no key bound can prove a retained row is
/// unaffected, so the partition must take the FULL rebuild, and the report
/// must not claim a scoped repair.
#[test]
fn unscopable_loss_falls_back_to_full_rebuild() {
    let dir = TempDir::new().expect("tempdir");
    let root = checkpoint_root(dir.path());

    {
        let engine = open(&dir);
        for i in 0..50u32 {
            let key = format!("node:0:{i:08}");
            put(
                &engine,
                u64::from(i) + 1,
                PartitionId::Node,
                key.as_bytes(),
                b"base-A",
            );
        }
        engine.persist().expect("persist A");
        create_checkpoint(&engine, &root).expect("checkpoint");
        put(
            &engine,
            2000,
            PartitionId::Node,
            b"node:0:99999999",
            b"tail-B",
        );
        engine.persist().expect("persist B");
    }

    // Obliterate every post-checkpoint table wholesale: no readable
    // metadata, no coverage, an unknowable loss.
    let node_dir = tree_dir(dir.path(), Partition::Node);
    let tables_dir = node_dir.join("tables");
    let ckpt = latest_checkpoint(&root)
        .expect("list")
        .expect("checkpoint exists");
    let mut obliterated = 0usize;
    {
        let ckpt_tables = checkpoint_table_names(&tables_dir, &ckpt);
        let mut stack = vec![tables_dir.clone()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else {
                continue;
            };
            for entry in rd.flatten() {
                let p = entry.path();
                let meta = entry.metadata().expect("metadata");
                if meta.is_dir() {
                    stack.push(p);
                    continue;
                }
                // An empty file holds nothing to destroy.
                if meta.len() == 0 || in_checkpoint(&p, &ckpt_tables) {
                    continue;
                }
                let len = meta.len() as usize;
                std::fs::write(&p, vec![0xFFu8; len]).expect("obliterate table");
                obliterated += 1;
            }
        }
    }
    assert!(
        obliterated > 0,
        "test must obliterate a post-checkpoint table"
    );
    lose_manifest(&node_dir);

    let engine = open(&dir);
    let report = verify_and_repair(&engine, &root).expect("verify_and_repair");
    let node = engine.tree_id(Partition::Node);
    assert!(
        report.repaired.contains(&node),
        "unscopable loss must still be repaired: {report:?}"
    );
    assert!(
        !report.scoped.contains(&node),
        "an unknowable loss must not claim a scoped repair: {report:?}"
    );
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:00000042")
            .expect("get A")
            .as_deref(),
        Some(b"base-A".as_slice())
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:0:99999999")
            .expect("get B")
            .as_deref(),
        Some(b"tail-B".as_slice())
    );
}
