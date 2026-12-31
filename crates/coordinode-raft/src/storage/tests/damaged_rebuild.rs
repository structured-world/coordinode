//! A partition repaired from this member's checkpoint and its Raft log is
//! read back before the repair ends: damage in what was written leaves the
//! rebuild owed, and the next start gives the exact contents.

use std::collections::BTreeSet;
use std::io::{Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use lsm_tree::{AbstractTree as _, TableId};

use super::*;

/// Flip a byte of the middle data block of each of `tables`, in place: the
/// tree under rebuild has them open. Returns which. Their directory, `dir`,
/// also has files made ahead for later tables, and replaced ones, which go at
/// any moment; those of a version the caller holds do not.
fn damage_the_tables<'t>(
    tables: impl Iterator<Item = &'t lsm_tree::Table>,
    dir: &Path,
) -> BTreeSet<TableId> {
    let mut damaged = BTreeSet::new();
    for table in tables {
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
        damaged.insert(table.id());
    }
    damaged
}

/// The tables Counter consists of now.
fn counter_tables(engine: &StorageEngine) -> BTreeSet<TableId> {
    let tree = engine.tree(Partition::Counter).expect("the tree");
    let version = tree.current_version();
    version.iter_tables().map(lsm_tree::Table::id).collect()
}

/// Repair Counter of `engine` from the checkpoint at `ckpt` and `oplog`.
async fn repair_counter(
    engine: &Arc<StorageEngine>,
    oplog: RaftLogHandle,
    ckpt: &Path,
) -> Result<(), std::io::Error> {
    let engine = Arc::clone(engine);
    let ckpt = ckpt.to_path_buf();
    tokio::task::spawn_blocking(move || {
        rebuild_partition_from_checkpoint(&engine, &oplog, &ckpt, Partition::Counter)
    })
    .await
    .expect("rebuild task")
}

/// Open the store at `dir` with no compaction of its own. The repair leaves
/// the checkpoint's table and the replayed tail's in level 0, two runs a
/// compaction merges at once: it could read them before they are damaged and
/// install its whole output before they are read back.
fn open_uncompacted(dir: &Path) -> Arc<StorageEngine> {
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.compaction_workers = 0;
    Arc::new(StorageEngine::open(&config).expect("open"))
}

/// A member that applied four entries, the first of them in its checkpoint.
struct Member {
    dir: tempfile::TempDir,
    _ckpt_root: tempfile::TempDir,
    ckpt: PathBuf,
}

impl Member {
    async fn new() -> Self {
        use openraft::entry::RaftEntry;
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt_root = tempfile::tempdir().expect("tempdir");
        let ckpt = ckpt_root.path().join("c");
        let node = MemberNode::new("http://node-1".into(), None);
        let membership = openraft::Membership::new(
            vec![BTreeSet::from([1])],
            std::collections::BTreeMap::from([(1, node)]),
        )
        .expect("a uniform configuration");
        let engine = open_uncompacted(dir.path());
        let mut log = LogStore::open(Arc::clone(&engine)).expect("log");
        let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
        let first = vec![
            Entry::new_membership(log_id(1, 0), membership),
            two_tree_merge_entry(1, 1000),
        ];
        append_durable(&mut log, first.clone()).await;
        apply_entries(&mut sm, first).await;
        checkpoint_off_runtime(&engine, &ckpt).await;
        // The tail only the log can give the rebuilt tree.
        let tail: Vec<Entry> = (2..=4).map(|i| two_tree_merge_entry(i, 1000 * i)).collect();
        append_durable(&mut log, tail.clone()).await;
        apply_entries(&mut sm, tail).await;
        Self {
            dir,
            _ckpt_root: ckpt_root,
            ckpt,
        }
    }

    /// Start the member again.
    fn open(&self) -> (Arc<StorageEngine>, LogStore, CoordinodeStateMachine) {
        let engine = open_uncompacted(self.dir.path());
        let log = LogStore::open(Arc::clone(&engine)).expect("log");
        let sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
        (engine, log, sm)
    }

    /// The directory of Counter's tree.
    fn tree_dir(&self, engine: &StorageEngine) -> PathBuf {
        let id = engine.tree_id(Partition::Counter);
        self.dir.path().join(id.dir())
    }
}

/// Bug prevented: the repair dropped its intent and served the partition
/// before anything read what it had written, so damage in the replayed tail
/// was found by a later reader, with nothing owed any more.
#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_repair_from_a_checkpoint_stays_owed() {
    let member = Member::new().await;
    {
        let (engine, log, _sm) = member.open();
        let tree_dir = member.tree_dir(&engine);
        let (tell, told) = std::sync::mpsc::channel();
        let rebuilt = Arc::clone(&engine);
        engine.set_rebuilt_hook(Some(Box::new(move || {
            let tree = rebuilt.tree(Partition::Counter).expect("the tree");
            let version = tree.current_version();
            let damaged = damage_the_tables(version.iter_tables(), &tree_dir);
            tell.send(damaged).expect("the test waits for it");
        })));
        let outcome = repair_counter(&engine, log.oplog_handle(), &member.ckpt).await;
        // It holds the engine, which the restart below is to close.
        engine.set_rebuilt_hook(None);
        let damaged: Vec<_> = told.try_iter().collect();
        let checked = counter_tables(&engine);
        assert!(!checked.is_empty(), "the result has a table");
        assert_eq!(damaged, [checked], "damaged once, and what was read back");
        let refused = outcome.expect_err("a damaged result ends no repair");
        let name = format!("the {} tree", engine.tree_id(Partition::Counter));
        assert!(refused.to_string().contains(&name), "{refused}");
        assert_eq!(
            engine.pending_rebuilds().expect("intents"),
            [engine.tree_id(Partition::Counter)],
            "the rebuild is owed"
        );
        assert!(member.ckpt.exists(), "what it is made from stays");
    }

    let (engine, log, _sm) = member.open();
    assert_eq!(
        engine.pending_rebuilds().expect("intents"),
        [engine.tree_id(Partition::Counter)],
        "owed after the restart"
    );
    repair_counter(&engine, log.oplog_handle(), &member.ckpt)
        .await
        .expect("the source is whole");
    assert_eq!(counted(&engine), 4, "every entry once");
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
}

/// The other direction: a compaction read the repaired tables whole and
/// installed its output, and only then do they rot. The tree has none of them
/// any more, so the repair ends, and what it serves is exact after a restart.
#[tokio::test(flavor = "multi_thread")]
async fn damage_in_tables_a_compaction_replaced_is_none_of_the_result() {
    let member = Member::new().await;
    {
        let (engine, log, _sm) = member.open();
        let tree_dir = member.tree_dir(&engine);
        let (tell, told) = std::sync::mpsc::channel();
        let rebuilt = Arc::clone(&engine);
        engine.set_rebuilt_hook(Some(Box::new(move || {
            let tree = rebuilt.tree(Partition::Counter).expect("the tree");
            let replaced = tree.current_version();
            tree.major_compact(u64::MAX, rebuilt.gc_watermark())
                .expect("compact");
            let damaged = damage_the_tables(replaced.iter_tables(), &tree_dir);
            tell.send(damaged).expect("the test waits for it");
        })));
        repair_counter(&engine, log.oplog_handle(), &member.ckpt)
            .await
            .expect("the tree is whole");
        engine.set_rebuilt_hook(None);
        let damaged = told.try_recv().expect("the hook ran");
        assert_eq!(damaged.len(), 2, "the checkpoint's table and the tail's");
        let served = counter_tables(&engine);
        assert!(!served.is_empty(), "the result has a table");
        assert!(served.is_disjoint(&damaged), "{served:?} {damaged:?}");
        assert_eq!(counted(&engine), 4, "every entry once");
        assert!(engine.pending_rebuilds().expect("intents").is_empty());
    }

    let (engine, _log, _sm) = member.open();
    assert_eq!(counted(&engine), 4, "after the restart");
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
}

/// The other direction: a partition taken whole from a peer is no repair of
/// damage, and its install reads nothing back.
#[tokio::test(flavor = "multi_thread")]
async fn a_copy_from_a_peer_is_not_read_back() {
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    apply_entries(&mut sm, vec![two_tree_merge_entry(1, 1000)]).await;
    let read_back = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&read_back);
    engine.set_rebuilt_hook(Some(Box::new(move || {
        count.fetch_add(1, Ordering::Relaxed);
    })));
    install_counter_through(&engine, 6).await.expect("install");
    assert_eq!(counted(&engine), 6);
    assert_eq!(read_back.load(Ordering::Relaxed), 0);
}
