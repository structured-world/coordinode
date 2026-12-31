//! A partition repaired from this member's checkpoint and its Raft log is
//! read back before the repair ends: damage in what was written leaves the
//! rebuild owed, and the next start gives the exact contents.

use std::io::{Seek as _, SeekFrom, Write as _};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

/// Flip a byte of the middle data block of every table `tree` consists of, in
/// place: the tree under rebuild has them open. Returns how many. Its
/// directory, `dir`, also has files made ahead for later tables, and replaced
/// ones, which go at any moment; those of a version held do not.
fn damage_the_tables(tree: &lsm_tree::AnyTree, dir: &std::path::Path) -> usize {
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

/// Repair Counter of `engine` from the checkpoint at `ckpt` and `oplog`.
async fn repair_counter(
    engine: &Arc<StorageEngine>,
    oplog: RaftLogHandle,
    ckpt: &std::path::Path,
) -> Result<(), std::io::Error> {
    let engine = Arc::clone(engine);
    let ckpt = ckpt.to_path_buf();
    tokio::task::spawn_blocking(move || {
        rebuild_partition_from_checkpoint(&engine, &oplog, &ckpt, Partition::Counter)
    })
    .await
    .expect("rebuild task")
}

/// Bug prevented: the repair dropped its intent and served the partition
/// before anything read what it had written, so damage in the replayed tail
/// was found by a later reader, with nothing owed any more.
#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_repair_from_a_checkpoint_stays_owed() {
    use openraft::entry::RaftEntry;
    let dir = tempfile::tempdir().expect("tempdir");
    let ckpt_root = tempfile::tempdir().expect("tempdir");
    let ckpt = ckpt_root.path().join("c");
    let membership = openraft::Membership::new(
        vec![std::collections::BTreeSet::from([1])],
        std::collections::BTreeMap::from([(1, MemberNode::new("http://node-1".into(), None))]),
    )
    .expect("a uniform configuration");
    {
        let engine = open_dir(dir.path());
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

        let tree_dir = dir.path().join(engine.tree_id(Partition::Counter).dir());
        let damaged = Arc::new(AtomicUsize::new(0));
        let (count, rebuilt) = (Arc::clone(&damaged), Arc::clone(&engine));
        engine.set_rebuilt_hook(Some(Box::new(move || {
            let tree = rebuilt.tree(Partition::Counter).expect("the tree");
            assert!(
                damage_the_tables(tree, &tree_dir) > 0,
                "the result has a table"
            );
            count.fetch_add(1, Ordering::Relaxed);
        })));
        let refused = repair_counter(&engine, log.oplog_handle(), &ckpt)
            .await
            .expect_err("a damaged result ends no repair");
        // It holds the engine, which the restart below is to close.
        engine.set_rebuilt_hook(None);
        assert_eq!(damaged.load(Ordering::Relaxed), 1, "{refused}");
        let name = format!("the {} tree", engine.tree_id(Partition::Counter));
        assert!(refused.to_string().contains(&name), "{refused}");
        assert_eq!(
            engine.pending_rebuilds().expect("intents"),
            [engine.tree_id(Partition::Counter)],
            "the rebuild is owed"
        );
        assert!(ckpt.exists(), "what it is made from stays");
    }

    let engine = open_dir(dir.path());
    let log = LogStore::open(Arc::clone(&engine)).expect("log");
    let _sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    assert_eq!(
        engine.pending_rebuilds().expect("intents"),
        [engine.tree_id(Partition::Counter)],
        "owed after the restart"
    );
    repair_counter(&engine, log.oplog_handle(), &ckpt)
        .await
        .expect("the source is whole");
    assert_eq!(counted(&engine), 4, "every entry once");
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
