use std::io::Read;

use super::*;
use crate::limited_store::{
    give_room_back, limited_config, limited_engine, log_steps, take_all_room,
};
use coordinode_core::txn::proposal::PartitionId;
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::footprint::{Admission, Admit, FileCharge, Footprint};
use coordinode_storage::engine::scope::{Scope, TreeId};

/// A unit of the store's namespace: its marker, then the operations listed.
macro_rules! unit {
    ($($mutation:expr),* $(,)?) => {
        coordinode_storage::engine::scope::store_unit([$($mutation),*])
    };
}

/// The directory of the consensus log's tree under the endpoint `dir`.
fn raft_tree(dir: &std::path::Path) -> std::path::PathBuf {
    dir.join(coordinode_storage::engine::scope::store_tree(Partition::Raft).dir())
}

fn test_engine() -> (tempfile::TempDir, Arc<StorageEngine>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    (dir, engine)
}

fn log_id(term: u64, index: u64) -> openraft::type_config::alias::LogIdOf<TypeConfig> {
    openraft::LogId::new(CommittedLeaderId { term, node_id: 0 }, index)
}

/// A snapshot carrying metadata only.
fn empty_snapshot() -> SnapshotData {
    SnapshotData::Empty
}

/// The snapshot `sm` would send a follower now: its store pinned at its
/// applies.
async fn pinned(sm: &mut CoordinodeStateMachine) -> Snapshot {
    sm.get_current_snapshot()
        .await
        .expect("pin the store")
        .expect("a snapshot once something applied")
}

/// Put what `sm` applied on disk, as a compaction of the log does.
async fn persisted(sm: &mut CoordinodeStateMachine) -> Persisted {
    sm.applied_state_to_save().await.persist().await
}

/// Compact the log against `sm`: persist what it applied and have a builder
/// tell openraft.
async fn built(sm: &mut CoordinodeStateMachine) -> Snapshot {
    match persisted(sm).await {
        Persisted::Ended(save) => sm.saved_state().put(save),
        Persisted::NoRoom => unreachable!("the store has room"),
    }
    let mut builder = sm.get_snapshot_builder().await;
    builder.build_snapshot().await.expect("build")
}

/// The metadata and the bytes of a pinned snapshot, as the network sends them.
fn sent(snapshot: Snapshot) -> (SnapshotMeta, Vec<u8>) {
    let mut transfer = match snapshot.snapshot {
        SnapshotData::Pinned { transfer, .. } => Some(transfer),
        _ => None,
    }
    .expect("a snapshot to send is the pinned store");
    let mut bytes = Vec::new();
    transfer.read_to_end(&mut bytes).expect("stream the store");
    assert_eq!(bytes.len() as u64, transfer.len());
    (snapshot.meta, bytes)
}

/// `bytes` received by `engine`'s member, where the network receives them.
fn received(engine: &StorageEngine, bytes: &[u8]) -> SnapshotData {
    let dir = crate::snapshot::receive_target(&crate::snapshot::snapshot_dir(engine));
    SnapshotData::Received(
        coordinode_storage::engine::store_transfer::receive_store(&mut &bytes[..], &dir, || false)
            .expect("receive the snapshot"),
    )
}

/// The directories of the stores `engine`'s member holds received.
fn received_dirs(engine: &StorageEngine) -> Vec<std::path::PathBuf> {
    std::fs::read_dir(crate::snapshot::snapshot_dir(engine))
        .expect("the snapshot directory")
        .map(|entry| entry.expect("entry").path())
        .filter(|path| path.extension().is_some_and(|kind| kind == "recv"))
        .collect()
}

// -- AppendNotifier --

/// A wait dropped before its proposal reached the log (Raft refused it, or
/// the caller gave up) leaves nothing registered, however far it waited for
/// the entry to go. One answered and never read leaves nothing either.
/// Bug prevented: each such wait stayed registered for good, and one for a
/// write alone made every later append look its proposals up.
#[test]
fn a_dropped_append_wait_leaves_nothing_registered() {
    use coordinode_core::txn::proposal::ProposalId;

    let notifier = AppendNotifier::default();
    let id = ProposalId::from_raw(1);
    for (reach, registered) in [(LogReach::Durable, (1, 0)), (LogReach::Written, (1, 1))] {
        let refused = notifier.subscribe(id, reach);
        assert_eq!(notifier.registered(), registered, "{reach:?}: waiting");
        drop(refused);
        assert_eq!(notifier.registered(), (0, 0), "{reach:?}: given up");

        let unread = notifier.subscribe(id, reach);
        notifier.notify_written(&[(id, 7)]);
        notifier.notify(id, 7);
        assert_eq!(notifier.registered(), (0, 0), "{reach:?}: answered");
        drop(unread);
        assert_eq!(notifier.registered(), (0, 0), "{reach:?}: never read");
    }
}

/// A wait that took the place of another for the same proposal outlives it:
/// dropping the one before neither removes it nor miscounts it, and it is
/// answered.
#[tokio::test]
async fn a_dropped_append_wait_leaves_the_one_that_replaced_it() {
    use coordinode_core::txn::proposal::ProposalId;

    let notifier = AppendNotifier::default();
    let id = ProposalId::from_raw(1);
    for reach in [LogReach::Durable, LogReach::Written] {
        let before = notifier.subscribe(id, LogReach::Written);
        let kept = notifier.subscribe(id, reach);
        let live = (1, usize::from(reach == LogReach::Written));
        assert_eq!(
            notifier.registered(),
            live,
            "{reach:?}: one takes the place"
        );
        drop(before);
        assert_eq!(notifier.registered(), live, "{reach:?}: the live one stays");
        notifier.notify_written(&[(id, 7)]);
        notifier.notify(id, 7);
        assert_eq!(kept.await.expect("answered"), 7, "{reach:?}");
        assert_eq!(notifier.registered(), (0, 0));
    }
}

// -- LogStore --

mod damaged_rebuild;
mod installed_tables;
mod pending_apply;
mod segment_reads;
mod unfolded_trees;

#[tokio::test]
async fn log_store_save_and_read_vote() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(engine).unwrap();

    // No vote initially
    assert!(store.read_vote().await.unwrap().is_none());

    // Save a vote: term=1, node_id=42
    let vote = Vote::new(1, 42);
    store.save_vote(&vote).await.unwrap();

    // Read it back
    let loaded = store.read_vote().await.unwrap().unwrap();
    assert_eq!(loaded, vote);
}

/// Only a write under a user-data prefix counts as the user's data in the
/// log: a node whose log carries its own bookkeeping, removals and metadata
/// commands still joins, while one that acknowledged a write does not, even
/// if that write reached no tree before a crash.
#[tokio::test]
async fn only_user_writes_in_the_log_count_as_data() {
    use openraft::entry::RaftEntry;

    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(engine).unwrap();

    let bookkeeping = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(1),
        mutations: unit![
            Mutation::Command(
                coordinode_core::txn::proposal::MetadataCommand::RegisterFields {
                    names: vec!["name".to_string()],
                },
            ),
            Mutation::Put {
                partition: PartitionId::Schema,
                key: b"meta:routing".to_vec(),
                value: b"x".to_vec(),
            },
            Mutation::Delete {
                partition: PartitionId::Node,
                key: b"node:1:9".to_vec(),
            },
        ],
        commit_ts: Timestamp::from_raw(1001),
        start_ts: Timestamp::from_raw(1000),
        bypass_rate_limiter: false,
    };
    store
        .append(
            vec![Entry::new_normal(
                log_id(1, 1),
                Request::single(bookkeeping),
            )],
            IOFlushed::noop(),
        )
        .await
        .unwrap();
    assert!(!store.writes_user_data_from(0).unwrap());

    store
        .append(vec![make_entry(2, 1, "mine")], IOFlushed::noop())
        .await
        .unwrap();
    assert!(store.writes_user_data_from(0).unwrap());
    assert!(store.writes_user_data_from(2).unwrap());
    // Past the write: replay starts after it, so the trees answer for it.
    assert!(!store.writes_user_data_from(3).unwrap());
}

/// The Raft log takes its segment rotation from the engine's configuration:
/// it used fixed constants, so an operator's oplog settings reached the
/// embedded journal and not the log of a replicated node.
#[tokio::test]
async fn the_raft_log_rotates_by_the_engine_configuration() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.oplog_segment_max_entries = 3;
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    let mut store = LogStore::open(engine).expect("log store");

    let entries: Vec<Entry> = (1..=10).map(|i| make_entry(i, 1, "row")).collect();
    store
        .append(entries, IOFlushed::noop())
        .await
        .expect("append");
    // The writer thread puts the entries in the segments.
    store.sync.wait_idle();

    let sealed = store.oplog.lock().expect("lock").sealed_segment_count();
    assert_eq!(sealed, 3, "10 entries at 3 per segment seal three segments");
    let read = store.try_get_log_entries(1..=10).await.expect("read");
    assert_eq!(read.len(), 10);
}

/// An append does no file I/O: with the segments held by another thread (a
/// write of the segment waits out a full sync of the same file, as macOS
/// holds it), it returns at once and the entry reads back. The Raft core
/// appends; when it wrote the segment itself it waited out every sync of
/// the log and handed over one batch per sync.
#[tokio::test(flavor = "multi_thread")]
async fn an_append_returns_while_the_segments_are_held() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(engine).unwrap();
    let oplog = Arc::clone(&store.oplog);
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        let _held = oplog.lock().expect("lock");
        held_tx.send(()).expect("held");
        release_rx.recv().ok();
    });
    held_rx.recv().expect("the segments are held");

    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        store.append(vec![make_entry(1, 1, "a")], IOFlushed::noop()),
    )
    .await
    .expect("the append waited on the segments")
    .expect("append");
    let read = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        store.try_get_log_entries(1..=1),
    )
    .await
    .expect("the read waited on the segments")
    .expect("read");
    assert_eq!(read.len(), 1, "the entry reads back before it is written");

    release_tx.send(()).expect("release");
    holder.join().expect("holder");
}

#[tokio::test]
async fn log_store_append_and_read_entries() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(engine).unwrap();

    // Create entries
    let entries = vec![
        make_entry(1, 1, "first"),
        make_entry(2, 1, "second"),
        make_entry(3, 1, "third"),
    ];

    store.append(entries, IOFlushed::noop()).await.unwrap();

    // Read back
    let loaded = store.try_get_log_entries(1..=3).await.unwrap();
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded[0].log_id.index, 1);
    assert_eq!(loaded[2].log_id.index, 3);
}

#[tokio::test]
async fn log_store_get_log_state() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(engine).unwrap();

    // Empty state
    let state = store.get_log_state().await.unwrap();
    assert!(state.last_log_id.is_none());

    // Add entries
    let entries = vec![make_entry(1, 1, "a"), make_entry(2, 1, "b")];
    store.append(entries, IOFlushed::noop()).await.unwrap();

    let state = store.get_log_state().await.unwrap();
    assert_eq!(state.last_log_id.unwrap().index, 2);
}

#[tokio::test]
async fn log_store_truncate_after() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(engine).unwrap();

    let entries = vec![
        make_entry(1, 1, "a"),
        make_entry(2, 1, "b"),
        make_entry(3, 1, "c"),
    ];
    store.append(entries, IOFlushed::noop()).await.unwrap();

    // Truncate after index 1 (keep 1, delete 2 and 3)
    store.truncate_after(Some(log_id(1, 1))).await.unwrap();

    let remaining = store.try_get_log_entries(0..=10).await.unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].log_id.index, 1);
}

/// Truncating the log after an index leaves the segments holding the kept
/// entries in place: the kept prefix is durable at every step, so a crash in
/// the middle of a truncation cannot take entries openraft relies on. Only
/// the segments wholly above the cut go, and the one the cut falls in is cut
/// short; the log reopens with the prefix and takes new entries after it.
#[cfg(unix)]
#[tokio::test]
async fn a_truncation_never_removes_the_kept_prefix() {
    use std::os::unix::fs::MetadataExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.oplog_segment_max_entries = 3;
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    let mut store = LogStore::open(Arc::clone(&engine)).expect("log store");
    let entries: Vec<Entry> = (1..=10).map(|i| make_entry(i, 1, "row")).collect();
    store
        .append(entries, IOFlushed::noop())
        .await
        .expect("append");
    // The writer thread puts the entries in the segments.
    store.sync.wait_idle();

    let first_segment = {
        let oplog = store.oplog.lock().expect("lock");
        oplog.sealed_segment_paths()[0].to_path_buf()
    };
    let inode = std::fs::metadata(&first_segment).expect("stat").ino();

    store
        .truncate_after(Some(log_id(1, 5)))
        .await
        .expect("truncate");
    assert_eq!(
        std::fs::metadata(&first_segment)
            .expect("the kept segment is still there")
            .ino(),
        inode,
        "the segment of the kept prefix was removed and written again"
    );
    let kept = store.try_get_log_entries(0..=20).await.expect("read");
    assert_eq!(
        kept.iter().map(|e| e.log_id.index).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );
    drop(store);

    let mut store = LogStore::open(engine).expect("reopen");
    let kept = store.try_get_log_entries(0..=20).await.expect("read");
    assert_eq!(kept.len(), 5);
    store
        .append(vec![make_entry(6, 2, "after")], IOFlushed::noop())
        .await
        .expect("append after the cut");
    let all = store.try_get_log_entries(0..=20).await.expect("read");
    assert_eq!(
        all.last()
            .map(|e| (e.log_id.index, e.log_id.leader_id.term)),
        Some((6, 2))
    );
}

/// A change stream reports each entry's commit timestamp and the term of the
/// leader that wrote it; both come from the oplog record, so a record that
/// left them at zero sent every CDC event with `ts = 0, term = 0`.
#[tokio::test]
async fn oplog_record_carries_commit_ts_and_term() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(engine).unwrap();
    store
        .append(vec![make_entry(5, 3, "a")], IOFlushed::noop())
        .await
        .unwrap();
    store.sync.wait_idle();

    let records = store.oplog.lock().unwrap().read_range(5, 6).unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].ts, 1005, "the proposal's commit timestamp");
    assert_eq!(records[0].term, 3, "the term of the entry's leader");
}

/// A log record holds each proposal once, as its unit frame after a small
/// envelope, and reads back as the entry that was appended. The record
/// carried the proposals twice before: inside the envelope and again as
/// operations for change streams.
#[tokio::test]
async fn a_log_record_holds_each_proposal_once_as_its_frame() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(engine).unwrap();
    let proposals = vec![
        node_put(1, 1000, &[7u8; 256]),
        node_put(2, 1001, &[9u8; 256]),
    ];
    let entry = Entry::new_normal(log_id(1, 4), Request::batch(proposals.clone()));
    store
        .append(vec![entry.clone()], IOFlushed::noop())
        .await
        .unwrap();
    store.sync.wait_idle();

    let record = store
        .oplog
        .lock()
        .unwrap()
        .read_range(4, 5)
        .unwrap()
        .pop()
        .expect("the record");
    let expected: Vec<OplogOp> = proposals
        .iter()
        .map(|p| OplogOp::Unit {
            frame: encode_proposal(p).unwrap(),
        })
        .collect();
    assert!(
        matches!(record.ops.first(), Some(OplogOp::RaftEntry { data }) if data.len() < 64),
        "a small envelope comes first: {:?}",
        record.ops.first()
    );
    assert_eq!(
        record.ops[1..],
        expected[..],
        "each proposal follows once, as its frame"
    );

    let read = store.try_get_log_entries(4..=4).await.unwrap();
    assert_eq!(read, vec![entry]);
}

/// A record written before proposals were stored as unit frames, with the
/// proposals in its envelope and their operations after it, still reads as
/// the entry it recorded: retained log tails outlive the upgrade.
#[tokio::test]
async fn a_log_record_from_before_unit_frames_still_reads() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(engine).unwrap();
    let entry = Entry::new_normal(log_id(1, 1), Request::single(node_put(1, 1000, b"v")));
    let old = OplogEntry {
        ts: 1000,
        term: 1,
        index: 1,
        shard: 0,
        ops: vec![
            OplogOp::RaftEntry {
                data: rmp_serde::to_vec(&entry).unwrap(),
            },
            OplogOp::Insert {
                partition: 0,
                key: b"node:1:1".to_vec(),
                value: b"v".to_vec(),
            },
        ],
        is_migration: false,
        pre_images: None,
    };
    store.oplog.lock().unwrap().append(&old).unwrap();

    let read = store.try_get_log_entries(1..=1).await.unwrap();
    assert_eq!(read, vec![entry]);
}

#[tokio::test]
async fn log_store_purge() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();

    let entries = vec![
        make_entry(1, 1, "a"),
        make_entry(2, 1, "b"),
        make_entry(3, 1, "c"),
    ];
    append_durable(&mut store, entries).await;
    // Every tree durably holds entries 0..=2.
    engine.reset_raft_coverage(3, &[]).unwrap();

    // Purge up to index 2 (delete 1 and 2, keep 3)
    store.purge(log_id(1, 2)).await.unwrap();

    let remaining = store.try_get_log_entries(0..=10).await.unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].log_id.index, 3);
}

#[tokio::test]
async fn log_store_purge_stops_at_what_every_tree_holds() {
    // openraft may ask to forget an entry a tree has not flushed yet; the
    // entry is then its only copy, so the purge stops below it and records
    // the entry it actually stopped at.
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
    let entries = vec![
        make_entry(1, 1, "a"),
        make_entry(2, 1, "b"),
        make_entry(3, 1, "c"),
    ];
    // openraft purges only applied entries, which are on disk by then.
    append_durable(&mut store, entries).await;
    engine.reset_raft_coverage(2, &[]).unwrap();

    store.purge(log_id(1, 3)).await.unwrap();

    let remaining = store.try_get_log_entries(0..=10).await.unwrap();
    assert_eq!(
        remaining.iter().map(|e| e.log_id.index).collect::<Vec<_>>(),
        vec![2, 3],
        "entries at or above the durable floor stay"
    );
    assert_eq!(store.purge.purged().unwrap(), Some(log_id(1, 1)));
    let state = store.get_log_state().await.unwrap();
    assert_eq!(
        state.last_purged_log_id,
        Some(log_id(1, 3)),
        "openraft gave up what it asked for"
    );
}

#[tokio::test]
async fn log_store_purge_keeps_what_the_latest_checkpoint_lacks() {
    // A partition rebuild from the latest checkpoint replays the log from the
    // oldest entry the checkpoint's trees lack; purging past it would leave
    // the rebuild nothing to replay, even though every live tree holds it.
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
    let entries = vec![
        make_entry(1, 1, "a"),
        make_entry(2, 1, "b"),
        make_entry(3, 1, "c"),
    ];
    append_durable(&mut store, entries).await;
    engine.reset_raft_coverage(4, &[]).unwrap();
    engine.set_raft_log_keep_from(2);

    store.purge(log_id(1, 3)).await.unwrap();

    let remaining = store.try_get_log_entries(0..=10).await.unwrap();
    assert_eq!(
        remaining.iter().map(|e| e.log_id.index).collect::<Vec<_>>(),
        vec![2, 3]
    );
}

#[tokio::test]
async fn a_purge_below_what_is_already_purged_is_a_no_op() {
    // A later checkpoint can lower the floor below what an earlier purge
    // already removed. The purge must then remove nothing and succeed: an
    // error from purge stops consensus on a node that has lost nothing.
    // One entry per segment, so a purge really deletes the entries.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.oplog_segment_max_entries = 1;
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
    let entries = vec![
        make_entry(1, 1, "a"),
        make_entry(2, 1, "b"),
        make_entry(3, 1, "c"),
        make_entry(4, 1, "d"),
        make_entry(5, 1, "e"),
    ];
    append_durable(&mut store, entries).await;
    engine.reset_raft_coverage(6, &[]).unwrap();
    store.purge(log_id(1, 3)).await.unwrap();

    engine.set_raft_log_keep_from(2);
    store
        .purge(log_id(1, 5))
        .await
        .expect("a floor below the purged entries removes nothing");

    let remaining = store.try_get_log_entries(0..=10).await.unwrap();
    assert_eq!(
        remaining.iter().map(|e| e.log_id.index).collect::<Vec<_>>(),
        vec![4, 5],
        "nothing past the floor goes, nothing purged comes back"
    );
    assert_eq!(store.purge.purged().unwrap(), Some(log_id(1, 3)));
}

/// Segments a recorded purge left behind, as a crash right after the record
/// does, go when the purge is finished, though it records nothing new. What
/// a checkpoint needs of them by then stays.
#[tokio::test]
async fn segments_left_behind_a_recorded_purge_go_when_it_is_finished() {
    let (_dir, engine) = limited_engine(1);
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
    let entries = (1..=5).map(|i| make_entry(i, 1, "a")).collect();
    append_durable(&mut store, entries).await;
    engine.reset_raft_coverage(6, &[]).unwrap();
    let reopened = LogPurge::new(
        Arc::clone(&store.oplog),
        Some(log_id(1, 3)),
        store.incarnation,
    );
    let held = |store: &LogStore| -> Vec<u64> {
        let entries = store.read_segments(0, 10).unwrap();
        entries.iter().map(|e| e.log_id.index).collect()
    };

    engine.set_raft_log_keep_from(2);
    reopened.finish(&engine).unwrap();
    assert_eq!(held(&store), [2, 3, 4, 5], "the checkpoint needs entry 2");
    assert_eq!(reopened.purged().unwrap(), Some(log_id(1, 3)));

    engine.set_raft_log_keep_from(u64::MAX);
    reopened.finish(&engine).unwrap();
    assert_eq!(held(&store), [4, 5]);
    assert_eq!(reopened.purged().unwrap(), Some(log_id(1, 3)));
}

/// A purge a full store has no room for removes nothing and succeeds: an
/// error would stop consensus on a member that has lost nothing. openraft
/// does not ask for it again, so the store finishes it once room comes back,
/// and no further than what was given up.
#[tokio::test]
async fn a_purge_without_room_is_put_off() {
    let (dir, engine) = limited_engine(10_000);
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
    let entries = (1..=3).map(|i| make_entry(i, 1, "a")).collect();
    append_durable(&mut store, entries).await;
    engine.reset_raft_coverage(4, &[]).unwrap();
    // The floor is durable only once this is flushed too.
    engine.put(Partition::Node, b"node:1:9", b"v").unwrap();
    let scratch = dir.path().join("scratch");
    let taken = take_all_room(&engine, &scratch);

    store.purge(log_id(1, 2)).await.expect("put off, not fatal");
    assert_eq!(store.purge.purged().unwrap(), None, "nothing is recorded");
    assert_eq!(
        store.try_get_log_entries(0..=10).await.unwrap().len(),
        3,
        "every entry stays"
    );

    give_room_back(&engine, &scratch, taken);
    let handle = store.oplog_handle();
    handle.purge().finish(&engine).expect("finish");
    assert_eq!(store.purge.purged().unwrap(), Some(log_id(1, 2)));
}

/// A purge past the end of the log, as after an installed snapshot, is the
/// only record of where the log goes on: without room for it the purge fails.
/// Put off, it would leave a gap the next open could not tell from a loss.
/// The failure stops the member; opened again with room, openraft closes the
/// gap itself, and the log goes on past it, through one more open.
#[tokio::test]
async fn a_purge_past_the_log_end_is_not_put_off() {
    let dir = tempfile::tempdir().unwrap();
    let open = || {
        let engine = StorageEngine::open(&limited_config(dir.path())).expect("open");
        Arc::new(engine)
    };
    let ends = async |store: &mut LogStore| {
        let state = store.get_log_state().await.unwrap();
        (state.last_purged_log_id, state.last_log_id)
    };
    let held = async |store: &mut LogStore| -> Vec<u64> {
        let entries = store.try_get_log_entries(0..=20).await.unwrap();
        entries.iter().map(|e| e.log_id.index).collect()
    };
    {
        let engine = open();
        let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
        let entries = (1..=3).map(|i| make_entry(i, 1, "a")).collect();
        append_durable(&mut store, entries).await;
        // What an installed snapshot through entry 9 records.
        let position = rmp_serde::to_vec(&log_id(1, 9)).unwrap();
        engine.reset_raft_coverage(10, &position).unwrap();
        engine.put(Partition::Node, b"node:1:9", b"v").unwrap();
        let scratch = dir.path().join("scratch");
        let taken = take_all_room(&engine, &scratch);

        let refused = store.purge(log_id(1, 9)).await.unwrap_err();
        assert!(refused.to_string().contains("starts past entry 9"));
        assert_eq!(ends(&mut store).await, (None, Some(log_id(1, 3))));
        give_room_back(&engine, &scratch, taken);
    }
    {
        let engine = open();
        let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
        let mut sm = CoordinodeStateMachine::new(engine).expect("state machine");
        assert_eq!(ends(&mut store).await, (None, Some(log_id(1, 3))));

        openraft::StorageHelper::new(&mut store, &mut sm)
            .with_id(1)
            .get_initial_state()
            .await
            .expect("openraft starts");
        let gap_closed = (Some(log_id(1, 9)), Some(log_id(1, 9)));
        assert_eq!(ends(&mut store).await, gap_closed);
        append_durable(&mut store, vec![make_entry(10, 2, "b")]).await;
        assert_eq!(held(&mut store).await, [10]);
    }
    let mut store = LogStore::open(open()).unwrap();
    assert_eq!(
        ends(&mut store).await,
        (Some(log_id(1, 9)), Some(log_id(2, 10)))
    );
    assert_eq!(held(&mut store).await, [10]);
}

/// What a checkpoint needs of a log that ends below the purge holds nothing
/// back: the entries between are nowhere, so the log would keep a start no
/// rebuild can use, and openraft would look for the missing entries at the
/// next open. The log ends where it was purged at once, and the entry after
/// the gap does not go with the ones before it.
#[tokio::test]
async fn a_checkpoint_keeps_nothing_of_a_log_that_ends_below_the_purge() {
    let (_dir, engine) = limited_engine(10_000);
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
    let entries = (1..=3).map(|i| make_entry(i, 1, "a")).collect();
    append_durable(&mut store, entries).await;
    engine.reset_raft_coverage(10, &[]).unwrap();
    engine.set_raft_log_keep_from(2);

    store.purge(log_id(1, 9)).await.expect("purge");
    assert_eq!(store.purge.purged().unwrap(), Some(log_id(1, 9)));
    let state = store.get_log_state().await.unwrap();
    assert_eq!(state.last_purged_log_id, Some(log_id(1, 9)));
    assert_eq!(state.last_log_id, Some(log_id(1, 9)));
    assert!(!store.oplog.lock().unwrap().has_segments(), "nothing stays");

    append_durable(&mut store, vec![make_entry(10, 2, "b")]).await;
    engine.set_raft_log_keep_from(u64::MAX);
    store.oplog.lock().unwrap().rotate().unwrap();
    store.purge.finish(&engine).expect("finish");
    let held = store.read_segments(0, 20).unwrap();
    assert_eq!(
        held.iter().map(|e| e.log_id.index).collect::<Vec<_>>(),
        [10],
        "its segment holds an entry not given up"
    );
}

/// A purge past the end of the log that the tables do not reach fails and
/// changes nothing: purged as far as they reach, the log would go on past
/// entries neither it nor they hold.
#[tokio::test]
async fn a_purge_past_the_log_end_the_tables_lack_is_refused() {
    let (_dir, engine) = limited_engine(1);
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
    let entries = (1..=3).map(|i| make_entry(i, 1, "a")).collect();
    append_durable(&mut store, entries).await;
    engine.reset_raft_coverage(9, &[]).unwrap();

    let refused = store.purge(log_id(1, 9)).await.unwrap_err();
    assert!(refused.to_string().contains("only the entries below 9"));
    let state = store.get_log_state().await.unwrap();
    assert_eq!(state.last_purged_log_id, None);
    assert_eq!(state.last_log_id, Some(log_id(1, 3)));
    assert_eq!(store.read_segments(0, 20).unwrap().len(), 3);
}

/// openraft starts with the first entry given up only on a store that applied
/// it, holds state of its own and records no purge. A namespace without a row
/// is such state: a new member would lack it. The entry itself stays, and
/// nothing is written.
#[tokio::test]
async fn a_store_with_state_starts_its_log_past_the_first_entry() {
    let dir = tempfile::tempdir().unwrap();
    let engine = coordinode_test_fixtures::member_engine_at(dir.path());
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
    let entries = (0..=2).map(|i| make_entry(i, 1, "a")).collect();
    append_durable(&mut store, entries).await;

    assert!(!store.send_store_to_new_members(3).unwrap(), "no namespace");
    engine.deployment().create_namespace("empty").unwrap();
    assert!(!store.send_store_to_new_members(0).unwrap(), "not applied");
    let state = store.get_log_state().await.unwrap();
    assert_eq!(state.last_purged_log_id, None);

    assert!(store.send_store_to_new_members(3).unwrap());
    let state = store.get_log_state().await.unwrap();
    assert_eq!(state.last_purged_log_id, Some(log_id(1, 0)));
    assert_eq!(store.purge.purged().unwrap(), None);
    assert_eq!(store.read_segments(0, 10).unwrap().len(), 3);
}

/// What a full store has no room to persist is told as such, not as an error,
/// which would stop the member, and openraft is given no entry to purge the
/// log through. Once room comes back the next one stands at what is applied,
/// and is given once.
#[tokio::test]
async fn a_snapshot_build_without_room_covers_nothing() {
    let (dir, engine) = limited_engine(10_000);
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    let builds = sm.snapshot_builds_handle();
    let count = || builds.load(core::sync::atomic::Ordering::Relaxed);
    apply_entries(&mut sm, vec![node_key_entry(1, 1000, b"node:1:1", b"v")]).await;
    let scratch = dir.path().join("scratch");
    let taken = take_all_room(&engine, &scratch);

    assert!(matches!(persisted(&mut sm).await, Persisted::NoRoom));

    give_room_back(&engine, &scratch, taken);
    let told = built(&mut sm).await;
    assert_eq!(told.meta.last_log_id, Some(log_id(1, 1)));
    assert_eq!(count(), 1);

    let mut builder = sm.get_snapshot_builder().await;
    let again = builder.build_snapshot().await.expect("not fatal");
    assert_eq!(again.meta.last_log_id, None, "nothing new is on disk");
    assert_eq!(count(), 1, "it is not counted as a snapshot");
}

/// A store that cannot persist for another reason fails the build, which
/// stops the member: a disk that fails is not a full one.
#[tokio::test]
async fn a_failure_to_persist_fails_the_build() {
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(engine).expect("open");
    sm.saved_state()
        .put(Save::Failed("the disk is gone".into()));
    let mut builder = sm.get_snapshot_builder().await;
    let failed = builder.build_snapshot().await.expect_err("fatal");
    assert_eq!(failed.to_string(), "the disk is gone");
    assert_eq!(
        sm.snapshot_builds_handle()
            .load(core::sync::atomic::Ordering::Relaxed),
        0
    );
}

/// Record in `engine` what a node records as it opens: its deployment, of
/// sixteen `deployment` bytes, and its place in one of its groups.
fn record_member(engine: &StorageEngine, deployment: u8, member: MemberBinding) {
    engine
        .system_put(
            Partition::Deployment,
            coordinode_core::group::DEPLOYMENT_KEY,
            &[deployment; 16],
        )
        .expect("the deployment");
    let record = rmp_serde::to_vec(&member).expect("encode");
    engine
        .system_put(Partition::Raft, KEY_MEMBER, &record)
        .expect("the member");
}

/// Checkpoint `engine`, the store of a group's member, into `path` off the
/// async runtime: the checkpoint blocks, and on a store a state machine runs
/// over it waits for the applies to pause.
async fn checkpoint_off_runtime(engine: &Arc<StorageEngine>, path: &std::path::Path) {
    record_member(engine, 1, MemberBinding { group: 0, node: 1 });
    let (engine, path) = (Arc::clone(engine), path.to_path_buf());
    tokio::task::spawn_blocking(move || engine.create_checkpoint(&path))
        .await
        .expect("join")
        .expect("checkpoint");
}

#[tokio::test]
async fn a_reopened_store_keeps_the_log_from_the_lowest_base_of_its_checkpoint() {
    let (_dir, engine) = test_engine();
    record_member(&engine, 1, MemberBinding { group: 0, node: 1 });
    engine.reset_raft_coverage(7, &[]).unwrap();
    let ckpt_root = tempfile::tempdir().unwrap();
    engine.keep_raft_log_for_checkpoints(ckpt_root.path());
    assert_eq!(engine.raft_log_keep_from(), u64::MAX, "no checkpoint");

    engine
        .create_checkpoint(&ckpt_root.path().join("ckpt-1"))
        .unwrap();
    engine.keep_raft_log_for_checkpoints(ckpt_root.path());
    assert_eq!(engine.raft_log_keep_from(), 7);
}

/// A newer checkpoint of another deployment, of a store's own journal or one
/// never finished stands at no position of this group's log: the log stays
/// for the older one of this history, whatever theirs would say.
#[tokio::test]
async fn the_log_is_kept_for_the_newest_checkpoint_of_this_history() {
    let here = MemberBinding { group: 0, node: 1 };
    let root = tempfile::tempdir().unwrap();
    let (_dir, engine) = test_engine();
    record_member(&engine, 1, here);
    engine.reset_raft_coverage(7, &[]).unwrap();
    let own = root.path().join("ckpt-1");
    engine.create_checkpoint(&own).unwrap();

    // Another deployment, and another group of this one: neither's log holds
    // what this one's does at the same index.
    let elsewhere = MemberBinding { group: 5, node: 1 };
    for (name, deployment, member, why) in [
        ("ckpt-2", 2, here, "another deployment"),
        ("ckpt-3", 1, elsewhere, "group 5"),
    ] {
        let (_foreign_dir, foreign) = test_engine();
        record_member(&foreign, deployment, member);
        foreign.reset_raft_coverage(90, &[]).unwrap();
        let other = root.path().join(name);
        foreign.create_checkpoint(&other).unwrap();

        engine.set_raft_log_keep_from(u64::MAX);
        engine.keep_raft_log_for_checkpoints(root.path());
        assert_eq!(engine.raft_log_keep_from(), 7, "{why}");
        // Nor is a tree rebuilt from it.
        let refused = engine
            .checkpoint_raft_partition(&other, Partition::Node)
            .expect_err("another history");
        assert!(refused.to_string().contains(why), "{refused}");
    }
    let unfinished = root.path().join("ckpt-3").join("replay-floor");
    std::fs::remove_file(&unfinished).unwrap();
    engine.keep_raft_log_for_checkpoints(root.path());
    assert_eq!(engine.raft_log_keep_from(), 7);

    // One that cannot be read now may be a base: the older one covers it,
    // and without that one the whole log stays.
    let unread = root.path().join("ckpt-4").join("replay-floor");
    std::fs::create_dir_all(&unread).unwrap();
    engine.set_raft_log_keep_from(u64::MAX);
    engine.keep_raft_log_for_checkpoints(root.path());
    assert_eq!(engine.raft_log_keep_from(), 7);
    std::fs::rename(&own, root.path().join("moved")).unwrap();
    engine.set_raft_log_keep_from(u64::MAX);
    engine.keep_raft_log_for_checkpoints(root.path());
    assert_eq!(engine.raft_log_keep_from(), 0);
}

/// A checkpoint another member of the same group wrote stands in the same
/// log: it is as good a base as one of this member's own.
#[tokio::test]
async fn a_checkpoint_of_the_groups_other_member_is_a_base() {
    let root = tempfile::tempdir().unwrap();
    let (_dir, engine) = test_engine();
    record_member(&engine, 1, MemberBinding { group: 3, node: 1 });
    engine.reset_raft_coverage(20, &[]).unwrap();
    let (_peer_dir, peer) = test_engine();
    record_member(&peer, 1, MemberBinding { group: 3, node: 2 });
    peer.reset_raft_coverage(12, &[]).unwrap();
    let base = root.path().join("ckpt-1");
    peer.create_checkpoint(&base).unwrap();

    engine.keep_raft_log_for_checkpoints(root.path());
    assert_eq!(engine.raft_log_keep_from(), 12);
    let (_, held) = engine
        .checkpoint_raft_partition(&base, Partition::Node)
        .expect("the group's own log");
    assert_eq!(held.base_next(), 12);
}

/// A checkpoint that says nothing of whose it is, or of where its trees
/// stand, is no base; but nothing shows it is another's either, so the log is
/// not purged for its sake, nor for the store that does not know its own
/// group.
/// Bug prevented: two stores without a deployment counted as one history.
#[tokio::test]
async fn a_history_that_cannot_be_told_keeps_the_log_and_gives_no_base() {
    let here = MemberBinding { group: 0, node: 1 };
    let refused = |engine: &StorageEngine, root: &std::path::Path, why: &str| {
        engine.set_raft_log_keep_from(u64::MAX);
        engine.keep_raft_log_for_checkpoints(root);
        assert_eq!(engine.raft_log_keep_from(), 0, "{why}");
        let refused = engine
            .checkpoint_raft_partition(&root.join("ckpt-1"), Partition::Node)
            .expect_err(why);
        assert!(refused.to_string().contains(why), "{refused}");
    };
    let checkpoint = |engine: &StorageEngine| {
        let root = tempfile::tempdir().unwrap();
        engine
            .create_checkpoint(&root.path().join("ckpt-1"))
            .unwrap();
        root
    };
    let (_dir, unnamed) = test_engine();
    unnamed.reset_raft_coverage(7, &[]).unwrap();
    let by_unnamed = checkpoint(&unnamed);
    refused(
        &unnamed,
        by_unnamed.path(),
        "this store names no deployment",
    );

    let (_dir, member) = test_engine();
    record_member(&member, 1, here);
    member.reset_raft_coverage(7, &[]).unwrap();
    refused(&member, by_unnamed.path(), "seal names no deployment");

    let (_dir, ungrouped) = test_engine();
    ungrouped
        .system_put(
            Partition::Deployment,
            coordinode_core::group::DEPLOYMENT_KEY,
            &[1; 16],
        )
        .unwrap();
    ungrouped.reset_raft_coverage(7, &[]).unwrap();
    let by_ungrouped = checkpoint(&ungrouped);
    refused(&member, by_ungrouped.path(), "records no group");

    // Of this group, and at no position of its log.
    let (_dir, unplaced) = test_engine();
    record_member(&unplaced, 1, here);
    let by_unplaced = checkpoint(&unplaced);
    refused(&member, by_unplaced.path(), "records a position");
}

#[tokio::test]
async fn log_store_purge_with_nothing_durable_keeps_everything() {
    // A fresh record covers nothing, so no entry may go.
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();
    let entries = vec![make_entry(1, 1, "a"), make_entry(2, 1, "b")];
    append_durable(&mut store, entries).await;
    engine.reset_raft_coverage(0, &[]).unwrap();

    store.purge(log_id(1, 2)).await.unwrap();

    assert_eq!(store.try_get_log_entries(0..=10).await.unwrap().len(), 2);
    assert_eq!(store.purge.purged().unwrap(), None);
}

#[tokio::test]
async fn log_store_committed_roundtrip() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(engine).unwrap();

    // No committed initially
    assert!(store.read_committed().await.unwrap().is_none());

    store.save_committed(Some(log_id(1, 5))).await.unwrap();

    let loaded = store.read_committed().await.unwrap().unwrap();
    assert_eq!(loaded.index, 5);
}

// -- CoordinodeStateMachine --

#[tokio::test]
async fn state_machine_initial_state() {
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(engine).expect("open state machine");

    let (applied, membership) = sm.applied_state().await.unwrap();
    assert!(applied.is_none());
    assert!(membership.log_id().is_none());
}

#[tokio::test]
async fn state_machine_resumes_from_the_lowest_covered_prefix() {
    // The applied position comes from the trees' coverage bases: the entry
    // every tree durably holds, not a key one of them happened to flush.
    let (_dir, engine) = test_engine();
    let resume = log_id(3, 9);
    engine
        .reset_raft_coverage(10, &rmp_serde::to_vec(&resume).unwrap())
        .unwrap();

    let mut sm = CoordinodeStateMachine::new(engine).expect("open state machine");
    let (applied, _) = sm.applied_state().await.unwrap();
    assert_eq!(applied, Some(resume));
    assert_eq!(sm.applied_index(), 9);
}

#[test]
fn a_store_that_applied_entries_without_coverage_is_refused() {
    // A release before apply coverage kept only its own applied-index key.
    // Nothing proves which entries each tree holds, so the open refuses
    // rather than guessing.
    let (_dir, engine) = test_engine();
    engine
        .put(
            Partition::Deployment,
            KEY_SM_APPLIED,
            &rmp_serde::to_vec(&log_id(1, 42)).unwrap(),
        )
        .unwrap();

    let err = CoordinodeStateMachine::new(Arc::clone(&engine))
        .err()
        .expect("legacy store must be refused");
    assert!(
        err.to_string().contains("without an apply-coverage record"),
        "got: {err}"
    );
    assert!(
        !engine.raft_coverage().unwrap().has_record(),
        "the refused store is left untouched"
    );
}

/// The applied membership that does not decode fails the open. It was taken
/// as the initial, empty membership: the member forgot its group and could
/// elect itself alone.
#[test]
fn an_unreadable_applied_membership_refuses_the_open() {
    let (_dir, engine) = test_engine();
    engine
        .put(
            Partition::Deployment,
            KEY_SM_MEMBERSHIP,
            b"not-msgpack-bytes",
        )
        .unwrap();

    let err = CoordinodeStateMachine::new(Arc::clone(&engine))
        .err()
        .expect("an unreadable membership must not open as an empty one");
    assert!(err.to_string().contains("raft:sm:membership"), "got: {err}");
}

/// The purge point that does not decode fails the log's open. It was taken
/// as no purge at all, so the log claimed to start at entries it no longer
/// holds.
#[test]
fn an_unreadable_purge_point_refuses_the_log_open() {
    let (_dir, engine) = test_engine();
    engine
        .put(Partition::Raft, KEY_PURGED, b"not-msgpack-bytes")
        .unwrap();

    let err = LogStore::open(engine)
        .err()
        .expect("an unreadable purge point must not open as none");
    assert!(err.to_string().contains("raft:purged"), "got: {err}");
}

/// Readers waiting on the applied watermark (causal reads with an
/// `after_index`, the change stream's bound) must see an installed snapshot
/// at once: on an idle cluster no later apply would ever move it.
#[tokio::test]
async fn installing_a_snapshot_publishes_its_applied_index() {
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open state machine");
    let mut applied = sm.subscribe_applied();
    assert_eq!(*applied.borrow_and_update(), 0);

    let meta = SnapshotMeta {
        last_log_id: Some(log_id(2, 20)),
        last_membership: openraft::StoredMembership::default(),
    };
    sm.install_snapshot(&meta, empty_snapshot()).await.unwrap();

    assert!(applied.has_changed().unwrap(), "waiters are woken");
    assert_eq!(*applied.borrow(), 20);
    assert_eq!(sm.applied_index(), 20);
}

#[tokio::test]
async fn installing_a_snapshot_rebinds_every_tree_to_it() {
    // After the install every tree holds exactly the snapshot, so the
    // resume point is the snapshot and no older marker survives.
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open state machine");
    sm.apply_proposal(&node_put(1, 1000, b"pre-snapshot"), 5, 0)
        .unwrap();

    let snapshot_id = log_id(2, 20);
    let meta = SnapshotMeta {
        last_log_id: Some(snapshot_id),
        last_membership: openraft::StoredMembership::default(),
    };
    sm.install_snapshot(&meta, empty_snapshot()).await.unwrap();

    let coverage = engine.raft_coverage().unwrap();
    assert_eq!(
        coverage.resume_point(),
        Some((21, rmp_serde::to_vec(&snapshot_id).unwrap().as_slice()))
    );
    assert!(
        coverage.holds(engine.tree_id(Partition::Node), 5, 0),
        "below the snapshot"
    );
    assert_eq!(coverage.skip_until(), 21, "the pre-snapshot marker is gone");

    let mut reopened = CoordinodeStateMachine::new(engine).expect("reopen");
    assert_eq!(reopened.applied_state().await.unwrap().0, Some(snapshot_id));
}

// -- Dedup tests --

fn node_put(id: u64, commit_ts: u64, value: &[u8]) -> RaftProposal {
    RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(id),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: format!("node:1:{id}").into_bytes(),
            value: value.to_vec(),
        }],
        commit_ts: Timestamp::from_raw(commit_ts),
        start_ts: Timestamp::from_raw(commit_ts - 1),
        bypass_rate_limiter: false,
    }
}

#[test]
fn dedup_skips_duplicate_proposal() {
    // Apply same proposal twice — second should be detected as duplicate
    let (_dir, engine) = test_engine();
    let sm = CoordinodeStateMachine::new(engine).expect("open state machine");

    let proposal = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(42),
        mutations: unit![Mutation::Put {
            partition: coordinode_core::txn::proposal::PartitionId::Node,
            key: b"node:1:100".to_vec(),
            value: b"data".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(1000),
        start_ts: Timestamp::from_raw(999),
        bypass_rate_limiter: false,
    };

    // First apply: should return 1 mutation applied
    let r1 = sm.apply_proposal(&proposal, 1, 0).unwrap();
    assert_eq!(r1.mutations_applied, 1);

    // Second apply (same id + same size), carried by a later entry: should
    // return 0 (dedup)
    let r2 = sm.apply_proposal(&proposal, 2, 0).unwrap();
    assert_eq!(r2.mutations_applied, 0);
}

/// A metadata command of a namespace dropped ahead of it in the log answers
/// its proposer that the namespace was dropped, and changes nothing; the
/// same proposal carried again answers the same. Before, the apply failed
/// and stopped the state machine.
#[test]
fn a_command_of_a_dropped_namespace_answers_its_proposer() {
    use coordinode_core::txn::proposal::{MetadataCommand, ProposalId};

    let (_dir, engine) = test_engine();
    let sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open state machine");
    let proposal = |id: u64, ts: u64, mutations: Vec<Mutation>| RaftProposal {
        id: ProposalId::from_raw(id),
        mutations,
        commit_ts: Timestamp::from_raw(ts),
        start_ts: Timestamp::from_raw(ts - 1),
        bypass_rate_limiter: false,
    };
    let created = sm
        .apply_proposal(
            &proposal(
                1,
                100,
                vec![Mutation::Command(MetadataCommand::CreateNamespace {
                    name: "gone".into(),
                    token: coordinode_storage::engine::metadata::namespace_token(),
                    storage: Default::default(),
                })],
            ),
            1,
            0,
        )
        .unwrap();
    assert_eq!(created.skip_of(0), None);
    let gone = coordinode_storage::engine::metadata::namespace_by_name(&engine, "gone")
        .unwrap()
        .expect("created");
    sm.apply_proposal(
        &proposal(
            2,
            200,
            vec![Mutation::Command(MetadataCommand::DropNamespace {
                namespace: gone,
            })],
        ),
        2,
        0,
    )
    .unwrap();

    let late = proposal(
        3,
        300,
        vec![
            Mutation::Namespace(gone),
            Mutation::Command(MetadataCommand::RegisterFields {
                names: vec!["late".into()],
            }),
        ],
    );
    let answered = sm.apply_proposal(&late, 3, 0).expect("not a storage fault");
    let dropped = Some(coordinode_core::txn::proposal::UnitSkip::NamespaceDropped(
        gone,
    ));
    assert_eq!(answered.skip_of(0), dropped);
    assert_eq!(answered.refusal_of(0), None);
    let again = sm.apply_proposal(&late, 4, 0).expect("not a storage fault");
    assert_eq!(again.skip_of(0), dropped, "a duplicate answers alike");
}

#[test]
fn dedup_allows_different_size_same_id() {
    // Same proposal ID but different payload size should re-apply
    // (represents a retry with modified payload)
    let (_dir, engine) = test_engine();
    let sm = CoordinodeStateMachine::new(engine).expect("open state machine");

    let proposal_v1 = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(42),
        mutations: unit![Mutation::Put {
            partition: coordinode_core::txn::proposal::PartitionId::Node,
            key: b"node:1:100".to_vec(),
            value: b"short".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(1000),
        start_ts: Timestamp::from_raw(999),
        bypass_rate_limiter: false,
    };

    let proposal_v2 = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(42),
        mutations: unit![Mutation::Put {
            partition: coordinode_core::txn::proposal::PartitionId::Node,
            key: b"node:1:100".to_vec(),
            value: b"much-longer-value-that-changes-size".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(1001),
        start_ts: Timestamp::from_raw(1000),
        bypass_rate_limiter: false,
    };

    // First version applied
    let r1 = sm.apply_proposal(&proposal_v1, 1, 0).unwrap();
    assert_eq!(r1.mutations_applied, 1);

    // Second version with different size: should NOT be deduped
    let r2 = sm.apply_proposal(&proposal_v2, 2, 0).unwrap();
    assert_eq!(r2.mutations_applied, 1);
}

#[test]
fn dedup_gc_removes_old_entries() {
    // Verify that dedup GC cleans old entries
    let (_dir, engine) = test_engine();
    let sm = CoordinodeStateMachine::new(engine).expect("open state machine");

    sm.apply_proposal(&node_put(1, 100, b"data"), 1, 0).unwrap();

    // Verify dedup map has 1 entry
    let dedup_len = sm.dedup.lock().unwrap().len();
    assert_eq!(dedup_len, 1, "dedup map should have 1 entry");

    // Manually set the entry's `seen` to old time to trigger GC
    {
        let mut dedup = sm.dedup.lock().unwrap();
        if let Some(entry) = dedup.get_mut(&1u64) {
            entry.seen = Instant::now() - Duration::from_secs(DEDUP_MAX_AGE_SECS + 1);
        }
        // Force last_gc to be old too
        *sm.last_dedup_gc.lock().unwrap() =
            Instant::now() - Duration::from_secs(DEDUP_GC_INTERVAL_SECS + 1);
    }

    // Apply another proposal to trigger GC
    sm.apply_proposal(&node_put(2, 200, b"data2"), 2, 0)
        .unwrap();

    // Old entry should have been GC'd, new one remains
    let dedup = sm.dedup.lock().unwrap();
    assert!(!dedup.contains_key(&1u64), "old entry should be GC'd");
    assert!(dedup.contains_key(&2u64), "new entry should remain");
}

// -- Crash recovery --

/// One Raft entry whose single proposal merges into two trees, both
/// non-idempotent: an edge on Adj and a degree delta on Counter.
fn two_tree_merge_entry(index: u64, commit_ts: u64) -> Entry {
    use openraft::entry::RaftEntry;
    let proposal = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(index),
        mutations: unit![
            Mutation::Merge {
                partition: PartitionId::Adj,
                key: b"adj:R:out:1".to_vec(),
                operand: coordinode_storage::engine::merge::encode_add(7),
            },
            Mutation::Merge {
                partition: PartitionId::Counter,
                key: b"counter:degree:1".to_vec(),
                operand: coordinode_storage::engine::merge::encode_counter_delta(1),
            },
        ],
        commit_ts: Timestamp::from_raw(commit_ts),
        start_ts: Timestamp::from_raw(commit_ts - 1),
        bypass_rate_limiter: false,
    };
    Entry::new_normal(log_id(1, index), Request::single(proposal))
}

async fn apply_entries(sm: &mut CoordinodeStateMachine, entries: Vec<Entry>) {
    let stream = futures_util::stream::iter(entries.into_iter().map(|e| Ok((e, None))));
    sm.apply(stream).await.expect("apply");
}

/// Install a peer's Counter copy (six increments, standing at entry 7) with
/// the disk refusing `op` after `skip` of them, cut the power, reopen, and
/// install the copy again. Returns whether the fault stopped the install.
async fn install_cut_at(op: lsm_tree::fs::FaultOp, skip: u64) -> bool {
    use coordinode_storage::engine::core::{PartitionCopy, RaftPosition};
    let rig = coordinode_test_fixtures::PowerRig::new();
    let key = b"counter:degree:1".to_vec();
    let copy = Arc::new(PartitionCopy {
        rows: vec![(key.clone(), 6i64.to_le_bytes().to_vec())],
        position: Some(RaftPosition {
            next: 7,
            payload: rmp_serde::to_vec(&log_id(1, 6)).expect("payload"),
        }),
    });
    let install = |engine: &Arc<StorageEngine>| {
        let (engine, copy) = (Arc::clone(engine), Arc::clone(&copy));
        tokio::task::spawn_blocking(move || {
            engine.install_partition(Partition::Counter, &copy, true)
        })
    };

    let (engine, oracle) = open_rig_engine(&rig);
    let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle))
        .expect("open state machine");
    apply_entries(&mut sm, vec![two_tree_merge_entry(1, 1000)]).await;
    engine.persist().expect("persist");
    rig.fail_from(op, skip);
    let stopped = install(&engine).await.expect("install task").is_err();
    drop(sm);
    rig.cut(engine);

    let (engine, oracle) = open_rig_engine(&rig);
    let sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle))
        .expect("a store with an interrupted install opens");
    if stopped {
        assert!(
            engine
                .pending_rebuilds()
                .expect("intents")
                .contains(&engine.tree_id(Partition::Counter)),
            "{op:?} {skip}: the interrupted install is known"
        );
    }
    install(&engine)
        .await
        .expect("install task")
        .expect("the copy installs again");
    assert_eq!(
        engine
            .get(Partition::Counter, &key)
            .expect("get")
            .as_deref(),
        Some(6i64.to_le_bytes().as_slice()),
        "{op:?} {skip}: exactly the copy"
    );
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
    assert!(engine.raft_coverage().expect("coverage").holds(
        engine.tree_id(Partition::Counter),
        6,
        0
    ));
    drop(sm);
    stopped
}

/// A snapshot standing at entry 2 (`node:1:a` = `a1`, `node:1:b` = `b1`):
/// its metadata and its bytes.
async fn snapshot_image() -> (SnapshotMeta, Vec<u8>) {
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    apply_entries(
        &mut sm,
        vec![
            node_key_entry(1, 1000, b"node:1:a", b"a1"),
            node_key_entry(2, 2000, b"node:1:b", b"b1"),
        ],
    )
    .await;
    sent(pinned(&mut sm).await)
}

/// Install the snapshot of [`snapshot_image`] over a store holding a row the
/// snapshot lacks, with the disk refusing `op` after `skip` of them; cut the
/// power, reopen and install it again. Returns whether the fault stopped the
/// first install.
async fn snapshot_install_cut_at(
    op: lsm_tree::fs::FaultOp,
    skip: u64,
    meta: &SnapshotMeta,
    bytes: &[u8],
) -> bool {
    let rig = coordinode_test_fixtures::PowerRig::new();
    let (engine, clock) = open_rig_engine(&rig);
    let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(clock.clone()))
        .expect("open state machine");
    apply_entries(
        &mut sm,
        vec![node_key_entry(
            1,
            clock.next().as_raw(),
            b"node:1:stale",
            b"x",
        )],
    )
    .await;
    engine.persist().expect("persist");
    let snapshot = received(&engine, bytes);
    rig.fail_from(op, skip);
    let stopped = sm.install_snapshot(meta, snapshot).await.is_err();
    drop(sm);
    rig.cut(engine);

    let (engine, clock) = open_rig_engine(&rig);
    let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(clock))
        .expect("a store with an interrupted snapshot install opens");
    sm.install_snapshot(meta, received(&engine, bytes))
        .await
        .expect("the snapshot installs again");
    let read = |key: &[u8]| engine.get(Partition::Node, key).expect("get");
    assert_eq!(
        read(b"node:1:a").as_deref(),
        Some(b"a1".as_slice()),
        "{op:?} {skip}"
    );
    assert_eq!(
        read(b"node:1:b").as_deref(),
        Some(b"b1".as_slice()),
        "{op:?} {skip}"
    );
    assert_eq!(
        read(b"node:1:stale"),
        None,
        "{op:?} {skip}: exactly the snapshot"
    );
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
    assert_eq!(
        engine
            .raft_coverage()
            .expect("coverage")
            .resume_point()
            .map(|(next, _)| next),
        Some(3),
        "{op:?} {skip}: every tree stands at the snapshot"
    );
    drop(sm);
    stopped
}

#[tokio::test(flavor = "multi_thread")]
async fn a_power_cut_inside_a_snapshot_install_is_repaired_by_installing_again() {
    use lsm_tree::fs::FaultOp;
    let (meta, bytes) = snapshot_image().await;
    for op in [FaultOp::Write, FaultOp::SyncAll, FaultOp::SyncData] {
        let mut skip = 0;
        while snapshot_install_cut_at(op, skip, &meta, &bytes).await {
            skip += 1;
        }
    }
}

/// `len` bytes no codec shrinks.
fn noise(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.extend_from_slice(&state.to_le_bytes());
    }
    out.truncate(len);
    out
}

/// A member under a hard limit holding one row of its own (`node:1:stale`),
/// and a snapshot of another store to install over it: entry 2 of
/// `node:1:a` = [`noise`] of 2 MiB.
struct FullMember {
    dir: tempfile::TempDir,
    engine: Arc<StorageEngine>,
    sm: CoordinodeStateMachine,
    meta: SnapshotMeta,
    bytes: Vec<u8>,
}

async fn full_member() -> FullMember {
    let theirs = vec![
        node_key_entry(1, 1000, b"node:1:b", b"b1"),
        node_key_entry(2, 2000, b"node:1:a", &noise(2 << 20)),
    ];
    let own = vec![node_key_entry(1, 1000, b"node:1:stale", b"x")];
    limited_member(own, theirs).await
}

/// A member under a hard limit that applied `own`, and a snapshot of a store
/// that applied `theirs`.
async fn limited_member(own: Vec<Entry>, theirs: Vec<Entry>) -> FullMember {
    let (_source, sender) = test_engine();
    let mut sending = CoordinodeStateMachine::new(sender).expect("open");
    apply_entries(&mut sending, theirs).await;
    let (meta, bytes) = sent(pinned(&mut sending).await);

    let (dir, engine) = limited_engine(10_000);
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    apply_entries(&mut sm, own).await;
    engine.persist().expect("persist");
    FullMember {
        dir,
        engine,
        sm,
        meta,
        bytes,
    }
}

/// What a member holds of the rows of [`full_member`]: its own, and whether
/// the snapshot's stand whole.
fn holds(engine: &StorageEngine) -> (bool, bool) {
    let read = |key: &[u8]| engine.get(Partition::Node, key).expect("get");
    (
        read(b"node:1:stale").as_deref() == Some(b"x".as_slice()),
        read(b"node:1:a").as_deref() == Some(noise(2 << 20).as_slice())
            && read(b"node:1:b").as_deref() == Some(b"b1".as_slice()),
    )
}

/// What the store's files take, which must never pass its limit.
fn charged(engine: &StorageEngine) -> u64 {
    let footprint = engine.footprints().get("default").expect("a limit");
    footprint.charged()
}

/// Drive `work` until a received snapshot has begun to wait for room more
/// than `before` times.
async fn until_it_waits<T: core::fmt::Debug>(
    before: u64,
    mut work: core::pin::Pin<&mut impl Future<Output = T>>,
) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while room_waits() <= before {
        assert!(Instant::now() < deadline, "nothing waits for room");
        let step = tokio::time::timeout(Duration::from_millis(10), work.as_mut()).await;
        assert!(step.is_err(), "it did not wait: {step:?}");
    }
}

/// Drive `install`, which waits for room, to its end. Room coming back has it
/// begin again soon, which `begins` counts past `tried`; the install then
/// writes a whole snapshot, and its bound only tells a hang from a slow disk.
async fn until_installed(
    tried: u32,
    begins: &mut tokio::sync::watch::Receiver<u32>,
    mut install: core::pin::Pin<&mut impl Future<Output = Result<(), std::io::Error>>>,
) {
    let again = tokio::time::timeout(Duration::from_secs(20), async {
        tokio::select! {
            begins = begins.wait_for(|n| *n > tried) => {
                begins.expect("the member stands");
                None
            }
            installed = install.as_mut() => Some(installed),
        }
    });
    let installed = match again.await.expect("room coming back ends the wait") {
        Some(installed) => installed,
        None => tokio::time::timeout(Duration::from_secs(120), install)
            .await
            .expect("the install begun again ends"),
    };
    installed.expect("the snapshot installs");
}

/// Between two readings of the disk's free space, for a test that must see
/// room come back without one.
const NO_READING_MS: u64 = 3_600_000;

fn room_waits() -> u64 {
    crate::snapshot::ROOM_WAITS.load(core::sync::atomic::Ordering::SeqCst)
}

/// Have the first attempt of `member` to install find only `left` bytes of
/// room, everything else taken by the file `scratch` as it starts. The
/// result holds that file's charge once it is taken.
fn leave_room_once(member: &mut FullMember, left: u64) -> Arc<Mutex<Option<Arc<FileCharge>>>> {
    let taken = Arc::new(Mutex::new(None));
    let once = Arc::new(core::sync::atomic::AtomicBool::new(false));
    member.sm.before_install = Some(Arc::new({
        let engine = Arc::clone(&member.engine);
        let scratch = member.dir.path().join("scratch");
        let taken = Arc::clone(&taken);
        move || {
            if once.swap(true, core::sync::atomic::Ordering::SeqCst) {
                return;
            }
            let charge = take_all_room(&engine, &scratch);
            charge.truncate_to(charge.bytes() - left);
            *taken.lock().expect("taken") = Some(charge);
        }
    }));
    taken
}

/// A snapshot for which the store has no room is waited out before the
/// member takes it: it keeps the state it had, whole and readable, and
/// installs the snapshot once room comes back, inside its limit. Bug
/// prevented: the install failed on the limit, which ends openraft's state
/// machine for good.
#[tokio::test(flavor = "multi_thread")]
async fn a_snapshot_without_room_is_installed_once_room_comes_back() {
    let mut member = full_member().await;
    let engine = Arc::clone(&member.engine);
    let SnapshotData::Received(snapshot) = received(&engine, &member.bytes) else {
        unreachable!("received");
    };
    let scratch = member.dir.path().join("scratch");
    let taken = take_all_room(&engine, &scratch);
    let wait = crate::snapshot::InstallWait::new(&engine, member.sm.engine_work_handle(), None);
    let leader = Vote::new_committed(1, 1);
    let receiving = crate::snapshot::Receiving::default();
    let transfer = receiving.admit(leader).expect("the only transfer");
    let staged = crate::snapshot::Staged {
        store: snapshot,
        slot: transfer.slot().await,
    };
    let staged = {
        let mut fits = core::pin::pin!(wait.until_it_fits(staged));
        until_it_waits(0, fits.as_mut()).await;
        assert_eq!(holds(&engine), (true, false), "the old state stands whole");
        assert!(!engine.deployment().install_unfinished());

        give_room_back(&engine, &scratch, taken);
        tokio::time::timeout(Duration::from_secs(20), fits)
            .await
            .expect("room coming back ends the wait")
            .expect("the store is there")
    };
    member
        .sm
        .install_snapshot(&member.meta, SnapshotData::Received(staged.store))
        .await
        .expect("the snapshot installs");
    assert_eq!(holds(&engine), (false, true), "exactly the snapshot");
    assert!(charged(&engine) <= crate::limited_store::LIMIT);
    let applied = *member.sm.applied().lock().expect("applied");
    assert_eq!(applied, member.meta.last_log_id);
}

/// The node identity `spiffe://td.test/<name>`.
fn named(name: &str) -> crate::member::MemberIdentity {
    let id = coordinode_wire::peer::SpiffeId::parse(&format!("spiffe://td.test/{name}"));
    let id = coordinode_wire::peer::PeerIdentity::Spiffe(id.expect("id"));
    crate::member::MemberIdentity::from(&id)
}

/// The entry at `index` making `members` the group's voters, each under the
/// identity [`named`] so.
fn members_entry(index: u64, members: &[(u64, &str)]) -> Entry {
    use openraft::entry::RaftEntry;
    let nodes = members.iter().map(|(id, name)| {
        let node = MemberNode::new(format!("http://node-{id}"), Some(named(name)));
        (*id, node)
    });
    let membership = openraft::Membership::new(
        vec![members.iter().map(|(id, _)| *id).collect()],
        nodes.collect::<std::collections::BTreeMap<_, _>>(),
    );
    Entry::new_membership(log_id(1, index), membership.expect("uniform"))
}

/// Whether `engine` records the identity [`named`] so as retired.
fn retired(engine: &StorageEngine, name: &str) -> bool {
    let identity = named(name).canonical();
    coordinode_storage::engine::metadata::identity_retired(engine, &identity).expect("read")
}

/// Promise all the room left where `engine`'s trees go to a write that is not
/// applied yet.
fn promise_the_rest(engine: &StorageEngine) -> (Arc<Footprint>, Admission) {
    const PROMISED: u64 = 8 << 20;
    let footprint = Arc::clone(engine.footprints().get("default").expect("a limit"));
    let promised = footprint
        .admit(PROMISED, Admit::Client)
        .expect("room for the write");
    footprint.set_limit(footprint.committed(), 0);
    (footprint, promised)
}

/// A membership change is applied, and the identity of the member it removes
/// retired, though all the room left is promised to a write that comes after
/// it in the log. Bug prevented: the records were refused room beside that
/// write, which ends openraft's state machine for good.
#[tokio::test(flavor = "multi_thread")]
async fn a_membership_is_applied_beside_the_room_of_a_later_write() {
    let (_dir, engine) = limited_engine(10_000);
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    apply_entries(&mut sm, vec![members_entry(0, &[(1, "a"), (2, "b")])]).await;
    assert!(!retired(&engine, "b"));

    let (footprint, promised) = promise_the_rest(&engine);
    let before = footprint.admitted();
    apply_entries(&mut sm, vec![members_entry(1, &[(1, "a")])]).await;
    assert!(retired(&engine, "b"), "the member that left");
    assert!(!retired(&engine, "a"), "the member that stays");
    assert_eq!(footprint.admitted(), before, "the write keeps its room");
    drop(promised);

    drop(sm);
    let sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("reopen");
    let last = sm.last_membership.lock().expect("membership").clone();
    assert_eq!(last.log_id(), &Some(log_id(1, 1)), "recorded");
}

/// A member that records no history domain yet binds the snapshot's though
/// all the room its trees have left is promised to a write applied after the
/// install. The log, and the records of the replacements with it, are on an
/// endpoint with room: a write in the log is promised none there. Bug
/// prevented: the install waited for the promised room.
#[tokio::test(flavor = "multi_thread")]
async fn an_install_binds_the_history_domain_beside_the_room_of_a_later_write() {
    use coordinode_storage::engine::metadata::recorded_deployment;
    let domain = coordinode_core::group::DeploymentId([7; 16]);
    let (_source, sender) = test_engine();
    sender
        .put(
            Partition::Deployment,
            coordinode_core::group::DEPLOYMENT_KEY,
            domain.as_bytes(),
        )
        .expect("bind the sender");
    let mut sending = CoordinodeStateMachine::new(sender).expect("open");
    let theirs = vec![node_key_entry(1, 1000, b"node:1:b", b"b1")];
    apply_entries(&mut sending, theirs).await;
    let (meta, bytes) = sent(pinned(&mut sending).await);

    let dir = tempfile::tempdir().expect("tempdir");
    let endpoint = |id: &str, media, tier| {
        EndpointConfig::new(id, dir.path().join(id), media, Durability::Durable, tier)
            .with_hard_limit_bytes(crate::limited_store::LIMIT)
    };
    let config = StorageConfig::with_endpoints(vec![
        endpoint("log", Media::Ssd, Tier::Warm),
        endpoint("default", Media::Nvme, Tier::Hot),
    ]);
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    assert_eq!(recorded_deployment(&engine).expect("read"), None);
    let snapshot = received(&engine, &bytes);
    let (footprint, promised) = promise_the_rest(&engine);
    let (before, waits) = (footprint.admitted(), room_waits());

    let install = sm.install_snapshot(&meta, snapshot);
    let installed = tokio::time::timeout(Duration::from_secs(20), install).await;
    assert_eq!(room_waits(), waits, "it waited for room");
    installed.expect("the install ends").expect("installed");
    assert_eq!(recorded_deployment(&engine).expect("read"), Some(domain));
    let row = engine.get(Partition::Node, b"node:1:b").expect("get");
    assert_eq!(row.as_deref(), Some(b"b1".as_slice()));
    assert_eq!(footprint.admitted(), before, "the write keeps its room");
    drop(promised);
}

/// A member of nodes 1 (`a`) and 2 (`b`), and a snapshot through entry 3 of a
/// group that has replaced `b` by node 3 (`c`) in entry 2. Everything the
/// member holds is durable.
struct Regrouped {
    rig: coordinode_test_fixtures::PowerRig,
    engine: Arc<StorageEngine>,
    sm: CoordinodeStateMachine,
    meta: SnapshotMeta,
    bytes: Vec<u8>,
}

const OLD_MEMBERS: [(u64, &str); 2] = [(1, "a"), (2, "b")];
const NEW_MEMBERS: [(u64, &str); 2] = [(1, "a"), (3, "c")];

async fn regrouped() -> Regrouped {
    let (_source, sender) = test_engine();
    let mut sending = CoordinodeStateMachine::new(sender).expect("open");
    let theirs = vec![
        members_entry(0, &OLD_MEMBERS),
        node_key_entry(1, 1000, b"node:1:a", b"a1"),
        members_entry(2, &NEW_MEMBERS),
        node_key_entry(3, 3000, b"node:1:b", b"b1"),
    ];
    apply_entries(&mut sending, theirs).await;
    let (meta, bytes) = sent(pinned(&mut sending).await);

    let rig = coordinode_test_fixtures::PowerRig::new();
    let (engine, oracle) = open_rig_engine(&rig);
    let mut sm =
        CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle)).expect("open");
    apply_entries(&mut sm, vec![members_entry(0, &OLD_MEMBERS)]).await;
    let saved = sm.applied_state_to_save().await.persist().await;
    assert!(matches!(saved, Persisted::Ended(Save::Done(_))), "on disk");
    Regrouped {
        rig,
        engine,
        sm,
        meta,
        bytes,
    }
}

/// Lose power on `member`'s store and open it again as the node `seat` names.
fn cut_and_reopen(
    rig: &coordinode_test_fixtures::PowerRig,
    engine: Arc<StorageEngine>,
    sm: CoordinodeStateMachine,
    seat: &Arc<MembershipSeat>,
) -> (Arc<StorageEngine>, CoordinodeStateMachine) {
    drop(sm);
    rig.cut(engine);
    let (engine, oracle) = open_rig_engine(rig);
    let sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle))
        .expect("reopen")
        .with_seat(Arc::clone(seat));
    (engine, sm)
}

/// Power lost right after a snapshot is installed, nothing flushed since:
/// the member opens at the snapshot's position with the snapshot's own
/// membership, and is seated by it. Bug prevented: the membership was written
/// after the last barrier of the install, so the member came back at the new
/// position with the members it had before, which no entry above that
/// position corrects.
#[tokio::test(flavor = "multi_thread")]
async fn a_power_cut_after_an_install_keeps_the_snapshots_membership() {
    let Regrouped {
        rig,
        engine,
        mut sm,
        meta,
        bytes,
    } = regrouped().await;
    let snapshot = received(&engine, &bytes);
    sm.install_snapshot(&meta, snapshot)
        .await
        .expect("installed");

    let seat = MembershipSeat::new(3, named("c"));
    let (engine, mut sm) = cut_and_reopen(&rig, engine, sm, &seat);
    let (applied, membership) = sm.applied_state().await.expect("state");
    assert_eq!(applied, Some(log_id(1, 3)), "the snapshot's position");
    assert_eq!(membership, meta.last_membership, "the snapshot's members");
    assert!(seat.seated(), "node 3 is a member under its own identity");
    seat.decide(|installed| {
        assert_eq!(installed.member_of(&named("b")), None, "node 2 left");
    });
    assert!(retired(&engine, "b") && !retired(&engine, "c"));
    assert!(has_other_voters(&engine, 1).expect("read"), "node 3 is one");
}

/// Power lost inside an install, the deployment's records replaced and the
/// namespace's trees not, with no entry of the log beyond the old position:
/// the member opens at that position with the membership it had applied there,
/// seats nobody the unfinished snapshot added, and gives openraft the two
/// together, as its state and as its current snapshot. The voters of both
/// memberships are known to hold what it lacks. The snapshot then installs
/// whole.
#[tokio::test(flavor = "multi_thread")]
async fn a_power_cut_inside_an_install_keeps_the_membership_before_it() {
    let Regrouped {
        rig,
        engine,
        mut sm,
        meta,
        bytes,
    } = regrouped().await;
    let (_, before) = sm.applied_state().await.expect("state");
    assert_eq!(*before.log_id(), Some(log_id(1, 0)));
    let snapshot = received(&engine, &bytes);
    *crate::snapshot::BEFORE_NAMESPACE.lock() =
        Some(Box::new(|_| Err(io::Error::other("the member stops here"))));
    let stopped = sm.install_snapshot(&meta, snapshot).await;
    *crate::snapshot::BEFORE_NAMESPACE.lock() = None;
    let stopped = stopped.expect_err("the install stops");
    assert!(
        stopped.to_string().contains("the member stops here"),
        "{stopped}"
    );

    let seat = MembershipSeat::new(3, named("c"));
    let (engine, mut sm) = cut_and_reopen(&rig, engine, sm, &seat);
    let (applied, membership) = sm.applied_state().await.expect("state");
    assert_eq!(applied, Some(log_id(1, 0)), "the old position");
    assert_eq!(membership, before, "the members applied there");
    assert!(!seat.seated(), "no install made node 3 a member");
    seat.decide(|installed| {
        assert_eq!(installed.member_of(&named("b")), Some(2));
        assert_eq!(installed.member_of(&named("c")), None);
    });
    let current = sm.get_current_snapshot().await.expect("pin");
    let current = current.expect("an entry is applied").meta;
    assert_eq!(current.last_log_id, applied);
    assert_eq!(current.last_membership, before);
    // The report of an offline reset keeps the two apart, and the reset is
    // refused for either.
    let survey = offline_reset::survey(&engine).expect("survey");
    assert_eq!(survey.voters, [1, 2], "the voters applied");
    assert_eq!(survey.membership_at, Some(log_id(1, 0)));
    assert_eq!(
        survey.known_voters,
        [1, 2, 3],
        "who may hold what the member lacks"
    );
    let alone = offline_reset::Survey {
        member: Some(MemberBinding { node: 1, group: 0 }),
        voters: vec![1],
        known_voters: vec![1, 3],
        ..survey
    };
    assert!(matches!(
        offline_reset::plan(&alone),
        Err(offline_reset::Refusal::OtherVoters { voters }) if voters == [1, 3]
    ));

    let snapshot = received(&engine, &bytes);
    sm.install_snapshot(&meta, snapshot)
        .await
        .expect("installed");
    let (applied, membership) = sm.applied_state().await.expect("state");
    assert_eq!(applied, meta.last_log_id);
    assert_eq!(membership, meta.last_membership);
    assert!(seat.seated());
}

/// A member that stops and applies its log again from an earlier position
/// than its records stand at retires nobody who is a member: the membership
/// it holds is newer than the first ones the log gives it. Bug prevented: the
/// older membership was taken for the next one, so every member added since
/// was retired and no longer admitted by this node.
#[tokio::test(flavor = "multi_thread")]
async fn memberships_applied_again_retire_no_later_member() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = open_dir(dir.path());
    let entries = || {
        vec![
            members_entry(0, &[(1, "a")]),
            members_entry(1, &OLD_MEMBERS),
            members_entry(2, &NEW_MEMBERS),
        ]
    };
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    apply_entries(&mut sm, entries()).await;
    assert!(retired(&engine, "b") && !retired(&engine, "c"));
    engine.persist().expect("persist");
    drop(sm);
    drop(engine);

    let engine = open_dir(dir.path());
    let seat = MembershipSeat::new(3, named("c"));
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine))
        .expect("reopen")
        .with_seat(Arc::clone(&seat));
    assert_eq!(*sm.applied().lock().expect("applied"), None, "all again");
    for entry in entries() {
        apply_entries(&mut sm, vec![entry]).await;
        assert!(seat.seated(), "never unseated by an older membership");
    }
    assert!(retired(&engine, "b"), "the member that left");
    assert!(!retired(&engine, "a") && !retired(&engine, "c"), "members");
    let (applied, membership) = sm.applied_state().await.expect("state");
    assert_eq!(applied, Some(log_id(1, 2)));
    assert_eq!(*membership.log_id(), Some(log_id(1, 2)));
}

/// A member whose endpoint other files fill as far as they can goes on in its
/// group: its votes, the entry it was let in for and the entries the
/// consensus makes itself are all written, inside the limit, also while the
/// endpoint holds more than a lowered limit.
/// Bug prevented: a flush or an install took the last of the room, a record
/// the consensus cannot do without was refused, and the member stopped for
/// good.
#[tokio::test(flavor = "multi_thread")]
async fn a_full_member_writes_its_consensus_records_and_what_it_let_in() {
    use crate::cluster::{append_boundary::AppendBoundary, grpc_server::reserve_entries};
    use openraft::entry::RaftEntry;

    // More than the allowance of an appended file at its least: the next
    // entry in this segment asks for as much again.
    const SEGMENT: usize = 700 << 10;
    for lowered in [false, true] {
        let (dir, engine) = limited_engine(10_000);
        let footprint = Arc::clone(engine.footprints().get("default").expect("a limit"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open the log");
        let first = node_key_entry(1, 1000, b"node:1:a", &noise(SEGMENT));
        append_durable(&mut log, vec![first]).await;

        let request = openraft::raft::AppendEntriesRequest {
            vote: Vote::new_committed(1, 0),
            prev_log_id: Some(log_id(1, 1)),
            entries: vec![node_key_entry(2, 2000, b"node:1:b", &noise(32 << 10))],
            leader_commit: None,
        };
        let reserved = reserve_entries(engine.space(), &AppendBoundary::default(), &request)
            .unwrap_or_else(|e| unreachable!("room for the entry: {e}"));
        let scratch = dir.path().join("scratch");
        let taken = take_all_room(&engine, &scratch);
        if lowered {
            footprint.set_limit(footprint.charged() / 2, 0);
            take_all_room(&engine, &scratch);
        }

        append_durable(&mut log, request.entries).await;
        drop(reserved);
        for n in 0..8 {
            log.save_vote(&Vote::new(5 + n, 1))
                .await
                .unwrap_or_else(|e| unreachable!("lowered {lowered}, vote {n}: {e}"));
            let own = Entry::new_blank(log_id(5 + n, 3 + n));
            append_durable(&mut log, vec![own]).await;
        }
        assert!(footprint.charged() <= footprint.enforced_limit());
        drop(taken);
    }
}

/// The one command openraft gives to install a snapshot stands without room
/// and completes once there is some. Bug prevented: it returned the refusal,
/// which ends openraft's state machine for good. Room coming back has the
/// command begin again within a bound, though the disk is not read meanwhile;
/// how long the install then takes is the disk's, and the log says it step by
/// step. Bug prevented: the refusal of a record the install writes was taken
/// for a full disk, and the wait slept through the room to the next reading.
#[tokio::test(flavor = "multi_thread")]
async fn an_install_command_without_room_completes_once_there_is_some() {
    log_steps();
    let mut member = full_member().await;
    let engine = Arc::clone(&member.engine);
    engine.space().set_check_interval_ms(NO_READING_MS);
    let snapshot = received(&engine, &member.bytes);
    let scratch = member.dir.path().join("scratch");
    let (begun, mut begins) = tokio::sync::watch::channel(0u32);
    member.sm.before_install = Some(Arc::new(move || begun.send_modify(|n| *n += 1)));
    let taken = take_all_room(&engine, &scratch);
    let before = room_waits();
    {
        let mut install = core::pin::pin!(member.sm.install_snapshot(&member.meta, snapshot));
        until_it_waits(before, install.as_mut()).await;

        let tried = *begins.borrow_and_update();
        give_room_back(&engine, &scratch, taken);
        until_installed(tried, &mut begins, install).await;
    }
    assert_eq!(holds(&engine), (false, true), "exactly the snapshot");
    assert!(charged(&engine) <= crate::limited_store::LIMIT);
    let applied = *member.sm.applied().lock().expect("applied");
    assert_eq!(applied, member.meta.last_log_id);
}

/// Work refused only because writes let in before it hold the room waits for
/// them: not while they stand, though no file takes their bytes yet, and not
/// past the moment they give them back, though no file gave any. Bugs
/// prevented: a retry in a loop while the writes stand, and a wait nothing
/// ends once they are gone.
#[tokio::test(flavor = "multi_thread")]
async fn a_wait_for_room_admitted_writes_hold_ends_when_they_give_it_back() {
    let member = full_member().await;
    let engine = Arc::clone(&member.engine);
    engine.space().set_check_interval_ms(NO_READING_MS);
    let footprint = Arc::clone(engine.footprints().get("default").expect("a limit"));
    let room = footprint.growth_room();
    let held = footprint
        .admit(room / 4 * 3, Admit::Recovery)
        .expect("there is room");
    let lack = {
        let probe = engine.footprints().probe_lack();
        footprint
            .admit(room / 2, Admit::Recovery)
            .expect_err("the held writes leave a quarter");
        probe.found()
    };

    let wait = crate::snapshot::InstallWait::new(&engine, member.sm.engine_work_handle(), None);
    let mut over = core::pin::pin!(wait.until_over(&lack));
    until_it_waits(room_waits(), over.as_mut()).await;
    let early = tokio::time::timeout(Duration::from_millis(100), over.as_mut()).await;
    assert!(early.is_err(), "the writes still hold the room: {early:?}");

    drop(held);
    tokio::time::timeout(Duration::from_secs(20), over)
        .await
        .expect("the writes giving the room back end the wait")
        .expect("the store is there");
}

/// Room found before the install and taken by other work before the install
/// got to it: whatever part of the install it stops, the member is marked
/// unfinished, and the same install completes once room is back.
#[tokio::test(flavor = "multi_thread")]
async fn an_install_that_runs_out_of_room_partway_is_finished_later() {
    log_steps();
    let mut stopped_after = 0;
    // From none to less than the snapshot's 2 MiB row.
    for left in [0, 64 << 10, 256 << 10, 1 << 20, 3 << 19] {
        let mut member = full_member().await;
        let engine = Arc::clone(&member.engine);
        let snapshot = received(&engine, &member.bytes);
        let scratch = member.dir.path().join("scratch");
        let taken = leave_room_once(&mut member, left);
        let (begun, mut begins) = tokio::sync::watch::channel(0u32);
        let take_room = member.sm.before_install.take().expect("set just now");
        member.sm.before_install = Some(Arc::new(move || {
            take_room();
            begun.send_modify(|n| *n += 1);
        }));
        let before = room_waits();
        let mut install = core::pin::pin!(member.sm.install_snapshot(&member.meta, snapshot));
        until_it_waits(before, install.as_mut()).await;
        let tried = *begins.borrow_and_update();
        assert!(engine.deployment().install_unfinished(), "{left}");
        stopped_after += usize::from(!engine.pending_rebuilds().expect("intents").is_empty());
        assert!(charged(&engine) <= crate::limited_store::LIMIT, "{left}");

        let charge = taken.lock().expect("taken").take().expect("taken once");
        give_room_back(&engine, &scratch, charge);
        until_installed(tried, &mut begins, install).await;
        assert_eq!(
            holds(&engine),
            (false, true),
            "{left}: exactly the snapshot"
        );
        assert!(!engine.deployment().install_unfinished(), "{left}");
        assert!(engine.pending_rebuilds().expect("intents").is_empty());
        assert!(charged(&engine) <= crate::limited_store::LIMIT, "{left}");
    }
    assert!(stopped_after > 0, "no install stopped inside a tree");
}

/// An entry the log took and has not written yet is written before a snapshot
/// install grows anything, in the room it was promised; the install then
/// waits for room of its own and completes.
/// Bug prevented: the install took the promised room, and the write met the
/// limit, which stops the log and the member with it.
#[tokio::test(flavor = "multi_thread")]
async fn an_install_leaves_the_log_the_room_of_what_it_is_writing() {
    use crate::cluster::{append_boundary::AppendBoundary, grpc_server::reserve_entries};

    // The entry the snapshot ends with. The log takes about twice as much for
    // it, its segment being charged that far ahead.
    const WRITTEN: usize = 2 << 20;
    // Less than the install takes.
    const BESIDE: u64 = 3 << 19;
    log_steps();
    let mut member = full_member().await;
    let engine = Arc::clone(&member.engine);
    engine.space().set_check_interval_ms(NO_READING_MS);
    let mut log = LogStore::open(Arc::clone(&engine)).expect("open the log");
    member.sm = member.sm.with_log(&log.oplog_handle());
    let first = node_key_entry(1, 1000, b"node:1:stale", b"x");
    append_durable(&mut log, vec![first]).await;
    let snapshot = received(&engine, &member.bytes);
    let gate = Arc::clone(&member.sm.gate);

    let footprint = engine.footprints().get("default").expect("a limit");
    let request = openraft::raft::AppendEntriesRequest {
        vote: Vote::new_committed(1, 0),
        prev_log_id: Some(log_id(1, 1)),
        entries: vec![node_key_entry(2, 2000, b"node:1:a", &noise(WRITTEN))],
        leader_commit: None,
    };
    let reserved = reserve_entries(engine.space(), &AppendBoundary::default(), &request)
        .unwrap_or_else(|e| unreachable!("room for the entry: {e}"));
    let promised = footprint.admitted();
    assert!(promised >= WRITTEN as u64, "{promised} for {WRITTEN}");
    let scratch = member.dir.path().join("scratch");
    // Leaves the log what it was promised.
    let taken = take_all_room(&engine, &scratch);
    taken.truncate_to(taken.bytes() - BESIDE);

    // The log's writer stops before its next write.
    let (stopped, stops) = std::sync::mpsc::channel::<()>();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn({
        let oplog = Arc::clone(&log.oplog);
        move || {
            let _held = oplog.lock().expect("the log runs");
            stopped.send(()).expect("the test waits");
            // Ends when the sender is dropped.
            released.recv().unwrap_or_default();
        }
    });
    stops.recv().expect("held");
    let (tx, written) = <TypeConfig as openraft::type_config::TypeConfigExt>::oneshot();
    log.append(request.entries, IOFlushed::signal(tx))
        .await
        .expect("the log takes it");

    let before = room_waits();
    {
        let mut install = core::pin::pin!(member.sm.install_snapshot(&member.meta, snapshot));
        assert!(futures_util::poll!(install.as_mut()).is_pending());
        // An install that began has the gate; let it take what room it can,
        // to its end or until it waits for more.
        let began = gate.state.try_lock().is_err();
        if began {
            let deadline = Instant::now() + Duration::from_secs(20);
            while room_waits() <= before {
                assert!(Instant::now() < deadline, "it neither waits nor ends");
                let step = tokio::time::timeout(Duration::from_millis(10), install.as_mut());
                if step.await.is_ok() {
                    break;
                }
            }
        }
        drop(release);
        holder.join().expect("the holder");
        written
            .await
            .expect("answered")
            .expect("the entry's write has the room it was promised");
        drop(reserved);
        assert!(!began, "the install began before the write");

        until_it_waits(before, install.as_mut()).await;
        give_room_back(&engine, &scratch, taken);
        tokio::time::timeout(Duration::from_secs(20), install)
            .await
            .expect("room coming back wakes the install")
            .expect("the snapshot installs");
    }
    assert_eq!(holds(&engine), (false, true), "exactly the snapshot");
    assert!(charged(&engine) <= crate::limited_store::LIMIT);
}

/// Who writes out what a refused repair left in memory, while the room is
/// still promised.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WrittenOutBy {
    Nobody,
    /// A persist of the store, which returns once it has tried.
    Persist,
    /// A persist of the repaired partition alone, which returns likewise.
    PersistPartition,
    /// A flush worker the monitor hands the sealed memtables to.
    Worker,
}

/// A partition repaired from a checkpoint leaves the room promised to the log
/// alone to its durable end: the checkpoint's rows fit beside the promise, the
/// tables of the replayed tail do not, so the repair ends refused and owed,
/// and the promised write lands. With more room the same repair gives the
/// exact rows and their position, here and after a restart.
/// Bug prevented: only the first half of the repair left the promised room,
/// and the flush of the tail took it from a write the log was let in for.
#[tokio::test(flavor = "multi_thread")]
async fn a_repair_leaves_the_log_its_room_when_the_replayed_tail_is_written() {
    refused_repair_leaves_the_promised_room(WrittenOutBy::Nobody).await;
}

/// As above, with the store persisted while the repair is owed.
/// Bug prevented: the persist wrote the rows the repair left in memory into
/// the promised room, since only the repair's own thread left it alone.
#[tokio::test(flavor = "multi_thread")]
async fn a_persist_beside_an_owed_repair_leaves_the_log_its_room() {
    refused_repair_leaves_the_promised_room(WrittenOutBy::Persist).await;
}

/// As above, with the repaired partition alone persisted.
/// Bug prevented: the rule held for a persist of the whole store and not for
/// the same tree asked for by its partition.
#[tokio::test(flavor = "multi_thread")]
async fn a_partition_persist_beside_an_owed_repair_leaves_the_log_its_room() {
    refused_repair_leaves_the_promised_room(WrittenOutBy::PersistPartition).await;
}

/// As above, with a flush worker taking up what the repair left in memory.
/// Bug prevented: as with the persist, by a thread nobody asked.
#[tokio::test(flavor = "multi_thread")]
async fn a_background_flush_beside_an_owed_repair_leaves_the_log_its_room() {
    refused_repair_leaves_the_promised_room(WrittenOutBy::Worker).await;
}

/// The member-local journal is due a compaction by the commit points alone
/// while the Schema tree, which holds a record of it, is owed a repair whose
/// replayed tail has no room but that promised to an admitted write.
/// Bug prevented: the compaction wrote the tail out into the promised room, or
/// its refusal failed the commit point already recorded, which stopped the
/// writer of the consensus log for good.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_local_compaction_beside_an_owed_repair_leaves_the_log_its_room() {
    use openraft::entry::RaftEntry;

    /// The entry at `index` is committed: the log's writer records it in the
    /// member-local journal. Waited for each time, as one still queued is
    /// replaced by the next.
    async fn commit_point(log: &mut LogStore, index: u64) {
        let point = Some(log_id(1, index));
        log.save_committed(point).await.expect("queued");
        assert_eq!(log.read_committed().await.expect("recorded"), point);
    }

    const PROMISED: u64 = 8 << 20;
    // More than the checkpoint's rows take, less than the tail does.
    const BESIDE: u64 = 2 << 20;
    const TAIL: usize = 4 << 20;
    // More records than the open and the guard write.
    const EVERY: u64 = 16;
    // Sixteen intervals make a deferred record compact the journal itself.
    const OVERDUE: u64 = 16 * EVERY;
    let schema_row = |index: u64, key: &[u8], value: Vec<u8>| {
        Entry::new_normal(
            log_id(1, index),
            Request::single(RaftProposal {
                id: coordinode_core::txn::proposal::ProposalId::from_raw(index),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Schema,
                    key: key.to_vec(),
                    value,
                }],
                commit_ts: Timestamp::from_raw(index * 1000),
                start_ts: Timestamp::from_raw(index * 1000 - 1),
                bypass_rate_limiter: false,
            }),
        )
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = limited_config(dir.path());
    // Only the compaction under test writes tables.
    config.flush_workers = 0;
    config.compaction_workers = 0;
    config.max_memtable_age_secs = 0;
    config.endpoints[0].recovery_reserve_bytes = Some(16 << 20);
    config.local_journal_compact_entries = EVERY;
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    let mut log = LogStore::open(Arc::clone(&engine)).expect("log");
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    let membership = openraft::Membership::new(
        vec![std::collections::BTreeSet::from([1])],
        std::collections::BTreeMap::from([(1, MemberNode::new("http://node-1".into(), None))]),
    )
    .expect("a uniform configuration");
    let first = vec![
        Entry::new_membership(log_id(1, 0), membership),
        schema_row(1, b"zz:b", b"b1".to_vec()),
    ];
    append_durable(&mut log, first.clone()).await;
    apply_entries(&mut sm, first).await;
    let ckpt_root = tempfile::tempdir().expect("tempdir");
    let ckpt = ckpt_root.path().join("c");
    checkpoint_off_runtime(&engine, &ckpt).await;
    // The member's own guard, durable in its journal alone.
    let flushes = engine.memtable_flushes();
    engine.begin_index_transfer().expect("guard");
    assert_eq!(engine.memtable_flushes(), flushes, "compacted already");
    let tail = vec![schema_row(2, b"zz:a", noise(TAIL))];
    append_durable(&mut log, tail.clone()).await;
    apply_entries(&mut sm, tail).await;

    let entries = log.oplog_handle();
    let repair = || {
        let (engine, entries, ckpt) = (Arc::clone(&engine), entries.clone(), ckpt.clone());
        tokio::task::spawn_blocking(move || {
            rebuild_partition_from_checkpoint(&engine, &entries, &ckpt, Partition::Schema)
        })
    };
    let schema = engine.tree_id(Partition::Schema);
    let segments = || -> std::collections::BTreeSet<std::path::PathBuf> {
        std::fs::read_dir(dir.path().join("local-journal").join("0"))
            .expect("the local journal")
            .map(|entry| entry.expect("entry").path())
            .collect()
    };
    let footprint = Arc::clone(engine.footprints().get("default").expect("a limit"));
    let promised = footprint
        .admit(PROMISED, Admit::Recovery)
        .expect("room for the write");
    footprint.set_limit(footprint.committed() + BESIDE, 0);
    let refused = repair().await.expect("repair task");
    let refused = refused.expect_err("the tail's tables fit only in the promised room");
    assert!(
        refused.to_string().contains("capacity exhausted"),
        "{refused}"
    );
    assert_eq!(engine.pending_rebuilds().expect("intents"), [schema]);

    // The journal falls overdue. How many records it held is not known here,
    // so a whole overdue count of them is written.
    let kept = segments();
    let flushes = engine.memtable_flushes();
    for _ in 0..OVERDUE {
        commit_point(&mut log, 2).await;
    }
    assert!(
        engine.memtable_flushes() > flushes,
        "no compaction was tried"
    );
    // The write has what it was promised.
    drop(promised);
    let landed = engine
        .footprints()
        .file(&dir.path().join("landed"))
        .expect("a charge");
    landed.grow_to(PROMISED).expect("the promised room");
    // Nor did the refusal stop the writer of the log.
    let next = vec![schema_row(3, b"zz:c", b"c1".to_vec())];
    append_durable(&mut log, next.clone()).await;
    let after = segments();
    assert!(kept.is_subset(&after), "{kept:?} purged: {after:?}");
    // Tried again an interval later, not with each record.
    let tried = engine.memtable_flushes();
    commit_point(&mut log, 2).await;
    commit_point(&mut log, 2).await;
    assert!(
        engine.memtable_flushes() <= tried + 1,
        "every commit point tries the whole compaction again"
    );

    // With room again the ordinary compaction goes through by itself.
    footprint.set_limit(crate::limited_store::LIMIT, 0);
    repair()
        .await
        .expect("repair task")
        .expect("room for the tail");
    for _ in 0..OVERDUE {
        commit_point(&mut log, 3).await;
    }
    apply_entries(&mut sm, next).await;
    assert!(
        kept.is_disjoint(&segments()),
        "the journal is compacted once there is room"
    );
    let whole = |engine: &StorageEngine| {
        let read = |key: &[u8]| {
            let row = engine.get(Partition::Schema, key).expect("get");
            row.map(|row| row.to_vec())
        };
        assert_eq!(read(b"zz:b").as_deref(), Some(&b"b1"[..]));
        assert!(read(b"zz:a") == Some(noise(TAIL)), "the tail");
        assert_eq!(read(b"zz:c").as_deref(), Some(&b"c1"[..]));
        assert!(engine.index_transfer_pending().expect("guard"), "the guard");
        assert!(engine.pending_rebuilds().expect("intents").is_empty());
    };
    whole(&engine);

    drop((sm, log, entries, footprint, landed, engine));
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    whole(&engine);
    let mut log = LogStore::open(engine).expect("reopen the log");
    let point = log.read_committed().await.expect("commit point");
    assert_eq!(point, Some(log_id(1, 3)));
}

async fn refused_repair_leaves_the_promised_room(by: WrittenOutBy) {
    use openraft::entry::RaftEntry;

    const PROMISED: u64 = 8 << 20;
    // More than the checkpoint's rows take, less than the tail does.
    const BESIDE: u64 = 2 << 20;
    const TAIL: usize = 4 << 20;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = limited_config(dir.path());
    // The live tree writes no tables, so it gives back no room of its own:
    // nothing is due by age, and a memtable is due by size at half the
    // reserve, past the tail.
    config.flush_workers = usize::from(by == WrittenOutBy::Worker);
    config.compaction_workers = 0;
    config.max_memtable_age_secs = 0;
    config.endpoints[0].recovery_reserve_bytes = Some(16 << 20);
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    let mut log = LogStore::open(Arc::clone(&engine)).expect("log");
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    let membership = openraft::Membership::new(
        vec![std::collections::BTreeSet::from([1])],
        std::collections::BTreeMap::from([(1, MemberNode::new("http://node-1".into(), None))]),
    )
    .expect("a uniform configuration");
    let first = vec![
        Entry::new_membership(log_id(1, 0), membership),
        node_key_entry(1, 1000, b"node:1:b", b"b1"),
    ];
    append_durable(&mut log, first.clone()).await;
    apply_entries(&mut sm, first).await;
    let ckpt_root = tempfile::tempdir().expect("tempdir");
    let ckpt = ckpt_root.path().join("c");
    checkpoint_off_runtime(&engine, &ckpt).await;
    let tail = vec![node_key_entry(2, 2000, b"node:1:a", &noise(TAIL))];
    append_durable(&mut log, tail.clone()).await;
    apply_entries(&mut sm, tail).await;
    // Neither the checkpoint nor the log has it: gone once the tree is
    // replaced.
    engine
        .put(Partition::Node, b"node:1:stale", b"x")
        .expect("put");

    let repair = || {
        let (engine, oplog, ckpt) = (Arc::clone(&engine), log.oplog_handle(), ckpt.clone());
        tokio::task::spawn_blocking(move || {
            rebuild_partition_from_checkpoint(&engine, &oplog, &ckpt, Partition::Node)
        })
    };
    let read = |engine: &StorageEngine, key: &[u8]| {
        let row = engine.get(Partition::Node, key).expect("get");
        row.map(|row| row.to_vec())
    };
    let node = engine.tree_id(Partition::Node);
    let footprint = Arc::clone(engine.footprints().get("default").expect("a limit"));
    let promised = footprint
        .admit(PROMISED, Admit::Recovery)
        .expect("room for the write");
    footprint.set_limit(footprint.committed() + BESIDE, 0);
    // How the last flush of the tail by a worker ended. One that landed less
    // wrote a memtable sealed before the tail was in it; the monitor asks for
    // the next one then.
    let ended = tokio::sync::watch::Sender::new(None::<Result<u64, String>>);
    engine.on_background_flush(Box::new({
        let ended = ended.clone();
        move |tree, outcome| {
            if tree == node && !matches!(outcome, Ok(landed) if landed < TAIL as u64) {
                ended.send_replace(Some(outcome));
            }
        }
    }));

    let refused = repair().await.expect("repair task");

    let written_out = match by {
        WrittenOutBy::Nobody => None,
        WrittenOutBy::Persist => Some(engine.persist().map_err(|e| e.to_string())),
        WrittenOutBy::PersistPartition => {
            let persisted = engine.persist_partition(Partition::Node);
            Some(persisted.map_err(|e| e.to_string()))
        }
        WrittenOutBy::Worker => {
            // One refused while the repair ran is not the one asked for here;
            // tables that landed then leave this one nothing to write.
            ended.send_if_modified(|ended| {
                let refused = matches!(ended, Some(Err(_)));
                if refused {
                    *ended = None;
                }
                refused
            });
            let mut outcome = ended.subscribe();
            engine.footprints().squeeze();
            let outcome = outcome.wait_for(Option::is_some);
            let outcome = tokio::time::timeout(Duration::from_secs(20), outcome)
                .await
                .expect("no worker took up the memtables")
                .expect("the sender is here")
                .clone();
            outcome.map(|outcome| outcome.map(|_landed| ()))
        }
    };

    // Whatever the repair answered, and whoever wrote after it, the write has
    // what it was promised.
    drop(promised);
    let landed = engine
        .footprints()
        .file(&dir.path().join("landed"))
        .expect("a charge");
    landed.grow_to(PROMISED).expect("the promised room");
    let refused = refused.expect_err("the tail's tables fit only in the promised room");
    assert!(
        refused.to_string().contains("capacity exhausted"),
        "{refused}"
    );
    if let Some(written_out) = written_out {
        let e = written_out.expect_err("the tail fits only in the promised room");
        // A worker's refusal comes as the endpoint gave it.
        assert!(
            e.contains("capacity exhausted") || e.contains("footprint limit reached"),
            "{e}"
        );
    }
    assert_eq!(
        read(&engine, b"node:1:stale"),
        None,
        "refused past the replacement"
    );
    assert_eq!(engine.pending_rebuilds().expect("intents"), [node]);

    footprint.set_limit(crate::limited_store::LIMIT, 0);
    repair()
        .await
        .expect("repair task")
        .expect("room for the tail");
    let whole = |engine: &StorageEngine| {
        assert_eq!(read(engine, b"node:1:b").as_deref(), Some(&b"b1"[..]));
        assert!(read(engine, b"node:1:a") == Some(noise(TAIL)), "the tail");
        assert_eq!(read(engine, b"node:1:stale"), None);
        assert!(engine.pending_rebuilds().expect("intents").is_empty());
        let base = engine.raft_coverage().expect("coverage").base_of(node);
        assert_eq!(base, Some(3), "through entry 2");
    };
    whole(&engine);

    drop((sm, log, footprint, landed, engine));
    whole(&StorageEngine::open(&config).expect("reopen"));
}

/// An install behind a log that stopped with an entry it never wrote ends
/// with that, and replaces nothing: the entry may have been acknowledged by
/// nobody, but the log cannot say so.
/// Bug prevented: a stopped log releases its waiters as a written one does,
/// and the install went on.
#[tokio::test(flavor = "multi_thread")]
async fn an_install_behind_a_stopped_log_replaces_nothing() {
    use crate::cluster::{append_boundary::AppendBoundary, grpc_server::reserve_entries};

    let mut member = full_member().await;
    let engine = Arc::clone(&member.engine);
    let mut log = LogStore::open(Arc::clone(&engine)).expect("open the log");
    member.sm = member.sm.with_log(&log.oplog_handle());
    let first = node_key_entry(1, 1000, b"node:1:stale", b"x");
    append_durable(&mut log, vec![first]).await;
    let snapshot = received(&engine, &member.bytes);
    let request = openraft::raft::AppendEntriesRequest {
        vote: Vote::new_committed(1, 0),
        prev_log_id: Some(log_id(1, 1)),
        // The entry the snapshot ends with.
        entries: vec![node_key_entry(2, 2000, b"node:1:a", &noise(2 << 20))],
        leader_commit: None,
    };
    let _reserved = reserve_entries(engine.space(), &AppendBoundary::default(), &request)
        .unwrap_or_else(|e| unreachable!("room for the entry: {e}"));
    log.oplog.lock().expect("oplog").fail_writes();
    let (tx, written) = <TypeConfig as openraft::type_config::TypeConfigExt>::oneshot();
    log.append(request.entries, IOFlushed::signal(tx))
        .await
        .expect("the log takes it");
    written
        .await
        .expect("answered")
        .expect_err("the write fails");

    let install = member.sm.install_snapshot(&member.meta, snapshot);
    let stopped = tokio::time::timeout(Duration::from_secs(20), install)
        .await
        .expect("a stopped log ends the wait")
        .expect_err("the entry was never written");
    assert!(stopped.to_string().contains("the log stopped"), "{stopped}");
    assert_eq!(holds(&engine), (true, false), "what stood before");
    assert!(!engine.deployment().install_unfinished());
}

/// An install that ran out of room at its second tree leaves the first
/// replaced and the second as it was. A read that passed its fence before
/// the install began and binds its view now sees neither together: the
/// replaced tree refuses the view, the other answers what stood before. What
/// needs every tree at one position is refused meanwhile, the log keeps what
/// the old trees still need, and once room is back the install finishes and
/// a view sees all of it.
#[tokio::test(flavor = "multi_thread")]
async fn an_install_stopped_between_two_trees_shows_no_view_of_both() {
    const EDGE: &[u8] = b"edgeprop:1:a";
    let node = |value| capture_entry(1, 1000, PartitionId::Node, b"node:1:a", value, 0);
    let edge = |value| capture_entry(2, 2000, PartitionId::EdgeProp, EDGE, value, 0);
    let big = noise(2 << 20);
    let own = vec![node(b"old"), edge(b"old")];
    let theirs = vec![
        node(b"new"),
        edge(&big),
        capture_entry(3, 3000, PartitionId::Node, b"node:1:b", b"new", 0),
    ];
    let mut member = limited_member(own, theirs).await;
    let engine = Arc::clone(&member.engine);
    let needed = engine.raft_log_needed_from().expect("the log's need");
    let snapshot = received(&engine, &member.bytes);
    let scratch = member.dir.path().join("scratch");
    // Enough for the small trees, not for the big one.
    let taken = leave_room_once(&mut member, 3 << 19);
    let before = room_waits();
    let mut install = core::pin::pin!(member.sm.install_snapshot(&member.meta, snapshot));
    until_it_waits(before, install.as_mut()).await;

    let now = |part, key: &[u8]| engine.get(part, key).expect("get").map(|v| v.to_vec());
    assert_eq!(
        now(Partition::Node, b"node:1:a").as_deref(),
        Some(b"new".as_slice()),
        "the scenario needs the first tree replaced"
    );
    assert_eq!(
        now(Partition::EdgeProp, EDGE).as_deref(),
        Some(b"old".as_slice()),
        "and the second not"
    );
    let view = engine.snapshot();
    let replaced = engine.snapshot_get(&view, Partition::Node, b"node:1:a");
    assert!(
        matches!(replaced, Err(StorageError::SnapshotOutsideRetention { .. })),
        "{replaced:?}"
    );
    let kept = engine
        .snapshot_get(&view, Partition::EdgeProp, EDGE)
        .expect("a tree not replaced yet answers");
    assert_eq!(kept.as_deref(), Some(b"old".as_slice()));

    let cut = tokio::task::spawn_blocking({
        let engine = Arc::clone(&engine);
        move || {
            let fence = engine.raft_fence().expect("a state machine runs");
            fence.with_applies_paused(&mut |_, _| Ok(()))
        }
    })
    .await
    .expect("join");
    assert!(
        matches!(cut, Err(StorageError::CutNotReady { .. })),
        "{cut:?}"
    );
    assert_eq!(
        engine.raft_log_needed_from().expect("the log's need"),
        needed,
        "no tree still at the old state loses its log"
    );

    let charge = taken.lock().expect("taken").take().expect("taken once");
    give_room_back(&engine, &scratch, charge);
    tokio::time::timeout(Duration::from_secs(20), install)
        .await
        .expect("room coming back wakes the install")
        .expect("the snapshot installs");
    let view = engine.snapshot();
    let at = |part, key: &[u8]| {
        let value = engine.snapshot_get(&view, part, key).expect("a view");
        value.map(|v| v.to_vec())
    };
    assert_eq!(
        at(Partition::Node, b"node:1:a").as_deref(),
        Some(b"new".as_slice())
    );
    assert_eq!(at(Partition::EdgeProp, EDGE), Some(big));
}

/// Installing a received store by a direct call is whole by itself: once it
/// succeeds new views show the snapshot and the writes after it. One that
/// ran out of room keeps new views below what it replaced until the same
/// call succeeds. Bug prevented: the call returned success with every later
/// view held below it until the store was opened again.
#[tokio::test(flavor = "multi_thread")]
async fn a_direct_install_lets_views_stand_above_it_once_it_succeeds() {
    for short in [false, true] {
        let member = full_member().await;
        let engine = Arc::clone(&member.engine);
        let SnapshotData::Received(snapshot) = received(&engine, &member.bytes) else {
            unreachable!("received");
        };
        let last = member.meta.last_log_id.expect("the snapshot has entries");
        let payload = rmp_serde::to_vec(&last).expect("encode");
        let install = || {
            tokio::task::block_in_place(|| {
                crate::snapshot::install_received(&engine, &snapshot, last.index + 1, &payload)
            })
        };
        if short {
            let scratch = member.dir.path().join("scratch");
            let taken = take_all_room(&engine, &scratch);
            // Less than the snapshot's 2 MiB row.
            taken.truncate_to(taken.bytes() - (1 << 20));
            let refused = install().expect_err("no room for the big row");
            assert_eq!(refused.kind(), io::ErrorKind::StorageFull, "{refused}");
            assert!(engine.deployment().install_unfinished());
            give_room_back(&engine, &scratch, taken);
        }
        install().expect("the snapshot installs");
        assert!(!engine.deployment().install_unfinished(), "short: {short}");

        let at_view = |key: &[u8]| {
            let value = engine.snapshot_get(&engine.snapshot(), Partition::Node, key);
            value.expect("a view").map(|v| v.to_vec())
        };
        assert_eq!(at_view(b"node:1:b").as_deref(), Some(b"b1".as_slice()));
        assert_eq!(at_view(b"node:1:stale"), None, "short: {short}");
        engine
            .put(Partition::Node, b"node:1:after", b"v")
            .expect("write");
        assert_eq!(at_view(b"node:1:after").as_deref(), Some(b"v".as_slice()));
    }
}

/// Two installs of one store, the second begun before the first let views
/// stand above it: the first one's end never lets go of what the second
/// holds, nor the second's end of what the first does. Bug prevented: the
/// second install found the first one's hold and counted on it, the first
/// then released it, and views stood above a half-replaced store.
#[tokio::test(flavor = "multi_thread")]
async fn an_install_never_releases_the_views_another_one_holds() {
    for second_fails in [true, false] {
        let member = full_member().await;
        let engine = Arc::clone(&member.engine);
        let deployment = engine.deployment();
        let last = member.meta.last_log_id.expect("the snapshot has entries");
        let payload = rmp_serde::to_vec(&last).expect("encode");
        let copy = || match received(&engine, &member.bytes) {
            SnapshotData::Received(copy) => copy,
            _ => unreachable!("received"),
        };
        let (first, second) = (copy(), copy());
        let direct = || {
            tokio::task::block_in_place(|| {
                crate::snapshot::install_received(&engine, &second, last.index + 1, &payload)
            })
        };

        // The first is the state machine's: whole, its position to publish.
        tokio::task::block_in_place(|| {
            let next = last.index + 1;
            let members = encode_membership(&SnapshotMembership {
                next,
                installed: member.meta.last_membership.clone(),
                before: StoredMembership::default(),
            })
            .expect("encode");
            crate::snapshot::install_received_unpublished(
                &engine, &first, next, &payload, None, &members,
            )
        })
        .expect("the first installs");
        let held = engine.snapshot();

        if second_fails {
            let scratch = member.dir.path().join("scratch");
            let taken = take_all_room(&engine, &scratch);
            // Less than the snapshot's 2 MiB row.
            taken.truncate_to(taken.bytes() - (1 << 20));
            let refused = direct().expect_err("no room for the big row");
            assert_eq!(refused.kind(), io::ErrorKind::StorageFull, "{refused}");
            deployment.publish_install();
            assert!(
                deployment.install_unfinished(),
                "the second install stopped partway"
            );
            assert_eq!(engine.snapshot(), held, "views stay below it");
            give_room_back(&engine, &scratch, taken);
            direct().expect("the second installs");
        } else {
            direct().expect("the second installs");
            assert!(
                deployment.install_unfinished(),
                "the first one's position is not published"
            );
            assert_eq!(engine.snapshot(), held, "views stay below it");
            deployment.publish_install();
        }
        assert!(!deployment.install_unfinished(), "both are over");
        let view = engine.snapshot();
        let row = engine.snapshot_get(&view, Partition::Node, b"node:1:b");
        assert_eq!(
            row.expect("a view").as_deref(),
            Some(b"b1".as_slice()),
            "second_fails: {second_fails}"
        );
    }
}

/// A direct install is over before the next one can begin: one started while
/// the first still replaces trees, which then runs out of room, leaves the
/// store unfinished. Bug prevented: the first install released views after
/// the second had begun, and the second's failure went unnoticed.
#[tokio::test(flavor = "multi_thread")]
async fn a_direct_install_is_over_before_the_next_one_begins() {
    let member = full_member().await;
    let engine = Arc::clone(&member.engine);
    let last = member.meta.last_log_id.expect("the snapshot has entries");
    let payload = rmp_serde::to_vec(&last).expect("encode");
    let copy = || match received(&engine, &member.bytes) {
        SnapshotData::Received(copy) => copy,
        _ => unreachable!("received"),
    };
    let (first, second) = (copy(), copy());
    let next = last.index + 1;
    let scratch = member.dir.path().join("scratch");

    let taken = tokio::task::block_in_place(|| {
        std::thread::scope(|scope| {
            let mut started = None;
            let finish = |deployment: &coordinode_storage::engine::core::Deployment| {
                let taken = take_all_room(&engine, &scratch);
                // Less than the snapshot's 2 MiB row.
                taken.truncate_to(taken.bytes() - (1 << 20));
                let other = scope
                    .spawn(|| crate::snapshot::install_received(&engine, &second, next, &payload));
                started = Some((other, taken));
                deployment.finish_install();
            };
            crate::snapshot::replace_with_received(
                &engine, &first, next, &payload, None, None, finish,
            )
            .expect("the first installs");
            let (other, taken) = started.expect("the first install finished");
            let refused = other.join().expect("join").expect_err("no room");
            assert_eq!(refused.kind(), io::ErrorKind::StorageFull, "{refused}");
            taken
        })
    });
    assert!(engine.deployment().install_unfinished());

    give_room_back(&engine, &scratch, taken);
    tokio::task::block_in_place(|| {
        crate::snapshot::install_received(&engine, &second, next, &payload)
    })
    .expect("the second installs");
    assert!(!engine.deployment().install_unfinished());
    assert_eq!(holds(&engine), (false, true), "exactly the snapshot");
}

/// A member that shuts down while a snapshot waits for room ends the wait,
/// lets go of the store, and leaves what it held whole.
#[tokio::test(flavor = "multi_thread")]
async fn a_shutdown_ends_the_wait_for_room() {
    let mut member = full_member().await;
    let engine = Arc::clone(&member.engine);
    let (closing, closed) = tokio::sync::watch::channel(false);
    member.sm = member
        .sm
        .with_closing(crate::cluster::network::Closing::new(closed));
    let snapshot = received(&engine, &member.bytes);
    let _taken = take_all_room(&engine, &member.dir.path().join("scratch"));
    let refused = {
        let mut install = core::pin::pin!(member.sm.install_snapshot(&member.meta, snapshot));
        until_it_waits(0, install.as_mut()).await;
        closing.send_replace(true);
        tokio::time::timeout(Duration::from_secs(10), install)
            .await
            .expect("the shutdown ends the wait")
            .expect_err("the install did not finish")
    };
    assert_eq!(refused.kind(), io::ErrorKind::Interrupted, "{refused}");
    assert_eq!(holds(&engine), (true, false), "the old state stands whole");
    let work = member.sm.engine_work_handle();
    drop(member.sm);
    assert!(work.wait_idle(Duration::from_secs(10)).await);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_power_cut_inside_a_partition_install_is_repaired_by_installing_again() {
    use lsm_tree::fs::FaultOp;
    for op in [FaultOp::Write, FaultOp::SyncAll, FaultOp::SyncData] {
        let mut skip = 0;
        while install_cut_at(op, skip).await {
            skip += 1;
        }
    }
}

#[test]
fn captures_a_crash_left_behind_are_cleared_on_open() {
    // A partition capture lives only as long as the copy that made it, and
    // a received snapshot only until it installs; one a crash interrupted
    // would otherwise hold its files, and their disk space, for good.
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    // Captures are left in a directory an engine already opened.
    drop(StorageEngine::open(&config).expect("first open"));
    let partition_capture = dir.path().join("partition-capture").join("node-1");
    // A snapshot received from a leader and never installed.
    let snapshot_capture = dir.path().join("raft-snapshot").join("1.recv");
    std::fs::create_dir_all(&partition_capture).expect("mkdir");
    std::fs::create_dir_all(&snapshot_capture).expect("mkdir");

    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    assert!(!partition_capture.exists());
    let _sm = CoordinodeStateMachine::new(engine).expect("open state machine");
    assert!(!snapshot_capture.exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_rebuild_the_log_cannot_complete_changes_nothing() {
    // The checkpoint's Counter tree lacks entries 1..=3, and the log no
    // longer holds them. Rebuilding would lose them: the rebuild refuses
    // before it clears anything.
    let (_dir, engine) = test_engine();
    let store = LogStore::open(Arc::clone(&engine)).unwrap();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    let ckpt_root = tempfile::tempdir().unwrap();
    let ckpt = ckpt_root.path().join("c");
    checkpoint_off_runtime(&engine, &ckpt).await;
    apply_entries(
        &mut sm,
        (1..=3).map(|i| two_tree_merge_entry(i, 1000 * i)).collect(),
    )
    .await;
    let key = b"counter:degree:1";
    let before = engine.get(Partition::Counter, key).unwrap();

    let log = store.oplog_handle();
    let rebuilder = Arc::clone(&engine);
    let err = tokio::task::spawn_blocking(move || {
        rebuild_partition_from_checkpoint(&rebuilder, &log, &ckpt, Partition::Counter)
    })
    .await
    .expect("rebuild task")
    .expect_err("the log lacks what the checkpoint needs");
    assert!(err.to_string().contains("no longer holds"), "{err}");
    assert_eq!(engine.get(Partition::Counter, key).unwrap(), before);
    assert!(engine.pending_rebuilds().unwrap().is_empty());
}

/// The deployment tree, which keeps the closure ledger, rebuilt from a
/// checkpoint holds the closure records of the entries the rebuild replays
/// from the log, not only the checkpoint's: after the rebuild and a restart
/// every position answers its own commit ceiling, and the neighbouring
/// Schema tree is left as it was. Replaying only the proposals left the
/// replayed positions answered with the checkpoint's last ceiling.
#[tokio::test(flavor = "multi_thread")]
async fn a_deployment_rebuilt_from_a_checkpoint_keeps_the_replayed_ceilings() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = open_dir(dir.path());
    let mut log = LogStore::open(Arc::clone(&engine)).unwrap();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    // A group's history starts with its initial membership at entry 0, as
    // openraft initializes it; the data entries follow from 1. The rebuild
    // reads the log from the checkpoint's base, 0.
    use openraft::entry::RaftEntry;
    let membership = openraft::Membership::new(
        vec![std::collections::BTreeSet::from([1])],
        std::collections::BTreeMap::from([(1, MemberNode::new("http://node-1".into(), None))]),
    )
    .expect("a uniform configuration");
    let initial = Entry::new_membership(log_id(1, 0), membership);
    let first: Vec<Entry> = std::iter::once(initial)
        .chain((1..=3).map(|i| two_tree_merge_entry(i, 1000 * i)))
        .collect();
    append_durable(&mut log, first.clone()).await;
    apply_entries(&mut sm, first).await;
    let ckpt_root = tempfile::tempdir().unwrap();
    let ckpt = ckpt_root.path().join("c");
    checkpoint_off_runtime(&engine, &ckpt).await;
    let later: Vec<Entry> = (4..=6).map(|i| two_tree_merge_entry(i, 1000 * i)).collect();
    append_durable(&mut log, later.clone()).await;
    apply_entries(&mut sm, later).await;
    // The empty prefix through the membership commits nothing.
    let ceilings: Vec<u64> = (0..=6)
        .map(|i| engine.commit_ceiling_through(i).expect("ceiling"))
        .collect();
    assert_eq!(ceilings, [0, 1000, 2000, 3000, 4000, 5000, 6000]);
    let schema = schema_rows(&engine);

    rebuild(&engine, log.oplog_handle(), &ckpt, Partition::Deployment).await;
    for (i, ceiling) in (0..=6).zip(&ceilings) {
        assert_eq!(
            engine.commit_ceiling_through(i).expect("ceiling"),
            *ceiling,
            "position {i} after the rebuild"
        );
    }
    assert_eq!(schema_rows(&engine), schema, "the neighbouring Schema rows");

    // Every owner of the store closes; the reopened store reads the ledger
    // from the rebuilt tree alone.
    drop(sm);
    drop(log);
    engine.persist().expect("persist");
    drop(engine);
    let engine = open_dir(dir.path());
    let _log = LogStore::open(Arc::clone(&engine)).unwrap();
    let _sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("reopen");
    for (i, ceiling) in (0..=6).zip(&ceilings) {
        assert_eq!(
            engine.commit_ceiling_through(i).expect("ceiling"),
            *ceiling,
            "position {i} after the store reopened"
        );
    }
    assert_eq!(
        schema_rows(&engine),
        schema,
        "the neighbouring Schema rows after the store reopened"
    );
}

/// A member's seat follows the membership its state machine installs: none
/// before a membership names it, seated once one binds its number to its own
/// identity, unseated when it is removed and while the number is bound to
/// another identity (a replacement under the same number), and read again
/// from the stored membership when the store reopens. The seat is what a routed client
/// command is admitted by, so a member removed or not yet joined runs none.
#[tokio::test(flavor = "multi_thread")]
async fn the_membership_seat_follows_the_installed_membership() {
    use openraft::entry::RaftEntry;
    let identity = |name: &str| {
        crate::member::MemberIdentity::from(&coordinode_wire::peer::PeerIdentity::Spiffe(
            coordinode_wire::peer::SpiffeId::parse(&format!("spiffe://td.test/{name}"))
                .expect("id"),
        ))
    };
    let membership = |members: &[(u64, &str)]| {
        openraft::Membership::new(
            vec![members.iter().map(|(id, _)| *id).collect()],
            members
                .iter()
                .map(|(id, name)| {
                    (
                        *id,
                        MemberNode::new(format!("http://node-{id}"), Some(identity(name))),
                    )
                })
                .collect::<std::collections::BTreeMap<_, _>>(),
        )
        .expect("a uniform configuration")
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = open_dir(dir.path());
    let mut log = LogStore::open(Arc::clone(&engine)).unwrap();
    let seat = MembershipSeat::new(2, identity("b"));
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine))
        .expect("open")
        .with_seat(Arc::clone(&seat));
    assert!(!seat.seated(), "no membership installed yet");

    let steps = [
        (vec![(1, "a")], false, "a membership without node 2"),
        (
            vec![(1, "a"), (2, "b")],
            true,
            "node 2 bound to its own identity",
        ),
        (vec![(1, "a")], false, "node 2 removed"),
        (
            vec![(1, "a"), (2, "c")],
            false,
            "node 2 given to another identity",
        ),
    ];
    for (index, (members, seated, why)) in (0u64..).zip(steps) {
        let entry = Entry::new_membership(log_id(1, index), membership(&members));
        append_durable(&mut log, vec![entry.clone()]).await;
        // Appended alone, the membership binds nobody new: only its
        // installation by the state machine does.
        if index == 1 {
            assert_eq!(
                seat.decide(|installed| installed.member_of(&identity("b"))),
                None,
                "appended, not applied"
            );
        }
        apply_entries(&mut sm, vec![entry]).await;
        // The seat and every binding come from the one membership installed:
        // each identity it records is bound to its number, and no other.
        seat.decide(|installed| {
            assert_eq!(installed.seated(), seated, "{why}");
            for name in ["a", "b", "c"] {
                let bound = members
                    .iter()
                    .find(|(_, member)| *member == name)
                    .map(|(id, _)| *id);
                assert_eq!(installed.member_of(&identity(name)), bound, "{why}: {name}");
                if let Some(id) = bound {
                    assert!(installed.binds(id, &identity(name)), "{why}: {name}");
                }
            }
        });
    }

    drop(sm);
    drop(log);
    engine.persist().expect("persist");
    drop(engine);
    let engine = open_dir(dir.path());
    let _log = LogStore::open(Arc::clone(&engine)).unwrap();
    // On the same stored membership, the removed identity is not seated and
    // the one now holding the number is.
    let removed = MembershipSeat::new(2, identity("b"));
    let holding = MembershipSeat::new(2, identity("c"));
    let sm = CoordinodeStateMachine::new(Arc::clone(&engine))
        .expect("reopen")
        .with_seat(Arc::clone(&removed));
    assert!(!removed.seated(), "the removed identity after reopen");
    drop(sm);
    let _sm = CoordinodeStateMachine::new(Arc::clone(&engine))
        .expect("reopen")
        .with_seat(Arc::clone(&holding));
    assert!(holding.seated(), "the stored membership seats its holder");
}

/// A proposal handed over again after its first attempt got no answer in
/// time sits in the log twice. Its apply skips the repeat and marks that unit
/// as one that took no effect, so a reader of the raw log delivers the
/// proposal once: a change stream follows the history applied, not the
/// protocol's repeats. The mark was missing, and the tailer delivered both.
#[tokio::test(flavor = "multi_thread")]
async fn a_repeated_proposal_is_marked_and_read_once() {
    use coordinode_storage::oplog::tailer::{CdcFilters, OplogTailer, ResumeToken};
    use openraft::entry::RaftEntry;
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = open_dir(dir.path());
    let mut log = LogStore::open(Arc::clone(&engine)).unwrap();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    let membership = openraft::Membership::new(
        vec![std::collections::BTreeSet::from([1])],
        std::collections::BTreeMap::from([(1, MemberNode::new("http://node-1".into(), None))]),
    )
    .expect("a uniform configuration");
    let first = two_tree_merge_entry(1, 1_000);
    let openraft::entry::EntryPayload::Normal(request) = &first.payload else {
        unreachable!("a normal entry");
    };
    let repeat = Entry::new_normal(log_id(1, 2), request.clone());
    let entries = vec![
        Entry::new_membership(log_id(1, 0), membership),
        first,
        repeat,
    ];
    append_durable(&mut log, entries.clone()).await;
    apply_entries(&mut sm, entries).await;

    let degree = engine
        .get(Partition::Counter, b"counter:degree:1")
        .expect("read")
        .expect("applied");
    assert_eq!(degree.as_ref(), 1i64.to_le_bytes(), "applied once");
    let at = |index| coordinode_core::txn::operation::LogPosition { index, sub: 0 };
    assert!(
        !coordinode_storage::engine::operations::unit_skipped(&engine, at(1)).expect("mark"),
        "the first hand-over took effect"
    );
    assert!(
        coordinode_storage::engine::operations::unit_skipped(&engine, at(2)).expect("mark"),
        "the repeat is marked as taking no effect"
    );

    let dirs = raft_oplog_dirs(&engine, 0).expect("oplog dirs");
    let mut tailer = OplogTailer::new(&dirs.all, ResumeToken::from_start(0))
        .expect("tailer")
        .with_unit_decisions(coordinode_storage::engine::operations::unit_decisions(
            Arc::clone(engine.deployment()),
        ));
    let read = tailer
        .read_next(100, &CdcFilters::default(), 3)
        .expect("read the log");
    let carrying: Vec<u64> = read
        .iter()
        .filter(|(entry, _)| {
            entry
                .ops
                .iter()
                .any(|op| !matches!(op, OplogOp::RaftEntry { .. }))
        })
        .map(|(entry, _)| entry.index)
        .collect();
    assert_eq!(carrying, [1], "the proposal is read once: {read:?}");
}

/// A proposal bound to a client operation: a counter increment bound to
/// operation 1 of incarnation 1 with intent `intent`, or (intent 0) that
/// incarnation's enrollment.
fn bound_entry(index: u64, id: u64, commit_ts: u64, intent: u8) -> Entry {
    use coordinode_core::txn::operation::{
        DEFAULT_ADMISSION_WINDOW, INTENT_DIGEST_LEN, ISSUER_ID_LEN, IntentDigest, IssuerId,
        OperationBinding, OperationCommand, OperationId,
    };
    use openraft::entry::RaftEntry;
    let issuer = IssuerId([0x5a; ISSUER_ID_LEN]);
    let mutations = if intent == 0 {
        vec![Mutation::Operation(OperationCommand::Enroll {
            issuer,
            incarnation: 1,
            window: DEFAULT_ADMISSION_WINDOW,
        })]
    } else {
        // The increment is the store's namespace's data, the enrollment above
        // the deployment's.
        unit![
            Mutation::Merge {
                partition: PartitionId::Counter,
                key: b"counter:bound".to_vec(),
                operand: coordinode_storage::engine::merge::encode_counter_delta(1),
            },
            Mutation::Operation(OperationCommand::Bind(OperationBinding {
                op: OperationId {
                    issuer,
                    incarnation: 1,
                    sequence: 1,
                },
                intent: IntentDigest([intent; INTENT_DIGEST_LEN]),
                attempt: 100,
            })),
        ]
    };
    let proposal = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(id),
        mutations,
        commit_ts: Timestamp::from_raw(commit_ts),
        start_ts: Timestamp::from_raw(commit_ts - 1),
        bypass_rate_limiter: false,
    };
    Entry::new_normal(log_id(1, index), Request::single(proposal))
}

/// The application rows of the Schema tree a rebuild compares: every key
/// but this member's own (`raft:`, `meta:`).
fn schema_rows(engine: &StorageEngine) -> Vec<(Vec<u8>, Vec<u8>)> {
    engine
        .prefix_scan(Partition::Schema, &[])
        .expect("scan")
        .map(|guard| {
            let (key, value) = guard.into_inner().expect("row");
            (key.to_vec(), value.to_vec())
        })
        .filter(|(key, _)| !key.starts_with(b"raft:") && !key.starts_with(b"meta:"))
        .collect()
}

/// A retransmitted proposal bound to a client operation (same id, same
/// size, a later commit) is decided again by its binding when a rebuild
/// replays it, as its apply decided it: the rebuilt deployment tree holds
/// the durable mark of the refused retransmission at its position, and every
/// position keeps its ceiling, the retransmission's commit too, after the
/// rebuild, the next apply and a restart; the neighbouring Schema tree is
/// left as it was. The checkpoint is taken after the enrollment and before
/// the first binding, so both proposals with that id are replayed. The
/// rebuild's filter of repeated proposals dropped it unmarked and left its
/// commit out of the ledger.
#[tokio::test(flavor = "multi_thread")]
async fn a_rebuild_decides_a_retransmitted_bound_proposal_as_its_apply_did() {
    use openraft::entry::RaftEntry;
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = open_dir(dir.path());
    let mut log = LogStore::open(Arc::clone(&engine)).unwrap();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    let membership = openraft::Membership::new(
        vec![std::collections::BTreeSet::from([1])],
        std::collections::BTreeMap::from([(1, MemberNode::new("http://node-1".into(), None))]),
    )
    .expect("a uniform configuration");
    let first = vec![
        Entry::new_membership(log_id(1, 0), membership),
        bound_entry(1, 900, 1_000, 0),
    ];
    append_durable(&mut log, first.clone()).await;
    apply_entries(&mut sm, first).await;
    let ckpt_root = tempfile::tempdir().unwrap();
    let ckpt = ckpt_root.path().join("c");
    checkpoint_off_runtime(&engine, &ckpt).await;
    // The first binding, then another intent for the same operation with the
    // same id and size: the binding refuses that one and marks the unit.
    let later = vec![
        bound_entry(2, 901, 2_000, 7),
        bound_entry(3, 901, 3_000, 8),
        two_tree_merge_entry(4, 4_000),
    ];
    append_durable(&mut log, later.clone()).await;
    apply_entries(&mut sm, later).await;
    let refused = coordinode_core::txn::operation::LogPosition { index: 3, sub: 0 };
    let marked = |engine: &StorageEngine| {
        coordinode_storage::engine::operations::unit_skipped(engine, refused).expect("mark")
    };
    let ceilings_of = |engine: &StorageEngine, through: u64| -> Vec<u64> {
        (0..=through)
            .map(|i| engine.commit_ceiling_through(i).expect("ceiling"))
            .collect()
    };
    assert!(
        marked(&engine),
        "the apply marked the refused retransmission"
    );
    let rows = schema_rows(&engine);
    assert_eq!(ceilings_of(&engine, 4), [0, 1_000, 2_000, 3_000, 4_000]);
    // Both proposals with id 901, at entries 2 and 3, lie in the range the
    // rebuild replays: the checkpoint's deployment tree stands before them.
    let base = {
        let engine = Arc::clone(&engine);
        let ckpt = ckpt.clone();
        tokio::task::spawn_blocking(move || {
            engine
                .checkpoint_raft_partition(&ckpt, Partition::Deployment)
                .expect("checkpoint")
                .1
                .base_next()
        })
        .await
        .expect("checkpoint task")
    };
    assert!(
        base <= 2,
        "the checkpoint holds entry 2 (replay from {base})"
    );

    rebuild(&engine, log.oplog_handle(), &ckpt, Partition::Deployment).await;
    assert_eq!(schema_rows(&engine), rows, "the neighbouring Schema rows");
    assert!(marked(&engine), "the rebuild kept the mark");
    assert_eq!(
        ceilings_of(&engine, 4),
        [0, 1_000, 2_000, 3_000, 4_000],
        "after the rebuild"
    );

    // The state machine that ran across the rebuild goes on.
    let five = two_tree_merge_entry(5, 5_000);
    append_durable(&mut log, vec![five.clone()]).await;
    apply_entries(&mut sm, vec![five]).await;
    let ceilings = [0, 1_000, 2_000, 3_000, 4_000, 5_000];
    assert_eq!(ceilings_of(&engine, 5), ceilings, "after the next entry");
    let rows = schema_rows(&engine);

    // Every owner of the store closes; the directory opens again.
    drop(sm);
    drop(log);
    engine.persist().expect("persist");
    drop(engine);
    let engine = open_dir(dir.path());
    let _log = LogStore::open(Arc::clone(&engine)).unwrap();
    let _sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("reopen");
    assert_eq!(
        schema_rows(&engine),
        rows,
        "the Schema rows after the store reopened"
    );
    assert!(marked(&engine), "the mark after the store reopened");
    assert_eq!(
        ceilings_of(&engine, 5),
        ceilings,
        "after the store reopened"
    );
}

/// The store at `dir`, opened as [`test_engine`] opens it.
fn open_dir(dir: &std::path::Path) -> Arc<StorageEngine> {
    Arc::new(
        StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]))
        .expect("open"),
    )
}

/// Rebuild `partition` of `engine` from the checkpoint at `ckpt` and the
/// log `oplog`.
async fn rebuild(
    engine: &Arc<StorageEngine>,
    oplog: RaftLogHandle,
    ckpt: &std::path::Path,
    partition: Partition,
) {
    let engine = Arc::clone(engine);
    let ckpt = ckpt.to_path_buf();
    tokio::task::spawn_blocking(move || {
        rebuild_partition_from_checkpoint(&engine, &oplog, &ckpt, partition)
    })
    .await
    .expect("rebuild task")
    .expect("rebuild");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_partition_installed_ahead_is_left_alone_until_the_applies_pass_it() {
    // A peer's copy of Counter standing at entry 6 replaces the local one
    // while the applies stand at 1. Entries 2..=6 are already in the copy:
    // applying them again would count them twice, and a fold at 5 must not
    // lower the copy's base below 7.
    use coordinode_storage::engine::core::{PartitionCopy, RaftPosition};
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    apply_entries(&mut sm, vec![two_tree_merge_entry(1, 1000)]).await;

    let key = b"counter:degree:1".to_vec();
    let copy = PartitionCopy {
        rows: vec![(key.clone(), 6i64.to_le_bytes().to_vec())],
        position: Some(RaftPosition {
            next: 7,
            payload: rmp_serde::to_vec(&log_id(1, 6)).expect("payload"),
        }),
    };
    let installer = Arc::clone(&engine);
    tokio::task::spawn_blocking(move || {
        installer.install_partition(Partition::Counter, &copy, true)
    })
    .await
    .expect("install task")
    .expect("install");

    apply_entries(
        &mut sm,
        (2..=8).map(|i| two_tree_merge_entry(i, 1000 * i)).collect(),
    )
    .await;
    assert_eq!(
        engine
            .get(Partition::Counter, &key)
            .expect("get")
            .as_deref(),
        Some(8i64.to_le_bytes().as_slice()),
        "six from the copy, then entries 7 and 8"
    );
    let coverage = engine.raft_coverage().expect("coverage");
    let counter = engine.tree_id(Partition::Counter);
    assert!(
        coverage.holds(counter, 6, 0),
        "the fold at 5 kept the copy's base"
    );
    assert!(coverage.holds(counter, 8, 0));
}

/// A partition installed ahead of the applies stands ahead of them after a
/// restart too: a fold made before the applies pass it leaves its base where
/// the copy put it, so a second restart applies none of the copy's entries
/// again.
/// Bug prevented: the restart forgot which trees stood ahead, the next fold
/// lowered the copy's base to the applies, and the entries between were
/// counted twice after the next one.
#[tokio::test(flavor = "multi_thread")]
async fn a_partition_installed_ahead_keeps_its_position_across_restarts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let open = || {
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("state machine");
        (engine, sm)
    };

    {
        let (engine, mut sm) = open();
        apply_entries(&mut sm, vec![two_tree_merge_entry(1, 1000)]).await;
        install_counter_through(&engine, 6).await.expect("install");
        engine.persist().expect("persist");
    }
    {
        let (engine, mut sm) = open();
        // Past a fold, short of the copy.
        let entries = resumed(&engine, 5);
        apply_entries(&mut sm, entries).await;
        assert_eq!(
            counted(&engine),
            6,
            "the copy holds every entry applied so far"
        );
        engine.persist().expect("persist");
    }
    let (engine, mut sm) = open();
    let entries = resumed(&engine, 8);
    apply_entries(&mut sm, entries).await;
    assert_eq!(
        counted(&engine),
        8,
        "six from the copy, then entries 7 and 8"
    );
}

/// How many of the entries `two_tree_merge_entry` makes Counter holds.
fn counted(engine: &StorageEngine) -> i64 {
    let value = engine
        .get(Partition::Counter, b"counter:degree:1")
        .expect("get")
        .expect("counted");
    i64::from_le_bytes(value[..].try_into().expect("a counter"))
}

/// The entries through `through` from where the store resumes, as openraft
/// delivers them again after a restart.
fn resumed(engine: &StorageEngine, through: u64) -> Vec<Entry> {
    let coverage = engine.raft_coverage().expect("coverage");
    let (next, _) = coverage.resume_point().expect("a resume point");
    (next.max(1)..=through)
        .map(|index| two_tree_merge_entry(index, 1000 * index))
        .collect()
}

/// Replace Counter with a peer's copy holding the entries through `last`.
async fn install_counter_through(
    engine: &Arc<StorageEngine>,
    last: u64,
) -> Result<(), coordinode_storage::error::StorageError> {
    use coordinode_storage::engine::core::{PartitionCopy, RaftPosition};
    let copy = PartitionCopy {
        rows: vec![(b"counter:degree:1".to_vec(), last.to_le_bytes().to_vec())],
        position: Some(RaftPosition {
            next: last + 1,
            payload: rmp_serde::to_vec(&log_id(1, last)).expect("payload"),
        }),
    };
    let engine = Arc::clone(engine);
    tokio::task::spawn_blocking(move || engine.install_partition(Partition::Counter, &copy, true))
        .await
        .expect("install task")
}

/// Install a copy through entry 6 while the applies stand past entry 1, then
/// one through entry 4, the store reopened in between when `reopen`. The
/// second is refused with the first left whole, and the applies end with
/// every entry counted once.
/// Bug prevented: the second copy was held to the applies only. It replaced
/// the first, whose position went on skipping entries 5 and 6: they were
/// lost.
async fn a_copy_behind_the_one_installed_is_refused(reopen: bool) {
    use coordinode_storage::error::StorageError;
    let dir = tempfile::tempdir().expect("tempdir");
    let open = || {
        let engine = open_dir(dir.path());
        let sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("state machine");
        (engine, sm)
    };
    let (mut engine, mut sm) = open();
    apply_entries(&mut sm, vec![two_tree_merge_entry(1, 1000)]).await;
    install_counter_through(&engine, 6)
        .await
        .expect("the first copy");
    let mut entries: Vec<Entry> = (2..=8).map(|i| two_tree_merge_entry(i, 1000 * i)).collect();
    if reopen {
        engine.persist().expect("persist");
        drop(sm);
        drop(engine);
        (engine, sm) = open();
        entries = resumed(&engine, 8);
    }

    let second = install_counter_through(&engine, 4).await;
    let kept = counted(&engine);
    apply_entries(&mut sm, entries).await;
    assert_eq!(counted(&engine), 8, "every entry once; second: {second:?}");
    assert!(
        matches!(second, Err(StorageError::PositionBehind { .. })),
        "a copy behind the tree it replaces: {second:?}"
    );
    assert_eq!(kept, 6, "the refusal left the first copy whole");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_copy_behind_the_one_installed_is_refused_at_once() {
    a_copy_behind_the_one_installed_is_refused(false).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_copy_behind_the_one_installed_is_refused_after_a_restart() {
    a_copy_behind_the_one_installed_is_refused(true).await;
}

/// A tree that flushed entries the others lost is skipped for exactly those
/// when the log brings them again, so a copy that ends before them cannot
/// take its place: they would be skipped over rows that lack them.
#[tokio::test(flavor = "multi_thread")]
async fn a_copy_behind_the_entries_a_tree_flushed_alone_is_refused() {
    use coordinode_storage::error::StorageError;
    use lsm_tree::AbstractTree;
    let rig = coordinode_test_fixtures::PowerRig::new();
    let entries: Vec<Entry>;
    {
        let (engine, oracle) = open_rig_engine(&rig);
        let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
            .expect("open");
        let ts = oracle.current().as_raw() + 1_000;
        entries = (1..=3)
            .map(|index| two_tree_merge_entry(index, ts + index))
            .collect();
        apply_entries(&mut sm, entries.clone()).await;
        let counter = engine.tree(Partition::Counter).expect("tree");
        counter.flush_active_memtable(0).expect("flush");
        counter.persist_flushes().expect("persist the flush");
        drop(sm);
        rig.cut(engine);
    }
    let (engine, oracle) = open_rig_engine(&rig);
    let mut sm =
        CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle)).expect("reopen");
    assert_eq!(counted(&engine), 3, "Counter kept what it flushed");
    let (applied, _) = sm.applied_state().await.expect("state");
    assert_eq!(applied, None, "the other trees lost the entries");

    let copy = install_counter_through(&engine, 1).await;
    apply_entries(&mut sm, entries).await;
    assert_eq!(counted(&engine), 3, "every entry once; copy: {copy:?}");
    assert!(
        matches!(copy, Err(StorageError::PositionBehind { .. })),
        "a copy behind the tree it replaces: {copy:?}"
    );
}

/// A rebuild from a checkpoint and the local log ends where the applies
/// stand, so a tree that holds more is not rebuilt until they pass it.
#[tokio::test(flavor = "multi_thread")]
async fn a_partition_installed_ahead_is_not_rebuilt_from_a_checkpoint() {
    use openraft::entry::RaftEntry;
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = open_dir(dir.path());
    let mut log = LogStore::open(Arc::clone(&engine)).expect("log");
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    // The rebuild reads the log from the checkpoint's base, 0: the group's
    // initial membership.
    let membership = openraft::Membership::new(
        vec![std::collections::BTreeSet::from([1])],
        std::collections::BTreeMap::from([(1, MemberNode::new("http://node-1".into(), None))]),
    )
    .expect("a uniform configuration");
    let first = vec![
        Entry::new_membership(log_id(1, 0), membership),
        two_tree_merge_entry(1, 1000),
    ];
    append_durable(&mut log, first.clone()).await;
    apply_entries(&mut sm, first).await;
    let ckpt_root = tempfile::tempdir().expect("tempdir");
    let ckpt = ckpt_root.path().join("c");
    checkpoint_off_runtime(&engine, &ckpt).await;
    install_counter_through(&engine, 6).await.expect("install");

    let rebuilder = Arc::clone(&engine);
    let oplog = log.oplog_handle();
    let rebuilt = tokio::task::spawn_blocking(move || {
        rebuild_partition_from_checkpoint(&rebuilder, &oplog, &ckpt, Partition::Counter)
    })
    .await
    .expect("rebuild task");
    let kept = counted(&engine);
    let later: Vec<Entry> = (2..=8).map(|i| two_tree_merge_entry(i, 1000 * i)).collect();
    append_durable(&mut log, later.clone()).await;
    apply_entries(&mut sm, later).await;
    assert_eq!(
        counted(&engine),
        8,
        "every entry once; rebuilt: {rebuilt:?}"
    );
    let refused = rebuilt.expect_err("a rebuild behind the tree it replaces");
    assert!(refused.to_string().contains("behind"), "{refused}");
    assert_eq!(kept, 6, "the refusal left the copy whole");
}

/// The entry that starts a group's history, its initial membership, and the
/// merges of entries 1 to `last`.
fn history_through(last: u64) -> Vec<Entry> {
    use openraft::entry::RaftEntry;
    let membership = openraft::Membership::new(
        vec![std::collections::BTreeSet::from([1])],
        std::collections::BTreeMap::from([(1, MemberNode::new("http://node-1".into(), None))]),
    )
    .expect("a uniform configuration");
    std::iter::once(Entry::new_membership(log_id(1, 0), membership))
        .chain((1..=last).map(|i| two_tree_merge_entry(i, 1000 * i)))
        .collect()
}

/// A checkpoint of the group ahead of this member repairs nothing until the
/// member has applied what the checkpoint holds, and is a good base then.
/// Bug prevented: its rows were recorded as those of the entries before the
/// member's position, and the entries between applied over them again.
#[tokio::test(flavor = "multi_thread")]
async fn a_checkpoint_ahead_of_the_applies_repairs_nothing_until_they_reach_it() {
    let ckpt_root = tempfile::tempdir().expect("tempdir");
    let ckpt = ckpt_root.path().join("c");
    {
        let (_dir, peer) = test_engine();
        let mut sm = CoordinodeStateMachine::new(Arc::clone(&peer)).expect("open");
        apply_entries(&mut sm, history_through(6)).await;
        checkpoint_off_runtime(&peer, &ckpt).await;
    }
    let (_dir, engine) = test_engine();
    // The log first: a store with a member and no vote has lost it.
    let mut log = LogStore::open(Arc::clone(&engine)).expect("log");
    record_member(&engine, 1, MemberBinding { group: 0, node: 1 });
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    append_durable(&mut log, history_through(3)).await;
    apply_entries(&mut sm, history_through(3)).await;

    let (rebuilder, oplog, from) = (Arc::clone(&engine), log.oplog_handle(), ckpt.clone());
    let ahead = tokio::task::spawn_blocking(move || {
        rebuild_partition_from_checkpoint(&rebuilder, &oplog, &from, Partition::Counter)
    })
    .await
    .expect("rebuild task");
    let kept = counted(&engine);

    let later: Vec<Entry> = history_through(8).split_off(4);
    append_durable(&mut log, later.clone()).await;
    apply_entries(&mut sm, later).await;
    assert_eq!(counted(&engine), 8, "every entry once; rebuilt: {ahead:?}");
    let refused = ahead.expect_err("a base ahead of the member");
    assert!(refused.to_string().contains("caught up"), "{refused}");
    assert_eq!(kept, 3, "the refusal left the tree whole");
    assert!(engine.pending_rebuilds().expect("intents").is_empty());

    rebuild(&engine, log.oplog_handle(), &ckpt, Partition::Counter).await;
    assert_eq!(counted(&engine), 8, "every entry once after the repair");
}

/// Leave Counter of `engine` owed a rebuild, as a repair cut short does.
async fn cut_a_repair_of_counter_short(engine: &Arc<StorageEngine>) {
    let engine = Arc::clone(engine);
    tokio::task::spawn_blocking(move || {
        let begun = engine.begin_partition_rebuild(Partition::Counter, &Vec::new());
        drop(begun.expect("begun"));
    })
    .await
    .expect("repair task");
}

/// A member owed a repair has a snapshot at its position and nothing to send
/// for it; it takes no such snapshot for its own state either. Once repaired
/// it pins its store as before.
/// Bug prevented: the snapshot went out as the whole state with a tree in it
/// that had lost its rows, and the member it reached held the loss for good.
#[tokio::test(flavor = "multi_thread")]
async fn an_owed_member_has_no_snapshot_to_send_until_repaired() {
    let (_dir, engine) = test_engine();
    let mut log = LogStore::open(Arc::clone(&engine)).expect("log");
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    append_durable(&mut log, history_through(3)).await;
    apply_entries(&mut sm, history_through(3)).await;
    let ckpt_root = tempfile::tempdir().expect("tempdir");
    let ckpt = ckpt_root.path().join("c");
    checkpoint_off_runtime(&engine, &ckpt).await;
    cut_a_repair_of_counter_short(&engine).await;

    let owed = sm
        .get_current_snapshot()
        .await
        .expect("no failure of the member")
        .expect("its position stands");
    assert_eq!(owed.meta.last_log_id, Some(log_id(1, 3)));
    assert!(
        matches!(owed.snapshot, SnapshotData::Withheld { .. }),
        "{:?}",
        owed.snapshot
    );

    rebuild(&engine, log.oplog_handle(), &ckpt, Partition::Counter).await;
    let whole = sm
        .get_current_snapshot()
        .await
        .expect("snapshot")
        .expect("applied");
    assert_eq!(whole.meta.last_log_id, Some(log_id(1, 3)));
    assert!(
        matches!(whole.snapshot, SnapshotData::Pinned { .. }),
        "{:?}",
        whole.snapshot
    );
    drop(whole);

    let ahead = SnapshotMeta {
        last_log_id: Some(log_id(1, 9)),
        ..owed.meta
    };
    let refused = sm
        .install_snapshot(&ahead, owed.snapshot)
        .await
        .expect_err("nothing to install");
    assert!(
        refused.to_string().contains("without its data"),
        "{refused}"
    );
    let coverage = engine.raft_coverage().expect("coverage");
    let counter = engine.tree_id(Partition::Counter);
    assert!(
        !coverage.holds(counter, 9, 0),
        "no position without its rows"
    );
    assert_eq!(counted(&engine), 3);
}

/// A repair that stops half way after a copy of its partition was asked for,
/// and before the copy is captured, leaves nothing to copy.
/// Bug prevented: whether the partition was whole was asked before the
/// applies paused, so the copy left with the full position and half the rows.
#[tokio::test(flavor = "multi_thread")]
async fn a_repair_cut_short_before_the_capture_gives_no_copy() {
    let (dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    apply_entries(&mut sm, history_through(3)).await;
    // Made once a copy is about to wait for the applies to pause.
    let asked = dir.path().join("partition-capture");
    assert!(!asked.exists());

    let (paused_tx, paused) = std::sync::mpsc::channel();
    let repairer = Arc::clone(&engine);
    let repair = tokio::task::spawn_blocking(move || {
        let fence = repairer.raft_fence().expect("a state machine runs");
        fence.with_applies_paused(&mut |_, _| {
            paused_tx.send(()).expect("the test waits");
            let by = Instant::now() + Duration::from_secs(60);
            while !asked.exists() {
                assert!(Instant::now() < by, "no copy was asked for");
                std::thread::yield_now();
            }
            repairer
                .begin_partition_rebuild(Partition::Counter, &Vec::new())
                .map(drop)
        })
    });
    let copied = tokio::task::spawn_blocking(move || {
        paused.recv().expect("the applies are paused");
        engine.copy_partition(Partition::Counter)
    })
    .await
    .expect("copy task");
    repair.await.expect("repair task").expect("begun");
    assert!(
        matches!(copied, Err(StorageError::CutNotReady { .. })),
        "{:?}",
        copied.map(|copy| copy.rows)
    );
}

/// A snapshot sent while a partition stands ahead of the applies carries
/// that partition's own position: the follower leaves it alone until its
/// applies pass it, as the leader does, rather than counting the entries the
/// copy already holds a second time.
#[tokio::test(flavor = "multi_thread")]
async fn a_partition_ahead_of_the_applies_travels_with_its_position() {
    use coordinode_storage::engine::core::{PartitionCopy, RaftPosition};
    let (_dir, leader) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&leader)).expect("open");
    apply_entries(&mut sm, vec![two_tree_merge_entry(1, 1000)]).await;
    let key = b"counter:degree:1".to_vec();
    let copy = PartitionCopy {
        rows: vec![(key.clone(), 6i64.to_le_bytes().to_vec())],
        position: Some(RaftPosition {
            next: 7,
            payload: rmp_serde::to_vec(&log_id(1, 6)).expect("payload"),
        }),
    };
    let installer = Arc::clone(&leader);
    tokio::task::spawn_blocking(move || {
        installer.install_partition(Partition::Counter, &copy, true)
    })
    .await
    .expect("install task")
    .expect("install");

    let (meta, bytes) = sent(pinned(&mut sm).await);
    assert_eq!(meta.last_log_id, Some(log_id(1, 1)));
    let (_dir2, follower) = test_engine();
    let mut fsm = CoordinodeStateMachine::new(Arc::clone(&follower)).expect("open follower");
    fsm.install_snapshot(&meta, received(&follower, &bytes))
        .await
        .expect("install");

    let later: Vec<Entry> = (2..=8).map(|i| two_tree_merge_entry(i, 1000 * i)).collect();
    apply_entries(&mut sm, later.clone()).await;
    apply_entries(&mut fsm, later).await;
    let counter = |engine: &StorageEngine| engine.get(Partition::Counter, &key).expect("get");
    assert_eq!(
        counter(&follower).as_deref(),
        Some(8i64.to_le_bytes().as_slice()),
        "six from the copy, then entries 7 and 8"
    );
    assert_eq!(counter(&follower), counter(&leader));
}

#[tokio::test]
async fn a_snapshot_holds_exactly_the_entries_up_to_its_log_id() {
    // A pinned snapshot is streamed while the state machine keeps applying.
    // A follower installs it and then receives every entry past its log id,
    // so an effect the data already carried from a later entry would be
    // applied twice.
    let (_dir, leader) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&leader)).expect("open");
    apply_entries(&mut sm, vec![two_tree_merge_entry(1, 1000)]).await;
    let snapshot = pinned(&mut sm).await;
    apply_entries(&mut sm, vec![two_tree_merge_entry(2, 2000)]).await;
    leader.persist().expect("flush the later entry");
    let (meta, bytes) = sent(snapshot);
    assert_eq!(meta.last_log_id, Some(log_id(1, 1)));

    let (_dir2, follower) = test_engine();
    let mut fsm = CoordinodeStateMachine::new(Arc::clone(&follower)).expect("open follower");
    fsm.install_snapshot(&meta, received(&follower, &bytes))
        .await
        .expect("install");
    apply_entries(&mut fsm, vec![two_tree_merge_entry(2, 2000)]).await;
    let key = b"counter:degree:1";
    assert_eq!(
        follower.get(Partition::Counter, key).expect("follower get"),
        leader.get(Partition::Counter, key).expect("leader get"),
        "the follower counts each entry once"
    );
}

/// An entry past the snapshot that the leader committed before the follower
/// installed the snapshot must win over the snapshot's older value for the
/// same key: the follower reads what the leader reads.
#[tokio::test]
async fn an_entry_after_the_snapshot_wins_over_the_installed_value() {
    use openraft::entry::RaftEntry;
    let put = |index: u64, ts: u64, value: &[u8]| {
        Entry::new_normal(
            log_id(1, index),
            Request::single(RaftProposal {
                id: coordinode_core::txn::proposal::ProposalId::from_raw(index),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:1:k".to_vec(),
                    value: value.to_vec(),
                }],
                commit_ts: Timestamp::from_raw(ts),
                start_ts: Timestamp::from_raw(ts - 1),
                bypass_rate_limiter: false,
            }),
        )
    };

    let leader_rig = coordinode_test_fixtures::PowerRig::new();
    let (leader, leader_clock) = open_rig_engine(&leader_rig);
    let mut sm =
        CoordinodeStateMachine::with_oracle(Arc::clone(&leader), Some(leader_clock.clone()))
            .expect("open leader");
    let t1 = leader_clock.current().as_raw() + 1;
    apply_entries(&mut sm, vec![put(1, t1, b"v1")]).await;
    let (meta, bytes) = sent(pinned(&mut sm).await);
    let t2 = leader_clock.current().as_raw() + 1;
    apply_entries(&mut sm, vec![put(2, t2, b"v2")]).await;

    // The snapshot reaches the follower after entry 2 was committed.
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let follower_rig = coordinode_test_fixtures::PowerRig::new();
    let (follower, follower_clock) = open_rig_engine(&follower_rig);
    let mut fsm = CoordinodeStateMachine::with_oracle(Arc::clone(&follower), Some(follower_clock))
        .expect("open follower");
    fsm.install_snapshot(&meta, received(&follower, &bytes))
        .await
        .expect("install");
    apply_entries(&mut fsm, vec![put(2, t2, b"v2")]).await;

    assert_eq!(
        follower
            .get(Partition::Node, b"node:1:k")
            .expect("follower get")
            .as_deref(),
        Some(b"v2".as_slice()),
        "the follower must read the entry committed after the snapshot"
    );
}

/// Close `namespace` of `engine`'s store for being idle, as the member's own
/// passes do, and leave the namespace `engine` is bound to open.
fn close_idle(engine: &StorageEngine, namespace: coordinode_core::namespace::NamespaceId) {
    let deployment = engine.deployment();
    assert!(deployment.namespace_is_open(namespace), "nothing to close");
    // A pass skips a namespace reached since the one before, or held by a
    // background pass for a moment.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while deployment.namespace_is_open(namespace) {
        assert!(std::time::Instant::now() < deadline, "never closed");
        deployment.close_idle_namespaces().expect("pass");
    }
    assert!(deployment.namespace_is_open(engine.namespace()));
}

/// A snapshot carries every namespace of the leader's catalog with its
/// trees, one closed for being idle included: the follower serves each one's
/// rows after the install, under the same id, and a namespace the follower
/// held that the leader's catalog does not name is gone, its directories with
/// it.
/// Bug prevented: only the namespaces open at the pin were sent, and the
/// install replaced the follower's rows of a closed one with none.
#[tokio::test]
async fn a_snapshot_installs_every_namespace_of_the_leader() {
    use coordinode_core::txn::proposal::in_namespace;
    use openraft::entry::RaftEntry;

    let (_leader_dir, leader) = test_engine();
    let other = leader
        .deployment()
        .create_namespace("other")
        .expect("create other");
    let put = |value: &[u8]| Mutation::Put {
        partition: PartitionId::Node,
        key: b"node:1:k".to_vec(),
        value: value.to_vec(),
    };
    let mut mutations = in_namespace(leader.namespace(), [put(b"of-default")]);
    mutations.extend(in_namespace(other, [put(b"of-other")]));
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&leader)).expect("open leader");
    apply_entries(
        &mut sm,
        vec![Entry::new_normal(
            log_id(1, 1),
            Request::single(RaftProposal {
                id: coordinode_core::txn::proposal::ProposalId::from_raw(1),
                mutations,
                commit_ts: Timestamp::from_raw(10),
                start_ts: Timestamp::from_raw(9),
                bypass_rate_limiter: false,
            }),
        )],
    )
    .await;
    close_idle(&leader, other);
    let (meta, bytes) = sent(pinned(&mut sm).await);

    let (follower_dir, follower) = test_engine();
    // Ids are handed out by each store alone: the follower's second
    // namespace takes the id the leader's "other" has, and its third one an
    // id the leader's catalog does not hold.
    let second = follower
        .deployment()
        .create_namespace("second")
        .expect("create second");
    assert_eq!(second, other);
    // An earlier value under each key: the install replaces both.
    follower
        .put(Partition::Node, b"node:1:k", b"earlier-default")
        .expect("the follower's row");
    follower
        .deployment()
        .engine(second)
        .expect("bind second")
        .put(Partition::Node, b"node:1:k", b"earlier-other")
        .expect("the follower's row of its second namespace");
    let stale = follower
        .deployment()
        .create_namespace("stale")
        .expect("create stale");
    assert_ne!(stale, other);
    // Its trees open, so its directories exist.
    drop(follower.deployment().engine(stale).expect("bind stale"));
    let stale_dir = follower_dir
        .path()
        .join(coordinode_storage::engine::scope::Scope::Namespace(stale).dir());
    assert!(stale_dir.exists());
    let mut fsm = CoordinodeStateMachine::new(Arc::clone(&follower)).expect("open follower");
    fsm.install_snapshot(&meta, received(&follower, &bytes))
        .await
        .expect("install");

    let deployment = follower.deployment();
    let names: Vec<String> = deployment
        .live_namespaces()
        .expect("catalog")
        .into_iter()
        .map(|(_, name)| name)
        .collect();
    assert_eq!(names, vec!["default".to_owned(), "other".to_owned()]);
    assert_eq!(deployment.namespace_id("other").expect("other"), other);
    let read = |engine: &StorageEngine| {
        engine
            .get(Partition::Node, b"node:1:k")
            .expect("read")
            .map(|v| v.to_vec())
    };
    assert_eq!(read(&follower).as_deref(), Some(&b"of-default"[..]));
    assert_eq!(
        read(&deployment.engine(other).expect("bind other")).as_deref(),
        Some(&b"of-other"[..]),
        "the second namespace's rows did not arrive"
    );
    assert!(!stale_dir.exists(), "the follower's own namespace stayed");
}

/// A member's checkpoint holds the rows of a namespace closed for being idle
/// when it was taken. The member keeps no journal of its own a reopen could
/// bring them back from, so the trees of the copy are what is read.
/// Bug prevented: the copy's catalog named the namespace live and its trees
/// were left out.
#[tokio::test]
async fn a_members_checkpoint_holds_a_namespace_closed_when_it_was_taken() {
    use coordinode_core::txn::proposal::in_namespace;
    use openraft::entry::RaftEntry;

    let (_dir, member) = test_engine();
    let other = member
        .deployment()
        .create_namespace("other")
        .expect("create other");
    let put = |value: &[u8]| Mutation::Put {
        partition: PartitionId::Node,
        key: b"node:1:k".to_vec(),
        value: value.to_vec(),
    };
    let mut mutations = in_namespace(member.namespace(), [put(b"of-default")]);
    mutations.extend(in_namespace(other, [put(b"of-other")]));
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&member)).expect("open member");
    apply_entries(
        &mut sm,
        vec![Entry::new_normal(
            log_id(1, 1),
            Request::single(RaftProposal {
                id: coordinode_core::txn::proposal::ProposalId::from_raw(1),
                mutations,
                commit_ts: Timestamp::from_raw(10),
                start_ts: Timestamp::from_raw(9),
                bypass_rate_limiter: false,
            }),
        )],
    )
    .await;
    close_idle(&member, other);

    let parent = tempfile::tempdir().expect("checkpoint parent");
    let target = parent.path().join("checkpoint");
    // Off the runtime, as a server takes it: it blocks for the applies.
    let taken = tokio::task::spawn_blocking({
        let (member, target) = (Arc::clone(&member), target.clone());
        move || member.deployment().create_checkpoint(&target)
    });
    taken.await.expect("join").expect("checkpoint");
    assert!(
        !target.join("oplog").exists(),
        "a journal in the copy could bring the rows back"
    );

    let copy = coordinode_storage::engine::core::Deployment::open_checkpoint(&target)
        .expect("open the checkpoint");
    assert_eq!(copy.namespace_id("other").expect("other"), other);
    let read = |id| {
        copy.engine(id)
            .expect("bind")
            .get(Partition::Node, b"node:1:k")
            .expect("read")
            .map(|v| v.to_vec())
    };
    assert_eq!(
        read(member.namespace()).as_deref(),
        Some(&b"of-default"[..])
    );
    assert_eq!(
        read(other).as_deref(),
        Some(&b"of-other"[..]),
        "the closed namespace's rows are not in the copy"
    );
}

/// The store a leader sends brings a type with the reverse record of what it
/// implies, in every namespace, and the member holds a definition of the
/// implied label to it at once. A store of a release keeping no such records
/// is refused before the install replaces anything.
/// Bug prevented: a member caught up from such a leader answered that nothing
/// implied the label.
#[tokio::test]
async fn an_installed_store_answers_for_the_types_implying_a_label() {
    use coordinode_core::schema::definition::{
        LabelSchema, PlacementPolicy, PropertyDef, PropertyType, encode_label_current_revision_key,
        encode_label_schema_key,
    };
    use coordinode_core::schema::label_id::{
        BindingState, LabelBinding, LabelId, implied_by_key, label_id_key,
    };
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope};
    use coordinode_core::txn::proposal::in_namespace;
    use coordinode_storage::engine::claims::evaluate::{Verdict, evaluate};
    use openraft::entry::RaftEntry as _;

    let [task, thing] = [10, 11].map(|raw| LabelId::new(raw).expect("an id"));
    let put = |partition, key, value| Mutation::Put {
        partition,
        key,
        value,
    };
    let bound = |name: &str, id, revision, state| {
        let binding = LabelBinding {
            id,
            revision,
            state,
        };
        [
            put(
                PartitionId::Schema,
                label_id_key(id).to_vec(),
                name.as_bytes().to_vec(),
            ),
            put(
                PartitionId::Schema,
                encode_label_current_revision_key(name),
                binding.encode().to_vec(),
            ),
        ]
    };
    let mut schema = LabelSchema::new("Task", PlacementPolicy::NodeId);
    schema.set_implies(vec!["Thing".into()]);

    for recorded in [true, false] {
        let (_leader_dir, leader) = test_engine();
        let other = leader
            .deployment()
            .create_namespace("other")
            .expect("create other");
        let mut catalog = vec![put(
            PartitionId::Schema,
            encode_label_schema_key(task, schema.schema_revision),
            schema.to_msgpack().expect("encode"),
        )];
        catalog.extend(bound("Thing", thing, 0, BindingState::Implicit));
        let revision = schema.schema_revision;
        catalog.extend(bound("Task", task, revision, BindingState::Declared));
        if recorded {
            let key = implied_by_key(thing, task).to_vec();
            catalog.push(put(PartitionId::Schema, key, Vec::new()));
        }
        let mut mutations = in_namespace(leader.namespace(), catalog.clone());
        mutations.extend(in_namespace(other, catalog));
        let mut sm = CoordinodeStateMachine::new(Arc::clone(&leader)).expect("open leader");
        apply_entries(
            &mut sm,
            vec![Entry::new_normal(
                log_id(1, 1),
                Request::single(RaftProposal {
                    id: coordinode_core::txn::proposal::ProposalId::from_raw(1),
                    mutations,
                    commit_ts: Timestamp::from_raw(10),
                    start_ts: Timestamp::from_raw(9),
                    bypass_rate_limiter: false,
                }),
            )],
        )
        .await;
        let (meta, bytes) = sent(pinned(&mut sm).await);

        let (_follower_dir, follower) = test_engine();
        follower
            .put(Partition::Node, b"node:1:own", b"kept")
            .expect("the member's own row");
        let mut fsm = CoordinodeStateMachine::new(Arc::clone(&follower)).expect("open follower");
        let snapshot = received(&follower, &bytes);
        if !recorded {
            let store = received_dirs(&follower).pop().expect("received above");
            // As the release that wrote no such record marked its store.
            coordinode_storage::format::write_marker(
                &store,
                coordinode_core::version::engine_format_version(),
                coordinode_storage::format::MarkerLayout::Timeline,
                follower.footprints(),
            )
            .expect("its marker");
        }
        let installed = fsm.install_snapshot(&meta, snapshot).await;
        let own = follower.get(Partition::Node, b"node:1:own").expect("read");
        if !recorded {
            let refusal = installed
                .expect_err("a store without the record")
                .to_string();
            assert!(refusal.contains(":Task IMPLIES :Thing"), "{refusal}");
            assert_eq!(own.as_deref(), Some(&b"kept"[..]), "nothing was replaced");
            assert!(follower.deployment().namespace_id("other").is_err());
            continue;
        }
        installed.expect("install");
        assert_eq!(own, None, "the leader's store took its place");

        let deployment = follower.deployment();
        for namespace in [follower.namespace(), other] {
            let engine = deployment.engine(namespace).expect("bind");
            for (property, agrees) in [(None, true), (Some("due"), false)] {
                let mut defined = LabelSchema::new("Thing", PlacementPolicy::NodeId);
                if let Some(property) = property {
                    defined.add_property(PropertyDef::new(property, PropertyType::Int));
                }
                let revision = defined.schema_revision;
                let binding = LabelBinding {
                    id: thing,
                    revision,
                    state: BindingState::Declared,
                };
                let points = std::collections::BTreeMap::from([
                    (
                        (Partition::Schema, encode_label_schema_key(thing, revision)),
                        Some(defined.to_msgpack().expect("encode")),
                    ),
                    (
                        (
                            Partition::Schema,
                            encode_label_current_revision_key("Thing"),
                        ),
                        Some(binding.encode().to_vec()),
                    ),
                ]);
                let claim = Claim::new(
                    ClaimScope::LabelSchema {
                        namespace,
                        label: "Thing".into(),
                    },
                    ClaimPredicate::CandidatePublished { revision },
                    0,
                );
                let verdict =
                    evaluate(&engine, &claim, &[], &points, engine.snapshot()).expect("evaluate");
                if agrees {
                    assert_eq!(verdict, Verdict::Holds, "{namespace}");
                } else {
                    assert!(
                        matches!(&verdict, Verdict::Contradicts(why)
                            if why.contains("Task") && why.contains("due")),
                        "{namespace}: {verdict:?}"
                    );
                }
            }
        }
    }
}

/// An entry putting `value` under `key` in the Node partition at `ts`.
fn node_key_entry(index: u64, ts: u64, key: &[u8], value: &[u8]) -> Entry {
    use openraft::entry::RaftEntry;
    Entry::new_normal(
        log_id(1, index),
        Request::single(RaftProposal {
            id: coordinode_core::txn::proposal::ProposalId::from_raw(index),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: key.to_vec(),
                value: value.to_vec(),
            }],
            commit_ts: Timestamp::from_raw(ts),
            // An unstamped entry (no oracle) carries no start either.
            start_ts: Timestamp::from_raw(if ts == 0 { 0 } else { ts - 1 }),
            bypass_rate_limiter: false,
        }),
    )
}

/// An entry putting `value` under the index entry `rest` of generation 40 at
/// `ts`.
fn index_entry(index: u64, ts: u64, rest: &[u8], value: &[u8]) -> Entry {
    use openraft::entry::RaftEntry;
    Entry::new_normal(
        log_id(1, index),
        Request::single(RaftProposal {
            id: coordinode_core::txn::proposal::ProposalId::from_raw(index),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Idx,
                key: generation_key(rest),
                value: value.to_vec(),
            }],
            commit_ts: Timestamp::from_raw(ts),
            start_ts: Timestamp::from_raw(ts - 1),
            bypass_rate_limiter: false,
        }),
    )
}

/// The logical key of entry `rest` of generation 40.
fn generation_key(rest: &[u8]) -> Vec<u8> {
    let mut key = vec![coordinode_core::index::encoding::GENERATION_TAGS[0]];
    key.extend_from_slice(&40u64.to_be_bytes());
    key.extend_from_slice(rest);
    key
}

/// Two replicas applying one Raft log: one replaces its copy of an index
/// generation with the other's history. A history taken before the replica
/// registered its replacement stands behind it in the Raft log and is
/// refused; one taken after completes it, and the published copy answers the
/// latest value, an earlier snapshot, and an entry applied while it was
/// prepared.
#[tokio::test]
async fn a_replica_replaces_a_generation_from_another_replicas_raft_history() {
    use coordinode_core::index::identity::GenerationId;
    use coordinode_core::txn::timestamp::TimestampOracle;
    let generation = GenerationId::from_raw(40);
    // Each replica applies an entry at its commit timestamp, as a cluster
    // node does: the histories line up version for version.
    let replica = |dir: &std::path::Path| {
        let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
        let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        let engine = Arc::new(StorageEngine::open_with_oracle(&config, oracle.clone()).unwrap());
        let sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle))
            .expect("open state machine");
        (engine, sm)
    };
    let a_dir = tempfile::tempdir().expect("tempdir");
    let b_dir = tempfile::tempdir().expect("tempdir");
    let (a, mut sm_a) = replica(a_dir.path());
    let (b, mut sm_b) = replica(b_dir.path());
    // Commit timestamps inside the retention window, which runs back from now.
    let now = TimestampOracle::new().next().as_raw();
    let log = [
        index_entry(1, now + 1000, b"k", b"v1"),
        index_entry(2, now + 2000, b"k", b"v2"),
        index_entry(3, now + 3000, b"j", b"j1"),
        index_entry(4, now + 4000, b"m", b"m1"),
    ];
    apply_entries(&mut sm_a, log[..2].to_vec()).await;
    let early = a.export_generation_history(generation).expect("export");
    apply_entries(&mut sm_a, log[2..3].to_vec()).await;
    apply_entries(&mut sm_b, log[..3].to_vec()).await;

    b.stage_generation(generation).expect("stage");
    b.import_generation_history(generation, &early.entries)
        .expect("import");
    assert!(
        matches!(
            b.finish_generation_import(generation, early.covers_through, early.history_from),
            Err(coordinode_storage::error::StorageError::PositionBehind { .. })
        ),
        "a history short of entry 3 cannot complete the replacement"
    );

    let current = a.export_generation_history(generation).expect("export");
    apply_entries(&mut sm_b, log[3..].to_vec()).await;
    b.import_generation_history(generation, &current.entries)
        .expect("import");
    b.finish_generation_import(generation, current.covers_through, current.history_from)
        .expect("finish");
    b.publish_generation(generation).expect("publish");

    let get = |key: &[u8]| {
        b.get(Partition::Idx, &generation_key(key))
            .expect("get")
            .map(|v| v.to_vec())
    };
    assert_eq!(get(b"k"), Some(b"v2".to_vec()));
    assert_eq!(get(b"j"), Some(b"j1".to_vec()));
    assert_eq!(get(b"m"), Some(b"m1".to_vec()), "applied while prepared");
    assert_eq!(
        b.snapshot_get(&(now + 1500), Partition::Idx, &generation_key(b"k"))
            .expect("historical read")
            .map(|v| v.to_vec()),
        Some(b"v1".to_vec())
    );
}

/// A state machine reopened after a snapshot was built stands at or past the
/// snapshot: every tree held its entries when it was captured. Standing
/// below it makes openraft install the snapshot over a store that already
/// holds it and more.
#[tokio::test]
async fn a_reopened_state_machine_stands_at_or_past_its_snapshot() {
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    apply_entries(
        &mut sm,
        (1..=3)
            .map(|i| node_key_entry(i, 1000 * i, format!("node:1:{i}").as_bytes(), b"v"))
            .collect(),
    )
    .await;
    let snapshot = built(&mut sm).await;
    assert_eq!(snapshot.meta.last_log_id, Some(log_id(1, 3)));
    drop(sm);

    let mut reopened = CoordinodeStateMachine::new(engine).expect("reopen");
    let applied = reopened.applied_state().await.expect("applied").0;
    assert!(
        applied >= Some(log_id(1, 3)),
        "the reopened state machine stands at {applied:?}, below the snapshot at 3"
    );
}

/// A snapshot installed over a store that already applied entries past it,
/// followed by those entries again (what openraft does when the applies
/// stand below its snapshot), leaves the store at its latest state: a key the
/// later entries created is there, and a key they changed holds the change.
#[tokio::test]
async fn entries_reapplied_after_a_snapshot_install_are_visible() {
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    let early = vec![
        node_key_entry(1, 1000, b"node:1:a", b"a1"),
        node_key_entry(2, 2000, b"node:1:b", b"b1"),
    ];
    let late = vec![
        node_key_entry(3, 3000, b"node:1:a", b"a2"),
        node_key_entry(4, 4000, b"node:1:c", b"c1"),
    ];
    apply_entries(&mut sm, early).await;
    let (meta, bytes) = sent(pinned(&mut sm).await);
    assert_eq!(meta.last_log_id, Some(log_id(1, 2)));
    apply_entries(&mut sm, late.clone()).await;

    sm.install_snapshot(&meta, received(&engine, &bytes))
        .await
        .expect("install");
    apply_entries(&mut sm, late).await;
    engine.persist().expect("persist");
    engine.major_compact(Partition::Node).expect("compact");

    let read = |key: &[u8]| engine.get(Partition::Node, key).expect("get");
    assert_eq!(
        read(b"node:1:a").as_deref(),
        Some(b"a2".as_slice()),
        "changed"
    );
    assert_eq!(read(b"node:1:b").as_deref(), Some(b"b1".as_slice()), "kept");
    assert_eq!(
        read(b"node:1:c").as_deref(),
        Some(b"c1".as_slice()),
        "created"
    );
}

/// The same after a restart: the store reopened with its seqno past every
/// applied entry, the snapshot installed, the entries after it replayed at
/// their own commit timestamps, which sit below that seqno.
#[tokio::test]
async fn entries_replayed_after_a_snapshot_install_on_reopen_are_visible() {
    let rig = coordinode_test_fixtures::PowerRig::new();
    let (engine, clock) = open_rig_engine(&rig);
    let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(clock.clone()))
        .expect("open");
    let ts = || clock.next().as_raw();
    let early = vec![
        node_key_entry(1, ts(), b"node:1:a", b"a1"),
        node_key_entry(2, ts(), b"node:1:b", b"b1"),
    ];
    let late = vec![
        node_key_entry(3, ts(), b"node:1:a", b"a2"),
        node_key_entry(4, ts(), b"node:1:c", b"c1"),
    ];
    apply_entries(&mut sm, early).await;
    // A leader's snapshot at entry 2, arriving after this member applied
    // further and restarted.
    let (meta, bytes) = sent(pinned(&mut sm).await);
    assert_eq!(meta.last_log_id, Some(log_id(1, 2)));
    apply_entries(&mut sm, late.clone()).await;
    drop(sm);
    // A clean stop: every applied entry is on disk, and the reopened seqno
    // sits past all of them.
    engine.persist().expect("persist");
    drop(engine);

    let (engine, clock) = open_rig_engine(&rig);
    let mut sm =
        CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(clock)).expect("reopen");
    sm.install_snapshot(&meta, received(&engine, &bytes))
        .await
        .expect("install");
    apply_entries(&mut sm, late).await;
    // Merged on disk, the versions of a key are ordered by seqno alone; a
    // read of the memtable first would hide a replay buried under a newer
    // installed row until a compaction.
    engine.persist().expect("persist");
    engine.major_compact(Partition::Node).expect("compact");

    let read = |key: &[u8]| engine.get(Partition::Node, key).expect("get");
    assert_eq!(read(b"node:1:a").as_deref(), Some(b"a2".as_slice()));
    assert_eq!(read(b"node:1:b").as_deref(), Some(b"b1".as_slice()));
    assert_eq!(read(b"node:1:c").as_deref(), Some(b"c1".as_slice()));
}

/// A vote is durable once `save_vote` returns: openraft answers the
/// candidate right after, and a node that forgot its vote in a crash could
/// grant a second one in the same term, electing two leaders.
#[tokio::test]
async fn a_saved_vote_survives_a_crash() {
    let rig = coordinode_test_fixtures::PowerRig::new();
    let vote = Vote::new(7, 3);
    {
        let (engine, _) = open_rig_engine(&rig);
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        log.save_vote(&vote).await.expect("save vote");
        drop(log);
        rig.cut(engine);
    }
    let (engine, _) = open_rig_engine(&rig);
    let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    assert_eq!(log.read_vote().await.expect("read vote"), Some(vote));
}

/// A store whose member-local journal compacts after every entry, so a saved
/// vote lives in the Raft tree alone once `save_vote` returns.
fn compacting_config(dir: &std::path::Path) -> StorageConfig {
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.local_journal_compact_entries = 1;
    config
}

/// Save `vote` on a fresh member at `dir`, then lose the Raft tree the way a
/// damaged disk does: the tree's directory is gone and the engine opens it
/// empty.
async fn member_whose_raft_tree_was_lost(dir: &std::path::Path, vote: Vote) -> StorageConfig {
    let config = compacting_config(dir);
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        log.save_vote(&vote).await.expect("save vote");
    }
    std::fs::remove_dir_all(raft_tree(dir)).expect("lose the Raft tree");
    config
}

/// A member that lost its Raft tree still holds its promise: the separate copy
/// of the vote survives the tree, and the reopened member reads the vote it
/// granted, never the engine's initial one, which would let it vote again in
/// the same term.
#[tokio::test]
async fn a_vote_survives_the_loss_of_the_raft_tree() {
    let dir = tempfile::tempdir().expect("tempdir");
    let vote = Vote::new(7, 3);
    let config = member_whose_raft_tree_was_lost(dir.path(), vote).await;
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    assert_eq!(
        log.read_vote().await.expect("read vote"),
        Some(vote),
        "the promise survives the tree"
    );
}

/// With both copies of its vote gone, an existing member does not open as a
/// fresh one: its log is bound to a group, so an absent vote is a lost one,
/// and the open is refused with the store left as it was.
#[tokio::test]
async fn a_member_that_lost_every_copy_of_its_vote_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = member_whose_raft_tree_was_lost(dir.path(), Vote::new(7, 3)).await;
    lose_the_copy(dir.path());
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    let err = LogStore::open(Arc::clone(&engine))
        .err()
        .expect("a member without its promise must not open");
    assert!(PromiseUnqualified::of(&err).is_some(), "typed: {err}");
    assert!(
        !copy_exists(dir.path()),
        "the refusal wrote no promise of its own"
    );
}

/// The slot files of the second copy of the store at `dir`.
fn copy_slots(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    coordinode_storage::engine::promise::copy_files(&lsm_tree::fs::StdFs, dir)
        .expect("list the copy")
        .into_iter()
        .map(|(_, path)| path)
        .collect()
}

/// Lose every slot of the second copy of the store at `dir`.
fn lose_the_copy(dir: &std::path::Path) {
    for slot in copy_slots(dir) {
        std::fs::remove_file(slot).expect("lose a slot of the copy");
    }
}

/// Whether any slot of the second copy of the store at `dir` exists.
fn copy_exists(dir: &std::path::Path) -> bool {
    !copy_slots(dir).is_empty()
}

/// Damage the last byte of every slot of the second copy at `dir`.
fn damage_the_copy(dir: &std::path::Path) {
    for slot in copy_slots(dir) {
        let mut bytes = std::fs::read(&slot).expect("read a slot");
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&slot, &bytes).expect("damage a slot");
    }
}

/// Damage the Raft tree of the store at `dir` so the next open salvages it
/// with loss: its manifest is gone, which makes the open rebuild the tree
/// from its tables, and every table lost its second half, which that
/// salvage cannot read.
fn salvage_the_raft_tree_with_loss(dir: &std::path::Path) {
    let tree = raft_tree(dir);
    for entry in std::fs::read_dir(&tree).expect("read the tree") {
        let path = entry.expect("entry").path();
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let manifest = name
            .strip_prefix('v')
            .or_else(|| name.strip_prefix("edits-"))
            .is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()));
        if manifest {
            std::fs::remove_file(&path).expect("lose a manifest file");
        }
    }
    let tables = tree.join("tables");
    for entry in std::fs::read_dir(&tables).expect("read the tables") {
        let path = entry.expect("entry").path();
        let len = std::fs::metadata(&path).expect("stat").len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("open a table")
            .set_len(len / 2)
            .expect("lose its second half");
    }
}

/// The open-time salvage of a damaged Raft tree reads back clean but
/// incomplete: the vote's record is gone though nothing errs. That readable
/// absence is not taken for a member that never voted; the second copy
/// gives the vote back.
#[tokio::test]
async fn a_lossy_salvage_of_the_raft_tree_keeps_the_vote() {
    let dir = tempfile::tempdir().expect("tempdir");
    let vote = Vote::new(8, 2);
    let config = compacting_config(dir.path());
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        log.save_vote(&vote).await.expect("save");
        engine
            .persist_partition(Partition::Raft)
            .expect("the vote in a table");
    }
    salvage_the_raft_tree_with_loss(dir.path());
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    assert!(
        engine
            .open_repairs()
            .iter()
            .any(|r| r.tree.part == Partition::Raft),
        "the open salvaged the Raft tree: {:?}",
        engine.open_repairs()
    );
    assert_eq!(
        engine.get(Partition::Raft, KEY_VOTE).expect("readable"),
        None,
        "the salvaged tree lost the vote's record without an error"
    );
    let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    assert_eq!(log.read_vote().await.expect("read"), Some(vote));
}

/// Lose the Raft tree of the store at `dir` and its member-local journal:
/// every record the journal no longer holds is gone with the tree, as after
/// a fold and a purge.
fn lose_the_tree_and_its_journal(dir: &std::path::Path) {
    std::fs::remove_dir_all(raft_tree(dir)).expect("lose the tree");
    std::fs::remove_dir_all(dir.join("local-journal")).expect("lose the local journal");
}

/// The purge point goes back to the tree with the vote: a member that lost
/// its Raft tree does not read entries its log no longer holds as if
/// nothing were purged.
#[tokio::test]
async fn the_purge_point_survives_the_loss_of_the_raft_tree() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = compacting_config(dir.path());
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let mut store = LogStore::open(Arc::clone(&engine)).expect("open log");
        store.save_vote(&Vote::new(1, 1)).await.expect("vote");
        append_durable(
            &mut store,
            vec![
                make_entry(1, 1, "a"),
                make_entry(2, 1, "b"),
                make_entry(3, 1, "c"),
            ],
        )
        .await;
        engine.reset_raft_coverage(3, &[]).expect("coverage");
        store.purge(log_id(1, 2)).await.expect("purge");
    }
    lose_the_tree_and_its_journal(dir.path());
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    let mut store = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    let state = store.get_log_state().await.expect("state");
    assert_eq!(
        state.last_purged_log_id,
        Some(log_id(1, 2)),
        "the purge point came back from the second copy"
    );
    assert_eq!(
        store.read_vote().await.expect("vote"),
        Some(Vote::new(1, 1))
    );
}

/// A recorded loss of committed entries goes back to the tree with the
/// vote: a member that lost its Raft tree while catching up stays out of
/// elections until it holds the lost entries again.
#[tokio::test]
async fn a_recorded_loss_survives_the_loss_of_the_raft_tree() {
    let (dir, config) = log_with_a_hole_at_3(5).await;
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        let (_, through) =
            LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp).expect("open");
        assert_eq!(through, Some(log_id(1, 5)));
    }
    lose_the_tree_and_its_journal(dir.path());
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
    let err = LogStore::open(Arc::clone(&engine))
        .err()
        .expect("alone, the recorded loss still refuses the member");
    assert!(err.to_string().contains("index 5"), "{err}");
    let (_, through) =
        LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp).expect("open");
    assert_eq!(
        through,
        Some(log_id(1, 5)),
        "the loss came back from the copy"
    );
}

/// The Raft tree and the first segment of the member-local journal are gone,
/// and what is left of the journal names a vote. That vote ends a history
/// whose beginning is unknown, so without the second copy the member is
/// refused, on every open; with it the member opens on the vote it gave, and
/// the next open finds nothing lost. No checkpoint is taken before that, not
/// by the store before its log opens nor by a holder of it after the refusal:
/// the copy records that its trees hold every local record, and would open
/// with that vote as if nothing had been lost.
#[tokio::test]
async fn a_vote_left_of_a_lost_history_needs_the_second_copy() {
    let dir = tempfile::tempdir().expect("tempdir");
    let checkpoints = tempfile::tempdir().expect("tempdir");
    let refused_checkpoint = |engine: &StorageEngine, when: &str| {
        let target = checkpoints.path().join("refused");
        let taken = engine.create_checkpoint(&target);
        assert!(
            matches!(taken, Err(StorageError::CutNotReady { .. })),
            "{when}: {taken:?}"
        );
        assert!(!target.exists(), "{when}: no copy is left");
    };
    let checkpoint_with = |engine: &StorageEngine, vote: Vote, name: &str| {
        let target = checkpoints.path().join(name);
        engine.create_checkpoint(&target).expect(name);
        let copy = StorageEngine::open_checkpoint(&target).expect("open the checkpoint");
        let held: Option<Vote> = load_stored(&copy, Partition::Raft, KEY_VOTE).expect("read");
        assert_eq!(held, Some(vote), "{name}");
    };
    let mut config = compacting_config(dir.path());
    config.local_journal_compact_entries = 1_000;
    config.oplog_segment_max_entries = 1;
    let last = Vote::new(4, 1);
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        for term in 1..=4 {
            log.save_vote(&Vote::new(term, 1)).await.expect("vote");
        }
    }
    std::fs::remove_dir_all(raft_tree(dir.path())).expect("lose the tree");
    let first = walk_files(&dir.path().join("local-journal"))
        .into_iter()
        .min()
        .expect("a segment");
    std::fs::remove_file(first).expect("lose the first segment");
    let copy: Vec<_> = copy_slots(dir.path())
        .into_iter()
        .map(|slot| (std::fs::read(&slot).expect("read a slot"), slot))
        .collect();
    lose_the_copy(dir.path());
    for open in 0..2 {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
        assert!(
            engine
                .get(Partition::Raft, KEY_VOTE)
                .expect("read")
                .is_some(),
            "open {open}: a vote is left"
        );
        refused_checkpoint(&engine, "before the log opens");
        let err = LogStore::open(Arc::clone(&engine))
            .err()
            .expect("a vote left of a lost history proves nothing");
        assert!(PromiseUnqualified::of(&err).is_some(), "typed: {err}");
        assert!(!copy_exists(dir.path()), "open {open}: no copy was made");
        refused_checkpoint(&engine, "after the refusal");
    }
    for (bytes, slot) in copy {
        std::fs::write(slot, bytes).expect("the copy back");
    }
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
        assert!(engine.member_records_lost());
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open on the copy");
        assert_eq!(log.read_vote().await.expect("vote"), Some(last));
        assert!(!engine.member_records_lost(), "settled");
        checkpoint_with(&engine, last, "settled");
    }
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    assert!(!engine.member_records_lost(), "nothing is lost any more");
    checkpoint_with(&engine, last, "reopened");
    let mut log = LogStore::open(engine).expect("reopen log");
    assert_eq!(log.read_vote().await.expect("vote"), Some(last));
}

/// Every file under `dir`.
fn walk_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("list") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else {
                files.push(path);
            }
        }
    }
    files
}

/// The second copy's payload for a member that holds `vote` and has neither
/// purged its log nor lost committed entries.
fn promises_of(vote: Option<Vote>) -> Vec<u8> {
    rmp_serde::to_vec(&Promises {
        member: None,
        vote,
        purged: None,
        catch_up: None,
    })
    .expect("encode")
}

/// The store incarnation `engine`'s consensus log marker names.
fn bound_incarnation(engine: &StorageEngine) -> Incarnation {
    match engine.consensus_binding().expect("binding") {
        ConsensusBinding::Bound(incarnation) => Some(incarnation),
        ConsensusBinding::Unbound | ConsensusBinding::Unnamed => None,
    }
    .expect("the marker names an incarnation")
}

/// A member opened for the first time records that it has not voted in both
/// places that matter: the second copy holds the explicit "no vote yet", and
/// the consensus log marker names the store's incarnation. Opened again it
/// is the same member, not a lost one.
#[tokio::test]
async fn a_new_member_records_its_promise_before_it_starts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = compacting_config(dir.path());
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
    assert_eq!(log.read_vote().await.expect("read"), None);
    let incarnation = bound_incarnation(&engine);
    assert_eq!(
        engine.read_promise_copy().expect("copy"),
        PromiseCopy::Held {
            incarnation,
            payload: promises_of(None),
        }
    );
    drop(log);
    drop(engine);
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    assert_eq!(log.read_vote().await.expect("read"), None);
    assert_eq!(
        engine.consensus_binding().expect("binding"),
        ConsensusBinding::Bound(incarnation),
        "the incarnation is drawn once"
    );
}

/// A damaged second copy is rewritten from the tree, and a tree that lost its
/// record takes it back from the copy: after one open both hold the vote
/// again, so the next loss of either still leaves one.
#[tokio::test]
async fn a_damaged_copy_is_restored_from_the_other() {
    let dir = tempfile::tempdir().expect("tempdir");
    let vote = Vote::new(4, 2);
    let config = compacting_config(dir.path());
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        log.save_vote(&vote).await.expect("save");
    }
    damage_the_copy(dir.path());
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
        assert_eq!(log.read_vote().await.expect("read"), Some(vote));
    }
    // The copy was rewritten: now the tree may go too.
    std::fs::remove_dir_all(raft_tree(dir.path())).expect("lose the tree");
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    assert_eq!(log.read_vote().await.expect("read"), Some(vote));
    assert_eq!(
        engine
            .get(Partition::Raft, KEY_VOTE)
            .expect("tree")
            .map(|b| b.to_vec()),
        Some(rmp_serde::to_vec(&vote).expect("encode")),
        "the tree took the vote back from the copy"
    );
}

/// Of two copies that disagree, the greater by the consensus engine's vote
/// order is the promise: a copy can lag the other only by an update that did
/// not finish, and the newer promise is kept, never the older.
#[tokio::test]
async fn the_greater_of_two_copies_is_the_promise() {
    let dir = tempfile::tempdir().expect("tempdir");
    let older = Vote::new(4, 2);
    let newer = Vote::new_committed(5, 1);
    let config = compacting_config(dir.path());
    let incarnation = {
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        log.save_vote(&older).await.expect("save");
        let incarnation = bound_incarnation(&engine);
        // An update the tree took and the copy did not.
        engine
            .commit_local(
                vec![LocalWrite::Put {
                    partition: Partition::Raft,
                    key: KEY_VOTE.to_vec(),
                    value: rmp_serde::to_vec(&newer).expect("encode"),
                }],
                LocalSync::BeforeUse,
            )
            .expect("tree only");
        incarnation
    };
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
        assert_eq!(log.read_vote().await.expect("read"), Some(newer));
        assert_eq!(
            engine.read_promise_copy().expect("copy"),
            PromiseCopy::Held {
                incarnation,
                payload: promises_of(Some(newer)),
            },
            "the lagging copy caught up"
        );
    }
    // The other way round: the copy ahead of a tree that lost its newest
    // record to a damaged block.
    let ahead = Vote::new(9, 3);
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
        engine
            .write_promise_copy(&incarnation, &promises_of(Some(ahead)))
            .expect("copy only");
    }
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    assert_eq!(log.read_vote().await.expect("read"), Some(ahead));
}

/// A second copy that belongs to another store (a file carried over from
/// another member's directory) is no promise of this one: it never outranks
/// the tree, it is replaced, and with the tree gone the member is refused
/// rather than opened on someone else's vote.
#[tokio::test]
async fn another_stores_copy_is_never_taken_for_the_promise() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mine = Vote::new(3, 1);
    let config = compacting_config(dir.path());
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        log.save_vote(&mine).await.expect("save");
        engine
            .write_promise_copy(&[0xee; 16], &promises_of(Some(Vote::new(50, 9))))
            .expect("foreign copy");
    }
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
        assert_eq!(log.read_vote().await.expect("read"), Some(mine));
        engine
            .write_promise_copy(&[0xee; 16], &promises_of(Some(Vote::new(50, 9))))
            .expect("foreign copy again");
    }
    std::fs::remove_dir_all(raft_tree(dir.path())).expect("lose the tree");
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    let err = LogStore::open(Arc::clone(&engine))
        .err()
        .expect("another store's copy must not open this member");
    assert!(PromiseUnqualified::of(&err).is_some(), "typed: {err}");
    assert!(err.to_string().contains("another store"), "{err}");
}

/// A store bound to its group before the marker carried an incarnation
/// keeps its vote: the tree's record becomes the second copy and the marker
/// gets an incarnation. One that already holds a group's history and has no
/// vote anywhere has lost it, and is refused.
#[tokio::test]
async fn a_store_bound_before_incarnations_is_converted_or_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let vote = Vote::new(6, 1);
    let config = compacting_config(dir.path());
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        log.save_vote(&vote).await.expect("save");
        append_durable(&mut log, vec![make_entry(1, 6, "x")]).await;
    }
    // The layout an earlier build left: an empty marker and no second copy.
    std::fs::write(dir.path().join("consensus-log"), b"").expect("empty marker");
    lose_the_copy(dir.path());
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
        assert_eq!(log.read_vote().await.expect("read"), Some(vote));
        assert!(matches!(
            engine.consensus_binding().expect("binding"),
            ConsensusBinding::Bound(_)
        ));
        assert!(matches!(
            engine.read_promise_copy().expect("copy"),
            PromiseCopy::Held { .. }
        ));
    }
    // The same layout with the tree's record lost as well.
    std::fs::write(dir.path().join("consensus-log"), b"").expect("empty marker");
    lose_the_copy(dir.path());
    std::fs::remove_dir_all(raft_tree(dir.path())).expect("lose the tree");
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    let err = LogStore::open(Arc::clone(&engine))
        .err()
        .expect("a member with a log and no vote anywhere lost it");
    assert!(PromiseUnqualified::of(&err).is_some(), "typed: {err}");
}

/// A conversion cut short after the second copy was written and before the
/// marker took its incarnation is finished by the next open under the
/// copy's incarnation, not a newly drawn one; the copy alone still proves
/// the vote when the tree's record is lost as well.
#[tokio::test]
async fn a_conversion_cut_short_before_the_marker_is_finished_by_the_next_open() {
    let incarnation = [0x5a; 16];
    let vote = Vote::new(6, 1);
    for lose_the_tree in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = compacting_config(dir.path());
        {
            let engine = Arc::new(StorageEngine::open(&config).expect("open"));
            let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
            log.save_vote(&vote).await.expect("save");
            append_durable(&mut log, vec![make_entry(1, 6, "x")]).await;
        }
        // The earlier layout, then the conversion's copy write and nothing
        // after it: the marker is still empty.
        std::fs::write(dir.path().join("consensus-log"), b"").expect("empty marker");
        lose_the_copy(dir.path());
        {
            let engine = StorageEngine::open(&config).expect("reopen");
            engine
                .write_promise_copy(&incarnation, &promises_of(Some(vote)))
                .expect("the conversion's copy");
        }
        if lose_the_tree {
            std::fs::remove_dir_all(raft_tree(dir.path())).expect("lose the tree");
        }

        let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
        let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
        assert_eq!(
            log.read_vote().await.expect("read"),
            Some(vote),
            "tree lost: {lose_the_tree}"
        );
        assert!(
            matches!(
                engine.consensus_binding().expect("binding"),
                ConsensusBinding::Bound(bound) if bound == incarnation
            ),
            "tree lost: {lose_the_tree}: the marker must take the copy's incarnation"
        );
        assert!(
            matches!(
                engine.read_promise_copy().expect("copy"),
                PromiseCopy::Held { incarnation: held, .. } if held == incarnation
            ),
            "tree lost: {lose_the_tree}"
        );
    }
}

/// An unchanged vote costs no write in either copy: openraft may save the
/// vote it already holds, and only a change needs a sync. The tree's copy
/// is made durable by a member-local journal sync, so a rewrite shows in
/// the journal's syncs even where the second copy is left alone.
#[tokio::test]
async fn saving_the_same_vote_again_writes_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = compacting_config(dir.path());
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
    let vote = Vote::new(2, 1);
    log.save_vote(&vote).await.expect("save");
    let syncs = engine.journal_syncs().expect("a member-local journal");
    lose_the_copy(dir.path());
    log.save_vote(&vote).await.expect("save the same");
    assert!(
        !copy_exists(dir.path()),
        "an unchanged vote must not be written again"
    );
    assert_eq!(
        engine.journal_syncs(),
        Some(syncs),
        "an unchanged vote must not sync the local journal again"
    );
    log.save_vote(&Vote::new(3, 1))
        .await
        .expect("save a change");
    assert!(copy_exists(dir.path()), "a changed vote is written");
}

/// Append `entries` and wait until the log reports them durable, as openraft
/// does before it counts on them.
async fn append_durable(log: &mut LogStore, entries: Vec<Entry>) {
    let (tx, rx) = <TypeConfig as openraft::type_config::TypeConfigExt>::oneshot();
    log.append(entries, IOFlushed::signal(tx))
        .await
        .expect("append");
    rx.await.expect("answered").expect("durable");
}

/// The end of the log after a crash is where the log on disk ends, never an
/// older end recorded beside it: a vote persists the Raft metadata with the
/// last log id of its time, and a log that reopened there would drop every
/// acknowledged entry after it.
#[tokio::test]
async fn the_log_reopens_at_its_durable_end_after_a_crash() {
    let rig = coordinode_test_fixtures::PowerRig::new();
    {
        let (engine, _) = open_rig_engine(&rig);
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        append_durable(
            &mut log,
            (1..=3).map(|i| make_entry(i, 1, "before")).collect(),
        )
        .await;
        log.save_vote(&Vote::new(1, 1)).await.expect("vote");
        append_durable(
            &mut log,
            (4..=6).map(|i| make_entry(i, 1, "after")).collect(),
        )
        .await;
        drop(log);
        rig.cut(engine);
    }
    let (engine, _) = open_rig_engine(&rig);
    let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    let state = log.get_log_state().await.expect("log state");
    assert_eq!(
        state.last_log_id.map(|id| id.index),
        Some(6),
        "the log ends at its last durable entry"
    );
}

/// A purge is recorded durably before it drops a segment: after a crash the
/// log reopens purged where it was, never promising entries already gone.
#[tokio::test]
async fn a_purge_survives_a_crash() {
    let rig = coordinode_test_fixtures::PowerRig::new();
    {
        let (engine, _) = open_rig_engine(&rig);
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        append_durable(&mut log, (1..=5).map(|i| make_entry(i, 1, "x")).collect()).await;
        engine.reset_raft_coverage(5, &[]).expect("coverage");
        log.purge(log_id(1, 3)).await.expect("purge");
        drop(log);
        rig.cut(engine);
    }
    let (engine, _) = open_rig_engine(&rig);
    let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    let state = log.get_log_state().await.expect("log state");
    assert_eq!(
        state.last_purged_log_id.map(|id| id.index),
        Some(3),
        "the purge point survives the crash"
    );
    assert_eq!(state.last_log_id.map(|id| id.index), Some(5));
}

fn open_rig_engine(
    rig: &coordinode_test_fixtures::PowerRig,
) -> (
    Arc<StorageEngine>,
    Arc<coordinode_core::txn::timestamp::TimestampOracle>,
) {
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(&rig.config(), Arc::clone(&oracle)).expect("open engine"),
    );
    (engine, oracle)
}

#[tokio::test]
async fn an_entry_one_tree_flushed_is_replayed_only_into_the_other() {
    // The entry reaches an SST in Adj while Counter's memtable is lost. On
    // restart openraft re-delivers it: Counter must get the delta, Adj must
    // not get the edge a second time. Resuming from a single applied-index
    // key gets one of the two wrong whichever tree flushed it.
    use lsm_tree::AbstractTree;

    let reference = {
        let rig = coordinode_test_fixtures::PowerRig::new();
        let (engine, oracle) = open_rig_engine(&rig);
        let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
            .expect("open");
        let ts = oracle.current().as_raw() + 1_000;
        apply_entries(&mut sm, vec![two_tree_merge_entry(1, ts)]).await;
        (
            engine.get(Partition::Adj, b"adj:R:out:1").unwrap(),
            engine.get(Partition::Counter, b"counter:degree:1").unwrap(),
        )
    };

    let rig = coordinode_test_fixtures::PowerRig::new();
    let ts;
    {
        let (engine, oracle) = open_rig_engine(&rig);
        let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
            .expect("open");
        ts = oracle.current().as_raw() + 1_000;
        apply_entries(&mut sm, vec![two_tree_merge_entry(1, ts)]).await;
        let adj = engine.tree(Partition::Adj).unwrap();
        adj.flush_active_memtable(0).unwrap();
        adj.persist_flushes().unwrap();
        drop(sm);
        rig.cut(engine);
    }

    let (engine, oracle) = open_rig_engine(&rig);
    let mut sm =
        CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle)).expect("reopen");
    let (applied, _) = sm.applied_state().await.unwrap();
    assert_eq!(applied, None, "nothing is covered in every tree yet");
    apply_entries(&mut sm, vec![two_tree_merge_entry(1, ts)]).await;
    assert_eq!(
        (
            engine.get(Partition::Adj, b"adj:R:out:1").unwrap(),
            engine.get(Partition::Counter, b"counter:degree:1").unwrap(),
        ),
        reference,
        "each tree holds the entry exactly once after the re-delivery"
    );
}

/// A field registration committed to the log but lost from the memtable is
/// decided again when openraft re-delivers it, and the re-decision binds the
/// same ids: it reads only what earlier entries bound, and an entry whose
/// bindings already reached disk decides nothing new. A registration that
/// re-decided against a different frontier would give a name an id other
/// data already means something else by.
#[tokio::test]
async fn a_registration_lost_before_flush_replays_to_the_same_ids() {
    use coordinode_core::txn::proposal::MetadataCommand;
    use coordinode_storage::engine::metadata::load_field_dictionary;
    use lsm_tree::AbstractTree;
    use openraft::entry::RaftEntry;

    let register = |index: u64, ts: u64, names: &[&str]| {
        Entry::new_normal(
            log_id(1, index),
            Request::single(RaftProposal {
                id: coordinode_core::txn::proposal::ProposalId::from_raw(index),
                mutations: unit![Mutation::Command(MetadataCommand::RegisterFields {
                    names: names.iter().map(|n| (*n).to_owned()).collect(),
                })],
                commit_ts: Timestamp::from_raw(ts),
                start_ts: Timestamp::from_raw(ts - 1),
                bypass_rate_limiter: false,
            }),
        )
    };
    let bindings = |engine: &StorageEngine| {
        let dictionary = load_field_dictionary(engine).expect("a consistent dictionary");
        ["b", "a", "c", "d"].map(|n| dictionary.lookup(n))
    };

    let rig = coordinode_test_fixtures::PowerRig::new();
    let (ts1, ts2);
    let before = {
        let (engine, oracle) = open_rig_engine(&rig);
        let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
            .expect("open");
        ts1 = oracle.current().as_raw() + 1_000;
        ts2 = ts1 + 1;
        apply_entries(&mut sm, vec![register(1, ts1, &["b", "a"])]).await;
        // Entry 1 reaches disk; entry 2 stays in the memtable the cut loses.
        let schema = engine.tree(Partition::Schema).unwrap();
        schema.flush_active_memtable(0).unwrap();
        schema.persist_flushes().unwrap();
        apply_entries(&mut sm, vec![register(2, ts2, &["a", "c", "d"])]).await;
        let before = bindings(&engine);
        drop(sm);
        rig.cut(engine);
        before
    };
    assert_eq!(before, [Some(1), Some(2), Some(3), Some(4)]);

    let (engine, oracle) = open_rig_engine(&rig);
    let mut sm =
        CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle)).expect("reopen");
    assert_eq!(
        bindings(&engine),
        [Some(1), Some(2), None, None],
        "the cut lost entry 2's bindings"
    );
    apply_entries(
        &mut sm,
        vec![
            register(1, ts1, &["b", "a"]),
            register(2, ts2, &["a", "c", "d"]),
        ],
    )
    .await;
    assert_eq!(
        bindings(&engine),
        before,
        "the re-delivered registrations bind what they bound before the cut"
    );
}

// -- Offline capture cut --

/// Entry `index`: a put of `key` = `value` into `partition` committed at
/// `ts`, carrying the closed bound `closed_below`.
fn capture_entry(
    index: u64,
    ts: u64,
    partition: PartitionId,
    key: &[u8],
    value: &[u8],
    closed_below: u64,
) -> Entry {
    use openraft::entry::RaftEntry;
    Entry::new_normal(
        log_id(1, index),
        Request {
            proposals: vec![RaftProposal {
                id: coordinode_core::txn::proposal::ProposalId::from_raw(index),
                // The deployment's registry names no namespace.
                mutations: {
                    let put = Mutation::Put {
                        partition,
                        key: key.to_vec(),
                        value: value.to_vec(),
                    };
                    if put.requires_namespace() {
                        unit![put]
                    } else {
                        Vec::from([put])
                    }
                },
                commit_ts: Timestamp::from_raw(ts),
                start_ts: Timestamp::from_raw(ts - 1),
                bypass_rate_limiter: false,
            }],
            closed_below,
        },
    )
}

/// What an offline capture of `engine` reads of `key` in `part`, or why it
/// refused.
fn captured(
    engine: &StorageEngine,
    part: Partition,
    key: &[u8],
) -> Result<Option<Vec<u8>>, String> {
    let (cut, _pin) = engine.pin_capture_cut().map_err(|e| e.to_string())?;
    engine
        .snapshot_get(&cut, part, key)
        .map(|value| value.map(|v| v.to_vec()))
        .map_err(|e| e.to_string())
}

/// A capture reads at the closed bound, which is exclusive: of the commits a
/// member applied, those below the bound are in, the one at it and the one
/// above it are out, however far the member applied.
#[tokio::test]
async fn an_offline_capture_takes_only_commits_below_the_closed_bound() {
    let rig = coordinode_test_fixtures::PowerRig::new();
    {
        let (engine, oracle) = open_rig_engine(&rig);
        let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
            .expect("open");
        let t = oracle.current().as_raw() + 1_000;
        apply_entries(
            &mut sm,
            vec![
                capture_entry(1, t + 1, PartitionId::Node, b"node:00:below", b"v", 0),
                capture_entry(2, t + 2, PartitionId::Node, b"node:00:at", b"v", t + 2),
                capture_entry(3, t + 3, PartitionId::Node, b"node:00:above", b"v", 0),
                capture_entry(4, t + 4, PartitionId::Node, b"node:00:last", b"v", 0),
            ],
        )
        .await;
        drop(sm);
        engine.persist().expect("persist");
    }
    let (engine, _) = open_rig_engine(&rig);
    let read = |key: &[u8]| captured(&engine, Partition::Node, key).expect("a qualified cut");
    assert!(read(b"node:00:below").is_some(), "below the bound");
    assert!(read(b"node:00:at").is_none(), "at the bound");
    assert!(read(b"node:00:above").is_none(), "above the bound");
}

/// A member reopened before its log is applied again serves a view only at
/// the bound its trees hold: none while they hold none, and below an entry
/// they hold that no bound covers, until the log brings the bound past it.
/// Bug prevented: the reopened member's reads stood on its clock, above
/// entries still to be applied under them.
#[tokio::test]
async fn a_reopened_member_stands_on_the_bound_its_log_brings() {
    let rig = coordinode_test_fixtures::PowerRig::new();
    let t = {
        let (engine, oracle) = open_rig_engine(&rig);
        let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
            .expect("open");
        let t = oracle.current().as_raw() + 1_000;
        apply_entries(
            &mut sm,
            vec![capture_entry(
                1,
                t + 1,
                PartitionId::Node,
                b"node:00:a",
                b"v",
                0,
            )],
        )
        .await;
        drop(sm);
        engine.persist().expect("persist");
        t
    };
    {
        let (engine, oracle) = open_rig_engine(&rig);
        let mut sm =
            CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle)).expect("reopen");
        assert_eq!(engine.settled_view(), None, "no bound was ever closed");
        assert!(engine.is_unsettled_at(0, engine.view_scope()));
        apply_entries(
            &mut sm,
            vec![capture_entry(
                2,
                t + 2,
                PartitionId::Node,
                b"node:00:b",
                b"v",
                t + 2,
            )],
        )
        .await;
        assert_eq!(engine.settled_view(), Some(t + 2), "the first bound");
        drop(sm);
        engine.persist().expect("persist");
    }
    let (engine, oracle) = open_rig_engine(&rig);
    let mut sm =
        CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle)).expect("reopen");
    let at = |view: u64, key: &[u8]| {
        engine
            .snapshot_get(&view, Partition::Node, key)
            .expect("served")
            .is_some()
    };
    assert_eq!(engine.settled_view(), Some(t + 2), "the bound on disk");
    assert!(at(t + 2, b"node:00:a"), "closed");
    assert!(!at(t + 2, b"node:00:b"), "applied, and not closed");
    apply_entries(
        &mut sm,
        vec![capture_entry(
            3,
            t + 3,
            PartitionId::Node,
            b"node:00:c",
            b"v",
            t + 3,
        )],
    )
    .await;
    assert_eq!(engine.settled_view(), Some(t + 3));
    assert!(at(t + 3, b"node:00:b"), "closed by the next entry");
}

/// A member brought up by a snapshot of a quiet group has a view as soon as
/// the snapshot is installed, and the read already waiting for its first one
/// is woken: nothing else comes to it until somebody writes. The group's last
/// entries reached the log out of timestamp order, so the first left its own
/// commit open and the second closed the log just past it.
/// Bug prevented: the member took the bound of the first, below a commit it
/// held, and its reads waited for an entry nobody was to send.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_installed_from_a_quiet_group_serves_the_read_that_waits() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    use core::task::{Context, Poll, Waker};

    #[derive(Default)]
    struct Woken(AtomicUsize);
    impl std::task::Wake for Woken {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let leader = coordinode_test_fixtures::PowerRig::new();
    let (sender, oracle) = open_rig_engine(&leader);
    let mut sending =
        CoordinodeStateMachine::with_oracle(Arc::clone(&sender), Some(oracle.clone()))
            .expect("open");
    let t = oracle.next().as_raw();
    apply_entries(
        &mut sending,
        vec![
            capture_entry(1, t + 2, PartitionId::Node, b"node:00:b", b"v", t + 1),
            capture_entry(2, t + 1, PartitionId::Node, b"node:00:a", b"v", t + 3),
        ],
    )
    .await;
    assert_eq!(sender.settled_view(), Some(t + 3), "the group is closed");
    let (meta, bytes) = sent(pinned(&mut sending).await);

    let joiner = coordinode_test_fixtures::PowerRig::new();
    let (engine, oracle) = open_rig_engine(&joiner);
    let mut sm =
        CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle)).expect("open");
    let woken = Arc::new(Woken::default());
    let waker = Waker::from(Arc::clone(&woken));
    let mut read = core::pin::pin!(engine.pending_commits().whole_above(0, engine.view_scope()));
    let mut poll = || read.as_mut().poll(&mut Context::from_waker(&waker));
    assert_eq!(poll(), Poll::Pending, "nothing to read yet");

    let snapshot = received(&engine, &bytes);
    sm.install_snapshot(&meta, snapshot).await.expect("install");
    let woken = woken.0.load(Ordering::SeqCst) > 0;
    assert_eq!(
        (
            engine.closure_frontier(),
            engine.settled_view(),
            woken,
            poll()
        ),
        (t + 3, Some(t + 3), true, Poll::Ready(())),
        "from {t}: the bound, the view, whether the read was woken and what it finds"
    );
    for key in [b"node:00:a", b"node:00:b"] {
        let row = engine
            .snapshot_get(&(t + 3), Partition::Node, key)
            .expect("the view is served");
        assert_eq!(row.as_deref(), Some(b"v".as_slice()));
    }
}

/// The same member reopened after its clock passed the bound, its Registry
/// tree compacted (as maintenance does at any time: each apply writes the
/// tree's coverage marker) before the capture pins its cut: the capture
/// still reads the state at the bound.
#[tokio::test]
async fn an_offline_capture_survives_a_registry_compaction_past_the_bound() {
    let rig = coordinode_test_fixtures::PowerRig::new();
    let t = {
        let (engine, oracle) = open_rig_engine(&rig);
        let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
            .expect("open");
        let t = oracle.current().as_raw() + 1_000;
        apply_entries(
            &mut sm,
            vec![
                capture_entry(1, t + 1, PartitionId::Node, b"node:00:below", b"v", 0),
                capture_entry(2, t + 2, PartitionId::Node, b"node:00:at", b"v", t + 2),
                capture_entry(3, t + 3, PartitionId::Node, b"node:00:above", b"v", 0),
                capture_entry(4, t + 4, PartitionId::Node, b"node:00:last", b"v", 0),
            ],
        )
        .await;
        drop(sm);
        engine.persist().expect("persist");
        t
    };
    let (engine, oracle) = open_rig_engine(&rig);
    // The clock past every commit, so the compaction's threshold is too.
    while oracle.current().as_raw() <= t + 4 {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    engine
        .force_compaction(Partition::Registry)
        .expect("compact the registry");
    let read = |key: &[u8]| captured(&engine, Partition::Node, key).expect("a qualified cut");
    assert!(read(b"node:00:below").is_some(), "below the bound");
    assert!(read(b"node:00:at").is_none(), "at the bound");
}

/// A member whose closed bound reached disk in the Schema tree while a
/// partition it covers lost the entries behind it is not captured as if the
/// bound held: the capture refuses, or holds what the bound covers.
#[tokio::test]
async fn an_offline_capture_refuses_a_bound_its_partitions_do_not_hold() {
    use lsm_tree::AbstractTree;
    let rig = coordinode_test_fixtures::PowerRig::new();
    {
        let (engine, oracle) = open_rig_engine(&rig);
        let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
            .expect("open");
        let t = oracle.current().as_raw() + 1_000;
        let mut entries: Vec<Entry> = (1..=4)
            .map(|i| capture_entry(i, t + i, PartitionId::Node, b"node:00:early", b"v", 0))
            .collect();
        apply_entries(&mut sm, std::mem::take(&mut entries)).await;
        engine.persist().expect("everything up to the fold on disk");
        apply_entries(
            &mut sm,
            vec![
                capture_entry(5, t + 5, PartitionId::Node, b"node:00:lost", b"v", 0),
                capture_entry(6, t + 6, PartitionId::Node, b"node:00:later", b"v", t + 6),
                capture_entry(7, t + 7, PartitionId::Node, b"node:00:later", b"v", 0),
                capture_entry(8, t + 8, PartitionId::Node, b"node:00:later", b"v", 0),
                capture_entry(9, t + 9, PartitionId::Node, b"node:00:later", b"v", t + 9),
            ],
        )
        .await;
        // The bound that covers entry 5 reaches disk; entry 5 itself does not.
        let schema = engine.tree(Partition::Schema).unwrap();
        schema.flush_active_memtable(0).unwrap();
        schema.persist_flushes().unwrap();
        drop(sm);
        rig.cut(engine);
    }
    let (engine, _) = open_rig_engine(&rig);
    match captured(&engine, Partition::Node, b"node:00:lost") {
        Err(_) => {}
        Ok(value) => assert!(value.is_some(), "the cut lacks a commit its bound covers"),
    }
}

/// The consumer registry keeps no history of its own: a capture at an
/// earlier closed bound, after a later registration change was compacted
/// over the one at the bound, refuses rather than read the later one.
#[tokio::test]
async fn an_offline_capture_does_not_read_a_later_registry_at_an_earlier_cut() {
    let rig = coordinode_test_fixtures::PowerRig::new();
    {
        let (engine, oracle) = open_rig_engine(&rig);
        let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
            .expect("open");
        let t = oracle.current().as_raw() + 1_000;
        apply_entries(
            &mut sm,
            vec![
                capture_entry(
                    1,
                    t + 1,
                    PartitionId::Registry,
                    b"reg:consumer",
                    b"first",
                    0,
                ),
                capture_entry(2, t + 2, PartitionId::Node, b"node:00:a", b"v", t + 2),
                capture_entry(
                    3,
                    t + 3,
                    PartitionId::Registry,
                    b"reg:consumer",
                    b"second",
                    0,
                ),
                capture_entry(4, t + 4, PartitionId::Node, b"node:00:b", b"v", 0),
            ],
        )
        .await;
        drop(sm);
        engine.persist().expect("persist");
        engine.set_gc_watermark(t + 100);
        engine
            .force_compaction(Partition::Registry)
            .expect("compact the registry");
        engine.persist().expect("persist");
    }
    let (engine, _) = open_rig_engine(&rig);
    match captured(&engine, Partition::Registry, b"reg:consumer") {
        Err(_) => {}
        Ok(value) => assert_eq!(
            value.as_deref(),
            Some(&b"first"[..]),
            "the registry at the cut, not a later one"
        ),
    }
}

// -- Crash campaign --

const RAFT_CAMPAIGN_ENTRIES: u64 = 24;

/// One campaign entry: a put naming it, an edge carrying its index and a +1
/// on a shared counter, across three trees.
fn raft_campaign_entry(index: u64, commit_ts: u64) -> Entry {
    use openraft::entry::RaftEntry;
    let proposal = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(index),
        mutations: unit![
            Mutation::Put {
                partition: PartitionId::Node,
                key: format!("node:00:c{index:04}").into_bytes(),
                value: b"x".to_vec(),
            },
            Mutation::Merge {
                partition: PartitionId::Adj,
                key: b"adj:C:out:1".to_vec(),
                operand: coordinode_storage::engine::merge::encode_add(index),
            },
            Mutation::Merge {
                partition: PartitionId::Counter,
                key: b"counter:campaign".to_vec(),
                operand: coordinode_storage::engine::merge::encode_counter_delta(1),
            },
        ],
        commit_ts: Timestamp::from_raw(commit_ts),
        start_ts: Timestamp::from_raw(commit_ts - 1),
        bypass_rate_limiter: false,
    };
    Entry::new_normal(log_id(1, index), Request::single(proposal))
}

/// Append and apply entries one by one until the first failure, with a full
/// flush, a flush of one tree alone, folds (every few entries under test) and
/// log purges on the way. Returns the entries applied.
async fn run_raft_campaign(
    engine: &Arc<StorageEngine>,
    log: &mut LogStore,
    sm: &mut CoordinodeStateMachine,
    base_ts: u64,
) -> Vec<u64> {
    use lsm_tree::AbstractTree;
    let mut applied = Vec::new();
    for i in 1..=RAFT_CAMPAIGN_ENTRIES {
        let entry = raft_campaign_entry(i, base_ts + i);
        // openraft applies an entry only once the log reports it durable.
        let (durable_tx, durable) = <TypeConfig as openraft::type_config::TypeConfigExt>::oneshot();
        if log
            .append(vec![entry.clone()], IOFlushed::signal(durable_tx))
            .await
            .is_err()
            || !matches!(durable.await, Ok(Ok(())))
        {
            return applied;
        }
        let stream = futures_util::stream::iter(std::iter::once(Ok((entry, None))));
        if sm.apply(stream).await.is_err() {
            return applied;
        }
        applied.push(i);
        let step = match i {
            7 => engine.persist().map_err(|e| e.to_string()),
            // One tree's flush made durable alone.
            9 => engine
                .tree(Partition::Adj)
                .map_err(|e| e.to_string())
                .and_then(|t| {
                    t.flush_active_memtable(0).map_err(|e| e.to_string())?;
                    t.persist_flushes().map_err(|e| e.to_string())
                }),
            // One tree's flush left to the next barrier, as the flush workers
            // leave it: the log purge below must not pass it.
            11 => engine
                .tree(Partition::Node)
                .map_err(|e| e.to_string())
                .and_then(|t| {
                    t.flush_active_memtable(0)
                        .map_err(|e| e.to_string())
                        .map(|_| ())
                }),
            13 | 19 => log.purge(log_id(1, i)).await.map_err(|e| e.to_string()),
            _ => Ok(()),
        };
        if step.is_err() {
            return applied;
        }
    }
    applied
}

fn check_raft_campaign(engine: &StorageEngine, applied: &[u64], label: &str) {
    let present: Vec<u64> = (1..=RAFT_CAMPAIGN_ENTRIES)
        .filter(|i| {
            engine
                .get(Partition::Node, format!("node:00:c{i:04}").as_bytes())
                .unwrap()
                .is_some()
        })
        .collect();
    for i in applied {
        assert!(present.contains(i), "{label}: applied entry {i} lost");
    }
    let counter = engine
        .get(Partition::Counter, b"counter:campaign")
        .unwrap()
        .map(|v| coordinode_storage::engine::merge::decode_counter(&v).unwrap())
        .unwrap_or(0);
    assert_eq!(
        counter,
        present.len() as i64,
        "{label}: each present entry counted once (present {present:?})"
    );
    let edges: Vec<u64> = engine
        .get(Partition::Adj, b"adj:C:out:1")
        .unwrap()
        .map(|v| {
            coordinode_core::graph::edge::PostingList::from_bytes(&v)
                .unwrap()
                .iter()
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(edges, present, "{label}: the edges are the present entries");
}

/// Reopen after the cut the way openraft does.
async fn recover_raft(rig: &coordinode_test_fixtures::PowerRig) -> Arc<StorageEngine> {
    let (engine, oracle) = open_rig_engine(rig);
    replay_log(engine, oracle).await
}

/// What openraft does over a reopened store: resume at the state machine's
/// applied position and re-deliver every log entry after it.
async fn replay_log(
    engine: Arc<StorageEngine>,
    oracle: Arc<coordinode_core::txn::timestamp::TimestampOracle>,
) -> Arc<StorageEngine> {
    let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle))
        .expect("reopen state machine");
    let (applied, _) = sm.applied_state().await.unwrap();
    let from = applied.map_or(0, |id| id.index + 1);
    let redelivered = log.try_get_log_entries(from..).await.unwrap();
    let stream = futures_util::stream::iter(redelivered.into_iter().map(|e| Ok((e, None))));
    sm.apply(stream).await.expect("re-apply");
    drop(sm);
    drop(log);
    engine
}

async fn raft_cut_at(op: lsm_tree::fs::FaultOp, k: u64) -> bool {
    let rig = coordinode_test_fixtures::PowerRig::new();
    let applied;
    {
        let (engine, oracle) = open_rig_engine(&rig);
        let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
        let mut sm =
            CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(Arc::clone(&oracle)))
                .expect("open state machine");
        let base_ts = oracle.current().as_raw() + 1_000;
        rig.fail_from(op, k);
        applied = run_raft_campaign(&engine, &mut log, &mut sm, base_ts).await;
        drop(sm);
        drop(log);
        rig.cut(engine);
    }
    for round in 0..2 {
        let engine = recover_raft(&rig).await;
        check_raft_campaign(
            &engine,
            &applied,
            &format!("{op:?} cut at {k}, open {round}"),
        );
        rig.cut(engine);
    }
    (applied.len() as u64) < RAFT_CAMPAIGN_ENTRIES
}

/// A power cut at every operation of one kind the Raft workload performs,
/// cut points run concurrently in windows. Returns how many were reached.
async fn raft_cut_at_every(op: lsm_tree::fs::FaultOp) -> u64 {
    let window = std::thread::available_parallelism().map_or(4, |n| n.get() as u64);
    let mut reached = 0;
    let mut start = 0;
    loop {
        let handles: Vec<_> = (start..start + window)
            .map(|k| tokio::spawn(raft_cut_at(op, k)))
            .collect();
        let mut window_hits = 0;
        for handle in handles {
            if handle.await.expect("cut point task") {
                window_hits += 1;
            }
        }
        reached += window_hits;
        if window_hits < window {
            return reached;
        }
        start += window;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_power_cut_at_any_sync_leaves_every_raft_entry_once() {
    // Log appends, table and manifest publishes, folds and purges all end in
    // a sync: a full one, or a data sync where the trees order their writes
    // with a barrier. Cutting at both walks the Raft path's whole durability
    // order.
    let full = raft_cut_at_every(lsm_tree::fs::FaultOp::SyncAll).await;
    let data = raft_cut_at_every(lsm_tree::fs::FaultOp::SyncData).await;
    assert!(full + data > 0, "the workload reached no sync");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_power_cut_at_any_write_leaves_every_raft_entry_once() {
    assert!(raft_cut_at_every(lsm_tree::fs::FaultOp::Write).await > 0);
}

// -- Config --

#[test]
fn default_config_values() {
    let config = default_raft_config();
    // default_raft_config honours the COORDINODE_TEST_RAFT_GENEROUS_TIMEOUTS
    // escape hatch (set in CI); assert the branch matching the current env.
    if std::env::var_os("COORDINODE_TEST_RAFT_GENEROUS_TIMEOUTS").is_some() {
        assert_eq!(config.heartbeat_interval, 150);
        assert_eq!(config.election_timeout_min, 1500);
        assert_eq!(config.election_timeout_max, 3000);
    } else {
        assert_eq!(config.heartbeat_interval, 150);
        assert_eq!(config.election_timeout_min, 300);
        assert_eq!(config.election_timeout_max, 600);
    }
    assert_eq!(config.max_payload_entries, 300);
}

// -- Purge persistence tests --

/// A Raft log whose write fails, as on a full disk, appends nothing more:
/// the batch that failed is refused, and so is every batch after it, so no
/// entry is written or acknowledged past one that may be lost. Reopened,
/// the log holds an unbroken run of entries ending at what is durable.
#[tokio::test]
async fn a_failed_log_write_stops_the_raft_log() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().to_path_buf();
    let config = || {
        StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            &path,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )])
    };
    {
        let engine = Arc::new(StorageEngine::open(&config()).expect("open"));
        let mut store = LogStore::open(Arc::clone(&engine)).expect("open log");
        // The answer openraft gets for an append: durable, or the failure.
        async fn appended(store: &mut LogStore, entry: Entry) -> Result<(), io::Error> {
            let (tx, rx) = <TypeConfig as openraft::type_config::TypeConfigExt>::oneshot();
            store
                .append(vec![entry], IOFlushed::signal(tx))
                .await
                .expect("an append is taken; the writer answers it");
            rx.await.expect("answered")
        }
        appended(&mut store, make_entry(1, 1, "a"))
            .await
            .expect("1 durable");
        appended(&mut store, make_entry(2, 1, "b"))
            .await
            .expect("2 durable");
        store.oplog.lock().expect("oplog").fail_writes();
        assert!(
            appended(&mut store, make_entry(3, 1, "c")).await.is_err(),
            "the write fails"
        );
        assert!(
            appended(&mut store, make_entry(4, 1, "d")).await.is_err(),
            "nothing is acknowledged past the failure"
        );
    }
    let engine = Arc::new(StorageEngine::open(&config()).expect("reopen"));
    let mut store = LogStore::open(Arc::clone(&engine)).expect("reopen log");
    let entries = store.try_get_log_entries(1..).await.expect("read");
    let indexes: Vec<u64> = entries.iter().map(|e| e.log_id.index).collect();
    assert!(
        indexes == [1, 2] || indexes == [1, 2, 3],
        "an unbroken log ending at what is durable: {indexes:?}"
    );
}

#[tokio::test]
async fn log_store_purge_persists_last_purged_log_id() {
    let (_dir, engine) = test_engine();
    let mut store = LogStore::open(Arc::clone(&engine)).unwrap();

    let entries = vec![
        make_entry(1, 1, "a"),
        make_entry(2, 1, "b"),
        make_entry(3, 1, "c"),
    ];
    append_durable(&mut store, entries).await;
    engine.reset_raft_coverage(3, &[]).unwrap();

    // Initially no purge
    let state = store.get_log_state().await.unwrap();
    assert!(state.last_purged_log_id.is_none(), "no purge initially");

    // Purge up to index 2
    store.purge(log_id(1, 2)).await.unwrap();

    // Verify purge tracked in-session
    let state = store.get_log_state().await.unwrap();
    assert_eq!(
        state.last_purged_log_id.unwrap().index,
        2,
        "last_purged_log_id should be 2 after purge"
    );
}

#[tokio::test]
async fn log_store_purge_survives_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().to_path_buf();
    let config = || {
        StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            &path,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )])
    };

    // Step 1: write + purge
    {
        let engine = Arc::new(StorageEngine::open(&config()).expect("open"));
        let mut store = LogStore::open(Arc::clone(&engine)).unwrap();

        let entries = vec![
            make_entry(1, 1, "a"),
            make_entry(2, 1, "b"),
            make_entry(3, 1, "c"),
        ];
        append_durable(&mut store, entries).await;
        engine.reset_raft_coverage(3, &[]).unwrap();
        store.purge(log_id(1, 2)).await.unwrap();
    }

    // Step 2: reopen, verify purge state persisted
    {
        let engine = Arc::new(StorageEngine::open(&config()).expect("reopen"));
        let mut store = LogStore::open(engine).unwrap();

        let state = store.get_log_state().await.unwrap();
        assert_eq!(
            state.last_purged_log_id.unwrap().index,
            2,
            "last_purged_log_id should survive reopen"
        );
        // Only entry 3 should remain
        assert_eq!(
            state.last_log_id.unwrap().index,
            3,
            "entry 3 should survive purge"
        );
    }
}

// -- Snapshot persistence tests --

/// A build compacts the log against the applied store: it copies and
/// serializes nothing, and leaves nothing beside the store. The data is the
/// store itself, pinned when a follower needs it, and installs on another
/// member.
#[tokio::test]
async fn a_build_keeps_nothing_and_a_pin_serves_the_data() {
    let (_dir, engine) = test_engine();
    engine
        .put(Partition::Node, b"node:0:1", b"alice")
        .expect("put");
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open state machine");
    *sm.last_applied.lock().unwrap() = Some(log_id(1, 5));

    let told = built(&mut sm).await;
    assert_eq!(told.meta.last_log_id, Some(log_id(1, 5)));
    assert!(matches!(told.snapshot, SnapshotData::Empty));
    assert!(
        snapshot_files(&engine).is_empty(),
        "nothing kept beside the store: {:?}",
        snapshot_files(&engine)
    );

    let (meta, bytes) = sent(pinned(&mut sm).await);
    assert_eq!(meta.last_log_id, Some(log_id(1, 5)));
    let (_other_dir, other) = test_engine();
    let mut other_sm = CoordinodeStateMachine::new(Arc::clone(&other)).expect("open other");
    other_sm
        .install_snapshot(&meta, received(&other, &bytes))
        .await
        .expect("install");
    assert_eq!(
        other.get(Partition::Node, b"node:0:1").unwrap().as_deref(),
        Some(&b"alice"[..])
    );
    assert!(
        snapshot_files(&other).is_empty(),
        "the received copy goes once installed: {:?}",
        snapshot_files(&other)
    );
}

/// Before anything applied there is no snapshot to send.
#[tokio::test]
async fn nothing_applied_is_no_snapshot() {
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(engine).expect("open state machine");
    assert!(sm.get_current_snapshot().await.unwrap().is_none());
}

/// Every file in `engine`'s snapshot directory; none when it does not exist.
fn snapshot_files(engine: &StorageEngine) -> Vec<std::path::PathBuf> {
    let Ok(dir) = std::fs::read_dir(crate::snapshot::snapshot_dir(engine)) else {
        return Vec::new();
    };
    let mut files: Vec<_> = dir.map(|entry| entry.unwrap().path()).collect();
    files.sort();
    files
}

/// A snapshot is the store, and the store must not hold the previous
/// snapshot: otherwise every snapshot carries all the ones before it and
/// grows with each build over unchanged data.
#[tokio::test]
async fn a_snapshot_does_not_carry_the_previous_one() {
    let (_dir, engine) = test_engine();
    engine
        .put(Partition::Node, b"node:0:1", &vec![7u8; 64 * 1024])
        .expect("put");
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open state machine");

    let mut sizes = Vec::new();
    for index in [5, 6] {
        *sm.last_applied.lock().unwrap() = Some(log_id(1, index));
        built(&mut sm).await;
        let (_, data) = sent(pinned(&mut sm).await);
        sizes.push(data.len());
    }

    // A build flushes every tree, so the second pin holds a few more small
    // tables until compaction merges them; carrying the first snapshot would
    // add at least the first one's whole size.
    assert!(
        sizes[1] < 2 * sizes[0],
        "the second snapshot of unchanged data grew from {} to {} bytes",
        sizes[0],
        sizes[1]
    );
}

#[tokio::test]
async fn snapshot_survives_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().to_path_buf();
    let config = || {
        StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            &path,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )])
    };

    // Step 1: build snapshot
    {
        let engine = Arc::new(StorageEngine::open(&config()).expect("open"));
        engine
            .put(Partition::Node, b"node:0:1", b"alice")
            .expect("put");

        let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open state machine");
        *sm.last_applied.lock().unwrap() = Some(log_id(1, 10));

        built(&mut sm).await;
    }

    // Step 2: reopen, verify snapshot is still there
    {
        let engine = Arc::new(StorageEngine::open(&config()).expect("reopen"));
        let mut sm = CoordinodeStateMachine::new(engine).expect("reopen state machine");

        let snap = sm.get_current_snapshot().await.unwrap();
        assert!(snap.is_some(), "snapshot should survive reopen");

        let snap = snap.unwrap();
        assert_eq!(
            snap.meta.last_log_id.unwrap().index,
            10,
            "snapshot last_log_id should be 10"
        );
        assert_eq!(
            snap.meta.last_log_id.unwrap().committed_leader_id().term,
            1,
            "snapshot last_log_id term should be 1"
        );

        let (_, data) = sent(snap);
        assert_eq!(&data[..4], b"CNST", "the store streams after reopen");
    }
}

fn make_entry(index: u64, term: u64, title: &str) -> Entry {
    use openraft::entry::RaftEntry;

    let proposal = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(index),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: format!("node:1:{index}").into_bytes(),
            value: title.as_bytes().to_vec(),
        }],
        commit_ts: Timestamp::from_raw(1000 + index),
        start_ts: Timestamp::from_raw(1000 + index - 1),
        bypass_rate_limiter: false,
    };

    Entry::new_normal(log_id(term, index), Request::single(proposal))
}

// -- oracle.advance_to() during Raft apply --

#[test]
fn apply_advances_oracle_to_commit_ts() {
    use coordinode_core::txn::timestamp::TimestampOracle;

    let dir = tempfile::TempDir::new().unwrap();
    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = Arc::new(StorageEngine::open_with_oracle(&config, oracle.clone()).unwrap());
    let sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
        .expect("open state machine");

    // Apply proposal with commit_ts=500
    let result = sm.apply_proposal(&node_put(1, 500, b"data"), 1, 0).unwrap();
    assert_eq!(result.mutations_applied, 1);

    // Oracle should have advanced to at least 500
    let next_ts = oracle.next();
    assert!(
        next_ts.as_raw() > 500,
        "oracle should have advanced past 500, got {}",
        next_ts.as_raw()
    );
}

#[test]
fn apply_100_entries_oracle_monotonic() {
    use coordinode_core::txn::timestamp::TimestampOracle;

    let dir = tempfile::TempDir::new().unwrap();
    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = Arc::new(StorageEngine::open_with_oracle(&config, oracle.clone()).unwrap());
    let sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
        .expect("open state machine");

    // Apply 100 proposals with increasing commit_ts, one per entry
    for i in 1..=100u64 {
        let proposal = node_put(i, 1000 + i, format!("v{i}").as_bytes());
        sm.apply_proposal(&proposal, i, 0).unwrap();
    }

    // Oracle should be at least at 1100 (last commit_ts)
    let final_ts = oracle.next();
    assert!(
        final_ts.as_raw() > 1100,
        "oracle should be past 1100 after 100 entries, got {}",
        final_ts.as_raw()
    );

    // Verify all 100 writes are readable
    for i in 1..=100u64 {
        let val = engine
            .get(Partition::Node, format!("node:1:{i}").as_bytes())
            .unwrap();
        assert_eq!(
            val.as_deref(),
            Some(format!("v{i}").as_bytes()),
            "mismatch at i={i}"
        );
    }
}

#[test]
fn apply_without_oracle_still_works() {
    // State machine without oracle applies normally
    let (_dir, engine) = test_engine();
    let sm = CoordinodeStateMachine::new(engine.clone()).expect("open state machine");

    let result = sm.apply_proposal(&node_put(1, 500, b"data"), 1, 0).unwrap();
    assert_eq!(result.mutations_applied, 1);

    let val = engine.get(Partition::Node, b"node:1:1").unwrap();
    assert_eq!(val.as_deref(), Some(b"data".as_slice()));
}

#[test]
fn apply_seqnos_match_commit_ts_with_oracle() {
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };

    // Create engine WITH oracle so seqno = oracle timestamp
    let dir = tempfile::TempDir::new().unwrap();
    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = Arc::new(StorageEngine::open_with_oracle(&config, oracle.clone()).unwrap());
    let sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
        .expect("open state machine");
    // Opening re-anchored the oracle to the wall clock; the leader's commit
    // timestamps below are real HLC values inside the retention window (a
    // contrived tiny timestamp would sit below the horizon and be refused).
    let base = oracle.current().as_raw() + 1_000;

    // Apply at commit_ts=base+500
    let proposal = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(1),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: b"node:1:1".to_vec(),
            value: b"first".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(base + 500),
        start_ts: Timestamp::from_raw(base + 499),
        bypass_rate_limiter: false,
    };
    sm.apply_proposal(&proposal, 1, 0).unwrap();

    // Apply at commit_ts=base+700
    let proposal2 = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(2),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: b"node:1:1".to_vec(),
            value: b"second".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(base + 700),
        start_ts: Timestamp::from_raw(base + 699),
        bypass_rate_limiter: false,
    };
    sm.apply_proposal(&proposal2, 2, 0).unwrap();

    // Each entry is applied at exactly its commit_ts, so time travel by
    // commit_ts is exact in both directions: at +500 the first write is
    // there, at +499 nothing is, at +700 the second supersedes it and at
    // +699 the first is still the visible version. A storage snapshot at S
    // sees seqnos strictly below S, so "as of commit_ts T" reads at T + 1.
    let at = |offset: u64| {
        engine
            .snapshot_get(&(base + offset + 1), Partition::Node, b"node:1:1")
            .unwrap()
    };
    assert_eq!(at(499), None, "nothing visible before the first commit_ts");
    assert_eq!(at(500).as_deref(), Some(b"first".as_ref()));
    assert_eq!(at(699).as_deref(), Some(b"first".as_ref()));
    assert_eq!(at(700).as_deref(), Some(b"second".as_ref()));
    let current_snap = engine.snapshot();
    let val_current = engine
        .snapshot_get(&current_snap, Partition::Node, b"node:1:1")
        .unwrap();
    assert_eq!(
        val_current.as_deref(),
        Some(b"second".as_ref()),
        "current snapshot should see last write"
    );

    // Verify oracle advanced past the last applied commit_ts
    let final_ts = oracle.next();
    assert!(
        final_ts.as_raw() > base + 700,
        "oracle should be past {}, got {}",
        base + 700,
        final_ts.as_raw()
    );
}

#[test]
fn multi_mutation_entry_is_atomic_at_its_commit_ts() {
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };

    // A proposal carrying several mutations must be visible as a whole at its
    // commit_ts and invisible as a whole one tick earlier. Applying the
    // mutations at commit_ts, commit_ts + 1, ... (one seqno per op) passed
    // the single-mutation tests above while exposing a torn transaction to
    // any snapshot reader inside the range.
    let dir = tempfile::TempDir::new().unwrap();
    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = Arc::new(StorageEngine::open_with_oracle(&config, oracle.clone()).unwrap());
    let sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle.clone()))
        .expect("open state machine");
    // A real HLC commit timestamp inside the retention window (see
    // `apply_seqnos_match_commit_ts_with_oracle`).
    let commit_ts = oracle.current().as_raw() + 1_500;

    let keys: Vec<Vec<u8>> = (1..=5u64)
        .map(|i| format!("node:1:{i}").into_bytes())
        .collect();
    let proposal = RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(1),
        mutations: coordinode_storage::engine::scope::store_unit(keys.iter().map(|k| {
            Mutation::Put {
                partition: PartitionId::Node,
                key: k.clone(),
                value: b"v".to_vec(),
            }
        })),
        commit_ts: Timestamp::from_raw(commit_ts),
        start_ts: Timestamp::from_raw(commit_ts - 1),
        bypass_rate_limiter: false,
    };
    let applied = sm.apply_proposal(&proposal, 1, 0).unwrap();
    assert_eq!(applied.mutations_applied, 5);

    // A storage snapshot at S sees seqnos strictly below S: "as of
    // commit_ts - 1" is a snapshot at commit_ts, "as of commit_ts" a snapshot
    // at commit_ts + 1.
    for key in &keys {
        assert_eq!(
            engine
                .snapshot_get(&commit_ts, Partition::Node, key)
                .unwrap(),
            None,
            "no key of the entry is visible before its commit_ts"
        );
        assert_eq!(
            engine
                .snapshot_get(&(commit_ts + 1), Partition::Node, key)
                .unwrap()
                .as_deref(),
            Some(b"v".as_ref()),
            "every key of the entry is visible at its commit_ts"
        );
    }
    // The oracle hands out strictly newer timestamps after the apply.
    assert!(oracle.next().as_raw() > commit_ts);
}

// ── Regression: unclean shutdown restart ─────────────────────────────────
//
// Bug: CoordiNode 0.3.17 crashed on restart with:
//   "create segment /data/oplog/0/oplog-00000000000000000000.bin: File exists (os error 17)"
//
// Root cause: the end of the log was read from a key recorded beside it,
// absent after the crash while the segment file existed. On restart,
// last_log_id=None → openraft called initialize() → SegmentWriter::create
// with create_new(true) on the existing segment → EEXIST.
//
// Fix: LogStore::open() reads the end of the log from its segments.

/// On re-open, last_log_id is read from the segment the entries went to
/// (not None), preventing the EEXIST crash.
#[tokio::test]
async fn restart_after_crash_recovers_last_log_id_from_oplog() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);

    // ── First "run": write entries ──
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("open engine"));
        let mut store = LogStore::open(Arc::clone(&engine)).expect("open store");

        let entries = vec![
            make_entry(1, 1, "alpha"),
            make_entry(2, 1, "beta"),
            make_entry(3, 1, "gamma"),
        ];
        store
            .append(entries, IOFlushed::noop())
            .await
            .expect("append");

        // State should have last_log_id=3 after a normal append.
        let state = store.get_log_state().await.expect("get_log_state");
        assert_eq!(
            state.last_log_id.expect("last_log_id after append").index,
            3
        );
    }

    // ── Restart: re-open the same data directory ──────────────────────────
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("re-open engine"));
        let mut store = LogStore::open(engine).expect("re-open store");

        let state = store
            .get_log_state()
            .await
            .expect("get_log_state after restart");

        // last_log_id must be recovered from the oplog segment, not None.
        // Without the fix this would be None → openraft calls initialize() →
        // SegmentWriter::create on existing segment → EEXIST crash.
        let recovered = state.last_log_id.expect(
            "last_log_id must be recovered from oplog after simulated crash; \
                 None would cause EEXIST crash on restart",
        );
        assert_eq!(
            recovered.index, 3,
            "recovered index must match last appended entry"
        );
    }
}

/// Variant: crash on a sealed segment (proper footer present).
/// After normal rotation the last segment has a footer → SegmentReader::open
/// succeeds on the fast path.  Recovery must still work.
#[tokio::test]
async fn restart_after_crash_with_sealed_segment_recovers_last_log_id() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);

    {
        let engine = Arc::new(StorageEngine::open(&config).expect("open engine"));
        let mut store = LogStore::open(Arc::clone(&engine)).expect("open store");

        let entries = vec![make_entry(1, 1, "x"), make_entry(2, 1, "y")];
        store
            .append(entries, IOFlushed::noop())
            .await
            .expect("append");

        // Force segment rotation so the active writer gets a footer.
        store.oplog.lock().expect("lock").rotate().expect("rotate");
    }

    {
        let engine = Arc::new(StorageEngine::open(&config).expect("re-open engine"));
        let mut store = LogStore::open(engine).expect("re-open store");

        let state = store.get_log_state().await.expect("get_log_state");
        let recovered = state
            .last_log_id
            .expect("last_log_id must be recovered from sealed segment");
        assert_eq!(recovered.index, 2);
    }
}

/// A log of entries 1..=6 in two sealed segments (1..=3, 4..=6) with
/// `committed` recorded, whose first segment then lost its footer and part of
/// entry 3 the way a disk shows writes it lost after a failed fsync.
async fn log_with_a_hole_at_3(committed: u64) -> (tempfile::TempDir, StorageConfig) {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = Arc::new(StorageEngine::open(&config).expect("open engine"));
    let active = raft_oplog_dirs(&engine, 0).expect("oplog dirs").active;
    {
        let mut store = LogStore::open(Arc::clone(&engine)).expect("open store");
        append_durable(&mut store, (1..=3).map(|i| make_entry(i, 1, "x")).collect()).await;
        store.oplog.lock().expect("lock").rotate().expect("rotate");
        append_durable(&mut store, (4..=6).map(|i| make_entry(i, 1, "x")).collect()).await;
        store.oplog.lock().expect("lock").rotate().expect("rotate");
        store
            .save_committed(Some(log_id(1, committed)))
            .await
            .expect("committed");
        engine
            .persist_partition(Partition::Raft)
            .expect("persist committed");
    }
    drop(engine);
    let first = active.join(format!("oplog-{:020}.bin", 1));
    let mut bytes = std::fs::read(&first).expect("read segment");
    let at = bytes.len() - (coordinode_storage::oplog::FOOTER_SIZE as usize + 8);
    bytes[at..].fill(0);
    std::fs::write(&first, &bytes).expect("write segment");
    (dir, config)
}

/// Committed entries are never cut away. When writes the disk lost leave a
/// hole at or below the committed index, the log is refused rather than
/// reopened shorter than what was acknowledged, and its segments stay as they
/// were.
#[tokio::test]
async fn a_hole_below_the_committed_index_refuses_the_log() {
    let (_dir, config) = log_with_a_hole_at_3(5).await;
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
    let err = LogStore::open(Arc::clone(&engine))
        .err()
        .expect("a hole below committed must refuse the log");
    assert!(
        err.to_string().contains("from index 3"),
        "names the first lost index: {err}"
    );
}

/// A member whose peers still hold what its disk lost opens instead: the log
/// ends before the hole, the committed index comes down to that end so the
/// state machine is not asked to replay entries that are gone, and the lost
/// committed entry is recorded durably, so a restart before the member has
/// caught up keeps it out of elections all the same.
#[tokio::test]
async fn a_member_whose_peers_hold_the_lost_entries_opens_to_catch_up() {
    let (_dir, config) = log_with_a_hole_at_3(5).await;
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        let (mut store, through) =
            LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp).expect("open");
        assert_eq!(through, Some(log_id(1, 5)), "the lost committed entry");
        let state = store.get_log_state().await.expect("log state");
        assert_eq!(state.last_log_id.map(|id| id.index), Some(2));
        assert_eq!(
            store.read_committed().await.expect("committed"),
            Some(log_id(1, 2)),
            "committed comes down to what the log holds"
        );
    }
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
    let (_, through) =
        LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp).expect("open again");
    assert_eq!(through, Some(log_id(1, 5)), "the loss survives a restart");

    // Without peers to catch up from, a recorded loss refuses the member.
    drop(engine);
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
    let err = LogStore::open(Arc::clone(&engine))
        .err()
        .expect("a member alone cannot recover what it lost");
    assert!(err.to_string().contains("index 5"), "{err}");

    // Caught up, the record goes, and the member opens like any other.
    clear_catch_up(&engine).expect("clear");
    let (_, through) =
        LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp).expect("open caught up");
    assert_eq!(through, None);
}

/// Record, durably, that the store's data holds every log entry through
/// `through`: what the state machine's applies, flushed, leave.
fn data_holds_through(config: &StorageConfig, through: LogId) {
    let engine = StorageEngine::open(config).expect("open engine");
    engine
        .reset_raft_coverage(
            through.index + 1,
            &rmp_serde::to_vec(&through).expect("encode"),
        )
        .expect("coverage");
}

/// The bound the trees of [`purged_past_some_trees`] left behind stand at,
/// and the entry its log is purged through, from a later term.
const BEHIND: (u64, u64) = (1, 2);
const PURGED: (u64, u64) = (2, 8);

/// A store whose log is purged through [`PURGED`], every tree holding the
/// entries through it but those `behind` names, which record [`BEHIND`].
fn purged_past_some_trees(
    behind: impl Fn(&StorageEngine, TreeId) -> bool,
) -> (tempfile::TempDir, StorageConfig, Arc<StorageEngine>) {
    let (dir, engine) = test_engine();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let encoded = |(term, index)| rmp_serde::to_vec(&log_id(term, index)).expect("encode");
    engine
        .reset_raft_coverage(BEHIND.1 + 1, &encoded(BEHIND))
        .expect("coverage");
    engine.fold_raft_coverage(0, PURGED.1 + 1, &encoded(PURGED), |tree| {
        behind(&engine, tree)
    });
    engine
        .put(Partition::Raft, KEY_PURGED, &encoded(PURGED))
        .expect("purge point");
    engine.persist().expect("persist");
    (dir, config, engine)
}

/// The entry a member resumes after, told alike to the log's open, the
/// offline survey and the state machine.
async fn resumed_after(engine: &Arc<StorageEngine>) -> Option<LogId> {
    let applied = applied_point(engine).expect("applied point");
    let surveyed = offline_reset::survey(engine).expect("survey").applied;
    assert_eq!(surveyed, applied, "the survey");
    let mut sm = CoordinodeStateMachine::new(Arc::clone(engine)).expect("state machine");
    let (resumed, _) = sm.applied_state().await.expect("applied state");
    assert_eq!(resumed, applied, "the state machine");
    applied
}

/// Trees of a namespace below the purge point were closed whole before it:
/// the member resumes after the very entry the log was purged through, term
/// included. A purge that reached no tree's bound leaves the bound.
#[tokio::test]
async fn a_member_resumes_after_the_purge_over_a_closed_namespaces_trees() {
    let in_namespace = |_: &StorageEngine, tree: TreeId| matches!(tree.scope, Scope::Namespace(_));
    let (_dir, _, engine) = purged_past_some_trees(in_namespace);
    let resumed = resumed_after(&engine).await;
    assert_eq!(resumed, Some(log_id(PURGED.0, PURGED.1)));

    let encoded = rmp_serde::to_vec(&log_id(1, 1)).expect("encode");
    engine
        .put(Partition::Raft, KEY_PURGED, &encoded)
        .expect("an earlier purge point");
    let resumed = resumed_after(&engine).await;
    assert_eq!(resumed, Some(log_id(BEHIND.0, BEHIND.1)));
}

/// A tree of the deployment's own set never closes, so one below the purge
/// point lost what the log no longer holds: its bound stands.
#[tokio::test]
async fn a_system_tree_behind_the_purge_keeps_its_bound() {
    let records = |_: &StorageEngine, tree| tree == TreeId::system(Partition::Deployment);
    let (_dir, _, engine) = purged_past_some_trees(records);
    let resumed = resumed_after(&engine).await;
    assert_eq!(resumed, Some(log_id(BEHIND.0, BEHIND.1)));
}

/// A tree under a rebuild has no bound until the rebuild ends, so it is not
/// among those below the purge point and does not hold the member back from
/// it: below the purge the member could not start, and no leader could send it
/// the snapshot that ends the rebuild. What the tree lacks is told by the
/// rebuild, which stays owed over a restart until it is done.
#[tokio::test]
async fn an_unfinished_rebuild_stays_owed_past_the_purge() {
    let in_namespace = |_: &StorageEngine, tree: TreeId| matches!(tree.scope, Scope::Namespace(_));
    let (_dir, config, engine) = purged_past_some_trees(in_namespace);
    drop(
        engine
            .begin_partition_rebuild(Partition::Node, &Vec::new())
            .expect("begin"),
    );
    let node = engine.tree_id(Partition::Node);
    let base = engine.raft_coverage().expect("coverage").base_of(node);
    assert_eq!(base, None, "the tree under the rebuild has no bound");
    let purge = Some(log_id(PURGED.0, PURGED.1));
    assert_eq!(resumed_after(&engine).await, purge);
    assert!(engine.owes_a_rebuild().expect("owed"));
    drop(engine);

    let engine = Arc::new(StorageEngine::open(&config).expect("reopen"));
    assert_eq!(engine.pending_rebuilds().expect("owed"), [node]);
    assert_eq!(resumed_after(&engine).await, purge, "after a restart");
    assert!(engine.owes_a_rebuild().expect("owed"), "after a restart");

    let repair = engine
        .begin_partition_rebuild(Partition::Node, &Vec::new())
        .expect("begin again");
    let through = log_id(PURGED.0, PURGED.1);
    let encoded = rmp_serde::to_vec(&through).expect("encode");
    engine
        .finish_raft_rebuild(repair, PURGED.1 + 1, &encoded)
        .expect("finish");
    assert_eq!(resumed_after(&engine).await, Some(through), "rebuilt");
    assert!(!engine.owes_a_rebuild().expect("owed"), "rebuilt");
}

/// A tree the open repaired without some of its rows holds less than the
/// purge found in it: until it is rebuilt the position stays below the purge.
#[tokio::test]
async fn a_tree_repaired_with_loss_keeps_the_position_below_the_purge() {
    let (dir, config, engine) = purged_past_some_trees(|engine, tree| {
        matches!(tree.scope, Scope::Namespace(_)) && tree != engine.tree_id(Partition::Node)
    });
    engine
        .put(Partition::Node, b"node:1:1", b"lost")
        .expect("put");
    engine.persist().expect("persist");
    let node = engine.tree_id(Partition::Node);
    drop(engine);
    let tree = dir.path().join(node.dir());
    for entry in std::fs::read_dir(&tree).expect("list the tree") {
        let path = entry.expect("entry").path();
        let name = path.file_name().expect("name").to_string_lossy();
        // The version files: without them the open rebuilds the tree from
        // its tables.
        let version = name.strip_prefix('v').or(name.strip_prefix("edits-"));
        if version.is_some_and(|id| id.parse::<u64>().is_ok()) {
            std::fs::remove_file(&path).expect("lose a version file");
        }
    }
    for entry in std::fs::read_dir(tree.join("tables")).expect("list the tables") {
        let path = entry.expect("entry").path();
        let zeroed = vec![0; std::fs::read(&path).expect("read a table").len()];
        std::fs::write(&path, zeroed).expect("damage a table");
    }

    let engine = Arc::new(StorageEngine::open(&config).expect("reopen repairs the tree"));
    let repairs = engine.open_repairs();
    assert!(
        repairs.iter().any(|r| r.tree == node && r.is_lossy()),
        "{repairs:?}"
    );
    let resumed = resumed_after(&engine).await;
    assert_eq!(resumed, Some(log_id(BEHIND.0, BEHIND.1)));
}

/// A member alone whose loss record names entries its data already holds
/// lost nothing it needs: the entries are applied, only their log copies
/// are gone. It opens, and the record goes, so later restarts open too. This
/// is the state a disk that lost writes left a one-member group in: a restart
/// recorded the loss after the entries had been applied, and every restart
/// after it refused the member for good.
#[tokio::test]
async fn a_recorded_loss_the_data_already_holds_does_not_refuse_a_member_alone() {
    let (_dir, config) = log_with_a_hole_at_3(5).await;
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        let (_, through) =
            LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp).expect("open");
        assert_eq!(through, Some(log_id(1, 5)), "the loss is recorded");
    }
    data_holds_through(&config, log_id(1, 6));

    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        LogStore::open(Arc::clone(&engine)).expect("a loss the data holds past refuses nothing");
    }
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
    let (_, through) =
        LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp).expect("open again");
    assert_eq!(through, None, "the record is gone for later restarts");
}

/// A hole the data already holds past costs a member alone nothing: the open
/// neither refuses it nor records a loss, since every entry the hole took is
/// applied. Entries past what the data holds are still guarded, as
/// [`a_hole_below_the_committed_index_refuses_the_log`] shows.
#[tokio::test]
async fn a_hole_the_data_already_holds_past_opens_a_member_alone() {
    let (_dir, config) = log_with_a_hole_at_3(5).await;
    data_holds_through(&config, log_id(1, 6));
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        let (_, through) = LogStore::open_with(Arc::clone(&engine), LostCommitted::Refuse)
            .expect("nothing the data lacks is lost");
        assert_eq!(through, None, "no loss is recorded");
    }
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
    LogStore::open(Arc::clone(&engine)).expect("and a restart opens it again");
}

/// A member with peers whose disk lost committed log entries catches up even
/// when its data holds past them: its vote is judged by its log, not by its
/// data, so a vote cast on the shorter log could elect a leader without those
/// entries. A new loss is recorded, and a recorded one survives a restart,
/// until its leader has sent the entries again.
#[tokio::test]
async fn a_member_with_peers_catches_up_on_a_loss_its_data_holds_past() {
    let (_dir, config) = log_with_a_hole_at_3(5).await;
    data_holds_through(&config, log_id(1, 6));
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        let (_, through) = LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp)
            .expect("open to catch up");
        assert_eq!(through, Some(log_id(1, 5)), "the new loss is recorded");
    }
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
    let (_, through) =
        LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp).expect("open again");
    assert_eq!(
        through,
        Some(log_id(1, 5)),
        "the recorded loss survives a restart"
    );
}

/// A member alone killed mid-write whose disk then lost the tail of its
/// newest, unsealed segment below the committed index: entries 1..=6
/// committed, the data through 2, the bytes of 4..=6 gone. Nothing can
/// restore them, so the open refuses, as it does for a hole in a sealed
/// segment; it must not end the log at 3 and go on without them.
#[tokio::test]
async fn a_lost_tail_below_the_committed_index_refuses_a_member_alone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let active = {
        let engine = Arc::new(StorageEngine::open(&config).expect("open engine"));
        let active = raft_oplog_dirs(&engine, 0).expect("oplog dirs").active;
        let mut store = LogStore::open(Arc::clone(&engine)).expect("open store");
        append_durable(&mut store, (1..=6).map(|i| make_entry(i, 1, "x")).collect()).await;
        store
            .save_committed(Some(log_id(1, 6)))
            .await
            .expect("committed");
        store.sync.wait_idle();
        engine
            .persist_partition(Partition::Raft)
            .expect("persist committed");
        active
    };
    data_holds_through(&config, log_id(1, 2));
    let segment = active.join(format!("oplog-{:020}.bin", 1));
    let mut bytes = std::fs::read(&segment).expect("read segment");
    let kept = bytes.len() / 2;
    bytes[kept..].fill(0);
    std::fs::write(&segment, &bytes).expect("write segment");

    // The server's open looks for an embedded journal to retire in the same
    // directory first; that look must leave the consensus log as it found it.
    assert!(
        !coordinode_storage::engine::core::Deployment::retire_embedded_journal(&config)
            .expect("look for a journal"),
        "a consensus log is no journal to retire"
    );
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
    let err = LogStore::open(Arc::clone(&engine))
        .err()
        .expect("committed entries the data lacks are gone: the member is refused");
    assert!(err.to_string().contains("acknowledged"), "{err}");
}

/// A member alone whose disk lost committed entries its data does not hold:
/// entries 1..=6 with 5 committed, a hole at 3, the data through 2, a vote
/// and a member binding. Its log is refused at open, as nothing can restore
/// what it lost.
async fn a_member_alone_that_lost_what_its_data_lacks() -> (tempfile::TempDir, StorageConfig) {
    let (dir, config) = log_with_a_hole_at_3(5).await;
    data_holds_through(&config, log_id(1, 2));
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        // Opened past the hole only to give the member its vote and binding.
        let (mut store, _) =
            LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp).expect("open");
        store.save_vote(&Vote::new(1, 1)).await.expect("vote");
        store
            .bind_member(MemberBinding { group: 0, node: 1 })
            .expect("bind");
    }
    (dir, config)
}

/// The offline reset of a member alone that lost committed entries its data
/// lacks: the report names the state of the data as the recovery point and
/// the entries past it as given up, the reset leaves a member that opens with
/// its log purged and committed one past every index it ever named (so new
/// entries take no index a position handed out before refers to), and it
/// keeps opening after a restart.
#[tokio::test]
async fn an_offline_reset_reopens_a_member_alone_from_the_state_of_its_data() {
    let (_dir, config) = a_member_alone_that_lost_what_its_data_lacks().await;
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        let err = LogStore::open(Arc::clone(&engine))
            .err()
            .expect("the member is refused before the reset");
        assert!(err.to_string().contains("index 5"), "{err}");
    }
    let engine = StorageEngine::open(&config).expect("reopen engine");
    let survey = offline_reset::survey(&engine).expect("survey");
    let plan = offline_reset::plan(&survey).expect("a reset can be made");
    assert_eq!(plan.recovery_point, log_id(1, 2), "the state of the data");
    assert_eq!(plan.highest.index, 6, "the last entry a segment holds");
    assert_eq!(plan.given_up, (3, 6));
    assert_eq!(plan.held_unapplied, 3, "entries 4..=6 are whole, 3 is not");
    assert_eq!(plan.floor, log_id(1, 7));
    offline_reset::apply(&engine, &plan).expect("reset");
    assert_eq!(
        offline_reset::survey(&engine)
            .expect("survey")
            .segments
            .len(),
        0,
        "no segment is left"
    );
    drop(engine);

    for open in ["after the reset", "after a restart"] {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        let mut store = LogStore::open(Arc::clone(&engine)).expect("the member opens");
        let state = store.get_log_state().await.expect("log state");
        assert_eq!(state.last_purged_log_id, Some(log_id(1, 7)), "{open}");
        assert_eq!(state.last_log_id, Some(log_id(1, 7)), "{open}");
        assert_eq!(
            store.read_committed().await.expect("committed"),
            Some(log_id(1, 7)),
            "{open}"
        );
        assert_eq!(
            applied_point(&engine).expect("applied"),
            Some(log_id(1, 7)),
            "the data stands at the floor {open}"
        );
    }
}

/// A reset is refused where its result could not be vouched for, and leaves
/// the store as it was: another voter holds the log; the data names no
/// applied point; the data holds everything named; the store changed since
/// the reset was planned.
#[tokio::test]
async fn an_offline_reset_is_refused_where_no_safe_point_exists() {
    use offline_reset::Refusal;

    let (_dir, config) = a_member_alone_that_lost_what_its_data_lacks().await;
    let engine = StorageEngine::open(&config).expect("reopen engine");
    let survey = offline_reset::survey(&engine).expect("survey");

    let unbound = offline_reset::Survey {
        member: None,
        ..survey.clone()
    };
    assert!(matches!(
        offline_reset::plan(&unbound),
        Err(Refusal::NoMember)
    ));
    let shared = offline_reset::Survey {
        known_voters: vec![1, 2],
        ..survey.clone()
    };
    assert!(matches!(
        offline_reset::plan(&shared),
        Err(Refusal::OtherVoters { voters }) if voters == vec![1, 2]
    ));
    let unapplied = offline_reset::Survey {
        applied: None,
        ..survey.clone()
    };
    assert!(matches!(
        offline_reset::plan(&unapplied),
        Err(Refusal::NoAppliedPoint)
    ));
    let whole = offline_reset::Survey {
        applied: Some(log_id(1, 6)),
        ..survey.clone()
    };
    assert!(matches!(
        offline_reset::plan(&whole),
        Err(Refusal::NothingLost { applied: 6 })
    ));

    let plan = offline_reset::plan(&survey).expect("a reset can be made");
    let stale = offline_reset::Plan {
        floor: log_id(1, 8),
        ..plan
    };
    assert!(matches!(
        offline_reset::apply(&engine, &stale),
        Err(Refusal::Changed)
    ));
    assert_eq!(
        offline_reset::survey(&engine)
            .expect("survey")
            .segments
            .len(),
        survey.segments.len(),
        "a refused reset removes nothing"
    );
}

/// A hole above the committed index lost only entries never acknowledged:
/// the log reopens ending right before it, and the entries past it are not
/// part of the log.
#[tokio::test]
async fn a_hole_above_the_committed_index_ends_the_log_before_it() {
    let (_dir, config) = log_with_a_hole_at_3(2).await;
    let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
    let mut store = LogStore::open(Arc::clone(&engine)).expect("reopen store");
    let state = store.get_log_state().await.expect("log state");
    assert_eq!(state.last_log_id.map(|id| id.index), Some(2));
    let entries = store.try_get_log_entries(1..7).await.expect("read");
    assert_eq!(
        entries.iter().map(|e| e.log_id.index).collect::<Vec<_>>(),
        vec![1, 2]
    );
}

// -- Temporal layout of the retained log --

/// The ordinary key of node `id` in shard 1.
fn node_key(id: u64) -> Vec<u8> {
    coordinode_core::graph::node::encode_node_key(
        1,
        coordinode_core::graph::node::NodeId::from_raw(id),
    )
}

/// A proposal writing `key` into the node partition.
fn node_key_put(id: u64, commit_ts: u64, key: Vec<u8>) -> RaftProposal {
    RaftProposal {
        id: coordinode_core::txn::proposal::ProposalId::from_raw(id),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key,
            value: b"v".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(commit_ts),
        start_ts: Timestamp::from_raw(commit_ts - 1),
        bypass_rate_limiter: false,
    }
}

/// A store at `dir` whose trees hold one ordinary node and whose consensus
/// log holds `entries` as this build writes them ([`LogStore::entry_to_oplog`]),
/// its marker as a release before the layout line left it.
fn store_with_log(dir: &std::path::Path, entries: &[Entry]) -> StorageConfig {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    {
        let engine = StorageEngine::open(&config).expect("open");
        engine
            .put(Partition::Node, &node_key(1), b"n")
            .expect("an ordinary node");
        engine.persist().expect("persist");
    }
    let records: Vec<_> = entries
        .iter()
        .map(|entry| LogStore::entry_to_oplog(entry).expect("encode"))
        .collect();
    let first = records.first().map_or(1, |r| r.index);
    let path = dir
        .join("oplog")
        .join("0")
        .join(format!("oplog-{first:020}.bin"));
    std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    let mut writer = coordinode_storage::oplog::SegmentWriter::create(
        &path,
        0,
        first,
        coordinode_storage::engine::config::SyncMethod::Full,
    )
    .expect("create");
    for record in &records {
        writer.append(record).expect("append");
    }
    writer.seal().expect("seal");
    coordinode_storage::format::write_marker(
        dir,
        coordinode_core::version::engine_format_version(),
        coordinode_storage::format::MarkerLayout::Unverified,
        &coordinode_storage::engine::footprint::Footprints::default(),
    )
    .expect("marker");
    config
}

/// Every file and directory under `dir`, with the bytes of each file.
fn tree_of(dir: &std::path::Path) -> Vec<(std::path::PathBuf, Option<Vec<u8>>)> {
    fn walk(
        root: &std::path::Path,
        dir: &std::path::Path,
        out: &mut Vec<(std::path::PathBuf, Option<Vec<u8>>)>,
    ) {
        for entry in std::fs::read_dir(dir).expect("list") {
            let path = entry.expect("entry").path();
            let relative = path.strip_prefix(root).expect("inside").to_path_buf();
            if path.is_dir() {
                out.push((relative, None));
                walk(root, &path, out);
            } else {
                out.push((relative, Some(std::fs::read(&path).expect("read"))));
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

/// A consensus entry whose proposals follow its envelope as unit frames,
/// the first in this build's layout and the second writing a temporal
/// version beside node records: the store is refused on open and keeps
/// every file as it was, its trees holding nothing of the earlier layout.
/// Bug prevented: the check reading only the envelope, whose proposals are
/// empty, or only the first unit, and recording a log a catching-up member
/// would apply the earlier layout from.
#[test]
fn a_consensus_entry_with_an_earlier_layout_row_in_its_second_unit_is_refused() {
    use openraft::entry::RaftEntry as _;
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = Entry::new_normal(
        log_id(1, 1),
        Request::batch(vec![
            node_key_put(1, 100, node_key(2)),
            node_key_put(
                2,
                101,
                coordinode_core::graph::node::encode_temporal_node_key(
                    1,
                    coordinode_core::graph::node::NodeId::from_raw(7),
                    10,
                ),
            ),
        ]),
    );
    let config = store_with_log(dir.path(), &[entry]);
    let before = tree_of(dir.path());
    let refusal = coordinode_storage::engine::core::Deployment::open(&config)
        .err()
        .expect("a store whose log holds the earlier layout is refused");
    assert!(
        matches!(
            refusal,
            coordinode_storage::error::StorageError::PreTimelineLayout {
                row: coordinode_core::graph::node_history::PreTimelineRow::VersionBesideNodes,
                ..
            }
        ),
        "refused for another reason: {refusal}"
    );
    assert_eq!(
        before,
        tree_of(dir.path()),
        "the refused open changed the store"
    );
}

/// A consensus entry whose second unit declares `Task IMPLIES Thing`
/// with no record of it under `Thing`: the store is refused on open
/// and keeps every file as it was, its trees holding nothing of the type.
/// Bug prevented: the check reading only the envelope or the first unit, and
/// a member catching up from this log to a catalog without the record.
#[test]
fn a_consensus_entry_declaring_an_unrecorded_implication_is_refused() {
    use coordinode_core::schema::definition::{
        LabelSchema, PlacementPolicy, encode_label_current_revision_key, encode_label_schema_key,
    };
    use coordinode_core::schema::label_id::{BindingState, LabelBinding, LabelId};
    use openraft::entry::RaftEntry as _;

    let [task, thing] = [10, 11].map(|raw| LabelId::new(raw).expect("an id"));
    let put = |key, value| Mutation::Put {
        partition: PartitionId::Schema,
        key,
        value,
    };
    let bind = |name: &str, id, revision, state| {
        let binding = LabelBinding {
            id,
            revision,
            state,
        };
        put(
            encode_label_current_revision_key(name),
            binding.encode().to_vec(),
        )
    };
    let mut schema = LabelSchema::new("Task", PlacementPolicy::NodeId);
    schema.set_implies(vec!["Thing".into()]);
    let mut declaring = node_key_put(2, 101, node_key(3));
    declaring.mutations = unit![
        bind("Thing", thing, 0, BindingState::Implicit),
        put(
            encode_label_schema_key(task, schema.schema_revision),
            schema.to_msgpack().expect("encode"),
        ),
        bind("Task", task, 1, BindingState::Declared),
    ];
    let entry = Entry::new_normal(
        log_id(1, 1),
        Request::batch(vec![node_key_put(1, 100, node_key(2)), declaring]),
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let config = store_with_log(dir.path(), &[entry]);
    let before = tree_of(dir.path());
    let refusal = coordinode_storage::engine::core::Deployment::open(&config)
        .err()
        .expect("a store whose log declares it unrecorded is refused");
    assert!(
        matches!(
            &refusal,
            coordinode_storage::error::StorageError::ImplicationUnrecorded { place, .. }
                if place.contains("entry 1 of log shard 0")
        ),
        "refused for another reason: {refusal}"
    );
    assert_eq!(
        before,
        tree_of(dir.path()),
        "the refused open changed the store"
    );
}

/// The same log with every unit in this build's layout, and a membership
/// entry that carries no unit, opens and records its layout.
#[test]
fn a_consensus_log_in_this_layout_opens() {
    use openraft::entry::RaftEntry as _;
    let dir = tempfile::tempdir().expect("tempdir");
    let membership = openraft::Membership::new(
        vec![std::collections::BTreeSet::from([1])],
        std::collections::BTreeMap::from([(1, MemberNode::new("http://node-1".into(), None))]),
    )
    .expect("a uniform configuration");
    let entries = [
        Entry::new_membership(log_id(1, 1), membership),
        Entry::new_normal(
            log_id(1, 2),
            Request::batch(vec![
                node_key_put(1, 100, node_key(2)),
                node_key_put(2, 101, node_key(3)),
            ]),
        ),
    ];
    let config = store_with_log(dir.path(), &entries);
    drop(coordinode_storage::engine::core::Deployment::open(&config).expect("opens"));
    assert_eq!(
        coordinode_storage::format::marker_layout(dir.path()).expect("marker"),
        Some(coordinode_storage::format::MarkerLayout::TimelineAndImplications)
    );
}
