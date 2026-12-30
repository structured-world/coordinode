use std::io::Read;

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::core::StorageEngine;

fn open(dir: &Path) -> StorageEngine {
    StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]))
    .expect("open")
}

/// One partition's rows, key and value.
type Rows = Vec<(Vec<u8>, Vec<u8>)>;

/// Every replicated partition's rows, as the receiver's install reads them.
fn rows(engine: &StorageEngine) -> Vec<(Partition, Rows)> {
    Partition::all()
        .iter()
        .copied()
        .filter(|p| *p != Partition::Raft)
        .map(|p| (p, engine.replicated_rows(p).expect("rows")))
        .collect()
}

fn stream(transfer: &mut StoreTransfer) -> Vec<u8> {
    let mut bytes = Vec::new();
    transfer.read_to_end(&mut bytes).expect("read the transfer");
    bytes
}

/// A store with flushed rows, rows still in the memtable, merge operands, a
/// range delete and a value large enough to live in a blob file.
fn populated(engine: &StorageEngine) {
    for i in 0..200u32 {
        engine
            .put(Partition::Node, format!("node:1:{i:05}").as_bytes(), b"v")
            .expect("put");
    }
    engine
        .merge(
            Partition::Counter,
            b"counter:degree:1",
            &crate::engine::merge::encode_counter_delta(3),
        )
        .expect("merge");
    engine
        .put(Partition::Blob, b"blob:1", &vec![7u8; 64 * 1024])
        .expect("blob");
    engine.persist().expect("persist");
    for i in 200..260u32 {
        engine
            .put(Partition::Node, format!("node:1:{i:05}").as_bytes(), b"w")
            .expect("put");
    }
    engine
        .remove_range(Partition::Node, b"node:1:00010", b"node:1:00020")
        .expect("remove range");
    engine
        .merge(
            Partition::Counter,
            b"counter:degree:1",
            &crate::engine::merge::encode_counter_delta(4),
        )
        .expect("merge");
}

/// The memtable entries of a tree wait for the stream's checksum in a file,
/// and read back as they were sent.
#[test]
fn stored_entries_read_back_as_sent() {
    let sent: Vec<PinnedEntry> = [
        (&b"a"[..], &b"one"[..], 3, lsm_tree::ValueType::Value),
        (b"b", b"", 7, lsm_tree::ValueType::Tombstone),
    ]
    .into_iter()
    .map(|(key, value, seqno, value_type)| PinnedEntry {
        key: key.into(),
        value: value.into(),
        seqno,
        value_type,
    })
    .collect();
    let len = entries_len(sent.iter().cloned()).expect("size");
    let bytes = encode_entries(sent.iter().cloned(), len).expect("encode");
    assert_eq!(bytes.len() as u64, len);

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("entries");
    let stored = store_entries(&mut bytes.as_slice(), &path).expect("store");
    assert_eq!(stored, Some(5), "the bytes of the keys and values");
    let mut entries = StoredEntries::open(&path).expect("open");
    let read: Vec<PinnedEntry> = entries.by_ref().collect();
    assert!(entries.failed.is_none());
    let plain = |entries: &[PinnedEntry]| -> Vec<_> {
        entries
            .iter()
            .map(|e| {
                (
                    e.key.to_vec(),
                    e.value.to_vec(),
                    e.seqno,
                    u8::from(e.value_type),
                )
            })
            .collect()
    };
    assert_eq!(plain(&read), plain(&sent));
}

/// Takes what is written to it, counting the writes.
#[derive(Default)]
struct Writes {
    count: usize,
    bytes: Vec<u8>,
}

impl Write for Writes {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.count += 1;
        self.bytes.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// What a transfer brings is written many entries at a time, whatever their
/// size. Bug prevented: each field of an entry was a write of its own, over a
/// hundred thousand of them for 100 MiB of rows in a memtable.
#[test]
fn a_received_store_is_written_in_large_pieces() {
    const LEAST: usize = 64 << 10;
    // A length of its own, so that no field ends where a buffer does.
    let value = vec![7u8; 4099];
    let sent = || {
        (0..300u64).map(|seqno| PinnedEntry {
            key: format!("node:1:{seqno:05}").into_bytes().into(),
            value: value.as_slice().into(),
            seqno,
            value_type: lsm_tree::ValueType::Value,
        })
    };
    let len = entries_len(sent()).expect("size");
    let bytes = encode_entries(sent(), len).expect("encode");
    let most = bytes.len() / LEAST + 1;

    let mut entries = Writes::default();
    // The count is read before the entries are.
    copy_entries(300, &mut &bytes[8..], &mut entries, read_error).expect("entries");
    assert_eq!(entries.bytes, bytes);
    assert!(entries.count <= most, "{} writes", entries.count);

    let mut file = Writes::default();
    let copied = copy_file(&mut bytes.as_slice(), &mut file, Some(len)).expect("file");
    assert_eq!(copied, len);
    assert_eq!(file.bytes, bytes);
    assert!(file.count <= most, "{} writes", file.count);
}

/// A tree without memtable entries makes no file, and a stream that ends
/// within an entry, or names a value type that is none, is refused.
#[test]
fn entries_that_do_not_read_whole_are_not_stored() {
    let dir = tempfile::tempdir().expect("tempdir");
    let none = dir.path().join("none");
    assert_eq!(
        store_entries(&mut &[0u8; 8][..], &none).expect("none"),
        None
    );
    assert!(!none.exists());

    let entry = PinnedEntry {
        key: b"key"[..].into(),
        value: b"value"[..].into(),
        seqno: 1,
        value_type: lsm_tree::ValueType::Value,
    };
    let len = entries_len(std::iter::once(entry.clone())).expect("size");
    let whole = encode_entries(std::iter::once(entry), len).expect("encode");
    // Every length short of the whole, past the count.
    for cut in 8..whole.len() {
        let path = dir.path().join(format!("cut-{cut}"));
        let err = store_entries(&mut &whole[..cut], &path).expect_err("cut");
        assert!(
            matches!(err, StorageError::Serialization(_)),
            "{cut}: {err}"
        );
    }
    let mut foreign = whole;
    if let Some(value_type) = foreign.last_mut() {
        *value_type = 0xFF;
    }
    let err = store_entries(&mut foreign.as_slice(), &dir.path().join("foreign"))
        .expect_err("no such value type");
    assert!(matches!(err, StorageError::Serialization(_)), "{err}");
}

/// Entries whose file gives back fewer than it holds rebuild no tree: the
/// iterator that hands them to the engine can only end, so why it ended is
/// asked for after.
#[test]
fn a_tree_missing_stored_entries_is_not_rebuilt() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    populated(&source);
    let sent = stream(&mut source.pin_store().expect("pin"));
    let target = tempfile::tempdir().expect("tempdir");
    let (trees, _) = read_trees(&mut sent.as_slice(), target.path()).expect("read the trees");
    let tree = trees
        .into_iter()
        .find(|tree| tree.name == TreeName::Partition(source.tree_id(Partition::Node)))
        .expect("the node tree");
    let entries = tree.entries.clone().expect("its memtable held rows");
    let whole = std::fs::read(&entries).expect("read");
    std::fs::write(&entries, &whole[..whole.len() - 4]).expect("cut");
    let config = Deployment::read_base_config(target.path());
    let err = restore_tree(&config, tree)
        .err()
        .expect("the last entry is cut");
    assert!(matches!(err, StorageError::Serialization(_)), "{err}");
}

/// The trees a transfer of `source` carries.
fn trees_sent(sent: &[u8]) -> u32 {
    let at = MAGIC.len() + 1;
    u32::from_le_bytes(sent[at..at + 4].try_into().expect("four bytes"))
}

/// A received store is a source to read, removed with its receiver and
/// cleared at the next open after a crash: building it, reading it and
/// closing it wait for no sync, however many of its trees are empty. Each
/// tree synced on its own made a receive cost dozens of waits for the disk
/// before the install, which is what a member's durability rests on, began.
/// What the trees ask of their file system is counted; the few files written
/// past it (the marker, the files of the stream) are not.
#[test]
fn a_received_store_waits_for_no_sync() {
    use lsm_tree::fs::{CountingFs, StdFs};

    for filled in [false, true] {
        let source_dir = tempfile::tempdir().expect("tempdir");
        let source = open(source_dir.path());
        if filled {
            populated(&source);
        }
        let expected = rows(&source);
        let sent = stream(&mut source.pin_store().expect("pin"));

        let disk = std::sync::Arc::new(CountingFs::new(std::sync::Arc::new(StdFs)));
        let target = tempfile::tempdir().expect("tempdir");
        let dir = target.path().join("received");
        let fs = std::sync::Arc::clone(&disk) as std::sync::Arc<dyn lsm_tree::fs::Fs>;
        let received = receive_store_on(fs, &mut sent.as_slice(), &dir, || false).expect("receive");
        let built = disk.stats().snapshot();
        assert!(built.files().bytes > 0, "the trees are written through it");

        let copy = received.read().expect("open the received store");
        assert_eq!(rows(&copy.records), expected);
        drop(copy);
        let read = disk.stats().snapshot();
        assert_eq!(
            (built.syncs(), read.syncs()),
            (0, 0),
            "syncs to build, then with a read and a close, of {} trees (filled: {filled})",
            trees_sent(&sent)
        );
    }
}

/// A checkpoint is a base kept past a crash: it is synced, whatever a
/// received copy goes without.
#[test]
fn a_checkpoint_is_synced() {
    use lsm_tree::fs::{CountingFs, StdFs};

    let source_dir = tempfile::tempdir().expect("tempdir");
    let disk = std::sync::Arc::new(CountingFs::new(std::sync::Arc::new(StdFs)));
    let fs = std::sync::Arc::clone(&disk) as std::sync::Arc<dyn lsm_tree::fs::Fs>;
    let source =
        StorageEngine::open(&StorageConfig::single_directory(source_dir.path()).with_fs(fs))
            .expect("open");
    populated(&source);
    let before = disk.stats().snapshot();
    let target = tempfile::tempdir().expect("tempdir");
    source
        .create_checkpoint(&target.path().join("base"))
        .expect("checkpoint");
    let written = disk
        .stats()
        .snapshot()
        .since(&before)
        .expect("one set of counters");
    let trees = Partition::all().len() as u64;
    assert!(
        written.directory.syncs >= trees,
        "a sync of each tree's folder at least, got {}",
        written.directory.syncs
    );
}

/// The received store reads as the source did at the pin, partition by
/// partition, whether a row came from a pinned file or a pinned memtable, and
/// the stream is exactly as long as it said.
#[test]
fn a_received_store_reads_as_the_source_at_the_pin() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    populated(&source);
    let expected = rows(&source);

    let mut transfer = source.pin_store().expect("pin");
    let bytes = stream(&mut transfer);
    assert_eq!(bytes.len() as u64, transfer.len());

    let target = tempfile::tempdir().expect("tempdir");
    let dir = target.path().join("received");
    let received = receive_store(&mut bytes.as_slice(), &dir, || false).expect("receive");
    assert!(received.positions().is_empty());
    let copy = received.read().expect("open the received store");
    assert_eq!(rows(&copy.records), expected);
    // What an install reads says the same.
    let own = source.namespace();
    let live = copy.live_namespaces().expect("namespaces");
    assert_eq!(live.iter().map(|(id, _)| *id).collect::<Vec<_>>(), [own]);
    let namespace = copy.namespace(own).expect("the namespace");
    assert_eq!(namespace.id(), own);
    assert!(!namespace.holds_history().expect("history"));
    for (partition, rows) in &expected {
        let read = if partition.is_deployment() {
            &copy.records
        } else {
            &namespace.engine
        };
        let read = read.replicated_rows(*partition).expect("rows");
        assert_eq!(&read, rows, "{partition:?}");
    }
    let absent = NamespaceId::from_raw(own.as_raw() + 1);
    assert!(
        copy.namespace(absent).is_err(),
        "a namespace nobody received"
    );
    drop(namespace);
    drop(copy);
    drop(received);
    assert!(!dir.exists(), "the received store goes when dropped");
}

/// A member's store is received and read whatever records of its own it keeps
/// beside the replicated rows, before and after its journal of them was
/// compacted: the copy has neither that journal nor the consensus tree, and
/// nothing of the sender's own is read from it. Bug prevented: the copy was
/// taken for a store that lost its journal, so no snapshot of such a member
/// could be installed.
#[test]
fn a_store_is_received_without_the_records_its_sender_keeps_for_itself() {
    use crate::engine::core::{LocalSync, LocalWrite};
    use crate::engine::index_copies::INDEX_TRANSFER_KEY;

    // Every second record compacts the journal, or none does.
    for compact_entries in [2, 4096] {
        let source_dir = tempfile::tempdir().expect("tempdir");
        let mut config = StorageConfig::single_directory(source_dir.path());
        config.local_journal_compact_entries = compact_entries;
        let oracle = std::sync::Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
        let source = StorageEngine::open_with_oracle(&config, oracle).expect("open a member");
        populated(&source);
        for term in 0..3u8 {
            let vote = LocalWrite::Put {
                partition: Partition::Raft,
                key: b"raft:vote".to_vec(),
                value: vec![term],
            };
            source
                .commit_local(vec![vote], LocalSync::BeforeUse)
                .expect("vote");
        }
        source.begin_index_transfer().expect("begin");
        assert!(source.index_transfer_pending().expect("pending"));
        let expected = rows(&source);

        let sent = stream(&mut source.pin_store().expect("pin"));
        let target = tempfile::tempdir().expect("tempdir");
        let dir = target.path().join("received");
        let mut received = receive_store(&mut sent.as_slice(), &dir, || false).expect("receive");
        received.measure_rows().expect("measure");
        let copy = received.read().expect("open the received store");
        let namespace = copy.namespace(source.namespace()).expect("the namespace");
        for (partition, rows) in &expected {
            let read = if partition.is_deployment() {
                &copy.records
            } else {
                &namespace.engine
            };
            let read = read.replicated_rows(*partition).expect("rows");
            assert_eq!(
                &read, rows,
                "{partition:?}, compacting at {compact_entries}"
            );
            assert!(
                read.iter().all(|(key, _)| key != INDEX_TRANSFER_KEY),
                "the sender's own record is among the rows"
            );
        }
        assert!(
            !dir.join("local-journal").exists(),
            "reading the copy started a journal in it"
        );
    }
}

/// The bytes counted of a partition are those of the rows an install writes,
/// the closure ledger's among them and the node's own records not; measuring
/// a received store lowers a tree's size to them and never raises it.
#[test]
fn a_received_store_measures_the_rows_an_install_writes() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    populated(&source);
    // Versions the last one replaces: received, not installed.
    for round in 0..20u32 {
        let value = vec![round as u8; 4096];
        source
            .put(Partition::Node, b"node:1:00000", &value)
            .expect("put");
    }
    for (partition, rows) in rows(&source) {
        let bytes: usize = rows.iter().map(|(k, v)| k.len() + v.len()).sum();
        let counted = source.replicated_bytes(partition).expect("bytes");
        assert_eq!(counted, bytes as u64, "{partition:?}");
    }

    let sent = stream(&mut source.pin_store().expect("pin"));
    let target = tempfile::tempdir().expect("tempdir");
    let dir = target.path().join("received");
    let mut received = receive_store(&mut sent.as_slice(), &dir, || false).expect("receive");
    let before = received.sizes().to_vec();
    received.measure_rows().expect("measure");
    let node = source.tree_id(Partition::Node);
    let of = |sizes: &[(TreeId, u64)]| {
        let found = sizes.iter().find(|(tree, _)| *tree == node);
        found.expect("the node tree").1
    };
    assert!(
        received
            .sizes()
            .iter()
            .zip(&before)
            .all(|(now, was)| now.0 == was.0 && now.1 <= was.1),
        "never more than was received"
    );
    assert_eq!(
        of(received.sizes()),
        source.replicated_bytes(Partition::Node).expect("bytes")
    );
    assert!(of(received.sizes()) < of(&before), "the old versions go");
}

/// A `STORAGE COLUMNAR` table travels as it stood at the pin, the rows its
/// memtable still held included, with no flush taken to pin it.
#[cfg(feature = "columnar")]
#[test]
fn a_columnar_table_travels_with_rows_still_in_its_memtable() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    source
        .columnar_insert(
            "Trade",
            b"row:1".to_vec(),
            b"flushed".to_vec(),
            source.next_seqno(),
        )
        .expect("insert");
    source.flush_columnar_table("Trade").expect("flush");
    source
        .columnar_insert(
            "Trade",
            b"row:2".to_vec(),
            b"unflushed".to_vec(),
            source.next_seqno(),
        )
        .expect("insert");
    let expected = vec![
        (b"row:1".to_vec(), b"flushed".to_vec()),
        (b"row:2".to_vec(), b"unflushed".to_vec()),
    ];
    assert_eq!(
        source.columnar_scan("Trade", u64::MAX).expect("scan"),
        expected
    );

    let flushes = source.memtable_flushes();
    let mut transfer = source.pin_store().expect("pin");
    assert_eq!(
        source.memtable_flushes(),
        flushes,
        "the pin flushed a memtable"
    );
    let bytes = stream(&mut transfer);

    let target = tempfile::tempdir().expect("tempdir");
    let dir = target.path().join("received");
    let received = receive_store(&mut bytes.as_slice(), &dir, || false).expect("receive");
    let copy = received.read().expect("open the received store");
    let namespace = copy.namespace(source.namespace()).expect("the namespace");
    let tables = namespace.columnar_tables().expect("tables");
    let rows: Vec<_> = tables.into_iter().map(|(_, rows)| rows).collect();
    assert_eq!(rows, [expected]);
}

/// A table a restart found flushed further than the other trees holds rows of
/// entries the applies have not reached again: the copy says so, and says
/// nothing of a table that stands where they do. Bug prevented: the receiver
/// recorded such a table at the snapshot's position and served the later rows
/// as of it.
#[cfg(feature = "columnar")]
#[test]
fn a_table_ahead_of_the_applies_travels_with_its_position() {
    use crate::engine::core::RaftApplyFence;

    struct AppliedBelow(u64);
    impl RaftApplyFence for AppliedBelow {
        fn with_applies_paused(
            &self,
            work: &mut dyn FnMut(&mut RaftApplyState, &[u8]) -> StorageResult<()>,
        ) -> StorageResult<()> {
            work(&mut RaftApplyState::new(self.0), &[])
        }
    }

    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    let position = |next, payload: &[u8]| RaftPosition {
        next,
        payload: payload.to_vec(),
    };
    let (ahead, level) = (position(9, b"id-of-8"), position(5, b"id-of-4"));
    let rows = vec![(b"k".to_vec(), b"v".to_vec())];
    source
        .replace_columnar_tables(
            vec![("Ahead@1".into(), rows.clone()), ("Level@2".into(), rows)],
            |id| {
                let at = if id == "Ahead@1" { &ahead } else { &level };
                Some((at.next, at.payload.as_slice()))
            },
        )
        .expect("install");
    source.register_raft_fence(std::sync::Arc::new(AppliedBelow(5)));

    let sent = stream(&mut source.pin_store().expect("pin"));
    let target = tempfile::tempdir().expect("tempdir");
    let dir = target.path().join("received");
    let received = receive_store(&mut sent.as_slice(), &dir, || false).expect("receive");
    let own = source.namespace();
    let at = received.table_position(own, "Ahead@1").expect("ahead");
    assert_eq!((at.next, &at.payload), (ahead.next, &ahead.payload));
    assert!(received.table_position(own, "Level@2").is_none());
    let another = NamespaceId::from_raw(own.as_raw() + 1);
    assert!(received.table_position(another, "Ahead@1").is_none());
    assert!(received.positions().is_empty(), "no partition is ahead");
}

/// A pin keeps what it pinned: writes and compactions after it change the
/// source, never the stream.
#[test]
fn a_transfer_holds_the_store_as_it_was_pinned() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    populated(&source);
    let expected = rows(&source);
    let mut transfer = source.pin_store().expect("pin");

    for i in 0..100u32 {
        source
            .put(
                Partition::Node,
                format!("node:1:{i:05}").as_bytes(),
                b"later",
            )
            .expect("put");
    }
    source.persist().expect("persist");
    source.major_compact(Partition::Node).expect("compact");
    source.major_compact(Partition::Counter).expect("compact");

    let bytes = stream(&mut transfer);
    let target = tempfile::tempdir().expect("tempdir");
    let dir = target.path().join("r");
    let received = receive_store(&mut bytes.as_slice(), &dir, || false).expect("receive");
    let copy = received.read().expect("open");
    assert_eq!(rows(&copy.records), expected);
}

/// Entry `index` of a group's log applied as a state machine applies it: its
/// commit, if any, the closure records it plans, then its bound.
fn closing_entry(engine: &StorageEngine, index: u64, commit: Option<u64>, below: u64) {
    if let Some(ts) = commit {
        engine.note_raft_effects(ts);
        engine.note_raft_applied(index, ts);
    }
    let (records, at) = engine
        .closure_record(below, index, false)
        .expect("plan the closure records")
        .expect("the entry changes the ledger");
    engine
        .apply_raft_proposal(&records, at, index, 0, |_| false)
        .expect("write the closure records");
    engine
        .raise_closure_frontier(below, index)
        .expect("install the plan");
}

/// A record written over at its own timestamp travels as it was last
/// written, to another member and into a checkpoint. The closed bound's
/// record is such a one: an entry whose bound leaves its own commit open and
/// the entry closing just past that commit both write it at the commit's
/// timestamp.
/// Bug prevented: a copy took the equal versions the other way round and
/// answered the bound the first of them carried, below a commit it holds.
#[test]
fn a_record_written_over_at_its_own_timestamp_travels_as_last_written() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        source_dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let source =
        StorageEngine::open_with_oracle(&config, std::sync::Arc::clone(&oracle)).expect("open");
    let commit = oracle.next().as_raw();
    closing_entry(&source, 1, Some(commit), commit);
    closing_entry(&source, 2, None, commit + 1);
    let answered = source.closure_frontier();
    // From the source's own tree, not from what it holds in memory.
    source.reload_closure_frontier().expect("read the bound");
    let stored = source.closure_frontier();

    let bytes = stream(&mut source.pin_store().expect("pin"));
    let target = tempfile::tempdir().expect("tempdir");
    let received = receive_store(
        &mut bytes.as_slice(),
        &target.path().join("received"),
        || false,
    )
    .expect("receive");
    let checkpoint = target.path().join("checkpoint");
    source.create_checkpoint(&checkpoint).expect("checkpoint");
    let bound_in = |dir: &Path| {
        let copy = StorageEngine::open_checkpoint(dir).expect("open the copy");
        copy.reload_closure_frontier().expect("read the bound");
        copy.closure_frontier()
    };
    let bounds = [
        answered,
        stored,
        bound_in(&received.dir),
        bound_in(&checkpoint),
    ];
    assert_eq!(
        bounds,
        [commit + 1; 4],
        "commit {commit}: in the source's memory, in its tree, in the received store, in the checkpoint"
    );
}

/// A receive nobody waits for any more stops at the next tree and removes
/// what it wrote, though its stream arrived whole. Bug prevented: it went on
/// rebuilding every tree beside the attempt that had taken its place.
#[test]
fn a_receive_given_up_stops_at_the_next_tree() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    populated(&source);
    let bytes = stream(&mut source.pin_store().expect("pin"));
    let target = tempfile::tempdir().expect("tempdir");
    let dir = target.path().join("received");

    let asked = core::cell::Cell::new(0u32);
    let err = receive_store(&mut bytes.as_slice(), &dir, || {
        asked.set(asked.get() + 1);
        asked.get() == 3
    })
    .expect_err("given up");
    assert!(
        matches!(&err, StorageError::Io(m) if m.contains("given up")),
        "{err}"
    );
    assert_eq!(asked.get(), 3, "no tree is begun after");
    assert!(trees_sent(&bytes) > 3, "trees were left to rebuild");
    assert!(!dir.exists(), "what was written is removed");
}

/// A stream damaged in transit installs nothing: a flipped byte fails the
/// checksum, a cut one ends early, and trailing bytes are refused. Each
/// leaves no directory behind.
#[test]
fn a_damaged_stream_is_refused_and_leaves_nothing() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    populated(&source);
    let bytes = stream(&mut source.pin_store().expect("pin"));
    let target = tempfile::tempdir().expect("tempdir");

    let mut flipped = bytes.clone();
    let middle = flipped.len() / 2;
    flipped[middle] ^= 0x40;
    let mut cut = bytes.clone();
    cut.truncate(bytes.len() - 3);
    let mut trailing = bytes.clone();
    trailing.push(0);

    let mut halved = bytes.clone();
    halved.truncate(bytes.len() / 2);

    for (name, damaged) in [
        ("flipped", flipped),
        ("cut", cut),
        ("halved", halved),
        ("trailing", trailing),
    ] {
        let dir = target.path().join(name);
        let err = receive_store(&mut damaged.as_slice(), &dir, || false).expect_err(name);
        assert!(
            matches!(err, StorageError::Serialization(_)),
            "{name}: {err}"
        );
        assert!(!dir.exists(), "{name}: the directory is removed");
    }
}

/// Another namespace of `source`'s store with one row, let go of.
fn other_namespace(source: &StorageEngine) -> NamespaceId {
    let deployment = source.deployment();
    let other = deployment.create_namespace("other").expect("create other");
    deployment
        .engine(other)
        .expect("bind other")
        .put(Partition::Node, b"node:1:k", b"of-other")
        .expect("put");
    other
}

/// Passes that close what is idle; more than one, since the first finds a
/// set reached since the pass before.
fn idle_passes(source: &StorageEngine) {
    for _ in 0..3 {
        source.deployment().close_idle_namespaces().expect("pass");
    }
}

/// A whole stream, its checksum right, that lacks a tree of a namespace its
/// own catalog holds live is refused and leaves nothing, whichever tree it
/// is; the same trees sent empty are received. Bug prevented: the open of the
/// received store made the absent trees empty, and the install replaced the
/// member's rows with them.
#[test]
fn a_transfer_lacking_a_tree_its_catalog_implies_is_refused() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    let other = source
        .deployment()
        .create_namespace("other")
        .expect("create other");
    let target = tempfile::tempdir().expect("tempdir");
    let scope = Scope::Namespace(other);
    for (at, lacking) in scope
        .partitions()
        .map(|part| TreeId { scope, part })
        .chain([TreeId::system(Partition::Deployment)])
        .enumerate()
    {
        let dir = target.path().join(format!("lacking-{at}"));
        let sent = sent_without(&source, Some(&TreeName::Partition(lacking)));
        let err =
            receive_store(&mut sent.as_slice(), &dir, || false).expect_err("a tree is missing");
        assert!(
            matches!(&err, StorageError::Serialization(m)
                if m.contains(&format!("tree {} is missing", lacking.name()))),
            "{err}"
        );
        assert!(!dir.exists(), "nothing of the stream is left");
    }

    let dir = target.path().join("whole");
    let sent = sent_without(&source, None);
    let received = receive_store(&mut sent.as_slice(), &dir, || false).expect("empty trees");
    let copy = received.read().expect("open");
    let rows = copy.namespace(other).expect("other");
    assert_eq!(
        rows.engine.get(Partition::Node, b"node:1:k").expect("get"),
        None
    );
}

/// What a transfer of `source` sends, whole or without its tree `lacking`,
/// its checksum over what it sends.
fn sent_without(source: &StorageEngine, lacking: Option<&TreeName>) -> Vec<u8> {
    let held = source.hold_live_sets().expect("hold");
    let mut pinned = source
        .pin_fenced(PinScope::Replicated, &held)
        .expect("pin")
        .expect("nothing changed");
    if let Some(lacking) = lacking {
        let whole = pinned.trees.len();
        pinned.trees.retain(|tree| tree.name != *lacking);
        assert_eq!(pinned.trees.len(), whole - 1, "{lacking:?} was sent");
    }
    stream(&mut StoreTransfer::new(pinned).expect("transfer"))
}

/// A whole stream whose catalog declares a `STORAGE COLUMNAR` table it brings
/// no tree of is refused and leaves nothing, a tree under the table's bare
/// name notwithstanding; a table without rows, a label that is no table and a
/// tree no table is declared for are received. Bug prevented: only the tables sent were
/// looked at, so the install dropped the member's own table with its rows.
#[cfg(feature = "columnar")]
#[test]
fn a_transfer_lacking_a_declared_table_is_refused() {
    use coordinode_core::schema::definition::{
        LabelSchema, PlacementPolicy, StorageLayout, encode_label_current_revision_key,
        encode_label_schema_key,
    };
    use coordinode_core::schema::label_id::{BindingState, LabelBinding, LabelId};

    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    let declare = |id: u32, name: &str, layout: StorageLayout, state: BindingState| {
        let id = LabelId::new(id).expect("an id");
        let mut schema = LabelSchema::new(name, PlacementPolicy::NodeId);
        schema.set_storage_layout(layout);
        source
            .put(
                Partition::Schema,
                &encode_label_schema_key(id, schema.schema_revision),
                &schema.to_msgpack().expect("encode"),
            )
            .expect("definition");
        let binding = LabelBinding {
            id,
            revision: schema.schema_revision,
            state,
        };
        source
            .put(
                Partition::Schema,
                &encode_label_current_revision_key(name),
                &binding.encode(),
            )
            .expect("binding");
        id
    };
    let trade = declare(1, "Trade", StorageLayout::Columnar, BindingState::Declared);
    let quote = declare(2, "Quote", StorageLayout::Columnar, BindingState::Declared);
    declare(3, "Person", StorageLayout::Row, BindingState::Declared);
    declare(4, "Dropped", StorageLayout::Columnar, BindingState::Retired);
    let trade = crate::columnar::tree_id("Trade", trade);
    let quote = crate::columnar::tree_id("Quote", quote);
    // "Trade" names no declaration; "Stray" is declared nowhere.
    for tree in [&trade, &quote, "Trade", "Stray"] {
        source.create_columnar_table(tree).expect("create");
    }

    let target = tempfile::tempdir().expect("tempdir");
    for (at, table, tree) in [(0, "Trade", &trade), (1, "Quote", &quote)] {
        let lacking = TreeName::Table(source.namespace(), tree.clone());
        let dir = target.path().join(format!("lacking-{at}"));
        let sent = sent_without(&source, Some(&lacking));
        let err = receive_store(&mut sent.as_slice(), &dir, || false)
            .expect_err("a declared table is missing");
        assert!(
            matches!(&err, StorageError::Serialization(m)
                if m.contains(&format!("table {table} of namespace"))),
            "{err}"
        );
        assert!(!dir.exists(), "nothing of the stream is left");
    }

    for lacking in [
        None,
        Some(TreeName::Table(source.namespace(), "Stray".to_owned())),
    ] {
        let dir = target.path().join(format!("whole-{}", lacking.is_some()));
        let sent = sent_without(&source, lacking.as_ref());
        receive_store(&mut sent.as_slice(), &dir, || false).expect("every declared table is sent");
    }
}

/// The two writes declaring, or with `Retired` dropping, the
/// `STORAGE COLUMNAR` table `name` as `id`.
#[cfg(feature = "columnar")]
fn table_writes(
    id: u32,
    name: &str,
    state: coordinode_core::schema::label_id::BindingState,
) -> [(Vec<u8>, Vec<u8>); 2] {
    use coordinode_core::schema::definition::{
        LabelSchema, PlacementPolicy, StorageLayout, encode_label_current_revision_key,
        encode_label_schema_key,
    };
    use coordinode_core::schema::label_id::{LabelBinding, LabelId};

    let id = LabelId::new(id).expect("an id");
    let mut schema = LabelSchema::new(name, PlacementPolicy::NodeId);
    schema.set_storage_layout(StorageLayout::Columnar);
    let binding = LabelBinding {
        id,
        revision: schema.schema_revision,
        state,
    };
    [
        (
            encode_label_schema_key(id, schema.schema_revision),
            schema.to_msgpack().expect("encode"),
        ),
        (
            encode_label_current_revision_key(name),
            binding.encode().to_vec(),
        ),
    ]
}

/// The rows a reader finds in the table `name` declared as `id`.
#[cfg(feature = "columnar")]
fn declared_rows(engine: &StorageEngine, name: &str, id: u32) -> Rows {
    let label = coordinode_core::schema::label_id::LabelId::new(id).expect("an id");
    let mut rows = Rows::new();
    engine
        .columnar_for_each::<StorageError>(
            (name, label),
            u64::MAX,
            &coordinode_core::budget::QueryBudget::new(1 << 20),
            |key, value| {
                rows.push((key.to_vec(), value.to_vec()));
                Ok(())
            },
        )
        .expect("read the table");
    rows
}

/// The tree of the table `name` declared as `id`.
#[cfg(feature = "columnar")]
fn tree_of(name: &str, id: u32) -> String {
    let label = coordinode_core::schema::label_id::LabelId::new(id).expect("an id");
    crate::columnar::tree_id(name, label)
}

/// A transfer brings each table under its declaration: one with rows, one
/// without, both made before the store grew into a group, and one declared
/// since under a dropped one's name, whose tree is still there.
#[cfg(feature = "columnar")]
#[test]
fn a_transfer_brings_the_tables_as_they_are_declared() {
    use coordinode_core::schema::label_id::BindingState::{Declared, Retired};
    use coordinode_core::txn::proposal::{Mutation, PartitionId};

    let source_dir = tempfile::tempdir().expect("tempdir");
    let target = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    let namespace = source.namespace();
    let old = vec![(b"row:1".to_vec(), b"qty=10".to_vec())];
    for (id, name) in [(1, "Trade"), (2, "Quote")] {
        source
            .create_columnar_table(&tree_of(name, id))
            .expect("create");
        for (key, value) in table_writes(id, name, Declared) {
            source.put(Partition::Schema, &key, &value).expect("put");
        }
    }
    let (key, value) = old[0].clone();
    source
        .columnar_insert(&tree_of("Trade", 1), key, value, source.next_seqno())
        .expect("insert");
    source
        .reset_raft_coverage(5, b"id-of-4")
        .expect("grow into a group");

    let receive = |sent: &[u8], name: &str| {
        let dir = target.path().join(name);
        receive_store(&mut &*sent, &dir, || false)
    };
    let received = receive(&sent_without(&source, None), "grown").expect("the tables it has");
    let copy = received.read().expect("open");
    let tables = copy.namespace(namespace).expect("the namespace").engine;
    assert_eq!(declared_rows(&tables, "Trade", 1), old);
    assert_eq!(declared_rows(&tables, "Quote", 2), []);

    let apply = |index: u64, writes: [(Vec<u8>, Vec<u8>); 2]| {
        let puts = writes.map(|(key, value)| Mutation::Put {
            partition: PartitionId::Schema,
            key,
            value,
        });
        let unit = crate::engine::scope::store_unit(puts);
        source
            .apply_raft_proposal(&unit, source.next_seqno(), index, 0, |_| false)
            .expect("apply");
    };
    apply(5, table_writes(1, "Trade", Retired));
    apply(6, table_writes(3, "Trade", Declared));
    let received = receive(&sent_without(&source, None), "declared-again").expect("whole");
    let copy = received.read().expect("open");
    let tables = copy.namespace(namespace).expect("the namespace").engine;
    assert_eq!(declared_rows(&tables, "Trade", 3), [], "a new, empty table");
    assert_eq!(declared_rows(&tables, "Quote", 2), []);
}

/// A table with an acknowledged row whose tree is lost, beside a tree under
/// the bare name with another row, which names no declaration: nobody takes
/// the second for the first. Who receives such a store refuses it, and the
/// member that lost the tree, whose own history cannot give the row back, is
/// not opened, however often it is tried, and keeps what it has. A cut read
/// for its other parts still opens, and refuses the table. Bug prevented: the
/// old tree answered for the table with an earlier table's rows, or the table
/// read as empty.
#[cfg(feature = "columnar")]
#[test]
fn a_tree_that_names_no_declaration_stands_for_no_table() {
    use coordinode_core::schema::label_id::BindingState::Declared;

    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    let namespace = source.namespace();
    let own = tree_of("Trade", 3);
    for (tree, value) in [("Trade", b"qty=10"), (own.as_str(), b"qty=20")] {
        source.create_columnar_table(tree).expect("create");
        source
            .columnar_insert(tree, b"k".to_vec(), value.to_vec(), source.next_seqno())
            .expect("insert");
    }
    for (key, value) in table_writes(3, "Trade", Declared) {
        source.put(Partition::Schema, &key, &value).expect("put");
    }
    source
        .reset_raft_coverage(5, b"id-of-4")
        .expect("stand in a group");
    assert_eq!(
        declared_rows(&source, "Trade", 3),
        [(b"k".to_vec(), b"qty=20".to_vec())]
    );

    let target = tempfile::tempdir().expect("tempdir");
    let dir = target.path().join("received");
    let lacking = TreeName::Table(namespace, own.clone());
    let sent = sent_without(&source, Some(&lacking));
    let err = receive_store(&mut sent.as_slice(), &dir, || false).expect_err("a table is missing");
    assert!(
        matches!(&err, StorageError::Serialization(m) if m.contains("table Trade of namespace")),
        "{err}"
    );
    assert!(!dir.exists(), "nothing of the stream is left");

    source.persist().expect("persist");
    drop(source);
    let tables = source_dir
        .path()
        .join(Scope::Namespace(namespace).dir())
        .join(crate::engine::scope::TABLES_DIR);
    std::fs::remove_dir_all(tables.join(&own)).expect("lose the tree");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        source_dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    for attempt in ["first", "second"] {
        let refused = StorageEngine::open(&config).err();
        assert!(
            matches!(&refused, Some(StorageError::TableTreeUndeclared { table, tree, .. })
                if table == "Trade" && *tree == own),
            "{attempt}: {refused:?}"
        );
        assert!(tables.join("Trade").is_dir(), "{attempt}: kept");
        assert!(!tables.join(&own).exists(), "{attempt}: nothing made");
    }

    let cut = StorageEngine::open_checkpoint(source_dir.path()).expect("the rest is whole");
    let label = coordinode_core::schema::label_id::LabelId::new(3).expect("an id");
    let read = cut.columnar_for_each::<StorageError>(
        ("Trade", label),
        u64::MAX,
        &coordinode_core::budget::QueryBudget::new(1 << 20),
        |_, _| Ok(()),
    );
    assert!(
        matches!(&read, Err(StorageError::TableTreeMissing { table }) if table == "Trade"),
        "{read:?}"
    );
}

/// A transfer keeps the namespaces it was taken of open until it drops: an
/// idle pass meanwhile closes none, and a use of one goes on at once. Bug
/// prevented: a pin keeps its tree's directory taken, so a namespace closed
/// under a transfer opened again only when the transfer was over.
#[test]
fn a_namespace_stays_open_while_a_transfer_of_it_lives() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    let other = other_namespace(&source);
    let transfer = source.pin_store().expect("pin");
    idle_passes(&source);
    assert!(source.deployment().namespace_is_open(other));

    drop(transfer);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while source.deployment().namespace_is_open(other) {
        assert!(std::time::Instant::now() < deadline, "never closed");
        idle_passes(&source);
    }
}

/// The trees pinned are those of the sets held before the cut: a set an idle
/// pass has out of the engine for a moment, to put it back once it finds the
/// holder, is in the copy all the same.
#[test]
fn a_set_out_of_the_engine_at_the_cut_is_pinned_all_the_same() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    let other = other_namespace(&source);
    let held = source.hold_live_sets().expect("hold");
    let sets = source.coordinator().sets();
    let out = sets.remove(other).expect("open");
    let of_other = |pinned: PinnedStore| {
        pinned
            .trees
            .iter()
            .filter(|tree| {
                matches!(tree.name, TreeName::Partition(id) if id.scope == Scope::Namespace(other))
            })
            .count()
    };
    let every = Scope::Namespace(other).partitions().count();
    let sent = source.pin_fenced(PinScope::Replicated, &held).expect("pin");
    assert_eq!(sent.map(of_other), Some(every), "a transfer");
    let kept = source.pin_at_cut(&held).expect("pin");
    assert_eq!(kept.map(|(p, _)| of_other(p)), Some(every), "a checkpoint");
    sets.insert(out);
}

/// A namespace created after the sets were held is not left out of the
/// copy: the cut is refused, and the copy holds the sets anew.
#[test]
fn a_namespace_created_before_the_cut_is_in_the_copy() {
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source = open(source_dir.path());
    let held = source.hold_live_sets().expect("hold");
    let other = other_namespace(&source);
    assert!(
        source
            .pin_fenced(PinScope::Replicated, &held)
            .expect("pin")
            .is_none()
    );
    assert!(source.pin_at_cut(&held).expect("pin").is_none());

    let bytes = stream(&mut source.pin_store().expect("pin anew"));
    let target = tempfile::tempdir().expect("tempdir");
    let received =
        receive_store(&mut bytes.as_slice(), &target.path().join("r"), || false).expect("receive");
    let copy = received.read().expect("open");
    let rows = copy.namespace(other).expect("other");
    assert_eq!(
        rows.engine
            .get(Partition::Node, b"node:1:k")
            .expect("get")
            .as_deref(),
        Some(&b"of-other"[..])
    );
}

/// A table name in the stream places files under the received directory
/// only: one that names another place is refused.
#[test]
fn a_table_name_cannot_leave_the_received_directory() {
    let ns = "ns/0000000000000001/";
    for id in ["", "..", ".", "a/b", "a\\b"] {
        let name = format!("{ns}tables/{id}");
        assert!(TreeName::decode(&name).is_err(), "{name}");
    }
    // A table named without its namespace, as before tables had one, or
    // under a name that is no namespace's, is refused too.
    for name in ["tables/t1", "ns/1/tables/t1", "ns//tables/t1"] {
        assert!(TreeName::decode(name).is_err(), "{name}");
    }
    assert!(
        TreeName::decode("system/raft").is_err(),
        "the Raft partition never travels"
    );
    let table = TreeName::Table(NamespaceId::from_raw(1), "t1".into());
    assert_eq!(table.encode(), format!("{ns}tables/t1"));
    assert_eq!(TreeName::decode(&table.encode()).expect("table"), table);
    let node = crate::engine::scope::store_tree(Partition::Node);
    assert_eq!(
        TreeName::decode(&node.name()).expect("partition"),
        TreeName::Partition(node)
    );
}

/// A stream naming its partitions without their set, as a copy made before
/// trees had sets did, is refused at its first tree: nothing of it is
/// written and the directory it was received into is removed.
#[test]
fn a_stream_naming_bare_partitions_is_refused_before_anything_lands() {
    for name in ["node", "schema", "registry"] {
        assert!(TreeName::decode(name).is_err(), "{name}");
    }
    let mut stream = Vec::new();
    stream.extend_from_slice(&MAGIC);
    stream.push(VERSION);
    stream.extend_from_slice(&1u32.to_le_bytes());
    stream.extend_from_slice(&4u16.to_le_bytes());
    stream.extend_from_slice(b"node");
    let root = tempfile::tempdir().expect("tempdir");
    let dir = root.path().join("received");
    let err =
        receive_store(&mut stream.as_slice(), &dir, || false).expect_err("a bare partition name");
    assert!(
        matches!(&err, StorageError::Serialization(m) if m.contains("tree name")),
        "{err}"
    );
    assert!(!dir.exists(), "nothing of the stream is left");
}
