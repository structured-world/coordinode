use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, Tier};
use tempfile::TempDir;

/// The inspector borrows the exact LSM buffer, not a Bytes/Vec copy. It
/// must select the same old value after a later write and handle absence.
#[test]
fn snapshot_inspector_borrows_the_lsm_value_without_copying() {
    let (engine, _dir) = test_engine();
    let key = b"borrowed-value";
    let value = vec![7; 4096];
    engine.put(Partition::Node, key, &value).expect("put");
    let (snapshot, _pin) = engine.pin_snapshot();
    let source = engine
        .tree(Partition::Node)
        .expect("tree")
        .get(key, snapshot)
        .expect("get")
        .expect("value");
    engine.put(Partition::Node, key, b"new").expect("overwrite");
    engine
        .with_snapshot_value(&snapshot, Partition::Node, key, |bytes| {
            let bytes = bytes.expect("old value");
            assert_eq!(bytes, value);
            assert_eq!(bytes.as_ptr(), source.as_ptr(), "payload was copied");
        })
        .expect("inspect");
    assert!(
        engine
            .with_snapshot_value(&snapshot, Partition::Node, b"missing", |bytes| bytes
                .is_none())
            .expect("absence")
    );
}

/// The io_uring rings this process has open, by descriptor: the entries of
/// each submission queue and the operations the kernel has completed on it, as
/// the kernel itself reports them (`/proc/self/fdinfo`).
#[cfg(all(target_os = "linux", feature = "io-uring"))]
fn kernel_rings() -> std::collections::BTreeMap<std::ffi::OsString, (u64, u64)> {
    let field = |info: &str, name: &str| -> Option<u64> {
        let line = info.lines().find_map(|line| line.strip_prefix(name))?;
        let value = line.trim();
        match value.strip_prefix("0x") {
            Some(hex) => u64::from_str_radix(hex, 16).ok(),
            None => value.parse().ok(),
        }
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let mut rings = std::collections::BTreeMap::new();
    for fd in std::fs::read_dir("/proc/self/fd").expect("descriptors") {
        let fd = fd.expect("descriptor");
        // The listing's own descriptor is closed by the time it is read here.
        let Ok(target) = std::fs::read_link(fd.path()) else {
            continue;
        };
        if target.as_os_str() != "anon_inode:[io_uring]" {
            continue;
        }
        let info = std::path::Path::new("/proc/self/fdinfo").join(fd.file_name());
        // The kernel leaves the queues out while another thread is in the
        // ring, so a report without them is asked for again.
        let ring = loop {
            let info = std::fs::read_to_string(&info).expect("a ring's report");
            if let (Some(mask), Some(completed)) =
                (field(&info, "SqMask:"), field(&info, "CqTail:"))
            {
                break (mask + 1, completed);
            }
            assert!(std::time::Instant::now() < deadline, "no queues: {info}");
            std::thread::yield_now();
        };
        rings.insert(fd.file_name(), ring);
    }
    rings
}

/// The read system calls this thread has made, as the kernel counts them. A
/// read through a ring is none.
#[cfg(all(target_os = "linux", feature = "io-uring"))]
fn plain_reads() -> u64 {
    let io = std::fs::read_to_string("/proc/thread-self/io").expect("the thread's counters");
    io.lines()
        .find_map(|line| line.strip_prefix("syscr:"))
        .and_then(|count| count.trim().parse().ok())
        .expect("a count of read calls")
}

/// A Linux build with the `io-uring` feature reads the blocks of a store with
/// no filesystem of its own through a ring of full size. The engine falls back
/// to plain reads, with the same rows, where the kernel refuses a ring and
/// where a read through it fails, which the ring completes as any other. So
/// the kernel's own counts tell them apart: the ring completed reads, and the
/// reading thread, where the fallback runs, made none of its own. The store is
/// opened again before the read: no block of it is in the cache.
#[cfg(all(target_os = "linux", feature = "io-uring"))]
#[test]
fn a_store_reads_its_blocks_through_the_ring() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    // No reads on the ring but the test's own.
    config.compaction_workers = 0;
    let key = |i: u32| format!("node:{i:08}").into_bytes();
    let value = |i: u32| i.to_le_bytes().repeat(64);
    {
        let engine = StorageEngine::open(&config).expect("open");
        for i in 0..4096 {
            engine
                .put(Partition::Node, &key(i), &value(i))
                .expect("put");
        }
        engine.persist().expect("persist");
    }

    // The storage library keeps a ring of its own for the whole process, which
    // the store does not read through: the store's is the one it opens.
    let closed = kernel_rings();
    let engine = StorageEngine::open(&config).expect("reopen");
    let before = kernel_rings();
    let opened: Vec<_> = before
        .iter()
        .filter(|(fd, ring)| ring.0 >= 256 && !closed.contains_key(*fd))
        .collect();
    assert_eq!(
        opened.len(),
        1,
        "the store's full-size ring: {closed:?} closed, {before:?} open"
    );
    let (ring, (_, completed_before)) = opened[0];
    // Far enough apart to lie in different blocks.
    let asked: Vec<u32> = (0..4096).step_by(256).collect();
    let keys: Vec<Vec<u8>> = asked.iter().map(|&i| key(i)).collect();
    let keys: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    // Looking at the counter is itself counted, the same each time.
    let looked = plain_reads();
    let looking = plain_reads() - looked;
    assert!(looking > 0, "the kernel counts this thread's reads");
    let plain_before = plain_reads();
    let got = engine.multi_get(Partition::Node, &keys).expect("read");
    let plain = plain_reads() - plain_before - looking;
    assert_eq!(plain, 0, "blocks were read past the ring");
    assert_eq!(got.len(), asked.len(), "an answer for every key");
    for (&i, got) in asked.iter().zip(&got) {
        assert_eq!(got.as_deref(), Some(&value(i)[..]), "row {i}");
    }
    let after = kernel_rings();
    assert!(
        after
            .get(ring)
            .is_some_and(|(_, completed)| completed > completed_before),
        "the ring completed no read: {before:?}, then {after:?}"
    );
}

/// Counter for unique MemFs paths across parallel tests.
static MEMFS_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Create a test engine. Uses MemFs when `COORDINODE_TEST_MEMFS=1` env var is set,
/// otherwise falls back to tempfile on disk.
///
/// MemFs is ~10x faster (no disk I/O) but has limitations:
/// - No oplog support (oplog uses std::fs directly)
/// - Compaction finalization may fail on some code paths (lsm-tree known limitation)
/// - TieredCache layers not supported (filesystem-based)
///
/// Returns `(StorageEngine, Option<TempDir>)` — TempDir is None for MemFs.
fn test_engine() -> (StorageEngine, Option<TempDir>) {
    if std::env::var("COORDINODE_TEST_MEMFS").as_deref() == Ok("1") {
        let engine = test_engine_memfs();
        (engine, None)
    } else {
        let dir = TempDir::new().expect("failed to create temp dir");
        let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        let engine = StorageEngine::open(&config).expect("failed to open engine");
        (engine, Some(dir))
    }
}

/// `remove_range` deletes exactly the keys in `[start, end)` and leaves keys
/// outside the range intact — the MVCC range-tombstone path.
#[test]
fn remove_range_deletes_only_keys_in_range() {
    let engine = test_engine_memfs();
    let key = |i: u64| {
        let mut k = b"node:0:".to_vec();
        k.extend_from_slice(&i.to_be_bytes());
        k
    };
    for i in 0..10u64 {
        engine.put(Partition::Node, &key(i), b"v").expect("put");
    }

    // Delete [k3, k7): removes 3,4,5,6; 0-2 and 7-9 survive.
    engine
        .remove_range(Partition::Node, &key(3), &key(7))
        .expect("remove_range");

    for i in 0..10u64 {
        let got = engine.get(Partition::Node, &key(i)).expect("get");
        if (3..7).contains(&i) {
            assert!(got.is_none(), "key {i} inside [3,7) must be deleted");
        } else {
            assert!(got.is_some(), "key {i} outside [3,7) must survive");
        }
    }
}

fn test_engine_memfs() -> StorageEngine {
    use crate::engine::config::{Durability, EndpointConfig, Media, Tier};
    let id = MEMFS_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let config = StorageConfig::with_endpoints_no_persistence(vec![EndpointConfig::new(
        "default-memfs",
        format!("/memfs/test_{id}"),
        Media::Ram,
        Durability::Volatile,
        Tier::Memory,
    )])
    .with_fs(Arc::new(lsm_tree::fs::MemFs::new()));
    StorageEngine::open(&config).expect("failed to open memfs engine")
}

/// `multi_get` returns one slot per input key in order: present keys carry
/// their value, absent keys carry `None`, and a cache-resident key resolves
/// identically to a cache-miss key. Mirrors the per-key `get` contract.
#[test]
fn multi_get_preserves_order_and_absence() {
    let engine = test_engine_memfs();
    engine.put(Partition::Node, b"node:k1", b"v1").expect("put");
    engine.put(Partition::Node, b"node:k2", b"v2").expect("put");
    engine.put(Partition::Node, b"node:k3", b"v3").expect("put");

    // Warm the cache for one key so the batch mixes a cache hit with misses.
    let _ = engine.get(Partition::Node, b"node:k2").expect("get");

    let keys: Vec<&[u8]> = vec![b"node:k1", b"absent", b"node:k3", b"node:k2"];
    let got = engine.multi_get(Partition::Node, &keys).expect("multi_get");

    assert_eq!(got.len(), 4);
    assert_eq!(got[0].as_deref(), Some(&b"v1"[..]));
    assert_eq!(got[1], None, "absent key must be None");
    assert_eq!(got[2].as_deref(), Some(&b"v3"[..]));
    assert_eq!(got[3].as_deref(), Some(&b"v2"[..]), "cache-hit slot");

    // Each multi_get slot agrees with an individual get on the same key.
    for k in &keys {
        let single = engine.get(Partition::Node, k).expect("get");
        let pos = keys.iter().position(|x| x == k).expect("key in set");
        let batch = got[pos].clone();
        assert_eq!(single, batch);
    }
}

/// Empty key set is a no-op returning an empty vector (no tree access).
#[test]
fn multi_get_empty_is_empty() {
    let engine = test_engine_memfs();
    let got = engine.multi_get(Partition::Node, &[]).expect("multi_get");
    assert!(got.is_empty());
}

/// `changed_keys_since` returns exactly the keys whose version
/// history advanced past the boundary seqno — new writes, deletes, and
/// merge-partition operands — and excludes untouched pre-boundary keys.
/// Exercises both the standard-tree path (Node/Counter) and the
/// KV-separated path (Blob).
#[test]
fn changed_keys_since_captures_post_boundary_only() {
    let (engine, _d) = test_engine();

    engine
        .put(Partition::Node, b"node:1:untouched", b"v0")
        .expect("put untouched");
    engine
        .put(Partition::Node, b"node:1:doomed", b"v0")
        .expect("put doomed");
    let boundary = engine.snapshot();

    // After the boundary: a fresh key, a delete of a pre-boundary key, a
    // merge operand (Counter), and a blob-tree write.
    engine
        .put(Partition::Node, b"node:1:fresh", b"v1")
        .expect("put fresh");
    engine
        .delete(Partition::Node, b"node:1:doomed")
        .expect("delete doomed");
    engine
        .merge(Partition::Counter, b"counter:deg:1", &5i64.to_le_bytes())
        .expect("merge counter");
    engine
        .put(Partition::Blob, b"blob:abc", &[7u8; 64])
        .expect("put blob");

    let node = engine
        .changed_keys_since(Partition::Node, boundary)
        .expect("changed node");
    assert!(node.contains(&b"node:1:fresh".to_vec()), "new key captured");
    assert!(
        node.contains(&b"node:1:doomed".to_vec()),
        "deleted key captured (tombstone)"
    );
    assert!(
        !node.contains(&b"node:1:untouched".to_vec()),
        "untouched pre-boundary key excluded"
    );

    let counter = engine
        .changed_keys_since(Partition::Counter, boundary)
        .expect("changed counter");
    assert!(
        counter.contains(&b"counter:deg:1".to_vec()),
        "merge-partition key captured via MergeOperand event"
    );

    let blob = engine
        .changed_keys_since(Partition::Blob, boundary)
        .expect("changed blob");
    assert!(
        blob.contains(&b"blob:abc".to_vec()),
        "KV-separated (blob) scan path captures the key"
    );

    // A scan from "now" sees nothing new.
    let now = engine.snapshot();
    assert!(
        engine
            .changed_keys_since(Partition::Node, now)
            .expect("changed at now")
            .is_empty(),
        "no keys changed at/after the current seqno"
    );
}

/// The keys a statement is given are paid for one by one before they are
/// copied, however many versions of each there are, and come in order; one
/// byte less than they take ends the scan with nothing kept.
/// Bug prevented: every version was copied, outside the statement's limit.
#[test]
fn changed_keys_are_paid_for_once_whatever_their_versions() {
    use coordinode_core::budget::{BudgetStop, QueryBudget, tree_bytes};

    let (engine, _d) = test_engine();
    let since = engine.snapshot();
    let long = [b"node:2:".to_vec(), vec![b'x'; 10_000]].concat();
    for version in 0..50u8 {
        for key in [b"node:3", &long[..], b"node:1"] {
            engine.put(Partition::Node, key, &[version]).expect("put");
        }
    }
    let changed = |budget: &QueryBudget| {
        let mut paid = budget.empty_charge();
        let keys = engine.changed_keys_since_within(Partition::Node, since, Some(&mut paid));
        keys.map(|keys| (keys, paid.bytes()))
    };
    let enough = QueryBudget::new(u64::MAX);
    let (keys, paid) = changed(&enough).expect("the keys");
    let expected = [b"node:1".to_vec(), long.clone(), b"node:3".to_vec()];
    assert!(keys.iter().eq(&expected), "each once, in order");
    let bytes: usize = expected.iter().map(Vec::len).sum();
    assert_eq!(paid, tree_bytes::<Vec<u8>, ()>(3) + bytes as u64);
    assert_eq!(enough.memory_peak(), paid, "nothing beside them");

    let exact = QueryBudget::new(paid);
    assert_eq!(changed(&exact).expect("the keys").0, keys);
    let short = QueryBudget::new(paid - 1);
    let refused = changed(&short);
    assert!(
        matches!(
            refused,
            Err(StorageError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert_eq!(short.memory_used(), 0, "given back");
}

/// A cancelled statement ends while the versions of one key are passed over,
/// with nothing left to do about them after the scan.
#[test]
fn a_cancelled_scan_ends_among_the_versions_of_a_key() {
    use coordinode_core::budget::{BudgetStop, CHECK_EVERY, QueryBudget};

    let (engine, _d) = test_engine();
    let since = engine.snapshot();
    for _ in 0..CHECK_EVERY {
        engine.put(Partition::Node, b"node:1", b"v").expect("put");
    }
    let changed = |budget: &QueryBudget| {
        let mut paid = budget.empty_charge();
        engine
            .changed_keys_since_within(Partition::Node, since, Some(&mut paid))
            .map(|keys| keys.len())
    };
    assert_eq!(changed(&QueryBudget::new(u64::MAX)).expect("the keys"), 1);
    let cancelled = QueryBudget::new(u64::MAX);
    cancelled.cancel();
    let stopped = changed(&cancelled);
    assert!(
        matches!(stopped, Err(StorageError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
    assert_eq!(cancelled.memory_used(), 0, "given back");
}

/// Asking what changed from a point no write has reached walks nothing, in
/// memory or once flushed; a write stamped exactly at that point is reported.
/// Bugs prevented: every such question held the partition's writers off and
/// walked its whole memtable to find nothing; a bound one too high, which
/// loses the write at the point itself.
#[test]
fn changed_keys_since_a_point_past_every_write_walks_nothing() {
    use std::sync::atomic::Ordering;

    let (engine, _d) = test_engine();
    let since = |from: u64| {
        let before = CHANGE_SCANS.load(Ordering::Relaxed);
        let keys = engine
            .changed_keys_since(Partition::Node, from)
            .expect("changed keys");
        (keys, CHANGE_SCANS.load(Ordering::Relaxed) - before)
    };
    engine
        .put(Partition::Node, b"node:1:held", b"v0")
        .expect("put");
    let highest = engine
        .tree(Partition::Node)
        .expect("the tree")
        .get_highest_seqno()
        .expect("a write");
    let held = vec![b"node:1:held".to_vec()];
    assert_eq!(since(highest + 1), (Vec::new(), 0), "past the write");
    assert_eq!(since(highest), (held.clone(), 1), "at the write");

    engine.persist().expect("flush");
    assert_eq!(since(highest + 1), (Vec::new(), 0), "past it, flushed");
    assert_eq!(since(highest), (held, 1), "at it, flushed");
}

#[test]
fn memfs_engine_basic_kv() {
    let engine = test_engine_memfs();
    engine
        .put(Partition::Node, b"node:00:00000001", b"hello")
        .expect("put");
    let val = engine
        .get(Partition::Node, b"node:00:00000001")
        .expect("get");
    assert_eq!(val.as_deref(), Some(b"hello".as_slice()));
}

#[test]
fn memfs_engine_all_partitions() {
    let engine = test_engine_memfs();
    for &part in Partition::all() {
        assert!(engine.tree(part).is_ok(), "partition {:?} missing", part);
    }
}

#[test]
fn memfs_engine_multi_partition_writes() {
    let engine = test_engine_memfs();

    // Write to multiple partitions
    engine
        .put(Partition::Node, b"node:00:00000001", b"alice")
        .expect("put node");
    engine
        .put(Partition::Schema, b"schema:label:User", b"schema_data")
        .expect("put schema");
    engine
        .put(
            Partition::EdgeProp,
            b"edgeprop:KNOWS:00000001:00000002",
            b"props",
        )
        .expect("put edgeprop");

    // Read back from each partition
    assert_eq!(
        engine
            .get(Partition::Node, b"node:00:00000001")
            .expect("get")
            .as_deref(),
        Some(b"alice".as_slice())
    );
    assert_eq!(
        engine
            .get(Partition::Schema, b"schema:label:User")
            .expect("get")
            .as_deref(),
        Some(b"schema_data".as_slice())
    );
    assert_eq!(
        engine
            .get(Partition::EdgeProp, b"edgeprop:KNOWS:00000001:00000002")
            .expect("get")
            .as_deref(),
        Some(b"props".as_slice())
    );

    // Non-existent key returns None
    assert!(
        engine
            .get(Partition::Node, b"node:00:99999999")
            .expect("get")
            .is_none()
    );
}

#[test]
fn memfs_engine_merge_operator_adj() {
    use crate::engine::merge::encode_add_batch;

    let engine = test_engine_memfs();

    // Merge operator on Adj partition (PostingListMerge)
    let key = b"adj:KNOWS:out:00000001";
    let delta1 = encode_add_batch(&[100, 200]);
    let delta2 = encode_add_batch(&[300]);

    engine.merge(Partition::Adj, key, &delta1).expect("merge 1");
    engine.merge(Partition::Adj, key, &delta2).expect("merge 2");

    // Read merged posting list
    let val = engine.get(Partition::Adj, key).expect("get adj");
    assert!(val.is_some(), "merged adj key should exist");
    let bytes = val.expect("adj bytes");
    let plist =
        coordinode_core::graph::edge::PostingList::from_bytes(&bytes).expect("decode posting list");
    let uids: Vec<u64> = plist.iter().collect();
    assert_eq!(uids, vec![100, 200, 300]);
}

#[test]
fn force_compaction_folds_adjacency_operands_preserving_value() {
    use crate::engine::merge::encode_add_batch;
    use coordinode_core::graph::edge::PostingList;

    let engine = test_engine_memfs();
    let key = b"adj:KNOWS:out:00000007";

    // Build a hub via many single-neighbour merge operands, the shape a
    // super-node takes after an incremental bulk load.
    let degree: u64 = 64;
    for t in 0..degree {
        engine
            .merge(Partition::Adj, key, &encode_add_batch(&[1000 + t]))
            .expect("merge");
    }
    let before_uids: Vec<u64> =
        PostingList::from_bytes(&engine.get(Partition::Adj, key).expect("get").expect("hub"))
            .expect("decode")
            .iter()
            .collect();
    assert_eq!(before_uids.len(), degree as usize);

    // force_compaction advances the watermark (nothing is pinned) and folds
    // the operand chain through the major compaction, preserving the value.
    engine.force_compaction(Partition::Adj).expect("compact");

    let after_uids: Vec<u64> =
        PostingList::from_bytes(&engine.get(Partition::Adj, key).expect("get").expect("hub"))
            .expect("decode")
            .iter()
            .collect();
    assert_eq!(after_uids, before_uids, "fold must preserve neighbours");

    // A later merge still composes correctly on top of the folded base.
    engine
        .merge(Partition::Adj, key, &encode_add_batch(&[9999]))
        .expect("merge after fold");
    let extended: Vec<u64> =
        PostingList::from_bytes(&engine.get(Partition::Adj, key).expect("get").expect("hub"))
            .expect("decode")
            .iter()
            .collect();
    assert!(extended.contains(&9999), "new edge visible after fold");
    assert_eq!(extended.len(), degree as usize + 1);
}

#[test]
fn gc_watermark_tracks_oldest_pin() {
    let engine = test_engine_memfs();

    // Writes advance the shared seqno.
    for i in 0..5u64 {
        engine
            .put(Partition::Node, format!("node:00:{i:08}").as_bytes(), b"v")
            .expect("put");
    }
    // No pins: the watermark advances to the current seqno so compaction
    // may fold / collect everything.
    engine.advance_gc_watermark();
    assert!(
        engine.gc_watermark() > 0,
        "watermark advances to current seqno when nothing is pinned"
    );

    // Pin a snapshot: the watermark must not exceed it.
    let (pinned, pin) = engine.pin_snapshot();
    assert!(
        engine.gc_watermark() <= pinned,
        "watermark capped at the pinned seqno"
    );

    // Newer writes move the current seqno well past the pin.
    for i in 5..15u64 {
        engine
            .put(Partition::Node, format!("node:00:{i:08}").as_bytes(), b"v")
            .expect("put");
    }
    engine.advance_gc_watermark();
    assert!(
        engine.gc_watermark() <= pinned,
        "an active pin holds the watermark back despite newer writes"
    );

    // Releasing the pin lets the watermark advance past the old snapshot.
    drop(pin);
    let after = engine.gc_watermark();
    assert!(
        after > pinned,
        "watermark advances after the pin is released (got {after}, pin {pinned})"
    );
}

#[test]
fn gc_watermark_holds_at_minimum_of_two_pins() {
    let engine = test_engine_memfs();
    for i in 0..3u64 {
        engine
            .put(Partition::Node, format!("node:00:{i:08}").as_bytes(), b"v")
            .expect("put");
    }
    let (first, pin_first) = engine.pin_snapshot();
    for i in 3..8u64 {
        engine
            .put(Partition::Node, format!("node:00:{i:08}").as_bytes(), b"v")
            .expect("put");
    }
    let (second, pin_second) = engine.pin_snapshot();
    assert!(second >= first, "later pin captures a newer seqno");
    // Watermark must sit at the OLDER pin while both are live.
    assert!(
        engine.gc_watermark() <= first,
        "watermark held at the oldest live pin"
    );
    // Dropping the newer pin alone must not advance past the older one.
    drop(pin_second);
    assert!(
        engine.gc_watermark() <= first,
        "older pin still holds the watermark after the newer one drops"
    );
    drop(pin_first);
    assert!(
        engine.gc_watermark() > first,
        "watermark advances only once the oldest pin drops"
    );
}

/// The complete cut as it stands answers below a commit still in flight at
/// once, instead of waiting out the snapshot wait first: its caller waits for
/// the commit's withdrawal itself. In a replicated group a registration lasts
/// a whole consensus round, so that wait cost every causal admission the
/// full snapshot wait.
#[test]
fn the_complete_cut_now_answers_below_a_commit_in_flight_without_waiting() {
    let engine = test_engine_memfs();
    engine
        .put(Partition::Node, b"node:00:00000001", b"v1")
        .expect("put");
    engine.set_snapshot_wait_ms(2_000);
    let in_flight_at = engine.next_seqno();
    let (_, _held) = engine.pending_commits().admit_direct(|| in_flight_at);

    let asked = std::time::Instant::now();
    let cut = engine.complete_cut_now();
    assert!(
        asked.elapsed() < std::time::Duration::from_millis(500),
        "the cut waited {:?} for a commit in flight",
        asked.elapsed()
    );
    assert_eq!(
        cut,
        in_flight_at.checked_sub(1),
        "the cut stops below the commit in flight"
    );
}

#[test]
fn memfs_engine_snapshot_read() {
    let engine = test_engine_memfs();

    // Write version 1
    engine
        .put(Partition::Node, b"node:00:00000001", b"v1")
        .expect("put v1");

    // Take snapshot: next_seqno() returns the seqno for the next write.
    // Snapshot at this value sees all writes with seqno < snap (i.e., v1).
    let snap = engine.next_seqno();

    // Write version 2
    engine
        .put(Partition::Node, b"node:00:00000001", b"v2")
        .expect("put v2");

    // Current read sees v2
    let current = engine
        .get(Partition::Node, b"node:00:00000001")
        .expect("get current");
    assert_eq!(current.as_deref(), Some(b"v2".as_slice()));

    // Snapshot read sees v1
    let historical = engine
        .snapshot_get(&snap, Partition::Node, b"node:00:00000001")
        .expect("snapshot get");
    assert_eq!(historical.as_deref(), Some(b"v1".as_slice()));
}

/// Whether a key was written between two snapshots is told by what the later
/// one shows: a value or a removal the earlier one does not include counts, a
/// write past the later one does not, nor does a key neither has.
#[test]
fn a_write_between_two_snapshots_is_told_from_one_outside_them() {
    let engine = test_engine_memfs();
    let written = |key: &[u8], earlier, view| {
        engine
            .written_between(Partition::Node, key, earlier, view)
            .expect("read")
    };
    engine.put(Partition::Node, b"a", b"1").expect("put");
    let first = engine.next_seqno();
    engine.put(Partition::Node, b"a", b"2").expect("put");
    let second = engine.next_seqno();
    engine.put(Partition::Node, b"b", b"1").expect("put");
    engine.delete(Partition::Node, b"a").expect("delete");
    let third = engine.next_seqno();

    assert!(written(b"a", first, second));
    assert!(!written(b"a", second, second), "nothing in between");
    assert!(!written(b"b", first, second), "written past the later one");
    assert!(written(b"b", second, third));
    assert!(written(b"a", second, third), "removed in between");
    assert!(!written(b"a", third, third), "removed before both");
    assert!(!written(b"absent", first, third));
}

#[test]
fn open_creates_all_partitions() {
    let (engine, _dir) = test_engine();
    for &part in Partition::all() {
        assert!(engine.tree(part).is_ok(), "partition {:?} missing", part);
    }
}

#[test]
fn put_get_delete_round_trip() {
    let (engine, _dir) = test_engine();
    let key = b"test_key";
    let value = b"test_value";

    // Initially missing
    assert!(
        engine
            .get(Partition::Node, key)
            .expect("get failed")
            .is_none()
    );
    assert!(
        !engine
            .contains_key(Partition::Node, key)
            .expect("contains_key failed")
    );

    // Put
    engine.put(Partition::Node, key, value).expect("put failed");

    // Get
    let result = engine.get(Partition::Node, key).expect("get failed");
    assert_eq!(result.as_deref(), Some(value.as_slice()));
    assert!(
        engine
            .contains_key(Partition::Node, key)
            .expect("contains_key failed")
    );

    // Delete
    engine.delete(Partition::Node, key).expect("delete failed");
    assert!(
        engine
            .get(Partition::Node, key)
            .expect("get failed")
            .is_none()
    );
}

#[test]
fn partitions_are_isolated() {
    let (engine, _dir) = test_engine();
    let key = b"shared_key";

    engine
        .put(Partition::Node, key, b"node_val")
        .expect("put failed");
    engine
        .put(Partition::Schema, key, b"schema_val")
        .expect("put failed");

    let node_val = engine.get(Partition::Node, key).expect("get failed");
    let schema_val = engine.get(Partition::Schema, key).expect("get failed");
    let adj_val = engine.get(Partition::Adj, key).expect("get failed");

    assert_eq!(node_val.as_deref(), Some(b"node_val".as_slice()));
    assert_eq!(schema_val.as_deref(), Some(b"schema_val".as_slice()));
    assert!(adj_val.is_none());
}

#[test]
fn overwrite_existing_key() {
    let (engine, _dir) = test_engine();
    let key = b"overwrite_me";

    engine.put(Partition::Node, key, b"v1").expect("put failed");
    engine.put(Partition::Node, key, b"v2").expect("put failed");

    let result = engine.get(Partition::Node, key).expect("get failed");
    assert_eq!(result.as_deref(), Some(b"v2".as_slice()));
}

#[test]
fn delete_nonexistent_key_is_ok() {
    let (engine, _dir) = test_engine();
    engine
        .delete(Partition::Node, b"no_such_key")
        .expect("delete should succeed");
}

#[test]
fn empty_value_nonempty_key() {
    let (engine, _dir) = test_engine();
    engine
        .put(Partition::Adj, b"k", b"")
        .expect("put empty value failed");

    let result = engine.get(Partition::Adj, b"k").expect("get failed");
    assert_eq!(result.as_deref(), Some(b"".as_slice()));
}

#[test]
fn large_value() {
    let (engine, _dir) = test_engine();
    let key = b"big";
    // 1MB value — tests KV separation threshold behavior.
    let value = vec![0xABu8; 1024 * 1024];

    engine
        .put(Partition::Blob, key, &value)
        .expect("put large failed");

    let result = engine.get(Partition::Blob, key).expect("get large failed");
    assert_eq!(result.as_deref(), Some(value.as_slice()));
}

#[test]
fn persist_and_reopen() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);

    {
        let engine = StorageEngine::open(&config).expect("open failed");
        engine
            .put(Partition::Node, b"persist_key", b"persist_val")
            .expect("put failed");
        engine.persist().expect("persist failed");
    }

    {
        let engine = StorageEngine::open(&config).expect("reopen failed");
        let result = engine
            .get(Partition::Node, b"persist_key")
            .expect("get failed");
        assert_eq!(result.as_deref(), Some(b"persist_val".as_slice()));
    }
}

#[test]
fn disk_space_reports_nonzero_after_writes() {
    let (engine, _dir) = test_engine();

    for i in 0..1000u32 {
        engine
            .put(Partition::Node, &i.to_be_bytes(), &[0xFFu8; 1024])
            .expect("put failed");
    }
    engine.persist().expect("persist failed");

    let space = engine.disk_space().expect("disk_space failed");
    assert!(
        space > 0,
        "disk space should be nonzero after 1MB of writes"
    );
}

#[test]
fn engine_with_no_compression() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.compression = crate::engine::config::CompressionConfig {
        hot_codec: crate::engine::config::CompressionCodec::None,
        cold_codec: crate::engine::config::CompressionCodec::None,
        cold_level_threshold: 4,
    };
    let engine = StorageEngine::open(&config).expect("open with no compression");
    engine
        .put(Partition::Node, b"k1", b"v1")
        .expect("put failed");
    let result = engine.get(Partition::Node, b"k1").expect("get failed");
    assert_eq!(result.as_deref(), Some(b"v1".as_slice()));
}

#[test]
fn engine_with_partition_compression_overrides() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.partition_compression = Some(vec![(
        Partition::Blob,
        crate::engine::config::CompressionCodec::None,
    )]);
    let engine = StorageEngine::open(&config).expect("open with overrides");

    engine
        .put(Partition::Node, b"n1", b"node_data")
        .expect("put node");
    engine
        .put(Partition::Blob, b"b1", b"blob_data")
        .expect("put blob");

    assert_eq!(
        engine
            .get(Partition::Node, b"n1")
            .expect("get node")
            .as_deref(),
        Some(b"node_data".as_slice())
    );
    assert_eq!(
        engine
            .get(Partition::Blob, b"b1")
            .expect("get blob")
            .as_deref(),
        Some(b"blob_data".as_slice())
    );
}

/// The default build carries zstd and uses it where the architecture puts it:
/// lz4 on the hot levels, zstd from the cold threshold down.
#[cfg(all(feature = "lz4", feature = "zstd"))]
#[test]
fn default_compression_is_lz4_hot_and_zstd_cold() {
    use crate::engine::config::{CompressionCodec, CompressionConfig};

    let config = CompressionConfig::default();
    assert_eq!(config.hot_codec, CompressionCodec::Lz4);
    assert_eq!(config.cold_codec, CompressionCodec::Zstd(3));
    assert_eq!(config.cold_level_threshold, 4);
}

/// A partition compressed with zstd alone is written, flushed to a table and
/// read back after a reopen, so the codec is really linked and really used.
#[cfg(feature = "zstd")]
#[test]
fn zstd_compressed_data_survives_flush_and_reopen() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.partition_compression = Some(vec![(
        Partition::Node,
        crate::engine::config::CompressionCodec::Zstd(9),
    )]);
    let value = |i: u32| format!("value_{i:06}_payload_with_some_extra_data_for_compression");

    {
        let engine = StorageEngine::open(&config).expect("open");
        for i in 0..200u32 {
            engine
                .put(
                    Partition::Node,
                    format!("key_{i:06}").as_bytes(),
                    value(i).as_bytes(),
                )
                .expect("put");
        }
        engine
            .tree(Partition::Node)
            .expect("tree")
            .flush_active_memtable(0)
            .expect("flush to a table");
        engine.persist().expect("persist");
    }

    let engine = StorageEngine::open(&config).expect("reopen");
    for i in 0..200u32 {
        let got = engine
            .get(Partition::Node, format!("key_{i:06}").as_bytes())
            .expect("get");
        assert_eq!(got.as_deref(), Some(value(i).as_bytes()), "key {i}");
    }
}

/// The configured codecs are the ones the tables are really written with: a
/// table flushed under zstd 22 on every level records zstd 22 for its data
/// blocks, a partition override records its own codec, and both read back
/// after a reopen.
#[cfg(all(feature = "lz4", feature = "zstd"))]
#[test]
fn configured_codecs_are_written_into_the_tables() {
    use crate::engine::config::{CompressionCodec, CompressionConfig};

    let dir = TempDir::new().expect("failed to create temp dir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.compression = CompressionConfig {
        hot_codec: CompressionCodec::zstd(22).expect("level"),
        cold_codec: CompressionCodec::zstd(22).expect("level"),
        cold_level_threshold: 4,
    };
    config.partition_compression = Some(vec![(Partition::Idx, CompressionCodec::Lz4)]);
    let value = |i: u32| format!("value_{i:06}_payload_with_some_extra_data_for_compression");

    {
        let engine = StorageEngine::open(&config).expect("open");
        for part in [Partition::Node, Partition::Idx] {
            for i in 0..200u32 {
                engine
                    .put(part, format!("key_{i:06}").as_bytes(), value(i).as_bytes())
                    .expect("put");
            }
            engine
                .tree(part)
                .expect("tree")
                .flush_active_memtable(0)
                .expect("flush to a table");
        }
        engine.persist().expect("persist");
    }

    let codecs_of = |part: Partition| -> Vec<lsm_tree::CompressionType> {
        let mut found = Vec::new();
        let mut dirs = vec![
            dir.path()
                .join(crate::engine::scope::store_tree(part).dir()),
        ];
        while let Some(at) = dirs.pop() {
            for entry in std::fs::read_dir(&at).expect("read dir").flatten() {
                let path = entry.path();
                if path.is_dir() {
                    dirs.push(path);
                } else if let Ok(props) = lsm_tree::inspect::read_table_properties(&path) {
                    found.push(props.data_block_compression);
                }
            }
        }
        found
    };
    let node = codecs_of(Partition::Node);
    assert!(!node.is_empty(), "the node partition has a table");
    assert!(
        node.iter()
            .all(|c| *c == lsm_tree::CompressionType::Zstd(22)),
        "{node:?}"
    );
    let idx = codecs_of(Partition::Idx);
    assert!(!idx.is_empty(), "the idx partition has a table");
    assert!(
        idx.iter().all(|c| *c == lsm_tree::CompressionType::Lz4),
        "{idx:?}"
    );

    let engine = StorageEngine::open(&config).expect("reopen");
    for part in [Partition::Node, Partition::Idx] {
        for i in 0..200u32 {
            let got = engine
                .get(part, format!("key_{i:06}").as_bytes())
                .expect("get");
            assert_eq!(got.as_deref(), Some(value(i).as_bytes()), "{part:?} {i}");
        }
    }
}

/// A zstd level outside what the table format can store is refused when the
/// configuration is built, not when the first block is written.
#[cfg(feature = "zstd")]
#[test]
fn zstd_level_out_of_range_is_rejected() {
    use crate::engine::config::CompressionCodec;

    assert!(CompressionCodec::zstd(22).is_ok());
    assert!(CompressionCodec::zstd(23).is_err());
}

#[test]
fn engine_compressed_data_survives_reopen() {
    let dir = TempDir::new().expect("failed to create temp dir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);

    {
        let engine = StorageEngine::open(&config).expect("open");
        for i in 0..100u32 {
            let key = format!("key_{i:06}");
            let value = format!("value_{i:06}_payload_with_some_extra_data_for_compression");
            engine
                .put(Partition::Node, key.as_bytes(), value.as_bytes())
                .expect("put");
        }
        engine.persist().expect("persist");
    }

    {
        let engine = StorageEngine::open(&config).expect("reopen");
        for i in 0..100u32 {
            let key = format!("key_{i:06}");
            let expected = format!("value_{i:06}_payload_with_some_extra_data_for_compression");
            let result = engine.get(Partition::Node, key.as_bytes()).expect("get");
            assert_eq!(
                result.as_deref(),
                Some(expected.as_bytes()),
                "data mismatch at key {i}"
            );
        }
    }
}

#[test]
fn all_partitions_support_crud() {
    let (engine, _dir) = test_engine();

    for &part in Partition::all() {
        let key = format!("key_{:?}", part);
        let value = format!("val_{:?}", part);

        engine
            .put(part, key.as_bytes(), value.as_bytes())
            .expect("put failed");
        let result = engine.get(part, key.as_bytes()).expect("get failed");
        assert_eq!(
            result.as_deref(),
            Some(value.as_bytes()),
            "CRUD failed for partition {:?}",
            part
        );

        engine.delete(part, key.as_bytes()).expect("delete failed");
        assert!(
            engine
                .get(part, key.as_bytes())
                .expect("get failed")
                .is_none()
        );
    }
}

/// Remove every manifest snapshot (`v{id}`) and edit log (`edits-{id}`) of
/// the tree at `tree_dir`, its tables left in place: the manifest loss an
/// open repairs.
pub(super) fn lose_manifest(tree_dir: &std::path::Path) {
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

/// A power cut mid-append leaves a torn last record in a tree's manifest edit
/// log. That record was never acknowledged, so the open rolls it back and
/// opens at the durable prefix: no repair (which would rebuild the manifest
/// from the tables and forget the tree's retention floor), every written row
/// still there.
#[test]
fn a_torn_manifest_tail_opens_without_a_repair() {
    use lsm_tree::AbstractTree;

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let tree_dir = dir
        .path()
        .join(crate::engine::scope::store_tree(Partition::Node).dir());
    // The edit logs of the tree with their sizes.
    let logs = || -> Vec<(std::path::PathBuf, u64)> {
        std::fs::read_dir(&tree_dir)
            .expect("read tree dir")
            .map(|entry| entry.expect("dir entry").path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .and_then(|name| name.strip_prefix("edits-"))
                    .is_some_and(|id| id.bytes().all(|b| b.is_ascii_digit()))
            })
            .map(|path| {
                let len = std::fs::metadata(&path).expect("metadata").len();
                (path, len)
            })
            .collect()
    };
    let (log, durable) = {
        let engine = StorageEngine::open(&config).expect("initial open");
        let tree = engine.tree(Partition::Node).expect("tree");
        engine
            .put(Partition::Node, b"node:torn-tail", b"survives")
            .expect("put");
        // A store with a journal leaves its flushes' durability to a
        // barrier: each barrier writes one manifest record.
        tree.flush_active_memtable(0).expect("flush");
        tree.persist_flushes().expect("barrier");
        let before = logs();
        // A second barrier appends one record: the one the power cut tears.
        engine
            .put(Partition::Node, b"node:torn-away", b"unacknowledged")
            .expect("put");
        tree.flush_active_memtable(0).expect("flush");
        tree.persist_flushes().expect("barrier");
        logs()
            .into_iter()
            .find_map(|(path, len)| {
                let was = before.iter().find(|(p, _)| p == &path)?.1;
                (len > was).then_some((path, was))
            })
            .expect("the second flush appended to an edit log")
    };
    // Five bytes of the torn record reached the disk.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&log)
        .expect("open edit log")
        .set_len(durable + 5)
        .expect("tear the tail");

    let engine = StorageEngine::open(&config).expect("open after a torn tail");
    assert!(
        engine.open_repairs().is_empty(),
        "a torn tail was repaired: {:?}",
        engine.open_repairs()
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:torn-tail")
            .expect("get")
            .as_deref(),
        Some(&b"survives"[..])
    );
}

/// Losing a partition's manifest (its tables intact) must not make the whole
/// engine unopenable: open repairs the tree from its SSTs, reports the repair
/// so the caller can decide whether a replay is owed, and once the open has
/// replayed what it owed the tree stops reporting it.
#[test]
fn open_repairs_partition_with_lost_manifest() {
    use lsm_tree::AbstractTree;

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);

    // Seed a flushed SST in the Node partition, then close the engine.
    {
        let engine = StorageEngine::open(&config).expect("initial open");
        engine
            .put(Partition::Node, b"node:manifest-loss", b"survives")
            .expect("put");
        engine
            .tree(Partition::Node)
            .expect("tree")
            .flush_active_memtable(0)
            .expect("flush");
    }

    // Manifest loss: tables present, every snapshot and edit log gone.
    lose_manifest(
        &dir.path()
            .join(crate::engine::scope::store_tree(Partition::Node).dir()),
    );

    // Reopen: the engine must come up (repairing the Node tree), the data
    // must still be readable, and the repair must be reported.
    {
        let engine = StorageEngine::open(&config).expect("open after manifest loss");
        assert_eq!(
            engine
                .get(Partition::Node, b"node:manifest-loss")
                .expect("get")
                .as_deref(),
            Some(&b"survives"[..])
        );
        let repairs = engine.open_repairs();
        assert_eq!(repairs.len(), 1, "exactly one partition was repaired");
        assert_eq!(repairs[0].tree, engine.tree_id(Partition::Node));
        // Every table found is intact, but with no manifest nothing says
        // which tables the tree held: one that is gone leaves no trace, so
        // the whole retained history is owed a reconciliation.
        assert!(matches!(
            repairs[0].replay_scope,
            lsm_tree::WalReplayScope::FullHistory
        ));
        assert!(repairs[0].is_lossy());
    }

    // The tree keeps a report until it is acknowledged, which only the
    // rebuild it owes does: the next open hands it out again.
    let engine = StorageEngine::open(&config).expect("reopen");
    let repairs = engine.open_repairs();
    assert_eq!(repairs.len(), 1, "the repair is owed until a rebuild");
    assert_eq!(repairs[0].tree, engine.tree_id(Partition::Node));
    assert!(repairs[0].is_lossy());
    assert_eq!(
        engine
            .get(Partition::Node, b"node:manifest-loss")
            .expect("get")
            .as_deref(),
        Some(&b"survives"[..])
    );
}

/// Repair at open makes every recovered table a run of its own in L0, so a
/// partition of more than 255 tables comes back as a level wider than a
/// manifest snapshot used to count. The repaired engine must open, keep
/// writing on top of that level, and open again afterwards.
#[test]
fn open_repairs_partition_with_more_than_255_tables() {
    use lsm_tree::AbstractTree;

    const TABLES: usize = 300;

    let dir = TempDir::new().expect("tempdir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    // No compaction worker, so every flush stays a table of its own.
    config.compaction_workers = 0;

    {
        let engine = StorageEngine::open(&config).expect("initial open");
        for i in 0..TABLES {
            let key = format!("k{i:05}");
            engine
                .put(Partition::Node, key.as_bytes(), key.as_bytes())
                .expect("put");
            engine
                .tree(Partition::Node)
                .expect("tree")
                .flush_active_memtable(0)
                .expect("flush");
        }
    }

    lose_manifest(
        &dir.path()
            .join(crate::engine::scope::store_tree(Partition::Node).dir()),
    );

    {
        let engine = StorageEngine::open(&config).expect("open after manifest loss");
        assert_eq!(engine.open_repairs().len(), 1, "the Node tree was repaired");
        assert!(
            engine.tree(Partition::Node).expect("tree").l0_run_count() > 255,
            "repair must have rebuilt a level wider than a byte can count",
        );
        engine
            .put(Partition::Node, b"after-repair", b"written")
            .expect("put after repair");
        engine.persist().expect("flush after repair");
    }

    // What the reopened tree reports again is the reconciliation a lost
    // manifest owes until a rebuild, not a failure to open its level.
    let engine = StorageEngine::open(&config).expect("reopen after repair");
    for i in 0..TABLES {
        let key = format!("k{i:05}");
        assert_eq!(
            engine
                .get(Partition::Node, key.as_bytes())
                .expect("get")
                .as_deref(),
            Some(key.as_bytes()),
            "{key} must survive the repair",
        );
    }
    assert_eq!(
        engine
            .get(Partition::Node, b"after-repair")
            .expect("get")
            .as_deref(),
        Some(&b"written"[..]),
    );
}

/// Fail-closed: an open failure that is NOT positively-identified structural
/// damage (here: the directory lock held by a live engine) must propagate as
/// an error, never trigger an in-place repair. Repairing on an ambiguous
/// error could rebuild the manifest around a misconfigured view and drop
/// healthy data.
#[test]
fn open_does_not_repair_on_held_directory_lock() {
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).expect("first open");
    engine
        .put(Partition::Node, b"node:locked", b"v")
        .expect("put");

    // Second open against the same directory: the held lock is an
    // environment error, not damage; it must surface, and the live
    // engine's data must remain untouched by any repair attempt.
    let second = StorageEngine::open(&config);
    assert!(second.is_err(), "double open must fail, not repair");
    assert_eq!(
        engine
            .get(Partition::Node, b"node:locked")
            .expect("get")
            .as_deref(),
        Some(&b"v"[..])
    );
    assert!(engine.open_repairs().is_empty());
}

/// The oplog trim contract: a record may be dropped only once its write is
/// durable in the partition trees (and not needed by the checkpoint floor).
/// Time-based retention alone must never discard a sealed segment whose
/// entries still exist only in memtables — that would lose them on crash.
#[test]
fn oplog_purge_never_drops_entries_not_yet_durable() {
    use crate::engine::oplog_journal::OplogJournalConfig;
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::timestamp::TimestampOracle;

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    // Rotate every 2 entries so the appends below land in SEALED segments
    // (the purge never touches the active one); 1-second retention makes
    // every sealed segment time-expired immediately.
    let journal = OplogJournalConfig {
        retention_secs: 1,
        max_segment_entries: 2,
        ..OplogJournalConfig::default()
    };
    let engine = StorageEngine::open_embedded_with_journal(&config, oracle, journal)
        .expect("open_embedded_with_journal");

    for i in 0..6u64 {
        let key = format!("node:purge:{i}");
        engine
            .oplog_append(
                &crate::engine::scope::store_unit([Mutation::Put {
                    partition: PartitionId::Node,
                    key: key.into_bytes(),
                    value: b"journal-only".to_vec(),
                }]),
                i + 1,
            )
            .expect("oplog_append")
            .expect("journal active");
        // Deliberately NOT applied to the tree: the journal is the only copy.
    }

    // Far-future clock: every sealed segment is far outside the time window.
    let far_future = 4_000_000_000u64;
    engine
        .oplog_purge_expired(far_future, u64::MAX)
        .expect("purge");

    let entries = engine
        .oplog_read_since(0)
        .expect("read_since")
        .expect("journal active");
    let seen: Vec<u64> = entries.iter().map(|e| e.ts).collect();
    assert!(
        (1..=6).all(|ts| seen.contains(&ts)),
        "non-durable journal entries were purged; surviving ts = {seen:?}"
    );
}

/// The other direction of the durability guard: once the writes ARE persisted
/// (and no checkpoint floor holds them), time-expired sealed segments must be
/// collected — the guard may not turn into unbounded retention.
#[test]
fn oplog_purge_collects_durable_expired_segments() {
    use crate::engine::oplog_journal::OplogJournalConfig;
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::timestamp::TimestampOracle;

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let journal = OplogJournalConfig {
        retention_secs: 1,
        max_segment_entries: 2,
        ..OplogJournalConfig::default()
    };
    let engine = StorageEngine::open_embedded_with_journal(&config, oracle.clone(), journal)
        .expect("open_embedded_with_journal");

    for i in 0..6u64 {
        let key = format!("node:purge:{i}");
        // Journalled and applied: the purge itself folds and persists the
        // coverage that makes these entries durable.
        engine
            .commit_journaled(
                &crate::engine::scope::store_unit([Mutation::Put {
                    partition: PartitionId::Node,
                    key: key.into_bytes(),
                    value: b"applied".to_vec(),
                }]),
                oracle.next().as_raw(),
            )
            .expect("commit_journaled");
    }

    let far_future = 4_000_000_000u64;
    let purged = engine
        .oplog_purge_expired(far_future, u64::MAX)
        .expect("purge");
    assert!(
        purged > 0,
        "durable time-expired sealed segments must be collected"
    );
}

/// A store whose journal rotates every two entries and expires at once, with
/// six durable entries written: every sealed segment is collectable unless
/// something keeps it.
fn journal_with_six_collectable_entries() -> (StorageEngine, TempDir) {
    use crate::engine::oplog_journal::OplogJournalConfig;
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::timestamp::TimestampOracle;

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let journal = OplogJournalConfig {
        retention_secs: 1,
        max_segment_entries: 2,
        ..OplogJournalConfig::default()
    };
    let engine = StorageEngine::open_embedded_with_journal(&config, oracle.clone(), journal)
        .expect("open_embedded_with_journal");
    for i in 0..6u64 {
        engine
            .commit_journaled(
                &crate::engine::scope::store_unit([Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:kept:{i}").into_bytes(),
                    value: b"applied".to_vec(),
                }]),
                oracle.next().as_raw(),
            )
            .expect("commit_journaled");
    }
    (engine, dir)
}

/// The lowest index the journal still holds.
fn first_journal_index(engine: &StorageEngine) -> u64 {
    engine
        .oplog_read_since(0)
        .expect("read")
        .expect("journal")
        .first()
        .map_or(u64::MAX, |e| e.index)
}

/// Neither expiry nor footprint reclamation removes journal entries a
/// consumer's published floor needs, and lowering nothing else, both remove
/// what lies below it.
#[test]
fn journal_purges_keep_what_a_consumer_floor_needs() {
    let (engine, _dir) = journal_with_six_collectable_entries();
    engine.set_consumer_journal_floor(2);
    engine
        .oplog_purge_expired(4_000_000_000, u64::MAX)
        .expect("purge");
    assert!(
        first_journal_index(&engine) <= 2,
        "expiry removed entries the consumer floor keeps"
    );
    engine.reclaim_footprint();
    assert!(
        first_journal_index(&engine) <= 2,
        "reclamation removed entries the consumer floor keeps"
    );

    engine.set_consumer_journal_floor(u64::MAX);
    engine
        .oplog_purge_expired(4_000_000_000, u64::MAX)
        .expect("purge");
    assert!(
        first_journal_index(&engine) > 2,
        "with the floor released the expired entries go"
    );
}

/// A hold keeps the journal from its index on while it lives, and a hold is
/// refused below what the journal still holds: a purge either ran before the
/// hold was asked for, or it keeps what the hold names.
#[test]
fn a_journal_hold_keeps_its_index_and_is_refused_below_the_journal() {
    let (engine, _dir) = journal_with_six_collectable_entries();
    let hold = engine
        .hold_journal_from(1)
        .expect("hold")
        .expect("index 1 is still held");
    assert_eq!(hold.index(), 1);
    engine
        .oplog_purge_expired(4_000_000_000, u64::MAX)
        .expect("purge");
    engine.reclaim_footprint();
    assert!(first_journal_index(&engine) <= 1, "a purge passed a hold");

    drop(hold);
    engine
        .oplog_purge_expired(4_000_000_000, u64::MAX)
        .expect("purge");
    let first = first_journal_index(&engine);
    assert!(first > 1, "the dropped hold still kept the journal");
    assert!(
        engine.hold_journal_from(0).expect("hold").is_none(),
        "a hold below what the journal holds was granted"
    );
    assert!(
        engine.hold_journal_from(first).expect("hold").is_some(),
        "a hold at the journal's first entry was refused"
    );
}

/// A store keeping no journal of its own refuses a journal hold rather than
/// pretend to keep anything.
#[test]
fn a_store_without_a_journal_refuses_a_journal_hold() {
    let dir = TempDir::new().expect("tempdir");
    let engine = StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]))
    .expect("open");
    assert!(matches!(
        engine.hold_journal_from(0),
        Err(StorageError::InvalidConfig(_))
    ));
    assert!(engine.journal_location().expect("location").is_none());
    assert!(engine.journal_next_index().expect("next").is_none());
}

/// End-to-end power-loss recovery under the crash-simulator filesystem: the
/// trees roll back to their last-fsynced content, and reopening the engine
/// replays the journal so every acknowledged write survives. This exercises
/// the real durability contract (journal fsyncs on append, trees flush
/// lazily) instead of assuming a graceful shutdown.
#[test]
fn power_loss_recovery_replays_journal_over_rolled_back_trees() {
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::timestamp::TimestampOracle;
    use lsm_tree::fs::{CrashFs, StdFs};

    let dir = TempDir::new().expect("tempdir");
    let crash_fs = Arc::new(CrashFs::new(StdFs));
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
    .with_fs(crash_fs.clone());

    let write = |engine: &StorageEngine, oracle: &TimestampOracle, i: u64, value: &[u8]| {
        let key = format!("node:crash:{i}");
        engine
            .commit_journaled(
                &crate::engine::scope::store_unit([Mutation::Put {
                    partition: PartitionId::Node,
                    key: key.into_bytes(),
                    value: value.to_vec(),
                }]),
                oracle.next().as_raw(),
            )
            .expect("commit_journaled");
    };

    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&config, oracle.clone()).expect("open before crash");
        for i in 0..4u64 {
            write(&engine, &oracle, i, b"flushed");
        }
        engine.persist().expect("persist first half");
        for i in 4..8u64 {
            write(&engine, &oracle, i, b"memtable-only");
        }
        // No persist for the second half: those rows exist only in memtables
        // and the fsynced journal when the "power" goes out.
    }
    crash_fs.crash();

    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&config, oracle).expect("open after crash");
    for i in 0..8u64 {
        let key = format!("node:crash:{i}");
        let expected: &[u8] = if i < 4 { b"flushed" } else { b"memtable-only" };
        assert_eq!(
            engine
                .get(Partition::Node, key.as_bytes())
                .expect("get")
                .as_deref(),
            Some(expected),
            "row {i} lost across the simulated power loss"
        );
    }
}

/// A store nobody has written to holds no data of its own, and one written to
/// holds it in the partition it was written to.
///
/// This is the question a node answers before joining a group that already has
/// data, so the false answer has to be exact: state the engine keeps about
/// itself must not read as the operator's data, or a fresh node could never
/// join, and the operator's data must not read as engine state, or a join
/// would silently replace it.
/// An order-sensitive merge chain means the same thing after every stage the
/// bytes pass through: in the memtable, after a flush, after a compaction and
/// after the directory is closed and opened again.
///
/// The operands of a posting list do not commute, and each stage is a chance
/// to reorder them: a flush writes them out, a compaction folds a prefix or
/// keeps it, and a reopen replays what the log and the tables hold. The
/// answer is read at every stage rather than only at the end, so a stage that
/// changed it is named by the assertion that fails.
#[test]
fn a_merge_chain_reads_the_same_through_flush_compaction_and_reopen() {
    use coordinode_core::graph::edge::PostingList;

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);

    let key = b"adj:FOLLOWS:out:42";
    let read = |engine: &StorageEngine| -> Vec<u64> {
        match engine.get(Partition::Adj, key).expect("get") {
            Some(bytes) => PostingList::from_bytes(&bytes)
                .expect("decode")
                .as_slice()
                .to_vec(),
            None => Vec::new(),
        }
    };

    {
        let engine = StorageEngine::open(&config).expect("open");

        // A chain whose meaning depends on its order: 2 is added, removed and
        // added again, 3 is added and removed. Only the order says that 2
        // survives and 3 does not.
        for operand in [
            crate::engine::merge::encode_add(1),
            crate::engine::merge::encode_add(2),
            crate::engine::merge::encode_add(3),
            crate::engine::merge::encode_remove(2),
            crate::engine::merge::encode_remove(3),
            crate::engine::merge::encode_add(2),
        ] {
            engine.merge(Partition::Adj, key, &operand).expect("merge");
        }

        assert_eq!(read(&engine), vec![1, 2], "in the memtable");

        engine.persist().expect("flush");
        assert_eq!(read(&engine), vec![1, 2], "after a flush");

        engine
            .major_compact(Partition::Adj)
            .expect("compact the partition");
        assert_eq!(read(&engine), vec![1, 2], "after a compaction");
    }

    // Closed and opened again: what the directory holds is what it said.
    let reopened = StorageEngine::open(&config).expect("reopen");
    assert_eq!(read(&reopened), vec![1, 2], "after a reopen");
}

/// A scan resolves a merge chain the same way a point read does, forwards,
/// backwards and at a snapshot.
///
/// The point read and the scan are different code paths over the same
/// operands, and a chain that a `get` folds correctly can still reach a scan
/// unfolded: an iterator that returned the raw operand, or the base without
/// the operands above it, would answer with a value no caller could tell from
/// a real one. The chain here is order-sensitive on purpose, so a path that
/// merges the operands in the wrong order fails rather than passing on a sum
/// that happens to commute.
#[test]
fn every_read_path_resolves_a_merge_chain() {
    use coordinode_core::graph::edge::PostingList;

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).expect("open");

    let key = b"adj:FOLLOWS:out:7";
    for operand in [
        crate::engine::merge::encode_add(1),
        crate::engine::merge::encode_add(2),
        crate::engine::merge::encode_remove(1),
        crate::engine::merge::encode_add(3),
    ] {
        engine.merge(Partition::Adj, key, &operand).expect("merge");
    }
    let expected = vec![2u64, 3];

    let decode = |bytes: &[u8]| {
        PostingList::from_bytes(bytes)
            .expect("decode")
            .as_slice()
            .to_vec()
    };

    // The point read, as the baseline every other path must match.
    let point = engine
        .get(Partition::Adj, key)
        .expect("get")
        .expect("present");
    assert_eq!(decode(&point), expected, "point read");

    // A forward prefix scan.
    let mut seen = Vec::new();
    for guard in engine.prefix_scan(Partition::Adj, b"adj:").expect("scan") {
        let (k, v) = guard.into_inner().expect("entry");
        if k.as_ref() == key {
            seen.push(decode(&v));
        }
    }
    assert_eq!(seen, vec![expected.clone()], "forward scan");

    // The reverse scan, which walks the same entries the other way.
    let mut seen_rev = Vec::new();
    for guard in engine
        .prefix_scan_rev(Partition::Adj, b"adj:")
        .expect("reverse scan")
    {
        let (k, v) = guard.into_inner().expect("entry");
        if k.as_ref() == key {
            seen_rev.push(decode(&v));
        }
    }
    assert_eq!(seen_rev, vec![expected.clone()], "reverse scan");

    // A snapshot scan taken after the whole chain is written sees all of it.
    let snapshot = engine.snapshot();
    let at_snapshot = engine
        .snapshot_prefix_scan(&snapshot, Partition::Adj, b"adj:")
        .expect("snapshot scan");
    let found: Vec<Vec<u64>> = at_snapshot
        .into_iter()
        .filter(|(k, _)| k.as_slice() == key)
        .map(|(_, v)| decode(&v))
        .collect();
    assert_eq!(found, vec![expected.clone()], "snapshot scan");

    // And the same after a flush, where the operands are in tables rather
    // than in the memtable the iterator merged them from.
    engine.persist().expect("flush");
    let mut after_flush = Vec::new();
    for guard in engine.prefix_scan(Partition::Adj, b"adj:").expect("scan") {
        let (k, v) = guard.into_inner().expect("entry");
        if k.as_ref() == key {
            after_flush.push(decode(&v));
        }
    }
    assert_eq!(after_flush, vec![expected], "forward scan after a flush");
}

#[test]
fn a_fresh_store_holds_no_user_data() {
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).expect("open");

    let occupied: Vec<&str> = Partition::all()
        .iter()
        .filter(|p| {
            p.user_data_prefix().is_some_and(|prefix| {
                engine
                    .prefix_scan(**p, prefix)
                    .expect("scan")
                    .next()
                    .is_some()
            })
        })
        .map(|p| p.name())
        .collect();
    assert!(
        occupied.is_empty(),
        "a fresh store must hold nothing of the operator's, found keys in {occupied:?}"
    );
    assert!(!engine.holds_user_data().expect("read the fresh store"));

    // The engine's own state among the deployment's records stays invisible
    // to the question: routing metadata is written at open, and the Raft
    // state machine keeps its applied id beside it.
    engine
        .put(Partition::Deployment, b"raft:sm:applied", b"7")
        .expect("put");
    assert!(
        !engine.holds_user_data().expect("read"),
        "state the deployment keeps about itself is not the operator's data"
    );

    engine
        .put(Partition::Schema, b"schema:label:Person", b"{}")
        .expect("put");
    assert!(
        engine.holds_user_data().expect("read"),
        "a label the operator defined is theirs"
    );

    let dir2 = TempDir::new().expect("tempdir");
    let engine2 = StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir2.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]))
    .expect("open");
    engine2
        .put(Partition::Node, b"node:00:00000001", b"mine")
        .expect("put");
    assert!(engine2.holds_user_data().expect("read the written store"));
}

/// `persist_partition` promises that every write to the partition before the
/// call is durable when it returns. A failure inside one call fails it; a
/// later call that answers success on a healthy disk wrote what the failed
/// one did not, and a power cut after it keeps the write. A failed sync is
/// never made good by a retry: the store reopens from what is durable.
/// Swept over every operation a persist makes,
/// for the node-local partition the Raft vote uses and for the schema
/// partition.
#[test]
fn a_persist_after_a_failed_one_keeps_the_write_across_a_power_cut() {
    use lsm_tree::fs::{CrashFs, Fault, FaultFs, FaultInjector, FaultOp, FaultRule, StdFs};
    const KEY: &[u8] = b"meta:probe";
    let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
    // A store whose persist of `partition` meets the faults `arm` sets, after
    // one write to it: the store, its file system's crash and fault controls.
    let store = |partition: Partition, arm: &dyn Fn(&FaultInjector)| {
        let dir = TempDir::new().expect("temp dir");
        let crash = Arc::new(CrashFs::new(StdFs));
        let faults = Arc::new(FaultInjector::new());
        let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        config.fs = Some(Arc::new(FaultFs::with_injector(
            CrashFs::clone(&crash),
            Arc::clone(&faults),
        )));
        let engine = StorageEngine::open(&config).expect("open");
        // What the open synced is not what the armed persist attempts.
        faults.clear();
        arm(&faults);
        engine.put(partition, KEY, b"v").expect("put");
        (dir, config, engine, crash, faults)
    };
    // A persist that answered success left the write durable: it survives a
    // power cut right after it, which every file falls back to its last sync
    // at, with nothing written or synced in between.
    let power_cut_keeps = |partition: Partition,
                           case: &str,
                           config: &StorageConfig,
                           engine: StorageEngine,
                           crash: &CrashFs,
                           faults: &FaultInjector| {
        for op in [
            FaultOp::Open,
            FaultOp::Write,
            FaultOp::SyncAll,
            FaultOp::SyncData,
            FaultOp::Rename,
        ] {
            faults.arm(FaultRule::new(op, refuse));
        }
        drop(engine);
        faults.clear();
        crash.crash();
        let engine = StorageEngine::open(config).expect("reopen");
        assert_eq!(
            engine.get(partition, KEY).expect("read").as_deref(),
            Some(&b"v"[..]),
            "{partition:?} {case}: the write the persist acknowledged was lost"
        );
    };
    // After a failed persist: a retry on a healthy disk that answers success
    // acknowledges a write that survives a power cut. Only a failed sync may
    // refuse the retry: a second sync of a file whose sync failed proves
    // nothing, so no persist names that file again. The store then opens
    // from what is durable, and a write persisted there is kept.
    let retry_keeps = |partition: Partition,
                       case: &str,
                       sync_failed: bool,
                       config: &StorageConfig,
                       engine: StorageEngine,
                       crash: &CrashFs,
                       faults: &FaultInjector| {
        faults.clear();
        let retry = engine.persist_partition(partition);
        if retry.is_ok() {
            return power_cut_keeps(partition, case, config, engine, crash, faults);
        }
        assert!(sync_failed, "{partition:?} {case}: retry: {retry:?}");
        for op in [
            FaultOp::Open,
            FaultOp::Write,
            FaultOp::SyncAll,
            FaultOp::SyncData,
            FaultOp::Rename,
        ] {
            faults.arm(FaultRule::new(op, refuse));
        }
        drop(engine);
        faults.clear();
        crash.crash();
        let engine = StorageEngine::open(config).expect("reopen after a refused retry");
        engine.put(partition, KEY, b"v").expect("put after reopen");
        let persisted = engine.persist_partition(partition);
        assert!(
            persisted.is_ok(),
            "{partition:?} {case}: persist after reopen: {persisted:?}"
        );
        power_cut_keeps(partition, case, config, engine, crash, faults);
    };

    let mut reached_by = Vec::new();
    for (partition, failed) in [Partition::Raft, Partition::Schema]
        .into_iter()
        .flat_map(|p| {
            [
                FaultOp::SyncAll,
                FaultOp::SyncData,
                FaultOp::Open,
                FaultOp::Write,
                FaultOp::Rename,
            ]
            .map(|op| (p, op))
        })
    {
        let mut reached = 0;
        for k in 0.. {
            // Every matching operation on the partition's files from the k-th
            // on fails, not just one: a one-shot rule could be taken by a
            // background thread's operation on the same files, leaving the
            // persist unfailed. Background work failing too only leaves more
            // for the retry to write.
            let (_dir, config, engine, crash, faults) = store(partition, &|_| {});
            faults.arm(
                FaultRule::new(failed, refuse)
                    .on_path(partition.name())
                    .skip(k),
            );
            if engine.persist_partition(partition).is_ok() {
                // The operation to fail lies past the last one a persist makes.
                break;
            }
            reached += 1;
            retry_keeps(
                partition,
                &format!("{failed:?} {k}"),
                matches!(failed, FaultOp::SyncAll | FaultOp::SyncData),
                &config,
                engine,
                &crash,
                &faults,
            );
        }
        reached_by.push((partition, failed, reached));
    }

    // The table's installation failed on its own: every sync of the edit log
    // that installs it fails. How often the table is synced before it varies
    // with the flush workers, so the count above does not reliably land here.
    // Installed by the persist, the failure leaves its outcome unknown;
    // installed by a flush worker, the tree settles it by writing a new
    // version, and the persist succeeds. A plain I/O error would mean the
    // installation was taken for not done. A success must hold across a power
    // cut as it is; an unknown outcome, after its retry.
    for partition in [Partition::Raft, Partition::Schema] {
        let edits = format!("{}{}edits", partition.name(), std::path::MAIN_SEPARATOR);
        let (_dir, config, engine, crash, faults) = store(partition, &|faults| {
            for op in [FaultOp::SyncAll, FaultOp::SyncData] {
                faults.arm(FaultRule::new(op, refuse).on_path(edits.as_str()));
            }
        });
        let first = engine.persist_partition(partition);
        let failed_installation = faults
            .take_syncs()
            .iter()
            .any(|(path, _)| path.to_string_lossy().contains(edits.as_str()));
        assert!(
            failed_installation,
            "{partition:?}: no sync of the edit log was failed"
        );
        assert!(
            matches!(
                first,
                Ok(())
                    | Err(StorageError::Engine(
                        lsm_tree::Error::InstallOutcomeUnknown(_)
                    ))
            ),
            "{partition:?}: a failed installation reported as {first:?}"
        );
        if first.is_ok() {
            eprintln!("{partition:?}: the failed installation was settled; the persist succeeded");
            power_cut_keeps(
                partition,
                "settled installation",
                &config,
                engine,
                &crash,
                &faults,
            );
        } else {
            eprintln!("{partition:?}: the failed installation left its outcome unknown");
            retry_keeps(
                partition,
                "unknown installation",
                true,
                &config,
                engine,
                &crash,
                &faults,
            );
        }
    }
    // Every partition's persist opens, writes and syncs a table; it need not
    // rename one. Which sync it is depends on the platform and the file:
    // the data alone (fdatasync) or the data with its metadata.
    let reached = |partition: Partition, op: FaultOp| {
        reached_by
            .iter()
            .find(|(p, o, _)| *p == partition && *o == op)
            .map_or(0, |(_, _, n)| *n)
    };
    for partition in [Partition::Raft, Partition::Schema] {
        for op in [FaultOp::Open, FaultOp::Write] {
            assert!(
                reached(partition, op) > 0,
                "{partition:?}: no {op:?} of a persist was failed: {reached_by:?}"
            );
        }
        assert!(
            reached(partition, FaultOp::SyncAll) + reached(partition, FaultOp::SyncData) > 0,
            "{partition:?}: no sync of a persist was failed: {reached_by:?}"
        );
    }
}

/// The device flush a persist ends with reaches every endpoint, not only the
/// one holding the journal: a barrier orders writes on its own device alone,
/// so a tree level on a second disk is durable only once that disk's cache
/// is flushed too.
#[test]
fn a_persist_flushes_the_device_of_every_endpoint() {
    use lsm_tree::fs::SyncKind;

    let (hot, cold) = (TempDir::new().expect("hot"), TempDir::new().expect("cold"));
    let injector = Arc::new(lsm_tree::fs::FaultInjector::new());
    let mut config = StorageConfig::with_endpoints(vec![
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
    config.fs = Some(Arc::new(lsm_tree::fs::FaultFs::with_injector(
        lsm_tree::fs::StdFs,
        Arc::clone(&injector),
    )));
    let engine = StorageEngine::open(&config).expect("open");
    engine
        .put(Partition::Node, b"node:00:00000001", b"row")
        .expect("put");
    // Only what the persist below syncs counts.
    drop(injector.take_syncs());
    engine.persist().expect("flush");

    let syncs = injector.take_syncs();
    for endpoint in [hot.path(), cold.path()] {
        assert!(
            syncs
                .iter()
                .any(|(path, kind)| *kind == SyncKind::Device && path == endpoint),
            "no device flush under {endpoint:?}: {syncs:?}"
        );
    }
}

/// A table flushed before its oplog entries are purged must be as durable as
/// those entries. Under a full-flush oplog the trees sync their files with
/// barriers, which keep them in order, and a persist then flushes the device
/// caches under the endpoint once, after every file sync: without that last
/// step a power cut on macOS after a purge could lose acknowledged writes.
/// Under a plain-fsync oplog the trees sync plainly and nothing flushes the
/// device.
#[test]
fn partition_trees_sync_as_durably_as_the_oplog() {
    use crate::engine::config::SyncMethod;
    use lsm_tree::fs::{SyncKind, SyncMode};

    for (method, expected) in [
        (SyncMethod::Full, SyncMode::Barrier),
        (SyncMethod::OpenDatasync, SyncMode::Barrier),
        (SyncMethod::Fsync, SyncMode::Normal),
    ] {
        let dir = TempDir::new().expect("temp dir");
        let injector = Arc::new(lsm_tree::fs::FaultInjector::new());
        let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        config.fs = Some(Arc::new(lsm_tree::fs::FaultFs::with_injector(
            lsm_tree::fs::StdFs,
            Arc::clone(&injector),
        )));
        config.oplog_sync_method = method;
        let engine = StorageEngine::open(&config).expect("open");
        engine
            .put(Partition::Node, b"node:00:00000001", b"row")
            .expect("put");
        // Only what the persist below syncs counts.
        drop(injector.take_syncs());
        engine.persist().expect("flush");

        let modes = injector.sync_modes_for("node");
        assert!(!modes.is_empty(), "{method:?}: the flush synced nothing");
        assert!(
            modes.iter().all(|m| *m == expected),
            "{method:?}: tree files synced at {modes:?}, expected {expected:?}"
        );
        // A compaction the flush starts may sync its own manifest edit after
        // the persist returns; what the persist promises is the flush's table
        // and manifest edit, synced before the device flush.
        let syncs = injector.take_syncs();
        let devices: Vec<usize> = syncs
            .iter()
            .enumerate()
            .filter(|(_, (path, kind))| *kind == SyncKind::Device && path == dir.path())
            .map(|(at, _)| at)
            .collect();
        if expected == SyncMode::Barrier {
            assert!(
                !devices.is_empty(),
                "{method:?}: no device flush of the endpoint: {syncs:?}"
            );
            let device = devices[0];
            // Separators normalized: Windows paths name `node\tables\`.
            let synced_before = |part: &str| {
                syncs[..device]
                    .iter()
                    .any(|(path, _)| path.to_string_lossy().replace('\\', "/").contains(part))
            };
            assert!(
                synced_before("node/tables/") && synced_before("node/edits-"),
                "{method:?}: the flushed table and its manifest edit come after the device flush: {syncs:?}"
            );
        } else {
            assert!(
                devices.is_empty(),
                "{method:?}: a device flush the method did not ask for: {syncs:?}"
            );
        }
    }
}

/// A durable store in `dir`.
fn test_config(dir: &std::path::Path) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

/// Apply Raft entry `index` as the apply path does: its commits, then the
/// closure records it plans, with its coverage, then the plan installed.
fn apply_closure_entry(engine: &StorageEngine, index: u64, commits: &[u64], below: u64) {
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

/// A log position closed long ago keeps a ceiling of its own commits however
/// many entries applied after it: never the highest commit applied since,
/// which would make a read at that position wait on later writers.
#[test]
fn an_old_closed_position_keeps_its_own_ceiling() {
    let engine = test_engine_memfs();
    apply_closure_entry(&engine, 1, &[10], 0);
    apply_closure_entry(&engine, 2, &[], 11);
    for index in 3..=2_000 {
        apply_closure_entry(&engine, index, &[10_000 + index], 0);
    }
    assert_eq!(engine.commit_ceiling_through(1).expect("ceiling"), 10);
}

/// Breakpoints piled up past the cache while the bound stalls, then a bound
/// closing an early prefix: every position answers its own ceiling, the
/// closed ones too, before and after a restart, which reads the head and
/// the newest breakpoints and seeks the rest. Before, the oldest open
/// positions merged, and a closed position 1 needed commit 20 still open.
#[test]
fn every_position_keeps_its_ceiling_past_the_cache_and_a_restart() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let positions =
        u64::try_from(crate::engine::closure_ledger::CACHED_BREAKPOINTS * 3).expect("small") + 1;
    {
        let engine = StorageEngine::open(&test_config(dir.path())).expect("open");
        for index in 1..=positions {
            apply_closure_entry(&engine, index, &[index * 10], 0);
        }
        apply_closure_entry(&engine, positions + 1, &[], 11);
        assert_eq!(engine.commit_ceiling_through(1).expect("ceiling"), 10);
        for index in 1..=positions {
            assert_eq!(
                engine.commit_ceiling_through(index).expect("ceiling"),
                index * 10,
                "position {index}"
            );
        }
        engine.persist().expect("persist");
    }
    let engine = StorageEngine::open(&test_config(dir.path())).expect("reopen");
    engine.reload_closure_frontier().expect("reload");
    for index in 1..=positions {
        assert_eq!(
            engine.commit_ceiling_through(index).expect("ceiling"),
            index * 10,
            "position {index} after a restart"
        );
    }
}

/// The breakpoint records the store holds, counted in the Schema tree's
/// reserved namespace.
fn stored_breakpoints(engine: &StorageEngine) -> u64 {
    use lsm_tree::AbstractTree;
    engine
        .tree(Partition::Deployment)
        .expect("the deployment tree")
        .prefix(
            crate::engine::closure_ledger::BREAKPOINT_PREFIX,
            lsm_tree::SeqNo::MAX,
            None,
        )
        .count() as u64
}

/// How many breakpoint records the ledger counts as held.
fn ledger_held(engine: &StorageEngine) -> u64 {
    engine
        .closure_held
        .load(std::sync::atomic::Ordering::Acquire)
}

/// A clock-backed store in `dir` under a hard limit of `limit` bytes.
fn clocked_capped(
    dir: &std::path::Path,
    limit: u64,
    reserve: Option<u64>,
) -> (
    StorageEngine,
    Arc<coordinode_core::txn::timestamp::TimestampOracle>,
) {
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let mut endpoint =
        EndpointConfig::new("default", dir, Media::Hdd, Durability::Durable, Tier::Warm)
            .with_hard_limit_bytes(limit);
    if let Some(reserve) = reserve {
        endpoint = endpoint.with_recovery_reserve_bytes(reserve);
    }
    let engine = StorageEngine::open_with_oracle(
        &StorageConfig::with_endpoints(vec![endpoint]),
        Arc::clone(&oracle),
    )
    .expect("open");
    (engine, oracle)
}

/// Commit one client write as entry `index` the way a consensus member
/// does: admitted first (its breakpoint and that breakpoint's removal
/// included), applied, its closure records written.
///
/// The admission goes into `log`, which stands for the member's log: there
/// the entry keeps its room until the trees cover it. This store has no log
/// of its own, so an admission given back at apply would leave the applied
/// data charged nowhere until its memtable flushed, and flushes running
/// behind on a loaded host would let the memtables grow past the limit.
fn admitted_write(
    engine: &StorageEngine,
    oracle: &coordinode_core::txn::timestamp::TimestampOracle,
    index: u64,
    value_len: usize,
    log: &mut Vec<crate::engine::footprint::Admitted>,
) -> bool {
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    // Incompressible, so the tables take what the values hold: a store
    // fills at its limit by the data written, not by what compresses away.
    let mut state = index.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let value = (0..value_len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect();
    let write = crate::engine::scope::store_unit([Mutation::Put {
        partition: PartitionId::Node,
        key: format!("node:1:w{index}").into_bytes(),
        value,
    }]);
    let Ok(admitted) = engine.admit_write(&write) else {
        return false;
    };
    let ts = oracle.next().as_raw();
    engine
        .apply_raft_proposal(&write, ts, index, 0, |_| false)
        .expect("apply");
    if let Some((records, at)) = engine
        .closure_record(0, index, false)
        .expect("plan the closure records")
    {
        engine
            .apply_raft_proposal(&records, at, index, 1, |_| false)
            .expect("write the closure records");
    }
    engine.raise_closure_frontier(0, index).expect("install");
    log.push(admitted);
    true
}

/// At a small hard limit the node memtable is flushed once it holds half the
/// recovery reserve, long before the configured write buffer, so its table
/// lands while the reserve still has room for it. Before, it flushed only at
/// the configured size, which a small limit never reaches.
#[test]
fn a_small_limit_flushes_memtables_at_half_its_reserve() {
    use lsm_tree::AbstractTree;
    const LIMIT: u64 = crate::engine::config::MIN_HARD_LIMIT_BYTES;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let (engine, oracle) = clocked_capped(dir.path(), LIMIT, None);
    let threshold = crate::engine::config::default_recovery_reserve(LIMIT) / 2;
    let node = engine.tree(Partition::Node).expect("node tree");
    let mut index = 0;
    let mut log = Vec::new();
    while index * (16 << 10) < 3 * threshold {
        index += 1;
        assert!(admitted_write(&engine, &oracle, index, 16 << 10, &mut log));
    }
    drop(log);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while node.table_count() == 0 || node.sealed_memtable_count() > 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "no flush at the reserve's threshold"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        node.active_memtable().size() <= threshold + (32 << 10),
        "the active memtable stays near the threshold: {}",
        node.active_memtable().size()
    );
}

/// A flush that does not fit fails, keeping its sealed memtable and the
/// limit; once room comes back on the endpoint it runs again by itself, with
/// no write to start it.
#[test]
fn a_flush_short_of_room_runs_again_once_room_comes_back() {
    use lsm_tree::AbstractTree;
    const LIMIT: u64 = 64 << 20;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let (engine, oracle) = clocked_capped(dir.path(), LIMIT, None);
    let mut log = Vec::new();
    for index in 1..=8 {
        assert!(admitted_write(&engine, &oracle, index, 16 << 10, &mut log));
    }
    drop(log);
    let footprints = engine.footprints().clone();
    let footprint = Arc::clone(footprints.get("default").expect("a limit"));
    let scratch = dir.path().join("scratch");
    let output = fill_with_scratch(&footprints, &footprint, &scratch);
    let (failed, failures) = std::sync::mpsc::channel();
    footprints.on_flush_failed(move || {
        // A failure after the test stopped listening tells nobody.
        if failed.send(()).is_err() {}
    });

    let node = engine.tree(Partition::Node).expect("node tree");
    node.rotate_memtable();
    footprints.squeeze();
    failures
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("the flush failed");
    await_stalled(&footprints);
    assert_eq!(node.sealed_memtable_count(), 1, "the failed flush kept it");
    assert_eq!(footprint.limit(), LIMIT, "the limit stays");

    footprints.removed(&scratch);
    drop(output);
    await_flushed(node, "the flush never ran again once room came back");
}

/// The bytes the file system allocated to every file under `dir`, read from
/// the disk and not from the store's account. An entry gone since it was
/// listed takes nothing; any other error fails the test.
pub(super) fn allocated_under(dir: &std::path::Path) -> u64 {
    fn unless_gone<T>(found: std::io::Result<T>) -> std::io::Result<Option<T>> {
        match found {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            found => found.map(Some),
        }
    }
    let mut total = 0;
    let mut listings = vec![std::fs::read_dir(dir).expect("list the store")];
    while let Some(listing) = listings.pop() {
        for entry in listing {
            let Some(entry) = unless_gone(entry).expect("read an entry") else {
                continue;
            };
            let Some(meta) = unless_gone(entry.metadata()).expect("metadata of an entry") else {
                continue;
            };
            if meta.is_dir() {
                listings.extend(unless_gone(std::fs::read_dir(entry.path())).expect("list below"));
            } else {
                total += crate::engine::footprint::allocated_bytes(&meta);
            }
        }
    }
    total
}

/// With the store in `dir` closed, fill the directory `scratch` of it until
/// the files under `dir` leave exactly `free` bytes of `limit`, as the file
/// system allocated them.
pub(super) fn leave_free(dir: &std::path::Path, limit: u64, free: u64) -> std::path::PathBuf {
    const PIECE: u64 = 64 << 10;
    let scratch = dir.join("scratch");
    std::fs::create_dir(&scratch).expect("scratch");
    let target = limit - free;
    let mut held = allocated_under(dir);
    let mut piece = 0;
    while held < target {
        let bytes = usize::try_from((target - held).min(PIECE)).expect("a piece");
        std::fs::write(scratch.join(piece.to_string()), vec![1u8; bytes]).expect("fill");
        piece += 1;
        let now = allocated_under(dir);
        assert!(now > held, "a piece of {bytes} bytes took no space: {now}");
        held = now;
    }
    assert_eq!(held, target, "the store leaves {free} bytes free");
    scratch
}

/// A store with 256 KiB of the smallest limit free opens again, time after
/// time, inside the limit and with its data: each tree's open writes its
/// manifest anew before it removes the one it read, one tree after another.
#[test]
fn a_nearly_full_store_reopens_inside_its_limit() {
    const LIMIT: u64 = crate::engine::config::MIN_HARD_LIMIT_BYTES;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let (engine, oracle) = clocked_capped(dir.path(), LIMIT, None);
    let mut log = Vec::new();
    for index in 1..=8 {
        assert!(admitted_write(&engine, &oracle, index, 16 << 10, &mut log));
    }
    drop(log);
    engine.persist().expect("persist");
    drop(engine);
    leave_free(dir.path(), LIMIT, 256 << 10);

    for _ in 0..3 {
        let (engine, _oracle) = clocked_capped(dir.path(), LIMIT, None);
        let footprint = engine.footprints().get("default").expect("a limit");
        assert!(
            footprint.charged() <= LIMIT,
            "the open passed the limit: {} over {LIMIT}",
            footprint.charged()
        );
        let allocated = allocated_under(dir.path());
        assert!(allocated <= LIMIT, "{allocated} on disk over {LIMIT}");
        assert_eq!(footprint.pending_limit(), None, "the limit itself holds");
        for index in 1..=8 {
            let row = engine
                .get(Partition::Node, format!("node:1:w{index}").as_bytes())
                .expect("read");
            assert!(row.is_some(), "row {index} after the reopen");
        }
    }
}

/// Room freed in the moment between a flush's failure and its registration
/// as stalled still wakes it: the change is not lost to the registration
/// coming after it. Before, the release saw no stalled flush and woke
/// nobody, then the failure registered and waited for a change already past.
#[test]
fn room_freed_while_a_failed_flush_registers_still_wakes_it() {
    use lsm_tree::AbstractTree;
    const LIMIT: u64 = 64 << 20;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let (engine, oracle) = clocked_capped(dir.path(), LIMIT, None);
    let mut log = Vec::new();
    for index in 1..=8 {
        assert!(admitted_write(&engine, &oracle, index, 16 << 10, &mut log));
    }
    drop(log);
    // Every other tree flushed: the node tree's flush is the only one, so no
    // other flush finishing wakes the monitor.
    engine.persist().expect("persist");
    for index in 0..8u32 {
        engine
            .put(
                Partition::Node,
                format!("node:1:only{index}").as_bytes(),
                &vec![u8::try_from(index).expect("small"); 16 << 10],
            )
            .expect("put");
    }
    let footprints = engine.footprints().clone();
    let footprint = Arc::clone(footprints.get("default").expect("a limit"));
    let scratch = dir.path().join("scratch");
    let output = fill_with_scratch(&footprints, &footprint, &scratch);
    // The room comes back on another thread exactly between the failure and
    // its registration, and is waited for there.
    let release = std::sync::Mutex::new(Some((footprints.clone(), scratch, output)));
    let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = Arc::clone(&released);
    footprints.on_flush_failed(move || {
        if let Some((footprints, scratch, output)) = release.lock().expect("lock").take() {
            seen.store(true, std::sync::atomic::Ordering::SeqCst);
            std::thread::spawn(move || {
                footprints.removed(&scratch);
                drop(output);
            })
            .join()
            .expect("release");
        }
    });

    let node = engine.tree(Partition::Node).expect("node tree");
    node.rotate_memtable();
    footprints.squeeze();
    await_flushed(node, "room freed before the failure registered was lost");
    assert!(
        released.load(std::sync::atomic::Ordering::SeqCst),
        "the flush failed and the room came back inside its failure"
    );
}

/// Fail every `failed` operation on the node tree's files from the `k`-th on
/// under a background flush of a fresh store, and check that it kept its
/// memtable, ran again on a healthy disk and lost no row to a power cut
/// after the barrier. `false`, nothing checked, when the flush makes fewer
/// such operations and so ran.
fn flush_failed_from_survives_a_power_cut(failed: lsm_tree::fs::FaultOp, k: u64) -> bool {
    use lsm_tree::AbstractTree;
    use lsm_tree::fs::{CrashFs, Fault, FaultFs, FaultInjector, FaultOp, FaultRule, StdFs};
    const LIMIT: u64 = 64 << 20;
    const ROWS: u32 = 64;
    let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
    let key = |i: u32| format!("node:1:flushed{i:04}").into_bytes();
    let dir = TempDir::new().expect("temp dir");
    let crash = Arc::new(CrashFs::new(StdFs));
    let faults = Arc::new(FaultInjector::new());
    let mut config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )
        .with_hard_limit_bytes(LIMIT),
    ]);
    config.fs = Some(Arc::new(FaultFs::with_injector(
        CrashFs::clone(&crash),
        Arc::clone(&faults),
    )));
    let engine = StorageEngine::open(&config).expect("open");
    // Every other tree flushed: the node tree's flush is the only one.
    engine.persist().expect("persist");
    for i in 0..ROWS {
        engine
            .put(Partition::Node, &key(i), &[7; 512])
            .expect("put");
    }
    let footprints = engine.footprints().clone();
    let (tx, failed_flush) = std::sync::mpsc::channel();
    footprints.on_flush_failed(move || {
        // A failure after the test stopped listening tells nobody.
        if tx.send(()).is_err() {}
    });

    // Every matching operation on the node tree's files from the k-th on
    // fails: a one-shot rule could be taken by another thread.
    faults.arm(FaultRule::new(failed, refuse).on_path("node").skip(k));
    let node = engine.tree(Partition::Node).expect("node tree");
    node.rotate_memtable();
    footprints.squeeze();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let failed_once = loop {
        if failed_flush.try_recv().is_ok() {
            break true;
        }
        if node.sealed_memtable_count() == 0 {
            break false;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{failed:?} {k}: the flush neither failed nor ran"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    if !failed_once {
        // The operation to fail lies past the last one a flush makes.
        faults.clear();
        return false;
    }
    assert_eq!(
        node.sealed_memtable_count(),
        1,
        "{failed:?} {k}: the failed flush gave up its memtable"
    );

    // A healthy disk; the next pass of the monitor runs it again.
    faults.clear();
    footprints.squeeze();
    await_flushed(node, "the failed flush never ran again on a healthy disk");
    engine
        .persist_partition(Partition::Node)
        .expect("the barrier on a healthy disk");

    // Power cut: nothing written from here on is durable, and every file
    // falls back to its last sync.
    for op in [
        FaultOp::Open,
        FaultOp::Write,
        FaultOp::SyncAll,
        FaultOp::SyncData,
        FaultOp::Rename,
    ] {
        faults.arm(FaultRule::new(op, refuse));
    }
    drop(engine);
    faults.clear();
    crash.crash();

    let engine = StorageEngine::open(&config).expect("reopen whole");
    let rows = engine
        .prefix_scan(Partition::Node, b"node:1:flushed")
        .expect("scan")
        .count();
    assert_eq!(
        rows, ROWS as usize,
        "{failed:?} {k}: rows after the power cut, each once"
    );
    for i in 0..ROWS {
        assert!(
            engine
                .get(Partition::Node, &key(i))
                .expect("read")
                .is_some(),
            "{failed:?} {k}: row {i} lost"
        );
    }
    true
}

/// A background flush whose disk fails at any of its operations keeps its
/// sealed memtable; once the disk is healthy it runs again, and after the
/// store's durability barrier a power cut leaves a store that opens whole,
/// every row once. Swept over every operation a flush makes on the node
/// tree's files. The node tree's flush syncs nothing itself (its durability
/// is the barrier, `persist`), so a failed sync of an installation is the
/// barrier's and is swept by the persist test above.
#[test]
fn a_background_flush_failed_at_any_step_keeps_its_rows_across_a_power_cut() {
    use lsm_tree::fs::FaultOp;
    let reached: Vec<(FaultOp, usize)> = [
        FaultOp::SyncAll,
        FaultOp::SyncData,
        FaultOp::Write,
        FaultOp::Flush,
        FaultOp::Open,
        FaultOp::Rename,
    ]
    .into_iter()
    .map(|failed| {
        let failures = (0..)
            .take_while(|&k| flush_failed_from_survives_a_power_cut(failed, k))
            .count();
        (failed, failures)
    })
    .collect();
    // A flush opens and writes its table's files and its installation's.
    let count = |op: FaultOp| {
        reached
            .iter()
            .find(|(o, _)| *o == op)
            .map_or(0, |(_, n)| *n)
    };
    for op in [FaultOp::Open, FaultOp::Write] {
        assert!(
            count(op) > 0,
            "no {op:?} of a flush was failed: {reached:?}"
        );
    }
}

/// A checkpoint refused for room leaves no partial checkpoint behind: its
/// links would keep tables a compaction replaced, and its journal copy would
/// keep its bytes, charged to a store that is already short of room.
#[test]
fn a_checkpoint_refused_for_room_leaves_nothing_behind() {
    const LIMIT: u64 = 64 << 20;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let (engine, oracle) = clocked_capped(dir.path(), LIMIT, None);
    let mut log = Vec::new();
    for index in 1..=8 {
        assert!(admitted_write(&engine, &oracle, index, 16 << 10, &mut log));
    }
    engine.persist().expect("persist");
    drop(log);
    engine
        .put(Partition::Node, b"node:1:unflushed", &vec![7u8; 64 << 10])
        .expect("put");
    let footprints = engine.footprints().clone();
    let footprint = Arc::clone(footprints.get("default").expect("a limit"));
    let scratch = dir.path().join("scratch");
    let output = fill_with_scratch(&footprints, &footprint, &scratch);
    let charged = footprint.charged();

    let target = dir.path().join("checkpoints").join("ckpt");
    let refused = engine.create_checkpoint(&target);
    assert!(
        refused.as_ref().is_err_and(StorageError::is_out_of_room),
        "the checkpoint is refused for room, retryably: {refused:?}"
    );
    assert!(!target.exists(), "the refused checkpoint left {target:?}");
    assert!(
        footprint.charged() <= charged,
        "the refused checkpoint holds {} bytes",
        footprint.charged() - charged
    );

    // With the room back, the same checkpoint is taken.
    footprints.removed(&scratch);
    drop(output);
    engine
        .create_checkpoint(&target)
        .expect("checkpoint with room");
}

/// A backup into a directory outside the store's endpoints is taken at the
/// limit, with no room left on the endpoint at all, and holds what the
/// memtables held: a put, merge operands and a range tombstone. The trees are
/// captured as they stand rather than flushed first, so the endpoint grows by
/// nothing. Before, each tree was flushed before it was linked, and the flush
/// was refused for room.
#[test]
fn a_backup_elsewhere_at_the_limit_takes_no_room_and_keeps_the_memtables() {
    const LIMIT: u64 = 64 << 20;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let backups = tempfile::TempDir::new().expect("tempdir");
    let (engine, oracle) = clocked_capped(dir.path(), LIMIT, None);
    let mut log = Vec::new();
    for index in 1..=8 {
        assert!(admitted_write(&engine, &oracle, index, 16 << 10, &mut log));
    }
    engine.persist().expect("persist");
    drop(log);
    // Left in the memtables.
    engine
        .put(Partition::Node, b"node:1:unflushed", &[7u8; 4096])
        .expect("put");
    engine
        .put(Partition::Node, b"node:1:gone-a", b"a")
        .expect("put");
    engine
        .put(Partition::Node, b"node:1:gone-b", b"b")
        .expect("put");
    engine
        .remove_range(Partition::Node, b"node:1:gone-", b"node:1:gone.")
        .expect("remove range");
    let adj = b"adj:KNOWS:out:1";
    for uid in [3, 5] {
        engine
            .merge(Partition::Adj, adj, &crate::engine::merge::encode_add(uid))
            .expect("merge");
    }
    let adjacency = engine.get(Partition::Adj, adj).expect("read").expect("set");

    let footprints = engine.footprints().clone();
    let footprint = Arc::clone(footprints.get("default").expect("a limit"));
    let scratch = dir.path().join("scratch");
    let output = fill_with_scratch(&footprints, &footprint, &scratch);
    let charged = footprint.charged();

    let target = backups.path().join("backup");
    engine
        .create_checkpoint(&target)
        .expect("a backup elsewhere needs no room on the endpoint");
    // Background syncs may give back room charged ahead of a writer meanwhile;
    // the backup itself adds nothing.
    assert!(
        footprint.charged() <= charged,
        "the endpoint grew: {} charged after the backup, {charged} before",
        footprint.charged()
    );
    footprints.removed(&scratch);
    drop(output);
    drop(engine);

    let copy = StorageEngine::open_checkpoint(&target).expect("the backup opens");
    assert_eq!(
        copy.get(Partition::Node, b"node:1:unflushed")
            .expect("read")
            .as_deref(),
        Some(&[7u8; 4096][..]),
        "the unflushed put"
    );
    for gone in [&b"node:1:gone-a"[..], b"node:1:gone-b"] {
        assert_eq!(
            copy.get(Partition::Node, gone).expect("read"),
            None,
            "the range tombstone"
        );
    }
    assert_eq!(
        copy.get(Partition::Adj, adj).expect("read"),
        Some(adjacency),
        "the merge operands"
    );
    for index in 1..=8u64 {
        assert!(
            copy.get(Partition::Node, format!("node:1:w{index}").as_bytes())
                .expect("read")
                .is_some(),
            "the flushed write {index}"
        );
    }
}

/// A checkpoint of a store with neither a journal nor a Raft log holds a
/// commit in every tree it wrote or in none: a commit writing the Node and
/// the Adj trees lands after the Node tree is captured and before the Adj
/// tree is, and the copy holds neither of its writes. With nothing to replay
/// from, a checkpoint holding the Adj half only would open as a state no
/// commit left.
#[test]
fn a_checkpoint_holds_a_commit_across_trees_whole_or_not_at_all() {
    use crate::engine::transaction::{CommitContext, Transaction};
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_core::txn::write_concern::WriteConcern;
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = TempDir::new().expect("tempdir");
    let backups = TempDir::new().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(&test_config(dir.path()), Arc::clone(&oracle))
            .expect("open"),
    );
    assert!(!engine.has_journal(), "a store with no journal to replay");
    assert!(engine.raft_fence().is_none(), "and no Raft log");

    let (pinned, node_pinned) = mpsc::channel();
    let (written, both_written) = mpsc::channel::<()>();
    // Told once both writes are in their trees, not once the commit is
    // answered: its sync waits for the pins to be done.
    engine.pause_applies_after_write(Arc::new(move || {
        written.send(()).expect("tell the checkpoint");
    }));
    *engine.on_tree_pinned.lock() = Some(Box::new(move |part| {
        // A test that stopped listening has nothing more to say.
        if part != Partition::Node || pinned.send(()).is_err() {
            return;
        }
        // Waits for the writes, or goes on without them once they are plainly
        // not coming: a hang here would be the test's, not the store's; the
        // writer's own expectations then fail.
        let landed = both_written.recv_timeout(Duration::from_secs(10));
        assert!(landed.is_ok(), "the writes never came: {landed:?}");
    }));

    let writer = {
        let (engine, oracle) = (Arc::clone(&engine), Arc::clone(&oracle));
        std::thread::spawn(move || {
            node_pinned
                .recv_timeout(Duration::from_secs(10))
                .expect("the Node tree was pinned");
            let snap = engine.snapshot();
            let mut txn = Transaction::new(
                &engine,
                Some(&oracle),
                Timestamp::from_raw(snap),
                Some(snap),
            );
            txn.put(Partition::Node, b"node:1:both", b"node half")
                .expect("put");
            txn.put(Partition::Adj, b"adj:R:out:both", b"adj half")
                .expect("put");
            let wc = WriteConcern::default();
            txn.commit(&CommitContext {
                write_concern: &wc,
                pipeline: None,
                id_gen: None,
            })
            .expect("commit across two trees");
        })
    };

    let target = backups.path().join("ckpt");
    engine.create_checkpoint(&target).expect("checkpoint");
    writer.join().expect("writer");
    *engine.on_tree_pinned.lock() = None;
    let both = |store: &StorageEngine| {
        (
            store.get(Partition::Node, b"node:1:both").expect("read"),
            store.get(Partition::Adj, b"adj:R:out:both").expect("read"),
        )
    };
    let (node, adj) = both(&engine);
    assert_eq!(node.as_deref(), Some(&b"node half"[..]), "the live store");
    assert_eq!(adj.as_deref(), Some(&b"adj half"[..]), "the live store");
    drop(engine);

    // The commit started after the checkpoint drew its cut.
    let copy = StorageEngine::open_checkpoint(&target).expect("the checkpoint opens");
    assert_eq!(
        both(&copy),
        (None, None),
        "the checkpoint holds a later commit"
    );
}

/// A checkpoint of a store with neither a journal nor a Raft log holds an
/// operation that creates a `STORAGE COLUMNAR` table and writes its rows
/// whole or not at all: started while the operation is between its first
/// and last row, the checkpoint waits for it and holds the table with every
/// row. Before, it took the table with the first row only.
#[cfg(feature = "columnar")]
#[test]
fn a_checkpoint_holds_a_table_operation_whole() {
    use coordinode_core::txn::timestamp::TimestampOracle;
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = TempDir::new().expect("tempdir");
    let backups = TempDir::new().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(&test_config(dir.path()), Arc::clone(&oracle))
            .expect("open"),
    );
    assert!(!engine.has_journal(), "a store with no journal to replay");

    let (first_landed, first_row) = mpsc::channel();
    let (go_on, may_go_on) = mpsc::channel::<()>();
    let writer = {
        let (engine, oracle) = (Arc::clone(&engine), Arc::clone(&oracle));
        std::thread::spawn(move || {
            let held = engine.hold_tree_set();
            engine.open_columnar_table("late").expect("create");
            let row = |i: u8| {
                engine
                    .columnar_insert_held(
                        &held,
                        "late",
                        vec![b'r', i],
                        vec![i],
                        oracle.next().as_raw(),
                    )
                    .expect("insert");
            };
            row(1);
            first_landed.send(()).expect("tell");
            // The checkpoint starts meanwhile; the operation goes on after
            // a pause it would fall into.
            let _released = may_go_on.recv_timeout(Duration::from_millis(300)).is_ok();
            row(2);
            drop(held);
        })
    };
    first_row
        .recv_timeout(Duration::from_secs(10))
        .expect("the first row landed");
    let checkpoint = {
        let engine = Arc::clone(&engine);
        let target = backups.path().join("ckpt");
        std::thread::spawn(move || engine.create_checkpoint(&target).map(|_| target))
    };
    // The checkpoint is under way while the operation is paused.
    std::thread::sleep(Duration::from_millis(100));
    let _told = go_on.send(()).is_ok();
    writer.join().expect("writer");
    let target = checkpoint.join().expect("checkpoint").expect("taken");
    drop(engine);

    let copy = StorageEngine::open_checkpoint(&target).expect("the checkpoint opens");
    let rows = copy.columnar_scan("late", u64::MAX).expect("scan");
    let keys: Vec<&[u8]> = rows.iter().map(|(key, _)| key.as_slice()).collect();
    assert!(
        keys.is_empty() || keys == [&b"r\x01"[..], b"r\x02"],
        "the operation is in the checkpoint whole or not at all: {keys:?}"
    );
}

/// A checkpoint of a store whose journal entries sit in the journal
/// writer's buffer (written in memory, not yet handed to the operating
/// system, one of them perhaps in part) copies the journal up to its last
/// whole entry: every active segment of the copy ends at a whole entry, and
/// the copy opens with every write. Before, the copy ended where the file
/// did, which a buffer flushed in the middle of an entry leaves inside it.
#[test]
fn a_checkpoint_journal_copy_ends_at_a_whole_entry() {
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_core::txn::write_concern::Journal;

    const WRITES: u64 = 2_000;
    let dir = TempDir::new().expect("tempdir");
    let backups = TempDir::new().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::new());
    let engine =
        StorageEngine::open_embedded(&test_config(dir.path()), Arc::clone(&oracle)).expect("open");
    assert!(engine.has_journal());
    for i in 0..WRITES {
        let write = crate::engine::scope::store_unit([Mutation::Put {
            partition: PartitionId::Node,
            key: format!("node:1:m{i:06}").into_bytes(),
            // Entries of uneven length, so the buffer's flushes fall inside
            // them.
            value: vec![b'v'; 37 + (i as usize % 61)],
        }]);
        engine
            .commit_logged(&write, oracle.next().as_raw(), Journal::Memory)
            .expect("commit");
    }

    let target = backups.path().join("b");
    engine.create_checkpoint(&target).expect("checkpoint");
    drop(engine);

    let mut segments = 0;
    let mut pending = vec![target.join("oplog")];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir)
            .expect("read the journal copy")
            .flatten()
        {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            if crate::oplog::segment::is_sealed(&path).unwrap_or(true) {
                continue;
            }
            let data = std::fs::read(&path).expect("read a segment copy");
            let header = usize::try_from(crate::oplog::segment::HEADER_SIZE).expect("small");
            let ends = crate::oplog::segment::frame_ends(&data[header..]);
            let last = ends.last().copied().unwrap_or(0) + crate::oplog::segment::HEADER_SIZE;
            assert_eq!(last, data.len() as u64, "{path:?} ends inside an entry");
            segments += 1;
        }
    }
    assert!(segments > 0, "the copy holds the active segment");

    let copy = StorageEngine::open_checkpoint(&target).expect("the copy opens");
    for i in 0..WRITES {
        assert!(
            copy.get(Partition::Node, format!("node:1:m{i:06}").as_bytes())
                .expect("read")
                .is_some(),
            "write {i}"
        );
    }
}

/// A checkpoint step refused for room on one endpoint is reported as that
/// refusal with the step added, never as the endpoint with the least room
/// left: there, `hot` is nearly full and the growth was refused on `cold`.
#[test]
fn a_checkpoint_refusal_names_where_the_growth_was_refused() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let endpoint = |id: &str| {
        EndpointConfig::new(
            id,
            dir.path().join(id),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )
        .with_hard_limit_bytes(64 << 20)
    };
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(
        &StorageConfig::with_endpoints(vec![endpoint("hot"), endpoint("cold")]),
        oracle,
    )
    .expect("open");
    let footprints = engine.footprints().clone();
    let hot = Arc::clone(footprints.get("hot").expect("hot"));
    let scratch = dir.path().join("hot").join("scratch");
    let _held = fill_with_scratch(&footprints, &hot, &scratch);
    let cold = footprints.get("cold").expect("cold");
    assert!(hot.room() < cold.room(), "hot has the least room");

    let refused = StorageError::Engine(lsm_tree::Error::Io(lsm_tree::io::Error::new(
        lsm_tree::io::ErrorKind::StorageFull,
        "endpoint \"cold\" footprint limit reached",
    )));
    let reported =
        Deployment::checkpoint_failure(refused, || "flush before checkpoint node".into());
    assert!(reported.is_out_of_room(), "retryable: {reported:?}");
    assert!(
        !matches!(reported, StorageError::CapacityExhausted { .. }),
        "no endpoint inferred: {reported:?}"
    );
    let text = reported.to_string();
    assert!(text.contains("cold"), "where it was refused: {text}");
    assert!(
        !text.contains("hot"),
        "not the endpoint with least room: {text}"
    );
    assert!(
        text.contains("flush before checkpoint node"),
        "the step: {text}"
    );
}

/// A failed checkpoint whose removal stops partway gives back only what is
/// gone: a file still on disk stays charged, so the next write cannot take
/// its room; once the removal finishes, its charge comes back too.
#[cfg(unix)]
#[test]
fn a_checkpoint_removed_partway_keeps_charging_what_is_left() {
    use std::os::unix::fs::PermissionsExt;
    const LIMIT: u64 = 64 << 20;
    const FILE: u64 = 64 << 10;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let (engine, _oracle) = clocked_capped(dir.path(), LIMIT, None);
    let footprints = engine.footprints().clone();
    let footprint = Arc::clone(footprints.get("default").expect("a limit"));

    let target = dir.path().join("checkpoints").join("ckpt");
    let locked = target.join("locked");
    std::fs::create_dir_all(&locked).expect("dirs");
    let charge = |path: &std::path::Path| {
        std::fs::write(path, vec![1u8; usize::try_from(FILE).expect("small")]).expect("write");
        let file = footprints.file(path).expect("a charge");
        file.grow_to(FILE).expect("room");
        file
    };
    let loose = charge(&target.join("loose"));
    let kept = charge(&locked.join("kept"));
    drop((loose, kept));
    let before = footprint.charged();

    // The file under `locked` cannot be unlinked: the removal stops there.
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o500)).expect("lock");
    engine.discard_checkpoint(&target);
    assert!(locked.join("kept").exists(), "the removal stopped partway");
    // Whether the loose file went first depends on the walk's order.
    let gone = if target.join("loose").exists() {
        0
    } else {
        FILE
    };
    assert_eq!(
        footprint.charged(),
        before - gone,
        "only a file that is gone was given back"
    );

    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o700)).expect("unlock");
    engine.discard_checkpoint(&target);
    assert!(!target.exists(), "the removal finished");
    assert_eq!(
        footprint.charged(),
        before - 2 * FILE,
        "and gave everything back"
    );
}

/// A compaction the limit stops partway gives back everything it took: its
/// unfinished outputs are removed and the room charged ahead of their writers
/// with them, so the endpoint holds what it held before the compaction began.
/// Room for the inputs' bytes is left, enough for the compaction to start, too
/// little for its outputs together with the allocation charged ahead of them.
#[test]
fn a_compaction_stopped_by_the_limit_holds_nothing_after() {
    use lsm_tree::AbstractTree;
    const LIMIT: u64 = 64 << 20;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let endpoint = EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )
    .with_hard_limit_bytes(LIMIT);
    let mut config = StorageConfig::with_endpoints(vec![endpoint]);
    // Only the compaction this test runs.
    config.compaction_workers = 0;
    let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open");
    let node = engine.tree(Partition::Node).expect("node tree");
    let mut index = 0;
    for _ in 0..4 {
        let mut log = Vec::new();
        for _ in 0..32 {
            index += 1;
            assert!(admitted_write(&engine, &oracle, index, 16 << 10, &mut log));
        }
        engine.persist().expect("flush a table");
        drop(log);
    }
    assert!(node.table_count() >= 4, "four tables to compact");
    let inputs = node.disk_space();

    let footprints = engine.footprints().clone();
    let footprint = Arc::clone(footprints.get("default").expect("a limit"));
    let scratch = dir.path().join("scratch");
    let output = footprints.file(&scratch).expect("a charge");
    let leave = inputs + inputs / 4;
    output
        .grow_to(footprint.limit() - footprint.charged() - leave)
        .expect("the scratch file takes all but the room left");
    let before = footprint.charged();

    let compacted = engine.major_compact(Partition::Node);
    // Refused as a file grew, not by the room check before the run: the
    // outputs were being written.
    let refusal = compacted.expect_err("the compaction was stopped by the limit");
    assert!(
        refusal.to_string().contains("more asked"),
        "refused while its outputs grew: {refusal}"
    );
    assert_eq!(
        footprint.charged(),
        before,
        "the stopped compaction holds no room after it returns"
    );
    footprints.removed(&scratch);
    drop(output);
}

/// Take everything the endpoint may still hold with a file at `scratch`.
fn fill_with_scratch(
    footprints: &crate::engine::footprint::Footprints,
    footprint: &crate::engine::footprint::Footprint,
    scratch: &std::path::Path,
) -> Arc<crate::engine::footprint::FileCharge> {
    let output = footprints.file(scratch).expect("a charge");
    let grown = (0..100).any(|_| {
        let room = footprint.enforced_limit() - footprint.charged();
        output.grow_to(output.bytes() + room - room % 4096).is_ok()
    });
    assert!(grown, "the scratch file takes the room");
    output
}

/// Wait until a failed flush is registered as stalled.
fn await_stalled(footprints: &crate::engine::footprint::Footprints) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !footprints.flush_stalled() {
        assert!(std::time::Instant::now() < deadline, "never registered");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Wait until `tree` holds no sealed memtable and a table.
fn await_flushed(tree: &impl lsm_tree::AbstractTree, what: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while tree.sealed_memtable_count() > 0 {
        assert!(std::time::Instant::now() < deadline, "{what}");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(tree.table_count() > 0, "the memtable became a table");
}

/// Write until a client write of one byte is refused, which is what a store
/// at its limit does to client writes. A refusal is by size, so a big write
/// refused leaves room for a small one: fill with big writes, then small
/// ones. The refusal that ends it is the evidence; a later write is not
/// asked, since an admission that finds no room first reclaims the journal
/// the trees cover, and a flush landing meanwhile may give it room. The
/// fill's log keeps its entries' room until the fill ends, so what the
/// memtables hold unflushed then stays within the limit.
fn fill_to_the_limit(
    engine: &StorageEngine,
    oracle: &coordinode_core::txn::timestamp::TimestampOracle,
    index: &mut u64,
) {
    let mut log = Vec::new();
    while admitted_write(engine, oracle, *index + 1, 16 << 10, &mut log) {
        *index += 1;
    }
    let mut small = 0;
    while admitted_write(engine, oracle, *index + 1, 1, &mut log) {
        *index += 1;
        small += 1;
        assert!(small < 100_000, "the store never refused a client write");
    }
}

/// What the default endpoint charges, how much of it its named files hold,
/// and each name's charge beside the file's length.
fn charges_against_files(engine: &StorageEngine) -> String {
    let footprint = engine.footprints().get("default").expect("a limit");
    let charges = footprint.charges();
    let named: u64 = charges.iter().map(|(_, bytes)| bytes).sum();
    let files: Vec<_> = charges
        .iter()
        .map(|(path, bytes)| {
            let len = std::fs::metadata(path).map(|meta| meta.len()).ok();
            (path.clone(), *bytes, len)
        })
        .collect();
    format!(
        "charged {} of which named {named}, the rest held by removed files still open; \
         (path, charged, length): {files:?}",
        footprint.charged()
    )
}

/// Persist `engine` as an operator of a full store does: a barrier short of
/// room is refused as the limit, losing nothing it was to write; the limit
/// is then raised, the barrier lands, and the limit goes back. The flushes
/// and compactions the full store held back resume once the limit is raised
/// and take room first; a compaction gives its inputs back when it ends, so
/// a barrier refused meanwhile is asked again, as an operator would.
fn persist_making_room(engine: &StorageEngine, limit: u64) {
    if let Err(short) = engine.persist() {
        assert!(
            short.to_string().contains("limit"),
            "a barrier fails only for want of room: {short}"
        );
        engine
            .set_hard_limit("default", 4 * limit, None)
            .expect("raise the limit");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while let Err(short) = engine.persist() {
            assert!(
                short.to_string().contains("limit"),
                "a barrier fails only for want of room: {short}"
            );
            assert!(
                std::time::Instant::now() < deadline,
                "the barrier never found room under the raised limit: {short}; {}",
                charges_against_files(engine)
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        engine
            .set_hard_limit("default", limit, None)
            .expect("restore the limit");
    }
}

/// At the smallest limit, with client writes already refused, entries that
/// only close retire the ledger's breakpoints in bounded batches, the files
/// never passing what the endpoint may hold, and a restart reads every
/// breakpoint back. A barrier the full store has no room for may be refused
/// and lands once room is made: nothing it was to write is lost. The store's
/// own log is captured, so a failing run shows what its maintenance reported.
#[test_log::test]
fn closing_entries_clean_up_within_the_limit_client_writes_are_refused_at() {
    use crate::engine::closure_ledger::RETIRE_BATCH;

    // The smallest limit a store takes.
    const LIMIT: u64 = crate::engine::config::MIN_HARD_LIMIT_BYTES;
    let dir = tempfile::TempDir::new().expect("tempdir");
    let mut index = 0;
    let held = {
        let (engine, oracle) = clocked_capped(dir.path(), LIMIT, None);
        engine.set_retention_window(std::time::Duration::from_secs(3_600));
        // More breakpoints than the cache keeps, then writes until the store
        // refuses the next one.
        let mut log = Vec::new();
        for _ in 0..crate::engine::closure_ledger::CACHED_BREAKPOINTS + 44 {
            index += 1;
            assert!(admitted_write(&engine, &oracle, index, 1_024, &mut log));
        }
        while admitted_write(&engine, &oracle, index + 1, 16 << 10, &mut log) {
            index += 1;
        }
        drop(log);
        let held = ledger_held(&engine);
        persist_making_room(&engine, LIMIT);
        held
    };
    let (engine, oracle) = clocked_capped(dir.path(), LIMIT, None);
    assert_eq!(
        stored_breakpoints(&engine),
        held,
        "every breakpoint read back"
    );
    assert!(held > crate::engine::closure_ledger::CACHED_BREAKPOINTS as u64);
    let footprint = engine.footprints().get("default").expect("a limit");
    engine.set_retention_window(std::time::Duration::from_secs(3_600));
    engine.reload_closure_frontier().expect("reload");
    assert_eq!(ledger_held(&engine), held);
    // Client writes are refused at the limit: the fill ends on a refusal.
    fill_to_the_limit(&engine, &oracle, &mut index);
    assert!(
        footprint.charged() <= footprint.enforced_limit(),
        "the files passed what the endpoint may hold: {} over {}",
        footprint.charged(),
        footprint.enforced_limit()
    );

    engine.set_retention_window(std::time::Duration::ZERO);
    // The store holds a group's history and no bound of it: nothing of it is
    // collected before the first one, so the entry that brings the bound
    // retires nothing, and every entry after it does.
    let mut index = index + 1;
    let before = ledger_held(&engine);
    let first = oracle.next().as_raw() + 1;
    apply_closure_entry(&engine, index, &[], first);
    assert_eq!(engine.closure_frontier(), first, "the first bound is held");
    assert_eq!(ledger_held(&engine), before, "retired under no bound");
    assert_eq!(stored_breakpoints(&engine), before);
    assert!(
        footprint.charged() <= footprint.enforced_limit(),
        "the files passed what the endpoint may hold: {} over {}",
        footprint.charged(),
        footprint.enforced_limit()
    );
    index += 1;
    while ledger_held(&engine) > 0 {
        let before = ledger_held(&engine);
        apply_closure_entry(&engine, index, &[], oracle.next().as_raw() + 1);
        let retired = before - ledger_held(&engine);
        assert!(retired > 0, "entry {index} retired none of {before}");
        assert!(retired <= RETIRE_BATCH as u64, "{retired} retired at once");
        assert_eq!(stored_breakpoints(&engine), ledger_held(&engine));
        assert!(
            footprint.charged() <= footprint.enforced_limit(),
            "the files passed what the endpoint may hold: {} over {}",
            footprint.charged(),
            footprint.enforced_limit()
        );
        index += 1;
    }
    persist_making_room(&engine, LIMIT);
    assert_eq!(
        footprint.limit(),
        LIMIT,
        "the limit stayed where it was set"
    );
    drop(engine);
    let (engine, _) = clocked_capped(dir.path(), LIMIT, None);
    assert_eq!(
        stored_breakpoints(&engine),
        0,
        "the cleanup survived a restart"
    );
}

/// Cleanup interrupted at either side of its records landing leaves a store
/// whose restart serves every position as before and completes the cleanup:
/// a plan whose records never landed retires nothing on reopen; records that
/// landed before the plan was installed are the state reopen reads; an entry
/// applied again over records the store already holds retires nothing, even
/// with the served snapshot moved on, so the ledger never counts records the
/// store still holds as removed.
#[test]
fn interrupted_cleanup_reopens_exact_and_completes() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let positions =
        u64::try_from(crate::engine::closure_ledger::CACHED_BREAKPOINTS).expect("small") + 44;
    let (first, closing) = {
        let engine = StorageEngine::open(&test_config(dir.path())).expect("open");
        let first = engine.snapshot();
        let pinned = engine
            .pin_readable_snapshot_at(first)
            .expect("the current snapshot is served");
        for index in 1..=positions {
            apply_closure_entry(&engine, index, &[first + index], 0);
        }
        // Everything below the served snapshot may go now.
        drop(pinned);
        for _ in 0..positions + 10 {
            engine
                .put(Partition::Node, b"node:1:later", b"v")
                .expect("write");
        }
        let closing = positions + 1;
        // Stopped before landing: a plan that removes breakpoints is made,
        // and its records are never written.
        let (records, _) = engine
            .closure_record(first + positions + 1, closing, false)
            .expect("plan")
            .expect("a cleanup batch");
        assert!(
            records
                .iter()
                .any(|m| matches!(m, coordinode_core::txn::proposal::Mutation::Delete { .. })),
            "the interrupted plan removes breakpoints"
        );
        engine.persist().expect("persist");
        (first, closing)
    };
    let check_exact = |engine: &StorageEngine, from: u64| {
        for index in from..=positions {
            assert_eq!(
                engine.commit_ceiling_through(index).expect("ceiling"),
                first + index,
                "position {index}"
            );
        }
    };
    {
        let engine = StorageEngine::open(&test_config(dir.path())).expect("reopen");
        engine.reload_closure_frontier().expect("reload");
        assert_eq!(ledger_held(&engine), positions, "nothing was retired");
        assert_eq!(stored_breakpoints(&engine), positions);
        check_exact(&engine, 1);
        // Stopped after landing, before the plan is installed.
        let (records, at) = engine
            .closure_record(first + positions + 1, closing, false)
            .expect("plan")
            .expect("a cleanup batch");
        engine
            .apply_raft_proposal(&records, at, closing, 0, |_| false)
            .expect("records land");
        engine.persist().expect("persist");
    }
    let engine = StorageEngine::open(&test_config(dir.path())).expect("reopen");
    engine.reload_closure_frontier().expect("reload");
    let after_batch = ledger_held(&engine);
    assert!(
        after_batch < positions,
        "the landed batch is the state read back"
    );
    assert_eq!(stored_breakpoints(&engine), after_batch);
    // The same entry applied again over records the deployment tree holds.
    if let Some((records, at)) = engine
        .closure_record(first + positions + 1, closing, true)
        .expect("plan")
    {
        engine
            .apply_raft_proposal(&records, at, closing, 0, |tree| {
                tree.partition() == Some(Partition::Deployment)
            })
            .expect("skipped");
    }
    engine
        .raise_closure_frontier(first + positions + 1, closing)
        .expect("install");
    assert_eq!(
        ledger_held(&engine),
        after_batch,
        "a replay retires nothing"
    );
    assert_eq!(stored_breakpoints(&engine), ledger_held(&engine));
    // The positions not retired keep their exact ceilings.
    check_exact(&engine, positions - after_batch + 1);
    let mut index = closing + 1;
    while ledger_held(&engine) > 0 {
        apply_closure_entry(&engine, index, &[], first + positions + 1);
        assert_eq!(stored_breakpoints(&engine), ledger_held(&engine));
        index += 1;
    }
    let one = engine.commit_ceiling_through(1).expect("ceiling");
    assert!(
        one > first,
        "position 1 never reads below its commit: {one}"
    );
}

/// Closing positions 1 and 2 (commits 10 and 20) keeps position 1 at 10
/// while a snapshot at 10 is still served: a read there after position 1
/// stays ready. The closed bound alone does not retire the distinction.
#[test]
fn a_served_snapshot_keeps_a_closed_positions_ceiling() {
    let engine = test_engine_memfs();
    let first = engine.snapshot();
    let held = engine
        .pin_readable_snapshot_at(first)
        .expect("the current snapshot is served");
    // This store's seqnos are a counter: commits one apart, as its writes.
    apply_closure_entry(&engine, 1, &[first], 0);
    apply_closure_entry(&engine, 2, &[first + 1], 0);
    apply_closure_entry(&engine, 3, &[], first + 2);
    assert_eq!(engine.commit_ceiling_through(1).expect("ceiling"), first);
    assert_eq!(
        engine.commit_ceiling_through(2).expect("ceiling"),
        first + 1
    );

    // Once nothing at or below the second commit is served, the two closed
    // prefixes are one for every read the store can answer.
    drop(held);
    for _ in 0..5 {
        engine
            .put(Partition::Node, b"node:1:later", b"v")
            .expect("write");
    }
    apply_closure_entry(&engine, 4, &[], first + 2);
    let served = engine.oldest_readable_seqno();
    assert!(served > first + 1, "the store moved on: {served}");
    let one = engine.commit_ceiling_through(1).expect("ceiling");
    assert!(one >= first && one < served, "position 1 reads {one}");
}

/// Bytes no codec shrinks, so a table is as large as the rows it holds.
fn unshrinkable(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect()
}

/// A Hot endpoint at the smallest limit, 8 MiB, with its default recovery
/// reserve, under cascade eviction above an uncapped Cold one, with no flush
/// worker: the monitor seals memtables and nothing writes them out but the
/// caller.
fn hot_at_its_least(dir: &Path) -> StorageConfig {
    let mut config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "hot",
            dir.join("hot"),
            Media::Nvme,
            Durability::Durable,
            Tier::Hot,
        )
        .with_hard_limit_bytes(8 << 20)
        .with_hard_limit_strategy(crate::engine::config::HardLimitStrategy::CascadeEvict),
        EndpointConfig::new(
            "cold",
            dir.join("cold"),
            Media::Hdd,
            Durability::Durable,
            Tier::Cold,
        ),
    ]);
    config.flush_workers = 0;
    config
}

/// Rows of 16 KiB: 768 of them hold 12 MiB, half again Hot's limit.
const ROWS_PAST_HOT: u64 = 768;

fn row_key(row: u64) -> Vec<u8> {
    format!("node:1:{row:06}").into_bytes()
}

fn row_value(row: u64) -> Vec<u8> {
    unshrinkable(16 * 1024, row)
}

/// Every accepted row reached a table and reads back with its value from the
/// same store opened again; the rows compared.
fn every_row_survives_reopen(dir: &Path) -> u64 {
    let engine = StorageEngine::open(&hot_at_its_least(dir)).expect("reopen");
    for row in 0..ROWS_PAST_HOT {
        let value = engine.get(Partition::Node, &row_key(row)).expect("read");
        assert_eq!(
            value.as_deref(),
            Some(row_value(row).as_slice()),
            "row {row} after the reopen"
        );
    }
    ROWS_PAST_HOT
}

/// Writes taken while the flushes fall behind reach tables on a Hot endpoint
/// at its least limit with its default reserve, though the memtables waiting
/// for a flush hold more than Hot can: twelve memtables of 1 MiB, each well
/// inside Hot's room, wait sealed with nothing writing them out until the
/// persist, which writes them in portions and evicts Hot's tables to Cold
/// itself, in one call.
#[test]
fn memtables_sealed_past_hot_room_persist_and_survive_reopen() {
    let dir = TempDir::new().expect("tempdir");
    {
        let engine = StorageEngine::open(&hot_at_its_least(dir.path())).expect("open");
        let node = engine.tree(Partition::Node).expect("node tree");
        let _held = engine.hold_flush_monitor().expect("the monitor runs");
        for row in 0..ROWS_PAST_HOT {
            engine
                .put(Partition::Node, &row_key(row), &row_value(row))
                .expect("every write is taken");
            if (row + 1) % 64 == 0 {
                node.rotate_memtable();
            }
        }
        // Sealed at every 1 MiB, no memtable spans two portions; a write past
        // its threshold may seal a portion into smaller memtables still.
        assert_eq!(node.active_memtable().size(), 0, "all 12 MiB wait sealed");
        assert!(
            node.sealed_memtable_count() >= 12,
            "each 1 MiB portion waits in a memtable of its own: {} sealed",
            node.sealed_memtable_count()
        );
        let persisted = engine.persist();
        assert!(
            persisted.is_ok(),
            "the sealed memtables never reached tables: {persisted:?}"
        );
        assert_eq!(node.sealed_memtable_count(), 0, "every portion landed");
    }
    let compared = every_row_survives_reopen(dir.path());
    eprintln!("{compared} of {ROWS_PAST_HOT} rows read back with their values");
}

/// A persist whose oldest memtable alone does not fit the room left on an
/// endpoint that only refuses ends with the typed refusal naming that
/// endpoint, once, instead of retrying a flush that cannot land; the memtable
/// stays sealed and nothing is lost.
#[test]
fn a_memtable_past_a_refusing_endpoints_room_is_refused_by_name() {
    let dir = TempDir::new().expect("tempdir");
    let mut config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "hot",
            dir.path().join("hot"),
            Media::Nvme,
            Durability::Durable,
            Tier::Hot,
        )
        .with_hard_limit_bytes(8 << 20),
    ]);
    config.flush_workers = 0;
    let engine = StorageEngine::open(&config).expect("open");
    let node = engine.tree(Partition::Node).expect("node tree");
    let hot = engine.footprints().get("hot").expect("hot is capped");
    // Bypass the admission that would refuse these writes at the client
    // ceiling: the memtable must hold more than the endpoint's room.
    let room = hot.limit() - hot.charged();
    let mut row = 0;
    while node.active_memtable().size() <= room {
        node.insert(row_key(row), row_value(row), engine.next_seqno());
        row += 1;
    }

    let refused = engine.persist();
    let Err(StorageError::CapacityExhausted { endpoint_id, .. }) = &refused else {
        unreachable!("a memtable past the room must be refused by name: {refused:?}");
    };
    assert_eq!(endpoint_id, "hot");
    assert_eq!(node.sealed_memtable_count(), 1, "the memtable stays sealed");
}

/// A store bound to a consensus log flushes to release that log, however it
/// came to be bound: by the bind itself, by a bind that finds the same
/// binding already there, or by the marker an open finds.
#[test]
fn a_consensus_binding_makes_flushes_release_the_log() {
    use std::sync::atomic::Ordering;
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "ep",
        dir.path(),
        Media::Nvme,
        Durability::Durable,
        Tier::Hot,
    )]);
    {
        let engine = StorageEngine::open(&config).expect("open");
        assert!(
            !engine.flushes_release_journal.load(Ordering::Acquire),
            "an unbound store's flushes release no log"
        );
        engine.bind_consensus_log(&[5u8; 16]).expect("bind");
        assert!(engine.flushes_release_journal.load(Ordering::Acquire));

        // The same binding found already there.
        engine
            .flushes_release_journal
            .store(false, Ordering::Release);
        engine.bind_consensus_log(&[5u8; 16]).expect("bind again");
        assert!(
            engine.flushes_release_journal.load(Ordering::Acquire),
            "a bind that finds its own binding leaves the store bound"
        );
    }
    let engine = StorageEngine::open(&config).expect("reopen");
    assert!(
        engine.flushes_release_journal.load(Ordering::Acquire),
        "the open reads the binding"
    );
}

/// Writes taken while the monitor is held up reach tables on a Hot endpoint
/// at its least limit with its default reserve: with nobody else sealing,
/// each write that crosses the memtable threshold seals its memtable itself,
/// so no memtable outgrows a portion Hot can take, and one persist lands
/// them all.
#[test]
fn writes_gathered_while_the_monitor_lags_persist_and_survive_reopen() {
    let dir = TempDir::new().expect("tempdir");
    {
        let engine = StorageEngine::open(&hot_at_its_least(dir.path())).expect("open");
        let node = engine.tree(Partition::Node).expect("node tree");
        {
            let _held = engine.hold_flush_monitor().expect("the monitor runs");
            for row in 0..ROWS_PAST_HOT {
                engine
                    .put(Partition::Node, &row_key(row), &row_value(row))
                    .expect("every write is taken");
            }
            let threshold = engine.flush_thresholds.of(Partition::Node);
            assert!(
                node.active_memtable().size() <= threshold + 16 * 1024 + 1024,
                "the active memtable outgrew its threshold: {} bytes",
                node.active_memtable().size()
            );
            let persisted = engine.persist();
            assert!(
                persisted.is_ok(),
                "the writes gathered while the monitor lagged never reached tables: {persisted:?}"
            );
        }
    }
    let compared = every_row_survives_reopen(dir.path());
    eprintln!("{compared} of {ROWS_PAST_HOT} rows read back with their values");
}

/// A journaled commit, synced before it returns, still falls behind the
/// durable floor once an unsynced entry stamped below it lands later: the
/// journal is not in timestamp order, and the unsynced tail's lowest stamp
/// bounds every durable view. The view below the commits in flight holds it,
/// so only a read that asked for durable effects may step back behind it.
#[test]
fn a_late_unsynced_entry_below_a_journaled_commit_holds_only_the_durable_floor() {
    use crate::engine::pending::ViewScope;
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::write_concern::Journal;
    let dir = TempDir::new().expect("temp dir");
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    // The flusher must not sync the tail while the test looks at it.
    config.volatile_flush_interval_ms = 3_600_000;
    let engine = StorageEngine::open_embedded(
        &config,
        Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new()),
    )
    .expect("open");
    let unit = |delta: i64| {
        crate::engine::scope::store_unit([Mutation::Merge {
            partition: PartitionId::Counter,
            key: b"counter:late".to_vec(),
            operand: crate::engine::merge::encode_counter_delta(delta),
        }])
    };
    // A bookkeeping commit draws its stamp first and reaches the journal last.
    let (late, held) = engine.pending_commits().obligate(|| engine.next_seqno());
    let journaled = engine.next_seqno();
    engine
        .commit_logged(&unit(1), journaled, Journal::Journal)
        .expect("journaled");
    engine
        .commit_logged(&unit(10), late, Journal::Cache)
        .expect("late, unsynced");
    drop(held);
    assert!(late < journaled);

    let view = journaled + 1;
    let pending = engine.pending_commits();
    assert_eq!(
        pending.snapshot_floor_in(ViewScope::Deployment, || view),
        view,
        "no commit is in flight: the complete view holds the journaled commit"
    );
    assert!(
        pending.durable_floor_in(ViewScope::Deployment, view) <= journaled,
        "the durable floor stops at the unsynced entry stamped below it"
    );
}
