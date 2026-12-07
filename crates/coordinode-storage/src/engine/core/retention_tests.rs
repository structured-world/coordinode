//! MVCC retention-window tests: the engine-owned time-travel window floor,
//! which snapshots stay readable across compaction, and what is refused.

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, Tier};
use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use std::time::Duration;
use tempfile::TempDir;

/// Oracle-backed engine (seqno == commit_ts) whose oracle starts at `base`.
fn oracle_engine(base: u64) -> (StorageEngine, Arc<TimestampOracle>, TempDir) {
    let dir = TempDir::new().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(base)));
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open");
    (engine, oracle, dir)
}

/// A partition under test with keys of its own shape.
#[derive(Debug, Clone, Copy)]
struct Subject {
    part: Partition,
    pid: PartitionId,
    key: &'static [u8],
    other_key: &'static [u8],
    prefix: &'static [u8],
}

/// `Node` carries a merge operator and `EdgeProp` does not: the two run
/// different compaction configurations and owe the same retention contract.
const SUBJECTS: [Subject; 2] = [
    Subject {
        part: Partition::Node,
        pid: PartitionId::Node,
        key: b"node:00:00000001",
        other_key: b"node:00:00000002",
        prefix: b"node:",
    },
    Subject {
        part: Partition::EdgeProp,
        pid: PartitionId::EdgeProp,
        key: b"edgeprop:T:00000001:00000002",
        other_key: b"edgeprop:T:00000001:00000003",
        prefix: b"edgeprop:",
    },
];

fn put_in(engine: &StorageEngine, pid: PartitionId, key: &[u8], value: &[u8], commit_ts: u64) {
    engine
        .apply_proposal_at(
            &crate::engine::scope::store_unit([Mutation::Put {
                partition: pid,
                key: key.to_vec(),
                value: value.to_vec(),
            }]),
            commit_ts,
        )
        .expect("apply");
}

fn delete_in(engine: &StorageEngine, pid: PartitionId, key: &[u8], commit_ts: u64) {
    engine
        .apply_proposal_at(
            &crate::engine::scope::store_unit([Mutation::Delete {
                partition: pid,
                key: key.to_vec(),
            }]),
            commit_ts,
        )
        .expect("apply");
}

fn read_in(
    engine: &StorageEngine,
    part: Partition,
    key: &[u8],
    snapshot: u64,
) -> StorageResult<Option<Vec<u8>>> {
    engine
        .snapshot_get(&snapshot, part, key)
        .map(|v| v.map(|b| b.to_vec()))
}

/// Seal the current memtable into its own table so the next compaction has
/// several tables to merge (a lone table is never rewritten).
fn flush_in(engine: &StorageEngine, part: Partition) {
    engine
        .tree(part)
        .expect("tree")
        .flush_active_memtable(0)
        .expect("flush");
}

/// Tables an install replaced are unlinked in the background, so a figure read
/// right after a compaction can still count them. Polls until nothing is held
/// beside the live version; if that never happens it returns the last sample,
/// so the caller's assertion reports the number rather than a timeout.
fn drained_history(
    engine: &StorageEngine,
    part: Partition,
) -> crate::engine::retention_stats::RetainedHistory {
    let mut last = engine.retained_history(part).expect("stats");
    for _ in 0..200 {
        if last.retained_bytes == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
        last = engine.retained_history(part).expect("stats");
    }
    last
}

fn put_at(engine: &StorageEngine, key: &[u8], value: &[u8], commit_ts: u64) {
    put_in(engine, PartitionId::Node, key, value, commit_ts);
}

fn read_at(engine: &StorageEngine, key: &[u8], snapshot: u64) -> StorageResult<Option<Vec<u8>>> {
    read_in(engine, Partition::Node, key, snapshot)
}

fn flush(engine: &StorageEngine) {
    flush_in(engine, Partition::Node);
}

/// Wall-clock microseconds now plus a wide margin: opening an engine
/// allocates timestamps, which re-anchors the oracle to the wall clock, so a
/// test that drives the clock itself must start in the future.
fn future_base() -> u64 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_micros();
    u64::try_from(now).expect("fits") + 1_000_000_000_000
}

/// Inside the window, time travel is exact across compaction: a key written
/// before a point and rewritten after it still reads its older version at
/// that point, a key never rewritten keeps its value, and the live version
/// is unaffected. Every snapshot here is at or above the watermark, so the
/// tree serves each one from the version that was current at it.
#[test]
fn time_travel_inside_the_window_survives_compaction() {
    for s in SUBJECTS {
        let base = future_base();
        let (engine, _oracle, _dir) = oracle_engine(base);
        engine.set_retention_window(Duration::from_secs(3_600));

        put_in(&engine, s.pid, s.key, b"v1", base + 1_000);
        flush_in(&engine, s.part);
        put_in(&engine, s.pid, s.key, b"v2", base + 3_000);
        flush_in(&engine, s.part);
        put_in(&engine, s.pid, s.other_key, b"lonely", base + 1_500);

        engine.force_compaction(s.part).expect("compact");

        assert_eq!(
            read_in(&engine, s.part, s.key, base + 4_000).expect("read"),
            Some(b"v2".to_vec()),
            "{s:?}"
        );
        assert_eq!(
            read_in(&engine, s.part, s.key, base + 2_500).expect("read"),
            Some(b"v1".to_vec()),
            "{s:?}: the version current between the two writes is readable after compaction"
        );
        assert_eq!(
            read_in(&engine, s.part, s.other_key, base + 4_000).expect("read"),
            Some(b"lonely".to_vec()),
            "{s:?}"
        );
        assert_eq!(
            read_in(&engine, s.part, s.other_key, base + 1_200).expect("read"),
            None,
            "{s:?}: a snapshot before the write does not see it"
        );
    }
}

/// The window keeps history of the data partitions only. The system ones
/// (the consumer registry, the Raft state) hold state nobody reads back in
/// time, rewritten on every heartbeat: compaction keeps their live version
/// alone, while a data key's versions inside the window survive.
#[test]
fn compaction_keeps_no_history_of_the_system_partitions() {
    let base = future_base();
    let (engine, _oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(3_600));
    // The records a system tree holds from the open on (the Raft tree keeps
    // this member's own, the member-local journal's among them).
    let held_at_open = |part| engine.approximate_len(part).expect("len");
    let opened = [
        (Partition::Registry, held_at_open(Partition::Registry)),
        (Partition::Raft, held_at_open(Partition::Raft)),
    ];

    // Replicated partitions are written by applied entries; the Raft
    // partition is this node's own and is written directly.
    for (part, pid, key) in [
        (
            Partition::Node,
            Some(PartitionId::Node),
            &b"node:00:00000001"[..],
        ),
        (
            Partition::Registry,
            Some(PartitionId::Registry),
            &b"consumer:a"[..],
        ),
        (Partition::Raft, None, &b"raft:vote"[..]),
    ] {
        for round in 0..10u64 {
            let value = round.to_le_bytes();
            match pid {
                Some(pid) => put_in(&engine, pid, key, &value, base + 1_000 * (round + 1)),
                None => engine.put(part, key, &value).expect("put"),
            }
            flush_in(&engine, part);
        }
        engine.force_compaction(part).expect("compact");
    }

    // The data tree holds the data alone.
    assert_eq!(
        engine.approximate_len(Partition::Node).expect("len"),
        10,
        "every data version inside the window is kept"
    );
    for (part, held) in opened {
        assert_eq!(
            engine.approximate_len(part).expect("len"),
            held + 1,
            "{}: only the live version of a system record is kept",
            part.name()
        );
    }

    // The system partitions' retention floors sit past the window, and a
    // time-travel read of data inside it is still served.
    assert!(engine.oldest_readable_seqno() <= base + 1_001);
    assert_eq!(
        read_in(&engine, Partition::Node, b"node:00:00000001", base + 1_001).expect("in window"),
        Some(0u64.to_le_bytes().to_vec())
    );
}

/// The system threshold drops the window but not the live pins: a reader
/// pinned at a snapshot still holds a system partition's versions at it.
#[test]
fn a_live_pin_holds_the_system_threshold_back() {
    let base = future_base();
    let (engine, _oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(3_600));
    put_in(
        &engine,
        PartitionId::Registry,
        b"consumer:a",
        b"1",
        base + 1_000,
    );

    let (pinned, _pin) = engine.pin_snapshot();
    put_in(
        &engine,
        PartitionId::Registry,
        b"consumer:a",
        b"2",
        base + 2_000,
    );
    engine.advance_gc_watermark();

    let data = engine.coordinator.gc_watermark_value_for(Partition::Node);
    let system = engine
        .coordinator
        .gc_watermark_value_for(Partition::Registry);
    assert_eq!(system, pinned, "the pin is the system threshold");
    assert!(data < system, "the window holds data further back");
}

/// A chain of merge operands inside the window keeps its intermediate
/// states, so time travel over it answers what the counter held at each
/// point rather than what it holds now.
///
/// This is the invariant the merge contract states from the other side:
/// operands at or above the horizon are never folded into the base, because
/// folding them would leave one value where the history was. It is worth its
/// own test because the cost of breaking it is invisible from the current
/// value, which stays right whatever the fold did to what came before it.
#[test]
fn time_travel_over_a_merge_chain_keeps_its_steps() {
    let base = future_base();
    let (engine, _oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(3_600));

    let key = b"counter:degree:1";
    let bump = |commit_ts: u64| {
        engine
            .apply_proposal_at(
                &crate::engine::scope::store_unit([Mutation::Merge {
                    partition: PartitionId::Counter,
                    key: key.to_vec(),
                    operand: crate::engine::merge::encode_counter_delta(1),
                }]),
                commit_ts,
            )
            .expect("apply the operand");
    };
    let read_at = |snapshot: u64| {
        engine
            .snapshot_get(&snapshot, Partition::Counter, key)
            .expect("read")
            .map(|v| crate::engine::merge::decode_counter(&v).expect("decode"))
    };

    // Three separate operands, each sealed into its own table so the
    // compaction below has a chain to work on rather than one memtable.
    for (i, ts) in [base + 1_000, base + 2_000, base + 3_000]
        .iter()
        .enumerate()
    {
        bump(*ts);
        flush_in(&engine, Partition::Counter);
        assert_eq!(
            read_at(ts + 1),
            Some(i as i64 + 1),
            "the counter reads its running total as each operand lands"
        );
    }

    engine
        .force_compaction(Partition::Counter)
        .expect("compact");

    // Every point of the chain still answers what it held there.
    assert_eq!(read_at(base + 1_500), Some(1), "after the first operand");
    assert_eq!(read_at(base + 2_500), Some(2), "after the second");
    assert_eq!(read_at(base + 3_500), Some(3), "after the third");
    assert_eq!(
        read_at(base + 500),
        None,
        "before the first operand the counter does not exist"
    );
}

/// Inside the window the superseded key version survives in the compaction
/// output, so the old snapshot is served from the latest tables while the
/// consumed inputs are already gone. Once the clock moves the watermark past
/// it, a compaction folds the version away and a read there is refused
/// rather than answered from what survived.
#[test]
fn history_below_the_watermark_is_released_and_refused() {
    for s in SUBJECTS {
        history_below_the_watermark(s);
    }
}

fn history_below_the_watermark(s: Subject) {
    let base = future_base();
    let (engine, oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(1));

    put_in(&engine, s.pid, s.key, b"v1", base + 1_000);
    // A key written once and never again: the fold below must leave it alone
    // while it collects the rewritten key's history beside it.
    put_in(&engine, s.pid, s.other_key, b"cold", base + 1_500);
    flush_in(&engine, s.part);
    put_in(&engine, s.pid, s.key, b"v2", base + 3_000);
    flush_in(&engine, s.part);
    engine.force_compaction(s.part).expect("compact");
    // The window is paid for in key versions, not in tables: the inputs the
    // compaction consumed are released at its install, and the older version
    // is still readable because the output kept it.
    assert_eq!(
        drained_history(&engine, s.part).retained_bytes,
        0,
        "{s:?}: no table is held only for history"
    );
    assert_eq!(
        read_in(&engine, s.part, s.key, base + 2_500).expect("read"),
        Some(b"v1".to_vec()),
        "{s:?}"
    );

    // Ten seconds pass; the next compaction folds what sits below the new
    // watermark.
    oracle.advance_to(Timestamp::from_raw(base + 10_000_000));
    engine.advance_gc_watermark();
    let watermark = engine.gc_watermark();
    assert_eq!(watermark, base + 10_000_001 - 1_000_000);
    engine.force_compaction(s.part).expect("compact");

    // Below the watermark: refused, never a panic or a wrong answer.
    match read_in(&engine, s.part, s.key, base + 2_500) {
        Err(StorageError::SnapshotOutsideRetention {
            snapshot,
            watermark: w,
        }) => {
            assert_eq!(snapshot, base + 2_500);
            assert_eq!(w, watermark);
        }
        other => panic!("{s:?}: expected SnapshotOutsideRetention, got {other:?}"),
    }
    assert!(
        engine.pin_snapshot_at(base + 2_500).is_none(),
        "{s:?}: a pin cannot protect history that is already collected"
    );
    let err = engine
        .snapshot_prefix_scan(&(base + 2_500), s.part, s.prefix)
        .expect_err("scan below the watermark is refused");
    assert!(matches!(err, StorageError::SnapshotOutsideRetention { .. }));
    let err = engine
        .prefix_scan_at(s.part, s.prefix, base + 2_500)
        .err()
        .expect("prefix_scan_at below the watermark is refused");
    assert!(matches!(err, StorageError::SnapshotOutsideRetention { .. }));

    // Borrowed inspection has the same admission boundary: the caller must
    // never observe bytes after its requested history has been collected.
    let mut inspected = false;
    let result = engine.with_snapshot_value(&(base + 2_500), s.part, s.key, |_| {
        inspected = true;
    });
    assert!(matches!(
        result,
        Err(StorageError::SnapshotOutsideRetention { .. })
    ));
    assert!(!inspected, "an expired snapshot reached the inspector");

    // At the watermark and above: served, and exact. Both keys have every
    // version below the watermark, and each keeps its own newest one.
    assert_eq!(
        read_in(&engine, s.part, s.key, watermark).expect("read"),
        Some(b"v2".to_vec()),
        "{s:?}"
    );
    assert_eq!(
        read_in(&engine, s.part, s.other_key, watermark).expect("read"),
        Some(b"cold".to_vec()),
        "{s:?}: a key's only version is its newest and survives the fold"
    );
    let pin = engine
        .pin_snapshot_at(watermark)
        .expect("a pin at the watermark is granted");
    assert_eq!(pin.seqno(), watermark);
    drop(pin);

    // A write after the fold: the folded key now straddles the watermark
    // again, and the next compaction keeps both sides of it.
    put_in(&engine, s.pid, s.key, b"v3", base + 10_000_500);
    flush_in(&engine, s.part);
    engine.force_compaction(s.part).expect("compact");
    assert_eq!(
        read_in(&engine, s.part, s.key, base + 10_000_400).expect("read"),
        Some(b"v2".to_vec()),
        "{s:?}: the newest version below the watermark serves a snapshot above it"
    );
    assert_eq!(
        read_in(&engine, s.part, s.key, base + 20_000_000).expect("read"),
        Some(b"v3".to_vec()),
        "{s:?}"
    );
}

/// A restart with the clock behind the last compaction's watermark (a host
/// that boots before its clock is synchronised, a restore onto a machine
/// running slow) still opens and reads itself. The schema partition is the
/// sharp case: its newest write is as old as the database while its floor is
/// as recent as the last compaction, and the routing read that precedes
/// every other partition's open goes through it.
#[test]
fn reopen_with_the_clock_behind_the_floor_still_opens() {
    let base = future_base();
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let s = SUBJECTS[0];

    let floor = {
        let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(base)));
        let engine = StorageEngine::open_with_oracle(&config, oracle).expect("open");
        engine.set_retention_window(Duration::from_secs(1));
        put_in(&engine, s.pid, s.key, b"v", base + 10_000_000);
        for part in Partition::all() {
            if *part != Partition::Raft {
                engine.force_compaction(*part).expect("compact");
            }
        }
        engine.persist().expect("persist");
        let floor = engine.oldest_readable_seqno();
        assert!(
            floor > base,
            "the compactions recorded a floor in the future"
        );
        floor
    };

    // A fresh oracle reads the wall clock, which `future_base` put far
    // behind every timestamp above.
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle))
        .expect("reopen with the clock behind the floor");
    assert!(
        engine.snapshot() >= floor,
        "the clock resumes above everything the previous session recorded"
    );
    assert_eq!(
        engine.get(s.part, s.key).expect("get").map(|b| b.to_vec()),
        Some(b"v".to_vec())
    );
    // New commits land above the old ones, not under them.
    put_in(&engine, s.pid, s.key, b"after", oracle.next().as_raw());
    assert_eq!(
        engine.get(s.part, s.key).expect("get").map(|b| b.to_vec()),
        Some(b"after".to_vec())
    );
}

/// A delete is a version like any other. Inside the window a snapshot before
/// it still reads the value and one after it reads nothing; once the
/// tombstone is the newest version below the watermark, the fold must not
/// bring the value under it back, in this process or after a reopen.
#[test]
fn a_delete_below_the_watermark_does_not_resurrect_the_value() {
    for s in SUBJECTS {
        delete_does_not_resurrect(s);
    }
}

fn delete_does_not_resurrect(s: Subject) {
    let base = future_base();
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);

    {
        let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(base)));
        let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open");
        engine.set_retention_window(Duration::from_secs(1));

        put_in(&engine, s.pid, s.key, b"v1", base + 1_000);
        put_in(&engine, s.pid, s.other_key, b"kept", base + 1_200);
        flush_in(&engine, s.part);
        delete_in(&engine, s.pid, s.key, base + 2_000);
        flush_in(&engine, s.part);
        engine.force_compaction(s.part).expect("compact");

        assert_eq!(
            read_in(&engine, s.part, s.key, base + 1_500).expect("read"),
            Some(b"v1".to_vec()),
            "{s:?}: a snapshot before the delete still reads the value"
        );
        assert_eq!(
            read_in(&engine, s.part, s.key, base + 2_500).expect("read"),
            None,
            "{s:?}: a snapshot after the delete reads nothing"
        );

        oracle.advance_to(Timestamp::from_raw(base + 10_000_000));
        engine.advance_gc_watermark();
        let watermark = engine.gc_watermark();
        engine.force_compaction(s.part).expect("compact");

        assert_eq!(
            read_in(&engine, s.part, s.key, watermark).expect("read"),
            None,
            "{s:?}: the tombstone is the newest version below the watermark"
        );
        assert_eq!(engine.get(s.part, s.key).expect("get"), None, "{s:?}");
        assert!(
            matches!(
                read_in(&engine, s.part, s.key, base + 1_500),
                Err(StorageError::SnapshotOutsideRetention { .. })
            ),
            "{s:?}: the value under the tombstone is refused, not served"
        );
        assert_eq!(
            read_in(&engine, s.part, s.other_key, watermark).expect("read"),
            Some(b"kept".to_vec()),
            "{s:?}: the neighbouring key is untouched by the delete"
        );
        engine.persist().expect("persist");
    }

    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(
        base + 10_000_500,
    )));
    let engine = StorageEngine::open_with_oracle(&config, oracle).expect("reopen");
    engine.set_retention_window(Duration::from_secs(1));
    assert_eq!(
        engine.get(s.part, s.key).expect("get"),
        None,
        "{s:?}: still deleted after a reopen"
    );
    assert_eq!(
        engine
            .get(s.part, s.other_key)
            .expect("get")
            .map(|b| b.to_vec()),
        Some(b"kept".to_vec()),
        "{s:?}"
    );
}

/// A record last written before the retention horizon is still the latest
/// state, and reading it together with its version is a read of the present:
/// it answers, rather than being refused as a read in the past. The version
/// reads as written, or as zero once compaction has settled the row.
#[test]
fn a_versioned_read_of_a_record_older_than_the_horizon_answers() {
    let base = future_base();
    let (engine, oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(1));
    let key = b"node:00:00000001";
    let other = b"node:00:00000002";
    put_at(&engine, key, b"old", base + 1_000);
    flush(&engine);
    // Much later: the horizon passes the record, and a compaction records a
    // retention floor above it.
    put_at(&engine, other, b"new", base + 60_000_000);
    flush(&engine);
    oracle.advance_to(Timestamp::from_raw(base + 120_000_000));
    engine.advance_gc_watermark();
    engine.force_compaction(Partition::Node).expect("compact");
    assert!(
        engine.oldest_readable_seqno() > base + 1_000,
        "the horizon is past the record"
    );

    let (value, version) = engine
        .get_versioned(Partition::Node, key)
        .expect("a read of the present is not a read in the past")
        .expect("the record is live");
    assert_eq!(value.as_ref(), b"old");
    assert_eq!(
        engine
            .record_version(Partition::Node, key)
            .expect("version"),
        Some(version),
        "the value and the version are one write's"
    );
}

/// A record's version is the commit timestamp of the write that produced it,
/// through compaction past the retention horizon and through a reopen: a
/// compaction that settles the row keeps it. The same value written again
/// later is another write with its own version, which the version a reader
/// saved before can never match.
#[test]
fn a_record_keeps_its_commit_timestamp_through_compaction() {
    let base = future_base();
    let (engine, oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(1));
    let key = b"node:00:00000001";
    let other = b"node:00:00000002";
    let settle = |at: u64| {
        put_at(&engine, other, b"tick", at);
        flush(&engine);
        oracle.advance_to(Timestamp::from_raw(at + 60_000_000));
        engine.advance_gc_watermark();
        engine.force_compaction(Partition::Node).expect("compact");
    };
    let c1 = base + 1_000;
    put_at(&engine, key, b"same", c1);
    flush(&engine);
    settle(base + 60_000_000);
    let saved = engine
        .record_version(Partition::Node, key)
        .expect("version");
    assert_eq!(
        saved,
        Some(c1),
        "settled, the record keeps its commit timestamp"
    );

    let c2 = base + 200_000_000;
    put_at(&engine, key, b"same", c2);
    flush(&engine);
    settle(base + 260_000_000);
    let now = engine
        .record_version(Partition::Node, key)
        .expect("version");
    assert_eq!(
        now,
        Some(c2),
        "the same value written again is another write"
    );
    assert_ne!(
        now, saved,
        "a version saved before the rewrite matches nothing"
    );
}

/// The window's disk cost is observable per partition, and it is paid in key
/// versions, not in tables: inside the window the compaction output carries
/// both versions of the key (so it is larger than one version) and nothing
/// is held beside it; once the watermark passes, the next compaction folds
/// the superseded version and the live figure shrinks. A partition never
/// written reports zero on both sides.
#[test]
fn retained_history_follows_the_window() {
    let base = future_base();
    let (engine, oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(1));
    let key = b"node:00:00000001";

    let untouched = engine.retained_history(Partition::Adj).expect("stats");
    assert_eq!(untouched.live_bytes, 0);
    assert_eq!(untouched.retained_bytes, 0);
    assert_eq!(untouched.retained_ratio(), 0.0);

    put_at(&engine, key, &[b'a'; 4096], base + 1_000);
    flush(&engine);
    put_at(&engine, key, &[b'b'; 4096], base + 3_000);
    flush(&engine);
    engine.force_compaction(Partition::Node).expect("compact");

    let inside = drained_history(&engine, Partition::Node);
    assert!(inside.live_bytes > 0, "the compacted output is live");
    assert_eq!(
        inside.retained_bytes, 0,
        "the consumed inputs are released at install, not held for the window"
    );
    assert_eq!(inside.retained_ratio(), 0.0);
    assert_eq!(
        read_at(&engine, key, base + 2_500).expect("read"),
        Some(vec![b'a'; 4096]),
        "the superseded version is served from the latest tables"
    );
    // Live agrees with the tree's own live accounting.
    let tree = engine.tree(Partition::Node).expect("tree");
    assert_eq!(
        inside.live_bytes,
        lsm_tree::AbstractTree::storage_stats(tree)
            .expect("storage_stats")
            .used_bytes
    );
    // The whole-engine view carries the same figure for this partition.
    let all = engine.retained_history_all().expect("all");
    let (_, from_all) = all
        .iter()
        .find(|(p, _)| *p == Partition::Node)
        .expect("Node present");
    assert_eq!(from_all.live_bytes, inside.live_bytes);

    oracle.advance_to(Timestamp::from_raw(base + 10_000_000));
    engine.advance_gc_watermark();
    engine.force_compaction(Partition::Node).expect("compact");

    let released = drained_history(&engine, Partition::Node);
    assert!(released.live_bytes > 0);
    assert_eq!(released.retained_bytes, 0);
    // The window's cost was the superseded version inside the output; folding
    // it is what shrinks the partition (by less than its 4 KiB, since a run
    // of one byte compresses to almost nothing).
    assert!(
        released.live_bytes < inside.live_bytes,
        "the superseded version left the live tables: {} -> {}",
        inside.live_bytes,
        released.live_bytes
    );
}

/// The read boundary a process sees must be the one it sees after a restart:
/// compact inside the window, reopen, and every snapshot the window still
/// covers is served with the value it had, while a snapshot below the
/// horizon is refused on both sides of the reopen. A compaction that dropped
/// the newest version below its threshold used to turn the first half into
/// "absent" after a reopen, and a filtering install used to turn it into a
/// refusal.
#[test]
fn a_reopen_serves_the_same_window_the_process_served() {
    for s in SUBJECTS {
        reopen_serves_the_window(s);
    }
}

fn reopen_serves_the_window(s: Subject) {
    let part = s.part;
    let put = |engine: &StorageEngine, value: &[u8], commit_ts: u64| {
        put_in(engine, s.pid, s.key, value, commit_ts);
    };
    let read = |engine: &StorageEngine, snapshot: u64| read_in(engine, s.part, s.key, snapshot);
    let seal = |engine: &StorageEngine| flush_in(engine, s.part);
    let base = future_base();
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    // A snapshot inside the window, after the two old versions and before the
    // newest one: it resolves to `v1`, the newest version below the watermark.
    let inside = base + 500_000;

    let watermark = {
        let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(base)));
        let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open");
        engine.set_retention_window(Duration::from_secs(1));

        // Versions straddling the watermark: v0 and v1 end up below it, v2
        // above. The fold has to collect v0, keep v1 (a snapshot at or above
        // the watermark can still resolve to it) and leave v2 alone.
        put(&engine, b"v0", base + 1_000);
        seal(&engine);
        put(&engine, b"v1", base + 2_000);
        seal(&engine);
        put(&engine, b"v2", base + 1_003_000);
        seal(&engine);
        let watermark = engine.gc_watermark();
        assert_eq!(watermark, base + 1_003_001 - 1_000_000);
        assert!(watermark <= inside && inside < base + 1_003_000);

        engine.force_compaction(part).expect("compact");
        assert_eq!(
            read(&engine, inside).expect("read before the reopen"),
            Some(b"v1".to_vec()),
            "{part:?}"
        );
        engine.persist().expect("persist");
        watermark
    };

    // A fresh process: nothing in memory, only what the manifest recorded.
    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(
        base + 1_003_500,
    )));
    let engine = StorageEngine::open_with_oracle(&config, oracle).expect("reopen");
    engine.set_retention_window(Duration::from_secs(1));

    assert!(
        engine.oldest_readable_seqno() <= inside,
        "{part:?}: the recorded floor ({}) must still admit a snapshot the window covers \
         ({inside}); the compaction ran at watermark {watermark}",
        engine.oldest_readable_seqno()
    );
    assert_eq!(
        read(&engine, inside).expect("read inside the window after the reopen"),
        Some(b"v1".to_vec()),
        "{part:?}: the newest version below the watermark survives compaction and reopen"
    );
    assert_eq!(
        read(&engine, base + 1_003_200).expect("read"),
        Some(b"v2".to_vec())
    );
    // Below the horizon the collected version is refused, not answered with
    // whatever survived.
    match read(&engine, base + 1_500) {
        Err(StorageError::SnapshotOutsideRetention { snapshot, .. }) => {
            assert_eq!(snapshot, base + 1_500);
        }
        other => panic!("expected SnapshotOutsideRetention below the horizon, got {other:?}"),
    }
}

/// Sum of the regular files directly under `dir`, `0` when the directory
/// does not exist: the test-side mirror of what `retained_history` scans,
/// computed independently through `std::fs`.
fn files_in(dir: &std::path::Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

/// The directory of `part`'s tree under an endpoint root.
fn tree_dir(part: Partition) -> std::path::PathBuf {
    crate::engine::scope::store_tree(part).dir()
}

/// Physical bytes of a partition across every endpoint root it may have
/// been routed to: `<root>/<tree>/tables` on each plus `blobs` on the
/// primary.
fn partition_bytes(roots: &[&std::path::Path], part: Partition) -> u64 {
    let mut total = 0;
    for root in roots {
        total += files_in(&root.join(tree_dir(part)).join("tables"));
    }
    total + files_in(&roots[0].join(tree_dir(part)).join("blobs"))
}

/// With per-level routing the partition's tables live under several
/// endpoint roots; the scan must cover every routed folder, or a bottom
/// level on the cold endpoint would be invisible and history there would
/// pass as free. Checked against an independent `std::fs` walk of all
/// three roots: live plus retained is exactly what is on disk.
#[test]
fn retained_history_spans_level_routed_endpoints() {
    let hot = TempDir::new().expect("hot");
    let warm = TempDir::new().expect("warm");
    let cold = TempDir::new().expect("cold");
    let config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "ep-hot",
            hot.path(),
            Media::Nvme,
            Durability::Durable,
            Tier::Hot,
        ),
        EndpointConfig::new(
            "ep-warm",
            warm.path(),
            Media::Ssd,
            Durability::Durable,
            Tier::Warm,
        ),
        EndpointConfig::new(
            "ep-cold",
            cold.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Cold,
        ),
    ]);
    let engine = StorageEngine::open(&config).expect("open");
    for i in 0..2000u32 {
        let key = format!("node:0:{i:010}");
        engine
            .put(Partition::Node, key.as_bytes(), b"payload")
            .expect("put");
    }
    engine.persist().expect("persist");
    engine
        .major_compact(Partition::Node)
        .expect("major compact");

    let cold_tables = cold.path().join(tree_dir(Partition::Node)).join("tables");
    assert!(
        files_in(&cold_tables) > 0,
        "precondition: the bottom level landed on the cold endpoint"
    );

    // Measured once the tables the compaction moved off the hot endpoint are
    // unlinked: until then they sit in the primary folder and the comparison
    // against it below says nothing.
    let history = drained_history(&engine, Partition::Node);
    assert_eq!(history.retained_bytes, 0, "the moved tables are released");
    let tree = engine.tree(Partition::Node).expect("tree");
    assert_eq!(
        history.live_bytes,
        lsm_tree::AbstractTree::storage_stats(tree)
            .expect("storage_stats")
            .used_bytes
    );
    assert_eq!(
        history.live_bytes + history.retained_bytes,
        partition_bytes(&[hot.path(), warm.path(), cold.path()], Partition::Node),
        "the scan covers the primary and every routed tables folder"
    );
    // Only the hot root would miss the cold level entirely.
    assert!(
        partition_bytes(&[hot.path()], Partition::Node) < history.live_bytes,
        "the primary folder alone does not hold the live version"
    );
}

/// A KV-separated partition keeps its values in blob files next to the
/// tables; the scan counts both, so live plus retained is what the two
/// folders hold, and the blob folder is where most of the bytes are.
#[test]
fn retained_history_of_a_blob_partition_counts_blob_files() {
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).expect("open");
    // Values above the KV-separation threshold go to blob files.
    let value = vec![0x5Au8; 16 * 1024];
    for i in 0..64u32 {
        let key = format!("blob:{i:08}");
        engine
            .put(Partition::Blob, key.as_bytes(), &value)
            .expect("put");
    }
    engine.persist().expect("persist");

    let blobs = dir.path().join(tree_dir(Partition::Blob)).join("blobs");
    assert!(
        files_in(&blobs) > 0,
        "precondition: blob files were written"
    );

    let history = engine.retained_history(Partition::Blob).expect("stats");
    let tree = engine.tree(Partition::Blob).expect("tree");
    assert_eq!(
        history.live_bytes,
        lsm_tree::AbstractTree::storage_stats(tree)
            .expect("storage_stats")
            .used_bytes
    );
    assert_eq!(
        history.live_bytes + history.retained_bytes,
        partition_bytes(&[dir.path()], Partition::Blob)
    );
    assert!(
        history.live_bytes > files_in(&dir.path().join(tree_dir(Partition::Blob)).join("tables")),
        "the live figure includes the blob files, not the index tables alone"
    );
}

/// An in-memory engine has no folders until something is flushed: the scan
/// reports zero rather than failing on the missing directories, and after a
/// flush the `MemFs` listing is read like a real one.
#[test]
fn retained_history_on_a_memory_engine_reads_memfs_folders() {
    let config = StorageConfig::with_endpoints_no_persistence(vec![EndpointConfig::new(
        "memfs",
        "/memfs/retention",
        Media::Ram,
        Durability::Volatile,
        Tier::Memory,
    )])
    .with_fs(Arc::new(lsm_tree::fs::MemFs::new()));
    let engine = StorageEngine::open(&config).expect("open");

    let empty = engine.retained_history(Partition::Node).expect("stats");
    assert_eq!(
        empty,
        crate::engine::retention_stats::RetainedHistory::default()
    );

    engine
        .put(Partition::Node, b"node:00:00000001", b"v")
        .expect("put");
    flush(&engine);
    let flushed = engine.retained_history(Partition::Node).expect("stats");
    assert!(
        flushed.live_bytes > 0,
        "the flushed table is visible through MemFs"
    );
    assert_eq!(flushed.retained_bytes, 0);
}

/// A tables folder the process cannot list is an error, not a zero: a zero
/// would read as "no history" on an endpoint whose history is simply
/// unreadable, and the capacity refresh would publish it as such.
///
/// The folder is made unlistable by putting a plain file in its place, not
/// by removing its permissions: a process running as root lists a mode-000
/// directory regardless, so a permission-based setup proves nothing there.
#[cfg(unix)]
#[test]
fn retained_history_reports_an_unreadable_tables_folder() {
    /// Puts the real folder back on drop, so the engine closes over the
    /// tree it opened even when an assertion fails. The engine keeps its
    /// table files open, and on unix an open file survives the rename.
    struct Restore {
        tables: std::path::PathBuf,
        aside: std::path::PathBuf,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.tables);
            let _ = std::fs::rename(&self.aside, &self.tables);
        }
    }

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).expect("open");
    engine
        .put(Partition::Node, b"node:00:00000001", b"v")
        .expect("put");
    flush(&engine);

    let tables = dir.path().join(tree_dir(Partition::Node)).join("tables");
    let aside = dir
        .path()
        .join(tree_dir(Partition::Node))
        .join("tables.aside");
    std::fs::rename(&tables, &aside).expect("move the folder aside");
    let _restore = Restore {
        tables: tables.clone(),
        aside,
    };
    std::fs::write(&tables, b"").expect("a file where the folder was");

    let err = engine
        .retained_history(Partition::Node)
        .expect_err("an unlistable tables folder must surface as an error");
    assert!(
        matches!(err, StorageError::Engine(_) | StorageError::Io(_)),
        "unexpected error kind: {err:?}"
    );
}

/// One observed gauge `set`: metric name, labels, value.
type Observed = (String, Vec<(String, String)>, f64);

/// A recorder that keeps every gauge `set` with its key and labels.
struct GaugeCapture(Arc<parking_lot::Mutex<Vec<Observed>>>);

struct GaugeHandle {
    key: metrics::Key,
    sink: Arc<parking_lot::Mutex<Vec<Observed>>>,
}

impl metrics::GaugeFn for GaugeHandle {
    fn increment(&self, _: f64) {}
    fn decrement(&self, _: f64) {}
    fn set(&self, value: f64) {
        let labels = self
            .key
            .labels()
            .map(|l| (l.key().to_owned(), l.value().to_owned()))
            .collect();
        self.sink
            .lock()
            .push((self.key.name().to_owned(), labels, value));
    }
}

impl metrics::Recorder for GaugeCapture {
    fn describe_counter(
        &self,
        _: metrics::KeyName,
        _: Option<metrics::Unit>,
        _: metrics::SharedString,
    ) {
    }
    fn describe_gauge(
        &self,
        _: metrics::KeyName,
        _: Option<metrics::Unit>,
        _: metrics::SharedString,
    ) {
    }
    fn describe_histogram(
        &self,
        _: metrics::KeyName,
        _: Option<metrics::Unit>,
        _: metrics::SharedString,
    ) {
    }
    fn register_counter(&self, _: &metrics::Key, _: &metrics::Metadata<'_>) -> metrics::Counter {
        metrics::Counter::noop()
    }
    fn register_gauge(&self, key: &metrics::Key, _: &metrics::Metadata<'_>) -> metrics::Gauge {
        metrics::Gauge::from_arc(Arc::new(GaugeHandle {
            key: key.clone(),
            sink: Arc::clone(&self.0),
        }))
    }
    fn register_histogram(
        &self,
        _: &metrics::Key,
        _: &metrics::Metadata<'_>,
    ) -> metrics::Histogram {
        metrics::Histogram::noop()
    }
}

/// The last value `seen` holds for gauge `name` of partition `part`.
fn partition_gauge(seen: &[Observed], name: &str, part: Partition) -> Option<f64> {
    seen.iter()
        .rev()
        .find(|(n, labels, _)| {
            n == name
                && labels
                    .iter()
                    .any(|(k, v)| k == "partition" && v == part.name())
        })
        .map(|(_, _, value)| *value)
}

/// Each partition's own read counters are published under its name: after
/// reads that went to the node tree's blocks, its cache hit ratio is there.
#[cfg(feature = "lsm-metrics")]
#[test]
fn the_tree_metrics_are_published_per_partition() {
    let sink = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let dir = TempDir::new().expect("tempdir");
    let engine = StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]))
    .expect("open");
    for i in 0..100u32 {
        engine
            .put(Partition::Node, format!("node:1:{i:05}").as_bytes(), b"v")
            .expect("put");
    }
    engine.persist().expect("persist");
    for _ in 0..2 {
        for i in 0..100u32 {
            engine
                .get(Partition::Node, format!("node:1:{i:05}").as_bytes())
                .expect("get");
        }
    }

    metrics::with_local_recorder(&GaugeCapture(Arc::clone(&sink)), || {
        super::publish_tree_metrics(&engine.coordinator.trees());
    });
    let ratio = partition_gauge(
        &sink.lock(),
        "coordinode_storage_block_cache_hit_ratio",
        Partition::Node,
    )
    .expect("the node tree's cache hit ratio");
    assert!(
        ratio > 0.0,
        "a second pass over the same keys hit no cached block: {ratio}"
    );
}

/// The footprint gauges are published by the engine's own background
/// sampling, on a deployment with no capacity limits too: they describe the
/// trees, not the enforcement of a limit.
#[test]
fn footprint_gauges_are_sampled_without_capacity_limits() {
    let sink = Arc::new(parking_lot::Mutex::new(Vec::new()));
    metrics::set_global_recorder(GaugeCapture(Arc::clone(&sink))).expect("recorder");

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    assert!(config.endpoints.iter().all(|ep| ep.hard_limit_bytes == 0));
    let engine = StorageEngine::open(&config).expect("open");
    engine
        .put(Partition::Registry, b"consumer:a", b"v")
        .expect("put");

    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while partition_gauge(
        &sink.lock(),
        "coordinode_storage_live_bytes",
        Partition::Registry,
    )
    .is_none()
    {
        assert!(
            std::time::Instant::now() < deadline,
            "no footprint sample within 30 s"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(
        partition_gauge(
            &sink.lock(),
            "coordinode_storage_retained_history_bytes",
            Partition::Registry
        )
        .is_some()
    );
}

/// The engine's background sampling publishes the stored nodes per label
/// from the label counters, leaves out a counter below zero, and drops the
/// series of a label whose last node is gone.
#[test]
fn node_counts_per_label_are_sampled() {
    use coordinode_core::graph::stats::{counter_delta_operand, label_count_key};

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).expect("open");
    engine
        .merge(
            Partition::Counter,
            &label_count_key("Project"),
            &counter_delta_operand(3),
        )
        .expect("count Project");
    engine
        .merge(
            Partition::Counter,
            &label_count_key("Broken"),
            &counter_delta_operand(-1),
        )
        .expect("an underflowed counter");

    let rendered = || {
        let mut out = String::new();
        engine.node_counts().render(&mut out);
        out
    };
    // An empty `sample` waits for no series at all.
    let wait_for = |sample: &str| {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let seen = || {
            let out = rendered();
            if sample.is_empty() {
                out.is_empty()
            } else {
                out.contains(sample)
            }
        };
        while !seen() {
            assert!(
                std::time::Instant::now() < deadline,
                "no sample {sample:?} within 30 s: {}",
                rendered()
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    };
    wait_for("coordinode_graph_nodes_total{label=\"Project\"} 3\n");
    assert!(
        !rendered().contains("Broken"),
        "a counter below zero is not published"
    );

    // The last Project node goes: its series goes with the next sample.
    engine
        .merge(
            Partition::Counter,
            &label_count_key("Project"),
            &counter_delta_operand(-3),
        )
        .expect("delete Project's nodes");
    wait_for("");
}

/// The capacity refresh publishes the two gauges per partition with the
/// values `retained_history` reports, under the `partition` label.
#[test]
fn capacity_refresh_publishes_retained_history_gauges() {
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).expect("open");
    engine
        .put(Partition::Node, b"node:00:00000001", b"v")
        .expect("put");
    flush(&engine);
    let expected = engine.retained_history(Partition::Node).expect("stats");

    let sink = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let recorder = GaugeCapture(Arc::clone(&sink));
    metrics::with_local_recorder(&recorder, || engine.refresh_capacity());

    let seen = sink.lock();
    assert_eq!(
        partition_gauge(&seen, "coordinode_storage_live_bytes", Partition::Node),
        Some(expected.live_bytes as f64)
    );
    assert_eq!(
        partition_gauge(
            &seen,
            "coordinode_storage_retained_history_bytes",
            Partition::Node
        ),
        Some(expected.retained_bytes as f64)
    );
    assert!(
        seen.iter()
            .filter(|(n, _, _)| n == "coordinode_storage_live_bytes")
            .count()
            >= Partition::all().len() - 1,
        "every user-data partition is published"
    );
}

/// The configured window becomes a GC floor on an oracle-backed engine:
/// `watermark == now_seqno - window`, refreshed as the clock advances and
/// on every runtime change of the window.
#[test]
fn retention_window_holds_the_watermark_back_on_oracle_engines() {
    let base = future_base();
    let (engine, oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(1));
    let window_us = 1_000_000;
    assert_eq!(engine.retention_window(), Duration::from_secs(1));

    engine.advance_gc_watermark();
    let snap = engine.snapshot();
    assert!(snap > base, "oracle sits at or past the future base");
    assert_eq!(engine.gc_watermark(), snap - window_us);

    // Time passes: the floor follows the oracle.
    oracle.advance_to(Timestamp::from_raw(base + 5_000_000));
    engine.advance_gc_watermark();
    let snap = engine.snapshot();
    assert_eq!(snap, base + 5_000_001);
    assert_eq!(engine.gc_watermark(), snap - window_us);

    // Widening the window at runtime moves the floor back immediately.
    engine.set_retention_window(Duration::from_secs(3));
    assert_eq!(engine.gc_watermark(), snap - 3 * window_us);

    // A window reaching past the epoch saturates at "keep everything".
    engine.set_retention_window(Duration::from_secs(100 * 365 * 24 * 3600));
    assert_eq!(engine.gc_watermark(), 0);
}

/// The commit path ticks the window: after a proposal the watermark already
/// reflects the oracle position that commit advanced to, no background
/// timer needed.
#[test]
fn commit_path_refreshes_the_window_floor() {
    let base = future_base();
    let (engine, _oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(1));
    engine.advance_gc_watermark();
    let before = engine.gc_watermark();

    put_at(&engine, b"node:00:00000001", b"v", base + 5_000_000);
    assert_eq!(
        engine.gc_watermark(),
        base + 5_000_001 - 1_000_000,
        "the proposal's commit_ts moved the oracle and, with it, the floor"
    );
    assert!(engine.gc_watermark() > before);
}

/// A live snapshot pin below the window floor still wins: the watermark is
/// the minimum of every input, a pinned reader is never collected under.
#[test]
fn snapshot_pin_below_the_window_floor_wins() {
    let base = future_base();
    let (engine, _oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(1));

    // Pin inside the window (half a second back): the window floor is still
    // the lower of the two.
    let target = engine.snapshot() - 500_000;
    let pin = engine.pin_snapshot_at(target).expect("inside the window");
    assert_eq!(engine.gc_watermark(), engine.snapshot() - 1_000_000);
    // Narrowing the window to 1 ms would lift the floor over the pin; the
    // pin holds it.
    engine.set_retention_window(Duration::from_millis(1));
    assert_eq!(engine.gc_watermark(), target);
    drop(pin);
    assert_eq!(engine.gc_watermark(), engine.snapshot() - 1_000);
}

/// The consumer floor (registry) and the window floor combine by `min`: a
/// consumer lagging beyond the window extends retention for itself, a
/// consumer ahead of the window does not shrink it.
#[test]
fn consumer_floor_below_the_window_floor_wins() {
    let base = future_base();
    let (engine, _oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(1));

    engine.set_consumer_retention_floor(base - 2_000_000);
    assert_eq!(engine.gc_watermark(), base - 2_000_000);
    engine.set_consumer_retention_floor(engine.snapshot());
    assert_eq!(engine.gc_watermark(), engine.snapshot() - 1_000_000);
    engine.set_consumer_retention_floor(u64::MAX);
    assert_eq!(engine.gc_watermark(), engine.snapshot() - 1_000_000);
}

/// Without an oracle the seqno is a plain counter, not a clock, so the
/// window is meaningless and imposes no floor: the watermark tracks the
/// current seqno as before (compaction folds everything).
#[test]
fn retention_window_is_inert_without_an_oracle() {
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).expect("open");
    for i in 0..10u64 {
        engine
            .put(Partition::Node, format!("node:00:{i:08}").as_bytes(), b"v")
            .expect("put");
    }
    engine.set_retention_window(Duration::from_secs(7 * 24 * 3600));
    engine.advance_gc_watermark();
    assert_eq!(engine.gc_watermark(), engine.snapshot());
    assert_eq!(
        engine.retention_window(),
        Duration::from_secs(7 * 24 * 3600)
    );
}

/// The window is read from `StorageConfig` at open and applies immediately.
#[test]
fn retention_window_comes_from_storage_config() {
    let dir = TempDir::new().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(
        future_base(),
    )));
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.retention_window_secs = 2;
    let engine = StorageEngine::open_with_oracle(&config, oracle).expect("open");
    assert_eq!(engine.retention_window(), Duration::from_secs(2));
    assert_eq!(engine.gc_watermark(), engine.snapshot() - 2_000_000);
}

/// The default window is five minutes, matching the documented default.
#[test]
fn default_retention_window_is_five_minutes() {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        "/nonexistent",
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    assert_eq!(config.retention_window_secs, 300);
}

/// The engine's own guard is a policy boundary; the tree keeps a physical one
/// and prunes history for reasons the window knows nothing about. A clear is
/// one: it raises the tree's retention floor to its own install seqno, so a
/// snapshot the window still permits can become unservable.
///
/// The read must then be refused with the same typed error the policy guard
/// raises — before the fix in coordinode-lsm-tree 5.8.6 the tree panicked, and
/// without the `From` mapping it would surface as an opaque engine error that
/// gRPC reports as INTERNAL instead of OUT_OF_RANGE.
#[test]
fn read_below_the_physical_floor_is_refused_not_panicked() {
    let base = future_base();
    let (engine, _oracle, _dir) = oracle_engine(base);
    // A window wide enough that policy alone would permit every read below.
    engine.set_retention_window(Duration::from_secs(7 * 24 * 3600));

    let key = b"node:00:00000001";
    put_at(&engine, key, b"v1", base + 1_000);
    flush(&engine);
    put_at(&engine, key, b"v2", base + 3_000);
    flush(&engine);

    let old_snapshot = base + 1_500;
    assert_eq!(
        read_at(&engine, key, old_snapshot).expect("readable before the reset"),
        Some(b"v1".to_vec())
    );
    assert!(
        engine.oldest_readable_seqno() <= old_snapshot,
        "policy horizon must still permit the snapshot before the reset"
    );

    // `clear_partition` installs a fresh empty version and drops the history
    // behind it — the repair path does this before reinstalling a known-good
    // base. The window knows nothing about it.
    engine
        .clear_partition(Partition::Node)
        .expect("clear partition");

    let horizon = engine.oldest_readable_seqno();
    assert!(
        horizon > old_snapshot,
        "clearing a partition must raise the horizon past the old snapshot \
         (horizon {horizon}, snapshot {old_snapshot})"
    );

    match read_at(&engine, key, old_snapshot) {
        Err(StorageError::SnapshotOutsideRetention { snapshot, .. }) => {
            assert_eq!(snapshot, old_snapshot);
        }
        other => panic!("expected SnapshotOutsideRetention, got {other:?}"),
    }
    // At and above the horizon the read is served — the partition is empty now,
    // so the answer is "no such key", which is a result and not an error.
    assert_eq!(read_at(&engine, key, horizon).expect("served"), None);
}

/// Clearing one partition does not refuse reads of another at a snapshot
/// that one still serves: a pinned snapshot of the node partition is read,
/// point, borrowed, batched and by prefix, after the edge-property
/// partition dropped its history past it. Before, every snapshot read was
/// bounded by the highest floor of every tree and was refused.
#[test]
fn clearing_another_partition_leaves_a_pinned_read_served() {
    let base = future_base();
    let (engine, _oracle, _dir) = oracle_engine(base);
    engine.set_retention_window(Duration::from_secs(7 * 24 * 3600));

    let key = b"node:00:00000001";
    put_at(&engine, key, b"v1", base + 1_000);
    flush(&engine);
    put_at(&engine, key, b"v2", base + 3_000);
    flush(&engine);
    put_in(
        &engine,
        PartitionId::EdgeProp,
        b"ep:other",
        b"x",
        base + 2_000,
    );
    flush_in(&engine, Partition::EdgeProp);
    let old_snapshot = base + 1_500;
    let pin = engine
        .pin_snapshot_at(old_snapshot)
        .expect("the snapshot is still readable");

    engine
        .clear_partition(Partition::EdgeProp)
        .expect("clear the other partition");
    assert!(
        engine.oldest_readable_seqno() > old_snapshot,
        "the store-wide horizon now lies past the snapshot"
    );

    assert_eq!(
        read_at(&engine, key, old_snapshot).expect("point read"),
        Some(b"v1".to_vec())
    );
    let borrowed = engine
        .with_snapshot_value(&old_snapshot, Partition::Node, key, |v| {
            v.map(<[u8]>::to_vec)
        })
        .expect("borrowed read");
    assert_eq!(borrowed, Some(b"v1".to_vec()));
    let mut batched = Vec::new();
    engine
        .snapshot_multi_get_each::<StorageError>(
            &old_snapshot,
            Partition::Node,
            &[key],
            None,
            |_, v| {
                batched.push(v.map(|v| v.as_bytes().to_vec()));
                Ok(())
            },
        )
        .expect("batched read");
    assert_eq!(batched, [Some(b"v1".to_vec())]);
    let scanned = engine
        .snapshot_prefix_scan(&old_snapshot, Partition::Node, b"node:00:")
        .expect("prefix read");
    assert_eq!(scanned.len(), 1);
    assert_eq!(&scanned[0].1[..], b"v1");

    // The cleared partition itself refuses the snapshot.
    assert!(matches!(
        read_in(&engine, Partition::EdgeProp, b"ep:other", old_snapshot),
        Err(StorageError::SnapshotOutsideRetention { .. })
    ));
    drop(pin);
}

/// An oracle engine configured with no time-travel window, the setting in
/// which nothing but the pins and the snapshot rule hold the watermark back,
/// and whose snapshots step behind an unapplied commit at once.
fn windowless_engine(base: u64) -> (StorageEngine, Arc<TimestampOracle>, TempDir) {
    let (engine, oracle, dir) = oracle_engine(base);
    engine.set_retention_window(Duration::ZERO);
    engine.set_snapshot_wait_ms(0);
    (engine, oracle, dir)
}

/// Register a commit that has its timestamp but has not applied, the way a
/// transaction's commit holds one between admission and local apply.
fn commit_in_flight<'e>(
    engine: &'e StorageEngine,
    oracle: &TimestampOracle,
    key: &[u8],
) -> (u64, crate::engine::pending::Admission<'e>) {
    engine
        .pending_commits()
        .admit_allocated(
            || oracle.next().as_raw(),
            vec![(Partition::Node, key.to_vec())],
            Vec::new(),
            None,
        )
        .expect("admit")
}

/// With nothing pinned, the watermark must not rise above the snapshot the
/// engine hands out. A snapshot stops below the oldest commit still in flight,
/// so the clock is not the right ceiling: the commit has taken a number the
/// snapshot excludes. A watermark that follows the clock leaves every reader
/// just handed a snapshot unable to pin it, and its commit refused with
/// `SnapshotOutsideRetention` although it asked for the latest state.
#[test]
fn an_unpinned_watermark_stays_at_or_below_the_snapshot_handed_out() {
    let base = future_base();
    let (engine, oracle, _dir) = windowless_engine(base);
    put_at(&engine, b"node:00:00000001", b"v", base + 1_000);

    let (commit_ts, in_flight) = commit_in_flight(&engine, &oracle, b"node:00:00000002");
    let snapshot = engine.snapshot();
    assert_eq!(
        snapshot, commit_ts,
        "the snapshot excludes the unapplied commit"
    );

    engine.advance_gc_watermark();
    assert!(
        engine.gc_watermark() <= snapshot,
        "watermark {} above the snapshot {snapshot} the engine just handed out",
        engine.gc_watermark()
    );
    assert!(
        engine.pin_snapshot_at(snapshot).is_some(),
        "a snapshot the engine handed out can be pinned"
    );
    drop(in_flight);
}

/// A transaction opened at the latest state holds its snapshot from the moment
/// it is taken. Taking the snapshot and pinning it as two steps leaves a gap:
/// the commit the snapshot stepped behind can land in between, the snapshot
/// floor rises past it, and any pin released elsewhere lets the watermark
/// follow, so the pin that comes next is refused.
#[test]
fn a_transaction_begun_at_the_latest_state_keeps_its_snapshot() {
    let base = future_base();
    let (engine, oracle, _dir) = windowless_engine(base);
    let key = b"node:00:00000001";
    put_at(&engine, key, b"old", base + 1_000);

    let (commit_ts, in_flight) = commit_in_flight(&engine, &oracle, key);
    // Some other reader's pin is released meanwhile, which republishes the
    // watermark while the commit is still in flight.
    engine.advance_gc_watermark();
    let txn = crate::engine::transaction::Transaction::begin(
        &engine,
        Some(&oracle),
        Timestamp::from_raw(commit_ts),
    );
    let snapshot = txn.snapshot().expect("begun at a snapshot");
    assert_eq!(snapshot, commit_ts, "begun behind the unapplied commit");

    // The commit lands and the node moves on, as it does under any load.
    put_at(&engine, key, b"new", commit_ts);
    drop(in_flight);
    let other = engine.pin_snapshot_at(engine.snapshot()).expect("pin");
    drop(other);
    engine.advance_gc_watermark();

    assert!(
        engine.gc_watermark() <= snapshot,
        "watermark {} passed the snapshot {snapshot} a live transaction reads at",
        engine.gc_watermark()
    );
    assert_eq!(
        read_at(&engine, key, snapshot).expect("still readable"),
        Some(b"old".to_vec())
    );
    drop(txn);
}

/// A transaction that reads at a timestamp covering a commit still in flight
/// misses that commit, and if the commit lands before this one registers,
/// nothing tells them apart but validation. Validation has to refuse: the
/// value this transaction computed came from a state the landed commit had
/// already replaced.
///
/// This is the shape of a statement that reads at the timestamp it was given
/// rather than at the engine's complete snapshot.
#[test]
fn a_read_that_missed_a_commit_in_flight_is_refused_when_it_writes() {
    let base = future_base();
    let (engine, oracle, _dir) = oracle_engine(base);
    let key = b"node:00:00000001";
    put_at(&engine, key, b"0", base + 1_000);

    let (landing_ts, in_flight) = commit_in_flight(&engine, &oracle, key);
    let read_ts = oracle.next();
    assert!(
        read_ts.as_raw() > landing_ts,
        "the read covers the commit in flight"
    );
    let mut txn = crate::engine::transaction::Transaction::new(
        &engine,
        Some(&oracle),
        read_ts,
        Some(read_ts.as_raw()),
    );
    assert_eq!(
        txn.get(Partition::Node, key).expect("read").as_deref(),
        Some(&b"0"[..]),
        "the commit in flight is not visible yet"
    );

    // The commit lands before this transaction registers its own write.
    put_at(&engine, key, b"1", landing_ts);
    drop(in_flight);

    txn.put(Partition::Node, key, b"1").expect("stage");
    let wc = coordinode_core::txn::write_concern::WriteConcern::majority();
    let ctx = crate::engine::transaction::CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    assert!(
        txn.commit(&ctx).is_err(),
        "a write computed from a state a landed commit replaced must be refused"
    );
}

/// The hold taken while a snapshot is chosen is gone once the snapshot is
/// pinned. A hold left behind would keep the watermark at the point the
/// reader started for as long as the engine runs.
#[test]
fn choosing_a_snapshot_leaves_no_hold_behind() {
    let base = future_base();
    let (engine, _oracle, _dir) = windowless_engine(base);
    put_at(&engine, b"node:00:00000001", b"v", base + 1_000);

    let (_, pin) = engine.pin_latest_snapshot();
    drop(pin.expect("pinned"));
    put_at(&engine, b"node:00:00000001", b"w", base + 2_000);
    engine.advance_gc_watermark();

    assert_eq!(
        engine.gc_watermark(),
        engine.snapshot(),
        "nothing is pinned, so the watermark reaches the latest complete snapshot"
    );
}

/// Only the release of the oldest pin moves the watermark. A younger pin
/// going away leaves the minimum where it was; the oldest going away lets it
/// advance to what is still pinned, or to the latest snapshot.
#[test]
fn only_the_oldest_release_moves_the_watermark() {
    let base = future_base();
    let (engine, _oracle, _dir) = windowless_engine(base);
    put_at(&engine, b"node:00:00000001", b"v", base + 1_000);
    let (older, older_pin) = engine.pin_latest_snapshot();
    put_at(&engine, b"node:00:00000001", b"w", base + 2_000);
    let (younger, younger_pin) = engine.pin_latest_snapshot();
    assert!(older < younger);
    let held = engine.gc_watermark();
    assert!(held <= older);

    drop(younger_pin);
    assert_eq!(
        engine.gc_watermark(),
        held,
        "a younger release moves nothing"
    );

    drop(older_pin);
    assert_eq!(
        engine.gc_watermark(),
        engine.snapshot(),
        "the oldest release lets the watermark reach the latest snapshot"
    );
}

/// Setting the snapshot a transaction already reads at keeps its pin; setting
/// one below the watermark is refused a pin rather than being given one that
/// protects nothing; adopting a snapshot with its pin keeps that pin.
#[test]
fn a_transaction_keeps_or_is_refused_its_pin_as_the_snapshot_changes() {
    let base = future_base();
    let (engine, oracle, _dir) = windowless_engine(base);
    put_at(&engine, b"node:00:00000001", b"v", base + 1_000);

    let mut txn =
        crate::engine::transaction::Transaction::begin(&engine, Some(&oracle), oracle.next());
    let view = txn.snapshot();
    txn.set_snapshot(view);
    assert!(txn.snapshot_pinned(), "the same snapshot keeps its pin");

    // Everything the transaction pinned is released, and the node moves on.
    txn.set_snapshot(None);
    put_at(&engine, b"node:00:00000001", b"w", base + 2_000);
    engine.advance_gc_watermark();
    let below = engine.gc_watermark() - 1;
    txn.set_snapshot(Some(below));
    assert!(
        !txn.snapshot_pinned(),
        "a snapshot below the watermark is not given a pin"
    );

    let (latest, pin) = engine.pin_latest_snapshot();
    txn.adopt_snapshot(latest, pin);
    assert_eq!(txn.snapshot(), Some(latest));
    assert!(txn.snapshot_pinned(), "an adopted snapshot keeps its pin");
}

/// Under concurrent commits every transaction begun at the latest state gets
/// its snapshot pinned. Taking the snapshot and then pinning it lets a commit
/// land in between: the floor rises past the snapshot, the next release
/// publishes it, and the pin is refused. Only concurrency opens that gap, so
/// this drives it with writers landing commits while readers begin.
#[test]
fn every_transaction_begun_under_concurrent_commits_is_pinned() {
    let base = future_base();
    let (engine, oracle, _dir) = windowless_engine(base);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let unpinned = std::sync::atomic::AtomicUsize::new(0);
    const READERS: usize = 4;
    const WRITERS: usize = 4;
    const BEGINS_PER_READER: usize = 20_000;

    std::thread::scope(|s| {
        for w in 0..WRITERS {
            let (engine, oracle, stop) = (&engine, &oracle, &stop);
            s.spawn(move || {
                let key = format!("node:00:{w:08}").into_bytes();
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let (ts, in_flight) = commit_in_flight(engine, oracle, &key);
                    put_at(engine, &key, b"v", ts);
                    drop(in_flight);
                    engine.advance_gc_watermark();
                }
            });
        }
        let readers: Vec<_> = (0..READERS)
            .map(|_| {
                let (engine, oracle, unpinned) = (&engine, &oracle, &unpinned);
                s.spawn(move || {
                    for _ in 0..BEGINS_PER_READER {
                        let txn = crate::engine::transaction::Transaction::begin(
                            engine,
                            Some(oracle),
                            oracle.next(),
                        );
                        if !txn.snapshot_pinned() {
                            unpinned.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                })
            })
            .collect();
        for reader in readers {
            reader.join().expect("reader");
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });

    assert_eq!(
        unpinned.into_inner(),
        0,
        "transactions begun at the latest state whose snapshot could not be pinned"
    );
}
