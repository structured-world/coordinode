//! Integration tests for embedded oplog-journal crash recovery.
//!
//! These validate the full round-trip an embedded engine performs:
//!   open_embedded → oplog_append + apply → drop (simulated crash) →
//!   open_embedded → verify the un-flushed tail is replayed from the journal.
//!
//! They mimic `OwnedLocalProposalPipeline`: a commit_ts is drawn from the
//! oracle and the proposal goes through `commit_journaled`, the same call the
//! real pipeline makes (journal, then apply at that ts with the coverage
//! marker). The recovery rule under test is per-partition coverage: an entry
//! is replayed into a partition iff that partition's record lacks its index.

use std::sync::Arc;

use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_core::txn::timestamp::TimestampOracle;
use lsm_tree::AbstractTree;
use tempfile::TempDir;

use super::{CrashKind, Deployment, LocalSync, LocalWrite, StorageEngine};
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::partition::Partition;
use crate::engine::scope::{NamespaceId, TreeId};
use crate::error::{StorageError, StorageResult};
use coordinode_core::txn::write_concern::Journal;

mod columnar_handoff;
mod journal_tail;
mod lost_member_records;
mod member_checkpoint;
mod purged_journal;
mod records_transfer;
mod unjournalled_commit;

/// A persistent (oplog-eligible) single-endpoint config rooted at `dir`.
fn durable_cfg(dir: &TempDir) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

/// Write a batch the way the embedded pipeline does: draw a commit_ts from the
/// oracle, journal the mutations at that ts in the store's namespace (unless
/// they name theirs), then apply them all at that ts. Returns the commit_ts.
fn write_batch(
    engine: &StorageEngine,
    oracle: &Arc<TimestampOracle>,
    mutations: &[Mutation],
) -> u64 {
    let commit_ts = oracle.next().as_raw();
    let unit = if matches!(mutations.first(), Some(Mutation::Namespace(_))) {
        mutations.to_vec()
    } else {
        crate::engine::scope::store_unit(mutations.iter().cloned())
    };
    engine
        .commit_journaled(&unit, commit_ts)
        .expect("commit_journaled");
    commit_ts
}

#[test]
fn embedded_engine_has_journal_on_durable_endpoint() {
    let dir = TempDir::new().expect("temp dir");
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle).expect("open");
    assert!(
        engine.has_journal(),
        "a Durable endpoint must get a retained oplog journal"
    );
}

/// Segment files under `root`, at any depth.
fn journal_segments(root: &std::path::Path) -> usize {
    std::fs::read_dir(root).map_or(0, |entries| {
        entries
            .filter_map(Result::ok)
            .map(|e| {
                let path = e.path();
                if path.is_dir() {
                    journal_segments(&path)
                } else {
                    usize::from(
                        path.file_name()
                            .and_then(std::ffi::OsStr::to_str)
                            .is_some_and(|n| n.starts_with("oplog-") && n.ends_with(".bin")),
                    )
                }
            })
            .sum()
    })
}

/// The embedded journal takes its segment rotation from the storage
/// configuration: it was opened with fixed defaults, so the operator's oplog
/// settings never reached it.
#[test]
fn the_embedded_journal_rotates_by_the_storage_configuration() {
    let dir = TempDir::new().expect("temp dir");
    let mut config = durable_cfg(&dir);
    config.oplog_segment_max_entries = 2;
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&config, oracle.clone()).expect("open");
    for i in 0..5u8 {
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Put {
                partition: PartitionId::Node,
                key: vec![b'k', i],
                value: vec![i],
            }],
        );
    }
    assert!(
        journal_segments(dir.path()) >= 3,
        "5 entries at 2 per segment need at least three segments, found {}",
        journal_segments(dir.path())
    );
}

#[test]
fn put_survives_crash_via_journal_replay() {
    let dir = TempDir::new().expect("temp dir");

    // Step 1: journal + apply, then "crash" (drop without persist).
    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).expect("open");
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:00:0001".to_vec(),
                value: b"survives".to_vec(),
            }],
        );
        // Drop without persist() — memtable lost, only the oplog has the write.
    }

    // Step 2: reopen — recovery must replay the journalled Put.
    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle).expect("reopen");
        let val = engine.get(Partition::Node, b"node:00:0001").expect("get");
        assert_eq!(
            val.as_deref(),
            Some(b"survives".as_slice()),
            "journal replay must restore an un-flushed Put"
        );
    }
}

#[test]
fn multi_partition_entry_replays_as_one_batch_at_its_ts() {
    // One journal entry spanning three partitions and a merge operand must
    // come back from replay exactly as it was committed: every op visible at a
    // snapshot one past the entry's ts, none of them at the ts itself, on
    // every partition. This pins the single-seqno MVCC contract across a
    // crash: a replayed entry is as atomic to a reader as a live one.
    let dir = TempDir::new().expect("temp dir");
    let mutations = [
        Mutation::Put {
            partition: PartitionId::Node,
            key: b"node:00:0007".to_vec(),
            value: b"n".to_vec(),
        },
        Mutation::Put {
            partition: PartitionId::Schema,
            key: b"schema:label:Anchor".to_vec(),
            value: b"{}".to_vec(),
        },
        Mutation::Merge {
            partition: PartitionId::Adj,
            key: b"adj:R:out:7".to_vec(),
            operand: crate::engine::merge::encode_add(9),
        },
        Mutation::Put {
            partition: PartitionId::Node,
            key: b"node:00:0008".to_vec(),
            value: b"m".to_vec(),
        },
    ];

    let commit_ts = {
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).expect("open");
        write_batch(&engine, &oracle, &mutations)
        // Drop without persist(): only the oplog holds the entry.
    };

    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle).expect("reopen");
    let probes: [(Partition, &[u8]); 4] = [
        (Partition::Node, b"node:00:0007"),
        (Partition::Schema, b"schema:label:Anchor"),
        (Partition::Adj, b"adj:R:out:7"),
        (Partition::Node, b"node:00:0008"),
    ];
    for (part, key) in probes {
        assert_eq!(
            engine.snapshot_get(&commit_ts, part, key).expect("get"),
            None,
            "{}:{}: nothing of the entry is visible before its ts",
            part.name(),
            String::from_utf8_lossy(key)
        );
        assert!(
            engine
                .snapshot_get(&(commit_ts + 1), part, key)
                .expect("get")
                .is_some(),
            "{}:{}: every op of the entry is visible at its ts after replay",
            part.name(),
            String::from_utf8_lossy(key)
        );
    }
}

#[test]
fn delete_survives_crash_via_journal_replay() {
    let dir = TempDir::new().expect("temp dir");

    // Step 1: write a value and make it durable (flushed to SST).
    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).expect("open");
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:00:0002".to_vec(),
                value: b"to-delete".to_vec(),
            }],
        );
        engine.persist().expect("persist");

        // Now journal a Delete but do NOT persist — it lives only in the oplog.
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Delete {
                partition: PartitionId::Node,
                key: b"node:00:0002".to_vec(),
            }],
        );
        // Crash.
    }

    // Step 2: reopen — the Delete must be replayed over the durable Put.
    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle).expect("reopen");
        let val = engine.get(Partition::Node, b"node:00:0002").expect("get");
        assert_eq!(
            val, None,
            "journal replay must restore an un-flushed Delete over flushed data"
        );
    }
}

#[test]
fn already_flushed_entries_are_not_replayed_over_newer_state() {
    // The critical no-double-apply guarantee: an entry whose data is already
    // durable in SST (entry.ts <= partition persisted seqno) must be SKIPPED on
    // recovery, while a later un-flushed entry to the same key IS replayed.
    let dir = TempDir::new().expect("temp dir");

    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).expect("open");

        // A: durable (flushed). Its journal entry stays retained.
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:00:0003".to_vec(),
                value: b"v1-durable".to_vec(),
            }],
        );
        engine.persist().expect("persist A");

        // B: overwrite the same key, NOT flushed — only in the oplog.
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:00:0003".to_vec(),
                value: b"v2-journalled".to_vec(),
            }],
        );
        // Crash.
    }

    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle).expect("reopen");
        let val = engine.get(Partition::Node, b"node:00:0003").expect("get");
        // Recovery skips the already-durable A (ts <= persisted) and replays
        // only B, so the final value is B — never a stale resurrection of A.
        assert_eq!(
            val.as_deref(),
            Some(b"v2-journalled".as_slice()),
            "recovery must skip flushed entries and replay only the un-flushed tail"
        );
    }
}

#[test]
fn merge_replayed_once_not_doubled() {
    // A merge that is durable must be skipped on recovery (not re-applied),
    // while an un-flushed merge must be replayed exactly once. Posting-list
    // merges on Adj are additive, so a double-apply would be observable as a
    // duplicated edge — here we assert the recovered value byte-matches a
    // single clean application.
    let dir = TempDir::new().expect("temp dir");
    let operand = crate::engine::merge::encode_add(9);

    // Reference: a clean single application (no crash) for byte comparison.
    let reference = {
        let ref_dir = TempDir::new().expect("temp dir");
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&ref_dir), oracle.clone()).expect("open");
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Merge {
                partition: PartitionId::Adj,
                key: b"adj:00:0008".to_vec(),
                operand: operand.clone(),
            }],
        );
        engine.persist().expect("persist");
        engine
            .get(Partition::Adj, b"adj:00:0008")
            .expect("get")
            .map(|v| v.to_vec())
    };

    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).expect("open");
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Merge {
                partition: PartitionId::Adj,
                key: b"adj:00:0008".to_vec(),
                operand: operand.clone(),
            }],
        );
        // Crash without persist — the merge lives only in the oplog.
    }

    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle).expect("reopen");
        let recovered = engine
            .get(Partition::Adj, b"adj:00:0008")
            .expect("get")
            .map(|v| v.to_vec());
        assert_eq!(
            recovered, reference,
            "a replayed merge must apply exactly once (byte-identical to a single clean apply)"
        );
    }
}

/// A store whose "power" can be cut: writes go through a fault injector over a
/// crash simulator. Dropping an engine flushes its memtables, so a plain drop
/// is a clean shutdown, not a crash; [`PowerRig::cut`] first makes every write
/// and sync fail, so that last flush never reaches the disk, then rolls every
/// file back to its last fsync.
struct PowerRig {
    dir: TempDir,
    crash: Arc<lsm_tree::fs::CrashFs>,
    faults: Arc<lsm_tree::fs::FaultInjector>,
    fs: Arc<dyn lsm_tree::fs::Fs>,
}

impl PowerRig {
    fn new() -> Self {
        let dir = TempDir::new().expect("temp dir");
        let crash = Arc::new(lsm_tree::fs::CrashFs::new(lsm_tree::fs::StdFs));
        let faults = Arc::new(lsm_tree::fs::FaultInjector::new());
        let fs: Arc<dyn lsm_tree::fs::Fs> = Arc::new(lsm_tree::fs::FaultFs::with_injector(
            lsm_tree::fs::CrashFs::clone(&crash),
            Arc::clone(&faults),
        ));
        Self {
            dir,
            crash,
            faults,
            fs,
        }
    }

    fn config(&self) -> StorageConfig {
        let mut config = durable_cfg(&self.dir).with_fs(Arc::clone(&self.fs));
        // Volatile commits stay unsynced until a test syncs them, so a cut
        // finds them where the test left them.
        config.volatile_flush_interval_ms = 60_000;
        config
    }

    fn open(&self) -> (StorageEngine, Arc<TimestampOracle>) {
        self.open_with(&self.config())
    }

    fn open_with(&self, config: &StorageConfig) -> (StorageEngine, Arc<TimestampOracle>) {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(config, oracle.clone()).expect("open");
        (engine, oracle)
    }

    /// Open the store as a group member opens it: its log is a consensus
    /// log, so its own records go to the member-local journal.
    fn open_group(&self, config: &StorageConfig) -> StorageResult<StorageEngine> {
        StorageEngine::open_with_oracle(config, Arc::new(TimestampOracle::new()))
    }

    /// Lose power: nothing written from now on is durable, the engine goes
    /// away, and every file falls back to what was fsynced before the cut,
    /// the journal's unsynced tail included.
    fn cut<E: core::ops::Deref<Target = Deployment>>(&self, engine: E) {
        let journal = engine.journal_crash_point(CrashKind::PowerCut);
        self.stop(engine);
        cut_journal(journal);
        self.crash.crash();
    }

    /// Kill the process: what it handed to the operating system stays, its
    /// own buffers (the journal's among them) are lost.
    fn kill<E: core::ops::Deref<Target = Deployment>>(&self, engine: E) {
        let journal = engine.journal_crash_point(CrashKind::Kill);
        self.stop(engine);
        cut_journal(journal);
    }

    /// Take `engine` away with every table write refused, so the flush its
    /// drop attempts never lands.
    fn stop<E: core::ops::Deref<Target = Deployment>>(&self, engine: E) {
        use lsm_tree::fs::{Fault, FaultOp, FaultRule};
        let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
        for op in [
            FaultOp::Open,
            FaultOp::Write,
            FaultOp::SyncAll,
            FaultOp::SyncData,
            FaultOp::Rename,
        ] {
            self.faults.arm(FaultRule::new(op, refuse));
        }
        drop(engine);
        self.faults.clear();
    }
}

/// Cut the journal segment a crash leaves short back to `point`, after the
/// engine that wrote it is gone (its drop syncs and seals the segment, which
/// the crash never let happen).
fn cut_journal(point: Option<(std::path::PathBuf, u64)>) {
    if let Some((path, len)) = point {
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_len(len))
            .expect("cut the journal segment");
    }
}

/// Journal and apply `mutations` at an explicit `commit_ts`, the way a late
/// finalize does: the timestamp was reserved earlier than a commit that
/// already landed, so the physical apply follows a larger timestamp.
fn write_batch_at(engine: &StorageEngine, mutations: &[Mutation], commit_ts: u64) {
    engine
        .commit_journaled(
            &crate::engine::scope::store_unit(mutations.iter().cloned()),
            commit_ts,
        )
        .expect("commit_journaled");
}

#[test]
fn late_finalize_behind_a_flushed_newer_commit_survives_a_crash() {
    // T100 reserves its timestamp first; T200 commits and reaches an SST;
    // then T100 finalizes into the memtable only. A partition's highest
    // persisted seqno is now 200, so a recovery that trusts it as coverage
    // skips T100 and loses an acknowledged write.
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        let t100 = oracle.next().as_raw();
        let t200 = oracle.next().as_raw();
        write_batch_at(
            &engine,
            &[Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:00:0200".to_vec(),
                value: b"t200".to_vec(),
            }],
            t200,
        );
        engine.persist().expect("persist t200");
        write_batch_at(
            &engine,
            &[Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:00:0100".to_vec(),
                value: b"t100".to_vec(),
            }],
            t100,
        );
        // Power loss: T100 is only in the journal.
        rig.cut(engine);
    }

    let (engine, _) = rig.open();
    assert_eq!(
        engine
            .get(Partition::Node, b"node:00:0100")
            .expect("get")
            .as_deref(),
        Some(b"t100".as_slice()),
        "the late-finalized commit must be replayed"
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:00:0200")
            .expect("get")
            .as_deref(),
        Some(b"t200".as_slice()),
        "the flushed newer commit must survive"
    );
}

/// A conditional registry write decided at apply comes back with the same
/// outcome after a power cut: lost with its memtable, the journal replays
/// it against the same registry it first saw, so it lands again; on disk
/// already, it is not decided again over the state it produced.
#[test]
fn a_conditional_registry_write_keeps_its_outcome_across_a_crash() {
    use coordinode_core::txn::proposal::MetadataCommand;
    let rig = PowerRig::new();
    let conditional = |expect: Option<&[u8]>, put: &[u8]| {
        vec![Mutation::Command(
            MetadataCommand::ConditionalRegistryWrite {
                expect: vec![(b"consumer:c".to_vec(), expect.map(<[u8]>::to_vec))],
                put: vec![(b"consumer:c".to_vec(), put.to_vec())],
            },
        )]
    };
    let record = |engine: &StorageEngine| {
        engine
            .get(Partition::Registry, b"consumer:c")
            .expect("read")
            .map(|v| v.to_vec())
    };
    {
        let (engine, oracle) = rig.open();
        write_batch(&engine, &oracle, &conditional(None, b"live"));
        engine.persist().expect("persist the first");
        write_batch(&engine, &oracle, &conditional(Some(b"live"), b"ended"));
        rig.cut(engine);
    }
    for _ in 0..2 {
        let (engine, _) = rig.open();
        assert_eq!(
            record(&engine).as_deref(),
            Some(&b"ended"[..]),
            "the replayed write decided as it first did, once"
        );
        engine.persist().expect("persist");
        rig.cut(engine);
    }
}

/// An index entry lost in a power cut together with its generation's first
/// binding is replayed from the journal into a fresh installation of that
/// generation, beside an earlier generation whose installation was already on
/// disk; both read back by their logical keys, also after another reopen,
/// and nothing is stored under a generation's own number.
#[test]
fn an_index_entry_and_its_new_binding_lost_to_a_crash_are_replayed() {
    use coordinode_core::index::encoding::encode_entry_key;
    use coordinode_core::index::identity::GenerationId;
    let rig = PowerRig::new();
    let early = encode_entry_key(GenerationId::from_raw(40), b"\x40a\x00", 1);
    let late = encode_entry_key(GenerationId::from_raw(41), b"\x40b\x00", 2);
    let put = |key: &[u8], value: &[u8]| Mutation::Put {
        partition: PartitionId::Idx,
        key: key.to_vec(),
        value: value.to_vec(),
    };
    {
        let (engine, oracle) = rig.open();
        write_batch_at(&engine, &[put(&early, b"n1")], oracle.next().as_raw());
        engine.persist().expect("persist the first generation");
        write_batch_at(&engine, &[put(&late, b"n2")], oracle.next().as_raw());
        // Power loss: the second generation's binding and entry were only in
        // the memtable; its commit is in the journal.
        rig.cut(engine);
    }
    for round in ["replayed", "reopened"] {
        let (engine, _) = rig.open();
        for (key, value) in [(&early, b"n1"), (&late, b"n2")] {
            assert_eq!(
                engine.get(Partition::Idx, key).expect("get").as_deref(),
                Some(value.as_slice()),
                "{round}"
            );
        }
        let installations = engine.installations().expect("installations").current();
        let (Some(a), Some(b)) = (
            installations.installation(40),
            installations.installation(41),
        ) else {
            panic!("{round}: both generations bound");
        };
        assert_ne!(a, b, "{round}");
        engine.persist().expect("persist");
    }
}

#[test]
fn late_finalized_merge_is_replayed_exactly_once() {
    // The same late-finalize order with a non-idempotent merge on the key the
    // flushed commit also merged into: skipping it loses an edge, replaying the
    // flushed one as well doubles it. Only exact coverage gets both right.
    let key = b"adj:R:out:42".to_vec();
    let first = crate::engine::merge::encode_add(1);
    let second = crate::engine::merge::encode_add(2);

    // Reference: both operands applied once each, with no crash.
    let reference = {
        let ref_dir = TempDir::new().expect("temp dir");
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&ref_dir), oracle.clone()).expect("open");
        let t100 = oracle.next().as_raw();
        let t200 = oracle.next().as_raw();
        for (operand, ts) in [(&second, t200), (&first, t100)] {
            write_batch_at(
                &engine,
                &[Mutation::Merge {
                    partition: PartitionId::Adj,
                    key: key.clone(),
                    operand: operand.clone(),
                }],
                ts,
            );
        }
        engine.persist().expect("persist");
        engine
            .get(Partition::Adj, &key)
            .expect("get")
            .map(|v| v.to_vec())
    };

    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        let t100 = oracle.next().as_raw();
        let t200 = oracle.next().as_raw();
        write_batch_at(
            &engine,
            &[Mutation::Merge {
                partition: PartitionId::Adj,
                key: key.clone(),
                operand: second.clone(),
            }],
            t200,
        );
        engine.persist().expect("persist t200");
        write_batch_at(
            &engine,
            &[Mutation::Merge {
                partition: PartitionId::Adj,
                key: key.clone(),
                operand: first.clone(),
            }],
            t100,
        );
        rig.cut(engine);
    }

    let (engine, _) = rig.open();
    assert_eq!(
        engine
            .get(Partition::Adj, &key)
            .expect("get")
            .map(|v| v.to_vec()),
        reference,
        "each merge operand must be applied exactly once after recovery"
    );
}

#[test]
fn recovery_twice_in_a_row_applies_each_merge_once() {
    // A recovery that replays the tail and then crashes again before any
    // flush must not apply the tail twice on the second open.
    let key = b"adj:R:out:77".to_vec();
    let operand = crate::engine::merge::encode_add(5);
    let reference = {
        let ref_dir = TempDir::new().expect("temp dir");
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&ref_dir), oracle.clone()).expect("open");
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Merge {
                partition: PartitionId::Adj,
                key: key.clone(),
                operand: operand.clone(),
            }],
        );
        engine.persist().expect("persist");
        engine
            .get(Partition::Adj, &key)
            .expect("get")
            .map(|v| v.to_vec())
    };
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Merge {
                partition: PartitionId::Adj,
                key: key.clone(),
                operand: operand.clone(),
            }],
        );
        rig.cut(engine);
    }
    for _ in 0..2 {
        let (engine, _) = rig.open();
        assert_eq!(
            engine
                .get(Partition::Adj, &key)
                .expect("get")
                .map(|v| v.to_vec()),
            reference,
            "a repeated recovery must not re-apply a covered merge"
        );
        rig.cut(engine);
    }
}

/// Applies a commit's proposal the way the embedded pipeline does: journaled,
/// then applied at its timestamp.
struct JournaledPipeline<'e>(&'e StorageEngine);

impl coordinode_core::txn::proposal::ProposalPipeline for JournaledPipeline<'_> {
    fn propose_and_wait(
        &self,
        proposal: &coordinode_core::txn::proposal::RaftProposal,
    ) -> Result<
        coordinode_core::txn::proposal::ProposalOutcome,
        coordinode_core::txn::proposal::ProposalError,
    > {
        self.0
            .commit_journaled(&proposal.mutations, proposal.commit_ts.as_raw())
            .map(|()| coordinode_core::txn::proposal::ProposalOutcome::local())
            .map_err(|e| coordinode_core::txn::proposal::ProposalError::Storage(e.to_string()))
    }
}

#[test]
fn kept_cardinality_counts_are_replayed_once_after_a_power_cut() {
    // Committed edges whose count changes reached only the journal come back
    // with their counts, once: a count replayed twice, or not at all, would
    // decide every later bound over the node from a wrong number.
    use crate::engine::transaction::{CommitContext, CommitError, Transaction};
    use coordinode_core::graph::cardinality::{
        CardinalityBound, CardinalityDescriptor, CardinalityMeasure, Direction,
        encode_cardinality_profile_key,
    };
    use coordinode_core::graph::edge::{encode_adj_key_forward, encode_adj_key_reverse};
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::schema::definition::{
        EdgeTypeSchema, encode_edge_type_current_revision_key, encode_edge_type_schema_key,
    };
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope, CountTrend};
    use coordinode_core::txn::timestamp::Timestamp;
    use coordinode_core::txn::write_concern::WriteConcern;

    let d = CardinalityDescriptor {
        edge_type: "OWNS".into(),
        direction: Direction::Outgoing,
        measure: CardinalityMeasure::DistinctNeighbours,
        bound: CardinalityBound::AtMostOne,
        schema_generation: 1,
    };
    let wc = WriteConcern::default();
    let commit = |engine: &StorageEngine, txn: &mut Transaction<'_>| -> Result<(), CommitError> {
        let pipeline = JournaledPipeline(engine);
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: Some(&pipeline),
            id_gen: None,
        };
        txn.commit(&ctx).map(|_| ())
    };
    /// A transaction deciding node 1's AT MOST ONE.
    fn begin<'a>(engine: &'a StorageEngine, oracle: &'a TimestampOracle) -> Transaction<'a> {
        let snap = engine.snapshot();
        let mut txn = Transaction::new(engine, Some(oracle), Timestamp::from_raw(snap), Some(snap));
        txn.claim(Claim::new(
            ClaimScope::Incident {
                node: NodeId::from_raw(1),
                edge_type: "OWNS".to_string(),
                direction: Direction::Outgoing,
            },
            ClaimPredicate::CardinalityBound {
                measure: CardinalityMeasure::DistinctNeighbours,
                bound: CardinalityBound::AtMostOne,
                trend: CountTrend::Grows,
            },
            0,
        ));
        txn
    }
    let add = |txn: &mut Transaction<'_>, target: u64| {
        txn.merge_adj_add(&encode_adj_key_forward("OWNS", NodeId::from_raw(1)), target);
        txn.merge_adj_add(&encode_adj_key_reverse("OWNS", NodeId::from_raw(target)), 1);
    };
    let kept = |engine: &StorageEngine| {
        engine
            .get(Partition::Counter, &d.counter_key(NodeId::from_raw(1)))
            .expect("read count")
            .map(|bytes| crate::engine::merge::decode_counter(&bytes).expect("decode"))
    };

    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        let mut schema = EdgeTypeSchema::new("OWNS");
        schema.declare_cardinality(d.clone()).expect("declare");
        let mut definition = Transaction::new(
            &engine,
            Some(&oracle),
            Timestamp::from_raw(engine.snapshot()),
            Some(engine.snapshot()),
        );
        for (key, value) in [
            (
                encode_edge_type_schema_key("OWNS", 1),
                schema.to_msgpack().expect("encode"),
            ),
            (
                encode_edge_type_current_revision_key("OWNS"),
                1u64.to_be_bytes().to_vec(),
            ),
            (
                encode_cardinality_profile_key("OWNS"),
                schema
                    .cardinality_profile()
                    .expect("profile")
                    .to_msgpack()
                    .expect("encode"),
            ),
        ] {
            definition
                .put(Partition::Schema, &key, &value)
                .expect("stage");
        }
        commit(&engine, &mut definition).expect("define");
        let snap = engine.snapshot();
        let mut cover = Transaction::new(
            &engine,
            Some(&oracle),
            Timestamp::from_raw(snap),
            Some(snap),
        );
        crate::engine::cardinality::rebuild(&mut cover, &d).expect("rebuild");
        commit(&engine, &mut cover).expect("cover");
        engine.persist().expect("persist the definition");

        // The edge and its count change reach only the journal.
        let mut first = begin(&engine, &oracle);
        add(&mut first, 2);
        commit(&engine, &mut first).expect("first edge");
        assert_eq!(kept(&engine), Some(1));
        rig.cut(engine);
    }

    for _ in 0..2 {
        let (engine, oracle) = rig.open();
        assert_eq!(kept(&engine), Some(1), "the count is back, once");
        let mut second = begin(&engine, &oracle);
        add(&mut second, 3);
        assert!(
            matches!(
                commit(&engine, &mut second),
                Err(CommitError::InvariantRefused { .. })
            ),
            "the recovered count still holds the bound"
        );
        rig.cut(engine);
    }
}

#[test]
fn late_finalized_point_and_range_batch_survives_a_crash() {
    // One entry carrying a range delete and a put, finalized behind a flushed
    // newer commit: after the crash the range delete must still hide the rows
    // it covered, and the put must be back.
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        let t_seed = oracle.next().as_raw();
        write_batch_at(
            &engine,
            &[
                Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:00:r1".to_vec(),
                    value: b"doomed".to_vec(),
                },
                Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:00:r2".to_vec(),
                    value: b"doomed".to_vec(),
                },
            ],
            t_seed,
        );
        engine.persist().expect("persist seed");
        let t100 = oracle.next().as_raw();
        let t200 = oracle.next().as_raw();
        write_batch_at(
            &engine,
            &[Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:00:0200".to_vec(),
                value: b"t200".to_vec(),
            }],
            t200,
        );
        engine.persist().expect("persist t200");
        write_batch_at(
            &engine,
            &[
                Mutation::RemoveRange {
                    partition: PartitionId::Node,
                    start: b"node:00:r".to_vec(),
                    end: b"node:00:s".to_vec(),
                },
                Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:00:0100".to_vec(),
                    value: b"t100".to_vec(),
                },
            ],
            t100,
        );
        rig.cut(engine);
    }

    let (engine, _) = rig.open();
    for key in [b"node:00:r1".as_slice(), b"node:00:r2"] {
        assert_eq!(
            engine.get(Partition::Node, key).expect("get"),
            None,
            "{}: the late-finalized range delete must be replayed",
            String::from_utf8_lossy(key)
        );
    }
    assert_eq!(
        engine
            .get(Partition::Node, b"node:00:0100")
            .expect("get")
            .as_deref(),
        Some(b"t100".as_slice()),
        "the put in the same entry must be replayed"
    );
}

#[test]
fn an_entry_flushed_in_one_partition_is_replayed_only_into_the_other() {
    // One entry merges into Adj and Counter; Adj reaches an SST on its own
    // while Counter's memtable is lost. Recovery must re-apply the entry to
    // Counter only: skipping it loses the delta, replaying it into Adj too
    // doubles the edge.
    let adj_key = b"adj:R:out:9".to_vec();
    let counter_key = b"counter:degree:9".to_vec();
    let entry = [
        Mutation::Merge {
            partition: PartitionId::Adj,
            key: adj_key.clone(),
            operand: crate::engine::merge::encode_add(3),
        },
        Mutation::Merge {
            partition: PartitionId::Counter,
            key: counter_key.clone(),
            operand: crate::engine::merge::encode_counter_delta(1),
        },
    ];
    let reference = {
        let ref_dir = TempDir::new().expect("temp dir");
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&ref_dir), oracle.clone()).expect("open");
        write_batch(&engine, &oracle, &entry);
        (
            engine.get(Partition::Adj, &adj_key).expect("get adj"),
            engine
                .get(Partition::Counter, &counter_key)
                .expect("get counter"),
        )
    };

    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        write_batch(&engine, &oracle, &entry);
        let adj = engine.tree(Partition::Adj).expect("adj tree");
        adj.flush_active_memtable(0).expect("flush adj alone");
        // On disk before the cut: the barrier a journaled store's flushes
        // wait for.
        adj.persist_flushes().expect("persist adj alone");
        rig.cut(engine);
    }

    let (engine, _) = rig.open();
    assert_eq!(
        (
            engine.get(Partition::Adj, &adj_key).expect("get adj"),
            engine
                .get(Partition::Counter, &counter_key)
                .expect("get counter"),
        ),
        reference,
        "each partition must hold the entry exactly once after recovery"
    );
}

#[test]
fn folded_coverage_survives_a_crash_and_later_entries_replay_once() {
    // A purge folds the applied prefix into every tree's base and removes the
    // markers under it. Entries below the fold are covered by the base alone;
    // an entry after it is covered by nothing on disk and is replayed, once.
    let key = b"counter:degree:77".to_vec();
    let delta = |d| Mutation::Merge {
        partition: PartitionId::Counter,
        key: key.clone(),
        operand: crate::engine::merge::encode_counter_delta(d),
    };
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        for _ in 0..3 {
            write_batch(&engine, &oracle, &[delta(1)]);
        }
        // Keeps every segment (inside the window) but folds and persists.
        engine.oplog_purge_expired(0, u64::MAX).expect("purge");
        write_batch(&engine, &oracle, &[delta(10)]);
        rig.cut(engine);
    }
    for _ in 0..2 {
        let (engine, _) = rig.open();
        let value = engine
            .get(Partition::Counter, &key)
            .expect("get")
            .expect("counter present");
        assert_eq!(
            crate::engine::merge::decode_counter(&value).expect("decode"),
            13,
            "three folded deltas and one replayed delta, each exactly once"
        );
        rig.cut(engine);
    }
}

/// Every partition tree of `engine` holds no table: nothing it applied has
/// been written to disk outside the journal.
fn holds_no_table(engine: &StorageEngine) -> bool {
    Partition::all()
        .iter()
        .all(|&part| engine.tree(part).expect("tree").table_count() == 0)
}

/// Opening a fresh store writes no table: its coverage base waits in the
/// trees' memtables for their first flush, and a store whose trees hold no
/// table has nothing on disk the journal could disagree with.
#[test]
fn a_fresh_store_opens_without_writing_a_table() {
    let rig = PowerRig::new();
    let (engine, _) = rig.open();
    assert!(
        holds_no_table(&engine),
        "opening a fresh store wrote tables"
    );
    rig.cut(engine);
}

/// A power cut before a fresh store's first table flush keeps every
/// journaled commit: with no table and no coverage record anywhere, the
/// whole journal replays exactly.
#[test]
fn a_power_cut_before_a_fresh_stores_first_flush_keeps_its_commits() {
    let rig = PowerRig::new();
    let (engine, oracle) = rig.open();
    commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Journal);
    rig.cut(engine);
    let (engine, oracle) = rig.open();
    assert_eq!(two_tree_state(&engine, "a"), (true, vec![1]));
    commit_at(&engine, &oracle, &two_tree_commit("b", 2), Journal::Journal);
    rig.cut(engine);
    let (engine, _) = rig.open();
    // Both commits add to the one adjacency list, each exactly once.
    assert_eq!(two_tree_state(&engine, "a"), (true, vec![1, 2]));
    assert_eq!(two_tree_state(&engine, "b"), (true, vec![1, 2]));
    rig.cut(engine);
}

/// Entries replayed at open are not flushed at open: the journal still
/// holds them, so a second power cut replays them again, each once.
#[test]
fn entries_replayed_at_open_stay_in_the_journal() {
    let rig = PowerRig::new();
    let (engine, oracle) = rig.open();
    commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Journal);
    rig.cut(engine);
    let (engine, _) = rig.open();
    assert!(holds_no_table(&engine), "the replay was flushed at open");
    rig.cut(engine);
    let (engine, _) = rig.open();
    assert_eq!(two_tree_state(&engine, "a"), (true, vec![1]));
    rig.cut(engine);
}

/// Writes that land in two partitions make a persist write tables for those
/// two trees only: no derived record of the writes lands anywhere else, and
/// coverage bookkeeping for the journal entries is no reason to write a
/// table for every other partition.
#[test]
fn a_persist_writes_tables_only_for_trees_that_took_writes() {
    let rig = PowerRig::new();
    let (engine, oracle) = rig.open();
    let tables = |engine: &StorageEngine| -> Vec<usize> {
        Partition::all()
            .iter()
            .map(|&part| engine.tree(part).expect("tree").table_count())
            .collect()
    };
    engine.persist().expect("persist");
    let before = tables(&engine);
    for i in 0..300u64 {
        commit_at(
            &engine,
            &oracle,
            &two_tree_commit(&format!("k{i}"), i),
            Journal::Journal,
        );
    }
    engine.persist().expect("persist");
    let after = tables(&engine);
    let written = before.iter().zip(&after).filter(|(b, a)| a > b).count();
    let which: Vec<_> = Partition::all()
        .iter()
        .zip(before.iter().zip(&after))
        .filter(|(_, (b, a))| a > b)
        .map(|(p, _)| p.name())
        .collect();
    assert_eq!(
        which,
        vec!["node", "adj"],
        "trees that got a table: {written} of {}",
        after.len()
    );
    rig.cut(engine);
}

/// A routine coverage fold writes only the trees its entries reached, so the
/// persist after it writes tables for those trees alone; the fold before a
/// purge brings every other tree's base up, and the store reopens over the
/// purged journal with every commit once.
#[test]
fn a_routine_fold_writes_only_the_trees_its_entries_reached() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 512;
    config.oplog_retention_secs = 1;
    // A background merge would take a table back out of the count.
    config.compaction_workers = 0;
    let (engine, oracle) = rig.open_with(&config);
    let tables = |engine: &StorageEngine| -> Vec<usize> {
        Partition::all()
            .iter()
            .map(|&part| engine.tree(part).expect("tree").table_count())
            .collect()
    };
    // The store's own first entry (its namespace's creation) reached the
    // deployment's records: a first fold takes it, so the window measured
    // below holds the commits alone.
    let warm = crate::engine::coverage::FOLD_EVERY;
    for i in 0..warm {
        commit_at(
            &engine,
            &oracle,
            &two_tree_commit(&format!("w{i}"), i),
            Journal::Cache,
        );
    }
    engine.persist().expect("persist");
    let before = tables(&engine);
    let commits = crate::engine::coverage::FOLD_EVERY + 100;
    for i in 0..commits {
        commit_at(
            &engine,
            &oracle,
            &two_tree_commit(&format!("k{i}"), i),
            Journal::Cache,
        );
    }
    engine.persist().expect("persist");
    let after = tables(&engine);
    let written = before.iter().zip(&after).filter(|(b, a)| a > b).count();
    // The two data trees the commits wrote, nothing else.
    assert_eq!(written, 2, "a fold wrote tables for untouched trees");

    let purged = engine
        .oplog_purge_expired(4_000_000_000, u64::MAX)
        .expect("purge");
    assert!(purged > 0, "the journal kept every segment");
    rig.cut(engine);
    let (engine, _) = rig.open_with(&config);
    assert!(two_tree_state(&engine, "k0").0, "the first commit lost");
    assert!(
        two_tree_state(&engine, &format!("k{}", commits - 1)).0,
        "the last commit lost"
    );
    rig.cut(engine);
}

/// A tree lost whole (its folder gone, recreated empty on open) while the
/// journal still holds every entry from the first one is rebuilt by
/// replaying all of them into it; the tree that kept its tables and record
/// takes none of them a second time.
#[test]
fn a_lost_tree_is_rebuilt_from_a_complete_journal() {
    let rig = PowerRig::new();
    let (engine, oracle) = rig.open();
    commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Journal);
    engine.persist().expect("persist");
    commit_at(&engine, &oracle, &two_tree_commit("b", 2), Journal::Journal);
    let adj = rig.config().endpoints[0]
        .path
        .join(crate::engine::scope::store_tree(Partition::Adj).dir());
    rig.cut(engine);
    std::fs::remove_dir_all(&adj).expect("remove the adjacency tree");
    let (engine, _) = rig.open();
    assert_eq!(two_tree_state(&engine, "a"), (true, vec![1, 2]));
    assert_eq!(two_tree_state(&engine, "b"), (true, vec![1, 2]));
    rig.cut(engine);
}

/// A journal segment lost from the middle takes entries no tree covers: the
/// open refuses rather than replay the entries around the hole as if it were
/// not there.
#[test]
fn a_segment_lost_from_the_middle_of_the_journal_is_refused() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    let (engine, oracle) = rig.open_with(&config);
    for i in 0..6u64 {
        commit_at(
            &engine,
            &oracle,
            &two_tree_commit(&format!("k{i}"), i),
            Journal::Journal,
        );
    }
    rig.cut(engine);
    let journal = config.endpoints[0].path.join("oplog").join("0");
    let mut segments: Vec<std::path::PathBuf> = std::fs::read_dir(&journal)
        .expect("journal dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("oplog-") && n.ends_with(".bin"))
        })
        .collect();
    segments.sort();
    assert!(segments.len() >= 3, "segments: {segments:?}");
    std::fs::remove_file(&segments[1]).expect("remove a middle segment");
    let oracle = Arc::new(TimestampOracle::new());
    let refused = StorageEngine::open_embedded(&config, oracle);
    assert!(
        matches!(refused, Err(StorageError::CoverageUnprovable { .. })),
        "a hole in the journal must be refused, got {:?}",
        refused.err()
    );
}

/// A tree lost whole after the journal was purged cannot be rebuilt from
/// what the journal still holds: the open refuses rather than replay part of
/// its history into an empty tree.
#[test]
fn a_lost_tree_behind_a_purged_journal_is_refused() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    config.oplog_retention_secs = 1;
    let (engine, oracle) = rig.open_with(&config);
    for i in 0..6u64 {
        commit_at(
            &engine,
            &oracle,
            &two_tree_commit(&format!("k{i}"), i),
            Journal::Journal,
        );
    }
    let purged = engine
        .oplog_purge_expired(4_000_000_000, u64::MAX)
        .expect("purge");
    assert!(purged > 0, "the journal kept every segment");
    let adj = config.endpoints[0]
        .path
        .join(crate::engine::scope::store_tree(Partition::Adj).dir());
    rig.cut(engine);
    std::fs::remove_dir_all(&adj).expect("remove the adjacency tree");
    let oracle = Arc::new(TimestampOracle::new());
    let refused = StorageEngine::open_embedded(&config, oracle);
    assert!(
        matches!(refused, Err(StorageError::CoverageUnprovable { .. })),
        "a lost tree behind a purged journal must be refused, got {:?}",
        refused.err()
    );
}

/// A group member's own record, put into the Raft tree.
fn member_put(key: &[u8], value: &[u8]) -> LocalWrite {
    LocalWrite::Put {
        partition: Partition::Raft,
        key: key.to_vec(),
        value: value.to_vec(),
    }
}

/// The member-local journal's segment directory under `config`.
fn local_journal_dir(config: &StorageConfig) -> std::path::PathBuf {
    crate::engine::local_journal::LocalJournal::dir(&config.endpoints[0].path)
}

/// A group member's record needed before use (a vote) costs one sync of the
/// member-local journal and no table, and a power cut right after keeps it.
#[test]
fn a_member_record_before_use_costs_one_journal_sync_and_survives_a_power_cut() {
    let rig = PowerRig::new();
    let config = rig.config();
    let engine = rig.open_group(&config).expect("open");
    let syncs = engine.journal_syncs().expect("a member-local journal");
    let flushes = engine.memtable_flushes();
    engine
        .commit_local(vec![member_put(b"vote", b"v1")], LocalSync::BeforeUse)
        .expect("commit");
    assert_eq!(engine.journal_syncs(), Some(syncs + 1), "journal syncs");
    assert_eq!(engine.memtable_flushes(), flushes, "tables written");
    rig.cut(engine);
    let engine = rig.open_group(&config).expect("reopen");
    assert_eq!(
        engine
            .get(Partition::Raft, b"vote")
            .expect("get")
            .as_deref(),
        Some(b"v1".as_slice())
    );
    rig.cut(engine);
}

/// A deferred record a power cut takes is gone and the store reopens; the
/// records written after it reuse no index and survive the next cut.
#[test]
fn a_deferred_member_record_lost_to_a_power_cut_leaves_the_store_openable() {
    let rig = PowerRig::new();
    let config = rig.config();
    let engine = rig.open_group(&config).expect("open");
    engine
        .commit_local(vec![member_put(b"mark", b"m")], LocalSync::Deferred)
        .expect("commit");
    rig.cut(engine);
    let engine = rig.open_group(&config).expect("reopen");
    assert_eq!(engine.get(Partition::Raft, b"mark").expect("get"), None);
    engine
        .commit_local(vec![member_put(b"vote", b"v2")], LocalSync::BeforeUse)
        .expect("commit");
    rig.cut(engine);
    let engine = rig.open_group(&config).expect("reopen");
    assert_eq!(
        engine
            .get(Partition::Raft, b"vote")
            .expect("get")
            .as_deref(),
        Some(b"v2".as_slice())
    );
    rig.cut(engine);
}

/// A flush of a tree holding a deferred record syncs the member-local journal
/// first: a table never holds an entry the journal lost, which would leave
/// the tree covering an index no journal holds and refuse every later open.
#[test]
fn a_tree_flush_syncs_the_member_local_journal_first() {
    let rig = PowerRig::new();
    let config = rig.config();
    let engine = rig.open_group(&config).expect("open");
    // A durable record first, so the deferred one sits in the middle of the
    // journal, where an index lost from it is a hole every tree must cover.
    engine
        .commit_local(vec![member_put(b"z", b"0")], LocalSync::BeforeUse)
        .expect("commit");
    engine
        .commit_local(vec![member_put(b"a", b"1")], LocalSync::Deferred)
        .expect("commit");
    engine.persist_partition(Partition::Raft).expect("flush");
    rig.cut(engine);
    let engine = rig.open_group(&config).expect("reopen");
    assert_eq!(
        engine.get(Partition::Raft, b"a").expect("get").as_deref(),
        Some(b"1".as_slice())
    );
    engine
        .commit_local(vec![member_put(b"b", b"2")], LocalSync::BeforeUse)
        .expect("commit");
    rig.cut(engine);
    let engine = rig
        .open_group(&config)
        .expect("reopen after a later record");
    assert_eq!(
        engine.get(Partition::Raft, b"b").expect("get").as_deref(),
        Some(b"2".as_slice())
    );
    rig.cut(engine);
}

/// Compaction folds and flushes only the trees holding member records, drops
/// the journal segments they cover, and the store reopens over the shortened
/// journal with every record.
#[test]
fn a_compaction_shortens_the_member_local_journal_and_keeps_every_record() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 256;
    // Deferred records alone compact at sixteen intervals: 4096 entries.
    config.local_journal_compact_entries = 256;
    let engine = rig.open_group(&config).expect("open");
    let tables = |engine: &StorageEngine| -> Vec<usize> {
        Partition::all()
            .iter()
            .map(|&part| engine.tree(part).expect("tree").table_count())
            .collect()
    };
    let before = tables(&engine);
    let records = 4096 + 10;
    for i in 0..records {
        let key = format!("r{i}");
        engine
            .commit_local(vec![member_put(key.as_bytes(), b"x")], LocalSync::Deferred)
            .expect("commit");
    }
    let after = tables(&engine);
    let written = before.iter().zip(&after).filter(|(b, a)| a > b).count();
    assert_eq!(
        written, 1,
        "compaction wrote tables for trees without records"
    );
    let segments = std::fs::read_dir(local_journal_dir(&config))
        .expect("journal dir")
        .filter_map(Result::ok)
        .count();
    assert!(segments <= 2, "the compaction left {segments} segments");
    engine
        .commit_local(vec![member_put(b"last", b"y")], LocalSync::BeforeUse)
        .expect("commit");
    rig.cut(engine);
    let engine = rig.open_group(&config).expect("reopen");
    for key in [
        "r0".to_owned(),
        format!("r{}", records - 1),
        "last".to_owned(),
    ] {
        assert!(
            engine
                .get(Partition::Raft, key.as_bytes())
                .expect("get")
                .is_some(),
            "{key} lost"
        );
    }
    rig.cut(engine);
}

/// The rig's store at the smallest hard limit, with nothing flushing in the
/// background: what a flush does here, the open itself does.
fn full_cfg(rig: &PowerRig) -> StorageConfig {
    let mut config = rig.config();
    config.endpoints[0] = config.endpoints[0]
        .clone()
        .with_hard_limit_bytes(crate::engine::config::MIN_HARD_LIMIT_BYTES);
    config.flush_workers = 0;
    config
}

/// 64 KiB no codec shrinks, distinct per `seed`.
fn incompressible(seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..64 << 10)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect()
}

/// What the tests below leave free of the limit: enough for the manifests an
/// open writes, less than the table of [`REPLAYED`] records.
const FREE: u64 = 256 << 10;

/// Records of 64 KiB an open replays: their table takes 384 KiB, twice that
/// charged while it is written, which an open that raised the limit by 1 MiB
/// had room for.
const REPLAYED: u64 = 6;

/// The open's own flush of what it replayed never passes the limit of a store
/// that fits it: with no room for the tables the store opens all the same,
/// keeps the journal of those records and serves them, and the next open with
/// room drains it. Before, an open raised the limit by 1 MiB and the tables
/// went past it.
#[test]
fn an_open_without_room_to_drain_a_member_journal_keeps_it_within_the_limit() {
    let rig = PowerRig::new();
    let dir = &rig.dir;
    let config = full_cfg(&rig);
    let limit = config.endpoints[0].hard_limit_bytes;
    let records = REPLAYED;
    let key = |record: u64| format!("record-{record}").into_bytes();
    {
        let engine = rig.open_group(&config).expect("open");
        for record in 0..records {
            engine
                .commit_local(
                    vec![member_put(&key(record), &incompressible(record))],
                    LocalSync::BeforeUse,
                )
                .expect("commit");
        }
        // Killed: a clean close would flush the records itself.
        rig.kill(engine);
    }
    let scratch = super::tests::leave_free(dir.path(), limit, FREE);
    let journal = super::tests::allocated_under(&local_journal_dir(&config));
    let assert_whole = |engine: &StorageEngine| {
        for record in 0..records {
            let held = engine.get(Partition::Raft, &key(record)).expect("get");
            assert!(
                held.as_deref() == Some(incompressible(record).as_slice()),
                "record {record} is not what was written"
            );
        }
    };

    for _ in 0..2 {
        let engine = StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new()))
            .expect("a store that fits its limit opens");
        let footprint = engine.footprints().get("default").expect("a limit");
        assert!(
            footprint.charged() <= limit,
            "the open passed the limit: {} over {limit}",
            footprint.charged()
        );
        // A drained journal goes only once the tables covering it landed, so
        // both were on disk together.
        let drained = if local_journal_dir(&config).exists() {
            0
        } else {
            journal
        };
        let allocated = super::tests::allocated_under(dir.path());
        assert!(
            allocated + drained <= limit,
            "{allocated} on disk beside {drained} of the drained journal, over {limit}"
        );
        assert!(local_journal_dir(&config).exists(), "the journal is kept");
        assert_whole(&engine);
        rig.kill(engine);
    }

    std::fs::remove_dir_all(scratch).expect("give the room back");
    let engine = StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new()))
        .expect("open with room");
    assert!(
        !local_journal_dir(&config).exists(),
        "the journal is drained"
    );
    // Its files give back what they were charged. Before, the charge stayed
    // until the next open.
    let journal = local_journal_dir(&config);
    let charges = engine
        .footprints()
        .get("default")
        .expect("a limit")
        .charges();
    let left: Vec<_> = charges
        .iter()
        .filter(|(path, _)| path.starts_with(&journal))
        .collect();
    assert!(left.is_empty(), "the removed journal is charged: {left:?}");
    assert_whole(&engine);
}

/// Every file under `root` with its length.
fn file_sizes(root: &std::path::Path) -> std::collections::BTreeMap<std::path::PathBuf, u64> {
    let mut sizes = std::collections::BTreeMap::new();
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("list").flatten() {
            let meta = entry.metadata().expect("measure");
            if meta.is_dir() {
                dirs.push(entry.path());
            } else {
                sizes.insert(entry.path(), meta.len());
            }
        }
    }
    sizes
}

/// A clean close leaves its store the room to open again. The store opens with
/// `ROOM` free, and opens again after a kill, which writes nothing; so what a
/// close then takes is the only thing between that and the last open. The
/// flush of a close charges each table and manifest edit 64 KiB past its end
/// while it is written, so small tables land until barely more than that is
/// free, while the manifest an open writes for every tree, charged the same
/// way, needs its own blocks beside it. Its journal holds every record the
/// close would flush, so the flush is not worth the open.
#[test]
fn a_clean_close_leaves_the_room_its_store_opens_in() {
    const ROOM: u64 = 96 << 10;
    const PARTITIONS: [PartitionId; 8] = [
        PartitionId::Node,
        PartitionId::Adj,
        PartitionId::EdgeProp,
        PartitionId::Blob,
        PartitionId::BlobRef,
        PartitionId::Idx,
        PartitionId::Counter,
        PartitionId::VectorF32,
    ];
    let rig = PowerRig::new();
    let dir = &rig.dir;
    let config = full_cfg(&rig);
    let limit = config.endpoints[0].hard_limit_bytes;
    let records: Vec<Mutation> = PARTITIONS
        .iter()
        .map(|&partition| Mutation::Put {
            partition,
            key: b"room:1:kept".to_vec(),
            value: vec![7; 100],
        })
        .collect();
    {
        let (engine, oracle) = rig.open_with(&config);
        write_batch(&engine, &oracle, &records);
        rig.kill(engine);
    }
    super::tests::leave_free(dir.path(), limit, ROOM);
    let free = || limit - super::tests::allocated_under(dir.path());

    let open = |after: &str| {
        let (before, room) = (file_sizes(dir.path()), free());
        let engine = StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new()))
            .unwrap_or_else(|e| {
                // A file the open was refused room for stays as far as it got.
                let made: Vec<_> = file_sizes(dir.path())
                    .into_iter()
                    .filter(|(path, len)| before.get(path) != Some(len))
                    .collect();
                panic!(
                    "the store does not open after {after} with {room} bytes free: {e}; \
                     files the open made or grew: {made:#?}"
                )
            });
        let charged = engine
            .footprints()
            .get("default")
            .expect("a limit")
            .charged();
        assert!(charged <= limit, "past the limit after {after}: {charged}");
        for partition in PARTITIONS {
            let held = engine
                .get(Partition::from(partition), b"room:1:kept")
                .expect("get");
            assert_eq!(
                held.as_deref(),
                Some([7u8; 100].as_slice()),
                "the record of {partition:?} after {after}"
            );
        }
        engine
    };
    rig.kill(open("the fill"));
    drop(open("a kill"));
    assert!(
        super::tests::allocated_under(dir.path()) <= limit,
        "the close passed the limit"
    );
    drop(open("a clean close"));
}

/// The barrier of a stop leaves the store the room to open again, as its
/// flushes do. The tables are written already, before the stop, and only
/// their manifest edit is left: some 40 bytes for each of `TABLES`, five
/// blocks in all, which fit `ROOM` with the 64 KiB a file is charged ahead of
/// its writer. The next open writes that manifest anew beside the old one,
/// charged the same way, and what the edit took is then missing. The barrier
/// runs on threads of its own, and a tree persists once more as it closes;
/// neither may take that room, since the journal holds every record.
#[test]
fn a_barrier_at_stop_leaves_the_room_its_store_opens_in() {
    const ROOM: u64 = 96 << 10;
    const TABLES: usize = 420;
    let rig = PowerRig::new();
    let dir = &rig.dir;
    let config = full_cfg(&rig);
    let limit = config.endpoints[0].hard_limit_bytes;
    let key = |table: usize| format!("room:1:{table:04}").into_bytes();
    let (engine, oracle) = rig.open_with(&config);
    engine.stop_starting_compactions();
    engine.persist().expect("persist what the open wrote");
    let edits = || -> Vec<_> {
        file_sizes(dir.path())
            .into_iter()
            .filter(|(path, _)| {
                path.file_name()
                    .and_then(std::ffi::OsStr::to_str)
                    .is_some_and(|name| name.starts_with("edits-"))
            })
            .collect()
    };
    let before = edits();
    let node = engine.tree(Partition::Node).expect("node tree");
    for table in 0..TABLES {
        write_batch(
            &engine,
            &oracle,
            &[Mutation::Put {
                partition: PartitionId::Node,
                key: key(table),
                value: vec![7; 100],
            }],
        );
        node.flush_active_memtable(0).expect("flush");
    }
    assert_eq!(before, edits(), "the flushes are not in the manifest yet");

    // Everything but `ROOM` taken, on disk and in the store's account.
    let scratch = super::tests::leave_free(dir.path(), limit, ROOM);
    let footprint = Arc::clone(engine.footprints().get("default").expect("a limit"));
    for path in file_sizes(&scratch).into_keys() {
        let meta = std::fs::metadata(&path).expect("measure");
        footprint
            .file(&path)
            .observe(crate::engine::footprint::allocated_bytes(&meta));
    }
    assert_eq!(footprint.charged(), limit - ROOM, "the account is the disk");

    let stopped = engine.persist_at_stop();
    drop(engine);
    let allocated = super::tests::allocated_under(dir.path());
    let grown: Vec<_> = edits()
        .into_iter()
        .filter(|edit| !before.contains(edit))
        .collect();
    let reopened = StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new()))
        .unwrap_or_else(|e| {
            panic!(
                "the store does not open with {} bytes free after a stop that \
                 returned {stopped:?}: {e}; manifest edits the stop wrote: {grown:?}",
                limit - allocated
            )
        });
    let charged = reopened
        .footprints()
        .get("default")
        .expect("a limit")
        .charged();
    assert!(charged <= limit, "the open passed the limit: {charged}");
    for table in 0..TABLES {
        let held = reopened.get(Partition::Node, &key(table)).expect("get");
        assert_eq!(
            held.as_deref(),
            Some([7u8; 100].as_slice()),
            "record {table} after the stop"
        );
    }
    let refused = stopped.expect_err("the barrier had no room beside the next open's");
    assert!(refused.is_out_of_room(), "{refused}");
}

/// Replayed columnar rows whose table has no room stay in memory with their
/// journal kept: the store opens within its limit and serves them, a crash
/// before room comes back replays them again, and once room comes back the
/// flush runs by itself.
#[cfg(feature = "columnar")]
#[test]
fn columnar_rows_replayed_without_room_wait_in_memory_and_land_later() {
    use lsm_tree::AbstractTree as _;
    let rig = PowerRig::new();
    let dir = &rig.dir;
    let mut config = full_cfg(&rig);
    let limit = config.endpoints[0].hard_limit_bytes;
    let rows: Vec<(Vec<u8>, Vec<u8>)> = (0..REPLAYED)
        .map(|row| (format!("row:{row:04}").into_bytes(), incompressible(row)))
        .collect();
    let tables = |engine: &StorageEngine| {
        let tree = engine.columnar_table_tree("Trade").expect("the table");
        tree.table_count()
    };
    // The table's creation writes one of its own, before any row lands.
    let created = {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&config, oracle.clone()).expect("open");
        for (key, value) in &rows {
            engine
                .columnar_insert("Trade", key.clone(), value.clone(), oracle.next().as_raw())
                .expect("columnar_insert");
        }
        let created = tables(&engine);
        rig.kill(engine);
        created
    };
    let scratch = super::tests::leave_free(dir.path(), limit, FREE);
    let assert_open = |engine: &StorageEngine| {
        let allocated = super::tests::allocated_under(dir.path());
        assert!(allocated <= limit, "{allocated} on disk over {limit}");
        let footprint = engine.footprints().get("default").expect("a limit");
        assert!(
            footprint.charged() <= limit,
            "the open passed the limit: {} over {limit}",
            footprint.charged()
        );
        assert!(
            engine.columnar_scan("Trade", u64::MAX).expect("scan") == rows,
            "a replayed row is missing or changed"
        );
    };
    {
        let engine = StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new()))
            .expect("open without room");
        assert_open(&engine);
        assert_eq!(tables(&engine), created, "its rows are in memory");
        rig.kill(engine);
    }

    config.flush_workers = 1;
    let engine = StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new()))
        .expect("open without room again");
    assert_open(&engine);
    assert_eq!(tables(&engine), created, "its rows are in memory");
    std::fs::remove_dir_all(&scratch).expect("give the room back");
    engine.footprints().removed_tree(&scratch);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while tables(&engine) == created {
        assert!(
            std::time::Instant::now() < deadline,
            "the flush never ran once room came back"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_open(&engine);
}

/// A deferred member record is synced by no timer: nothing was promised on
/// it, and recovery repairs its loss. The consensus log's writer records a
/// commit point this way with every synced group, and a sync of this journal
/// at an interval would run beside every sync of the log for nothing. The
/// next record written before use covers it with its own sync.
#[test]
fn a_deferred_member_record_is_synced_by_no_timer() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.volatile_flush_interval_ms = 20;
    let engine = rig.open_group(&config).expect("open");
    let syncs = engine.journal_syncs().expect("a member-local journal");
    engine
        .commit_local(vec![member_put(b"deferred", b"d")], LocalSync::Deferred)
        .expect("commit");
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert_eq!(
        engine.journal_syncs(),
        Some(syncs),
        "the deferred record was synced at the interval"
    );
    engine
        .commit_local(vec![member_put(b"synced", b"s")], LocalSync::BeforeUse)
        .expect("commit");
    assert_eq!(
        engine.journal_syncs(),
        Some(syncs + 1),
        "one sync covers both records"
    );
    rig.cut(engine);
    let engine = rig.open_group(&config).expect("reopen");
    for key in [b"deferred".as_slice(), b"synced"] {
        assert!(
            engine.get(Partition::Raft, key).expect("get").is_some(),
            "a record the sync covered was lost"
        );
    }
    rig.cut(engine);
}

/// Deferred member records alone are still synced once enough of them are
/// unsynced, so the tail a crash can take stays bounded in bytes.
#[test]
fn a_long_unsynced_tail_of_deferred_member_records_is_synced() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.volatile_flush_bytes = 256;
    let engine = rig.open_group(&config).expect("open");
    let syncs = engine.journal_syncs().expect("a member-local journal");
    for i in 0..64 {
        let key = format!("r{i}");
        engine
            .commit_local(
                vec![member_put(key.as_bytes(), &[0u8; 64])],
                LocalSync::Deferred,
            )
            .expect("commit");
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while engine.journal_syncs() == Some(syncs) {
        assert!(
            std::time::Instant::now() < deadline,
            "a tail far past the flush size was never synced"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    rig.cut(engine);
}

/// A deferred record never pays for the compaction: its writer is one that
/// must not wait (the consensus log's writer records every commit this way,
/// and a tree flush there holds up every append of the member). The
/// compaction that fell due is done by the next record written before use,
/// whose writer waits on a sync anyway.
#[test]
fn a_deferred_record_leaves_the_compaction_to_the_next_synced_one() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.local_journal_compact_entries = 8;
    let engine = rig.open_group(&config).expect("open");
    let flushes = engine.memtable_flushes();
    for i in 0..40 {
        let key = format!("r{i}");
        engine
            .commit_local(vec![member_put(key.as_bytes(), b"x")], LocalSync::Deferred)
            .expect("commit");
    }
    assert_eq!(
        engine.memtable_flushes(),
        flushes,
        "a deferred record flushed a tree to compact the journal"
    );
    engine
        .commit_local(vec![member_put(b"synced", b"y")], LocalSync::BeforeUse)
        .expect("commit");
    assert!(
        engine.memtable_flushes() > flushes,
        "the synced record left the due compaction undone"
    );
    rig.cut(engine);
    let engine = rig.open_group(&config).expect("reopen");
    for key in ["r0", "r39", "synced"] {
        assert!(
            engine
                .get(Partition::Raft, key.as_bytes())
                .expect("get")
                .is_some(),
            "{key} lost"
        );
    }
    rig.cut(engine);
}

/// Deferred records alone still compact the journal once it is far past due,
/// so it never grows without bound on a member that writes nothing synced.
#[test]
fn deferred_records_alone_compact_a_journal_far_past_due() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.local_journal_compact_entries = 8;
    let engine = rig.open_group(&config).expect("open");
    let flushes = engine.memtable_flushes();
    // Sixteen times the interval is where a deferred record compacts itself.
    for i in 0..(8 * 16 + 1) {
        let key = format!("r{i}");
        engine
            .commit_local(vec![member_put(key.as_bytes(), b"x")], LocalSync::Deferred)
            .expect("commit");
    }
    assert!(
        engine.memtable_flushes() > flushes,
        "the journal was never compacted"
    );
    rig.cut(engine);
}

/// Files under `root`, at any depth.
fn files_under(root: &std::path::Path) -> usize {
    std::fs::read_dir(root).map_or(0, |entries| {
        entries
            .filter_map(Result::ok)
            .map(|e| {
                let path = e.path();
                if path.is_dir() { files_under(&path) } else { 1 }
            })
            .sum()
    })
}

/// With the journal on one device and the tables on another, a table flush
/// still syncs the journal first and a power cut loses only what neither
/// device made durable: each device's own sync is what counts, never the
/// other's.
#[test]
fn a_journal_and_tables_on_different_devices_recover_together() {
    let rig = PowerRig::new();
    let journal_dir = rig.dir.path().join("journal");
    let tables_dir = rig.dir.path().join("fast");
    let mut config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "journal",
            &journal_dir,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        ),
        EndpointConfig::new(
            "fast",
            &tables_dir,
            Media::Nvme,
            Durability::Durable,
            Tier::Hot,
        ),
    ])
    .with_fs(Arc::clone(&rig.fs));
    config.volatile_flush_interval_ms = 60_000;
    let (engine, oracle) = rig.open_with(&config);
    commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Journal);
    commit_at(&engine, &oracle, &two_tree_commit("b", 2), Journal::Cache);
    // Level-0 tables go to the hot endpoint, the journal to the first one.
    let before = files_under(&tables_dir);
    engine.persist_partition(Partition::Node).expect("flush");
    engine.persist_partition(Partition::Adj).expect("flush");
    assert!(
        files_under(&tables_dir) > before,
        "the flush wrote no table on the second device"
    );
    commit_at(&engine, &oracle, &two_tree_commit("c", 3), Journal::Cache);
    assert!(
        journal_segments(&journal_dir) > 0 && journal_segments(&tables_dir) == 0,
        "the journal is not on its own device"
    );
    // Any sync of the journal makes `c` durable too (a background table
    // flush syncs it first), so whether `c` may survive is read from the
    // durable view the cut comes down on, not assumed.
    let now = engine.current_seqno();
    let c_synced = engine.durable_view(now) == now;
    rig.cut(engine);
    let (engine, _) = rig.open_with(&config);
    let edges = if c_synced { vec![1, 2, 3] } else { vec![1, 2] };
    assert_eq!(two_tree_state(&engine, "a"), (true, edges.clone()));
    assert!(
        two_tree_state(&engine, "b").0,
        "the flushed volatile commit was lost"
    );
    // Whole or not at all, and only if a device synced it.
    assert_eq!(
        two_tree_state(&engine, "c"),
        (c_synced, edges),
        "c synced before the cut: {c_synced}"
    );
    rig.cut(engine);
}

/// A node's own record in the journal of a store that has one is replayed
/// after a crash like any entry, but subscribers that follow the store's
/// commits never see it: it is this node's recovery state, not the data.
#[test]
fn a_node_record_in_the_store_journal_is_recovered_but_never_published() {
    let rig = PowerRig::new();
    let (engine, oracle) = rig.open();
    let sub = engine.subscribe_applied(Partition::Node, 16);
    engine
        .commit_local(
            vec![LocalWrite::Put {
                partition: Partition::Node,
                key: b"node:00:own".to_vec(),
                value: b"o".to_vec(),
            }],
            LocalSync::BeforeUse,
        )
        .expect("commit the node's record");
    commit_at(
        &engine,
        &oracle,
        &two_tree_commit("shared", 1),
        Journal::Journal,
    );
    let mut published = Vec::new();
    while let Some(event) = sub.try_next() {
        if let crate::engine::applied::AppliedEvent::Keys { keys, .. } = event {
            published.extend(keys.iter().map(|k| k.to_vec()));
        }
    }
    assert!(
        published.contains(&b"node:00:shared".to_vec()),
        "the shared commit was not published: {published:?}"
    );
    assert!(
        !published.contains(&b"node:00:own".to_vec()),
        "the node's own record reached a subscriber"
    );
    rig.cut(engine);
    let (engine, _) = rig.open();
    assert_eq!(
        engine
            .get(Partition::Node, b"node:00:own")
            .expect("get")
            .as_deref(),
        Some(b"o".as_slice()),
        "the node's record was lost to the crash"
    );
    rig.cut(engine);
}

/// A crash inside a compaction, after the trees holding member records were
/// flushed but before (or while) the covered segments were removed, leaves
/// the store openable with every record: the segments still on disk replay
/// over trees that already hold them, and the removed ones were covered.
#[test]
fn a_crash_inside_a_member_local_compaction_keeps_every_record() {
    // 0: crash before the first removal; 1: after the oldest segment went.
    for removed_before_crash in [0usize, 1] {
        let rig = PowerRig::new();
        let mut config = rig.config();
        config.oplog_segment_max_entries = 256;
        let dir = local_journal_dir(&config);
        let engine = rig.open_group(&config).expect("open");
        // Below the count that compacts on its own; the last syncs them all.
        let records = 2000;
        for i in 0..records {
            let sync = if i + 1 == records {
                LocalSync::BeforeUse
            } else {
                LocalSync::Deferred
            };
            engine
                .commit_local(vec![member_put(format!("r{i}").as_bytes(), b"x")], sync)
                .expect("commit");
        }
        // The journal as the compaction finds it: every record synced.
        let mut saved: Vec<(std::path::PathBuf, Vec<u8>)> = std::fs::read_dir(&dir)
            .expect("journal dir")
            .filter_map(Result::ok)
            .map(|e| {
                let path = e.path();
                let bytes = std::fs::read(&path).expect("read segment");
                (path, bytes)
            })
            .collect();
        saved.sort();
        assert!(
            saved.len() > 2,
            "segments before compaction: {}",
            saved.len()
        );
        engine
            .local_journal
            .as_ref()
            .expect("a member-local journal")
            .compact(
                || engine.coordinator.sets().list(),
                || engine.next_seqno(),
                |_, tree| engine.flush_memtables(tree),
            )
            .expect("compact");
        assert!(
            saved.iter().all(|(path, _)| !path.exists()),
            "the compaction left a covered segment"
        );
        rig.cut(engine);
        // Put back the segments the compaction removed, except the ones a
        // crash part-way through the removal would already have taken.
        for (path, bytes) in saved.iter().skip(removed_before_crash) {
            if !path.exists() {
                std::fs::write(path, bytes).expect("restore segment");
            }
        }
        let engine = rig
            .open_group(&config)
            .unwrap_or_else(|e| panic!("reopen after {removed_before_crash} removals: {e:?}"));
        for key in ["r0".to_owned(), format!("r{}", records - 1)] {
            assert!(
                engine
                    .get(Partition::Raft, key.as_bytes())
                    .expect("get")
                    .is_some(),
                "{key} lost after {removed_before_crash} removals"
            );
        }
        engine
            .commit_local(vec![member_put(b"after", b"a")], LocalSync::BeforeUse)
            .expect("commit after the reopen");
        rig.cut(engine);
        let engine = rig.open_group(&config).expect("reopen again");
        assert!(
            engine
                .get(Partition::Raft, b"after")
                .expect("get")
                .is_some()
        );
        rig.cut(engine);
    }
}

/// A segment lost from the middle of the member-local journal takes records
/// no tree covers: the open refuses rather than replay around the hole.
#[test]
fn a_segment_lost_from_the_middle_of_the_member_local_journal_is_refused() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    let engine = rig.open_group(&config).expect("open");
    for i in 0..6u8 {
        engine
            .commit_local(vec![member_put(&[b'k', i], b"x")], LocalSync::BeforeUse)
            .expect("commit");
    }
    rig.cut(engine);
    let mut segments: Vec<std::path::PathBuf> = std::fs::read_dir(local_journal_dir(&config))
        .expect("journal dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect();
    segments.sort();
    assert!(segments.len() >= 3, "segments: {segments:?}");
    std::fs::remove_file(&segments[1]).expect("remove a middle segment");
    let refused = rig.open_group(&config);
    assert!(
        matches!(refused, Err(StorageError::CoverageUnprovable { .. })),
        "a hole in the member-local journal must be refused, got {:?}",
        refused.err()
    );
}

/// A group member's own record of one namespace's tree, put into its Schema
/// tree.
fn schema_put(key: &[u8], value: &[u8]) -> LocalWrite {
    LocalWrite::Put {
        partition: Partition::Schema,
        key: key.to_vec(),
        value: value.to_vec(),
    }
}

/// Open the store as a member of a group whose deployment holds several
/// namespaces.
fn open_group_deployment(config: &StorageConfig) -> StorageResult<Arc<Deployment>> {
    Deployment::open_with_oracle(config, Arc::new(TimestampOracle::new()))
}

/// Records of two namespaces' Schema trees in the member-local journal land
/// in each one's own tree after a power cut: each names its tree, so the
/// replay finds the tree of the right namespace rather than refusing to open
/// for a partition it cannot place.
#[test]
fn member_records_of_several_namespaces_reopen_into_their_own_trees() {
    let rig = PowerRig::new();
    let config = rig.config();
    let deployment = open_group_deployment(&config).expect("open");
    let a_id = deployment.create_namespace("a").expect("a");
    let b_id = deployment.create_namespace("b").expect("b");
    for (id, value) in [(a_id, b"of-a"), (b_id, b"of-b")] {
        deployment
            .engine(id)
            .expect("bind")
            .commit_local(vec![schema_put(b"guard", value)], LocalSync::BeforeUse)
            .expect("commit");
    }
    rig.cut(deployment);
    let deployment = open_group_deployment(&config).expect("reopen");
    for (id, value) in [(a_id, b"of-a"), (b_id, b"of-b")] {
        assert_eq!(
            deployment
                .engine(id)
                .expect("bind")
                .get(Partition::Schema, b"guard")
                .expect("get")
                .as_deref(),
            Some(value.as_slice()),
            "{id}"
        );
    }
    rig.cut(deployment);
}

/// A compaction of the member-local journal driven by one namespace's records
/// keeps another namespace's record: the journal drops an entry only once
/// every tree it reached covers it, not once the same partition of another
/// namespace does.
#[test]
fn a_member_journal_compaction_keeps_another_namespaces_record() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 16;
    config.local_journal_compact_entries = 16;
    let deployment = open_group_deployment(&config).expect("open");
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b_id = deployment.create_namespace("b").expect("b");
    deployment
        .engine(b_id)
        .expect("bind b")
        .commit_local(vec![schema_put(b"kept", b"of-b")], LocalSync::BeforeUse)
        .expect("commit b");
    for i in 0..64u32 {
        a.commit_local(
            vec![schema_put(format!("a{i}").as_bytes(), b"x")],
            LocalSync::BeforeUse,
        )
        .expect("commit a");
    }
    drop(a);
    rig.cut(deployment);
    let deployment = open_group_deployment(&config).expect("reopen");
    assert_eq!(
        deployment
            .engine(b_id)
            .expect("bind b")
            .get(Partition::Schema, b"kept")
            .expect("get")
            .as_deref(),
        Some(b"of-b".as_slice())
    );
    rig.cut(deployment);
}

/// A tree that takes its first member record after a compaction dropped the
/// beginning of the journal took none of what was dropped: the store opens
/// again, with that record, whether or not a table held it by then, and goes
/// on through a further compaction and stop.
#[test]
fn a_tree_first_written_after_a_member_journal_compaction_reopens() {
    for flushed in [true, false] {
        let rig = PowerRig::new();
        let mut config = rig.config();
        config.oplog_segment_max_entries = 2;
        config.local_journal_compact_entries = 4;
        let deployment = open_group_deployment(&config).expect("open");
        let first = deployment.create_namespace("first").expect("first");
        let later = deployment.create_namespace("later").expect("later");
        let write = |deployment: &Arc<Deployment>, id, key: &[u8]| {
            deployment
                .engine(id)
                .expect("bind")
                .commit_local(vec![schema_put(key, b"x")], LocalSync::BeforeUse)
                .expect("commit");
        };
        for i in 0..4u8 {
            write(&deployment, first, &[b'k', i]);
        }
        let local = deployment.local_journal.as_ref().expect("a local journal");
        assert!(
            local.log().lock().expect("journal lock").first_index() > 0,
            "the compaction dropped nothing"
        );
        write(&deployment, later, b"late");
        if flushed {
            let engine = deployment.engine(later).expect("bind");
            engine.persist_partition(Partition::Schema).expect("flush");
        }
        rig.cut(deployment);

        let holds = |deployment: &Arc<Deployment>, id, key: &[u8]| {
            deployment
                .engine(id)
                .expect("bind")
                .get(Partition::Schema, key)
                .expect("get")
                .is_some()
        };
        let deployment = open_group_deployment(&config)
            .unwrap_or_else(|e| panic!("reopen, flushed {flushed}: {e}"));
        assert!(holds(&deployment, later, b"late"), "flushed {flushed}");
        for i in 0..4u8 {
            assert!(holds(&deployment, first, &[b'k', i]), "flushed {flushed}");
            write(&deployment, first, &[b'n', i]);
        }
        rig.cut(deployment);

        let deployment = open_group_deployment(&config)
            .unwrap_or_else(|e| panic!("reopen again, flushed {flushed}: {e}"));
        assert!(holds(&deployment, later, b"late"), "flushed {flushed}");
        assert!(holds(&deployment, first, b"n\x03"), "flushed {flushed}");
        rig.cut(deployment);
    }
}

/// The journal's first segment gone with no purge behind it is a loss, not a
/// purge: no tree's base reaches it, and the open refuses even though no
/// tree marks an entry of it.
#[test]
fn a_member_journal_that_lost_its_first_segment_is_refused() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    let engine = rig.open_group(&config).expect("open");
    for i in 0..6u8 {
        engine
            .commit_local(vec![member_put(&[b'k', i], b"x")], LocalSync::BeforeUse)
            .expect("commit");
    }
    rig.cut(engine);
    let first = std::fs::read_dir(local_journal_dir(&config))
        .expect("journal dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .min()
        .expect("a segment");
    std::fs::remove_file(&first).expect("remove the first segment");
    let refused = rig.open_group(&config);
    assert!(
        matches!(
            refused,
            Err(StorageError::CoverageUnprovable { from: 0, to: 2, .. })
        ),
        "a lost first segment must be refused, got {:?}",
        refused.err()
    );
}

/// Remove the first segment of the member-local journal under `config`.
fn lose_first_local_segment(config: &StorageConfig) {
    let first = std::fs::read_dir(local_journal_dir(config))
        .expect("journal dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .min()
        .expect("a segment");
    std::fs::remove_file(&first).expect("remove the first segment");
}

/// Assert that `config`'s store is refused, on every open, for the lost
/// entries below `to` of its member-local journal. Which of the trees that
/// may lack them the refusal names is not said.
fn assert_beginning_unproven(config: &StorageConfig, to: u64, what: &str) {
    for open in 0..2 {
        let refused = open_group_deployment(config);
        assert!(
            matches!(
                &refused,
                Err(StorageError::CoverageUnprovable { from: 0, to: end, .. }) if *end == to
            ),
            "{what}, open {open}: the entries below {to} are lost, got {:?}",
            refused.err()
        );
    }
}

/// The segments of the journal in `dir`, oldest first.
fn segments_of(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut segments: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .expect("journal dir")
        .map(|entry| entry.expect("entry").path())
        .collect();
    segments.sort();
    segments
}

/// Every file of the store's journals and of the rebuilds its trees are owed,
/// and its format marker, by path and contents.
fn recovery_files(config: &StorageConfig) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let root = &config.endpoints[0].path;
    let marker = root.join(crate::format::MARKER_FILE);
    let mut files = vec![(marker.clone(), std::fs::read(&marker).expect("marker"))];
    let mut dirs = vec![
        root.join("oplog"),
        root.join("local-journal"),
        root.join(super::REBUILD_INTENT_DIR),
    ];
    while let Some(dir) = dirs.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => panic!("list {dir:?}: {e}"),
        };
        for entry in entries {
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

/// A store with five entries in the journal it keeps for itself (`member`
/// false) or for its own records as a group's member, two to a segment, cut
/// with none of them in a table; the newest segment ends inside an entry and
/// the marker does not record the whole layout. Returns the journal's
/// directory.
fn a_cut_store_to_recover(
    rig: &PowerRig,
    config: &StorageConfig,
    member: bool,
) -> std::path::PathBuf {
    let root = &config.endpoints[0].path;
    let dir = if member {
        let engine = rig.open_group(config).expect("open");
        for i in 0..5u8 {
            engine
                .commit_local(vec![member_put(&[b'k', i], b"x")], LocalSync::BeforeUse)
                .expect("commit");
        }
        rig.cut(engine);
        local_journal_dir(config)
    } else {
        let (engine, oracle) = rig.open_with(config);
        for i in 0..5u64 {
            let unit = two_tree_commit(&format!("k{i}"), i);
            commit_at(&engine, &oracle, &unit, Journal::Journal);
        }
        rig.cut(engine);
        root.join("oplog").join("0")
    };
    let newest = segments_of(&dir).pop().expect("a segment");
    let mut bytes = std::fs::read(&newest).expect("read");
    // The start of an entry's length and nothing after it.
    bytes.extend_from_slice(&[0xFF; 5]);
    std::fs::write(&newest, bytes).expect("tear the tail");
    crate::format::write_marker(
        root,
        coordinode_core::version::engine_format_version(),
        crate::format::MarkerLayout::Timeline,
        &crate::engine::footprint::Footprints::default(),
    )
    .expect("marker");
    dir
}

/// A store refused for entries its journal lost is left as it was found:
/// every journal file keeps its name and bytes, the torn tail and what
/// follows the loss included, and the marker is not brought up to date. What
/// is left is what a copy of the store can still be recovered from.
#[test]
fn an_open_refused_for_a_lost_entry_changes_no_journal_and_no_marker() {
    for member in [true, false] {
        for torn in [true, false] {
            let case = format!("member {member}, torn {torn}");
            let rig = PowerRig::new();
            let mut config = rig.config();
            config.oplog_segment_max_entries = 2;
            let dir = a_cut_store_to_recover(&rig, &config, member);
            let segments = segments_of(&dir);
            assert!(segments.len() >= 3, "{case}: {segments:?}");
            let middle = &segments[1];
            if torn {
                // The footer and part of the last entry read as zeros, as
                // after a sync the disk refused.
                let mut bytes = std::fs::read(middle).expect("read");
                let footer = usize::try_from(crate::oplog::segment::FOOTER_SIZE).expect("small");
                let at = bytes.len() - footer - 8;
                bytes[at..].fill(0);
                std::fs::write(middle, bytes).expect("zero");
            } else {
                std::fs::remove_file(middle).expect("remove");
            }
            let before = recovery_files(&config);
            for open in 0..2 {
                let refused = if member {
                    rig.open_group(&config).err()
                } else {
                    StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new())).err()
                };
                assert!(
                    matches!(refused, Some(StorageError::CoverageUnprovable { .. })),
                    "{case}, open {open}: {refused:?}"
                );
                assert!(
                    recovery_files(&config) == before,
                    "{case}, open {open}: the refused store changed"
                );
            }
        }
    }
}

/// The deployment's records tree cannot say what it holds of the journal and
/// is owed a rebuild, while another tree lacks an entry the journal lost: the
/// open is refused and records no rebuild, so the next open does not take the
/// tree for one whose rebuild was cut short. With the entry back the store
/// opens and the rebuild is on disk with the records it keeps; a refusal
/// after that leaves it as it is.
#[test]
fn a_refused_open_records_no_rebuild_of_the_deployments_records() {
    use super::deployment_bootstrap_tests::{coverage_record_table, damage_records_tables};
    let records = TreeId::system(Partition::Deployment);
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    // No background rewrite of the table damaged below.
    config.compaction_workers = 0;
    let root = config.endpoints[0].path.clone();
    let (engine, oracle) = rig.open_with(&config);
    for i in 0..5u64 {
        let unit = two_tree_commit(&format!("k{i}"), i);
        commit_at(&engine, &oracle, &unit, Journal::Journal);
    }
    let coverage = coverage_record_table(&engine);
    rig.cut(engine);
    assert_eq!(damage_records_tables(&root, &coverage), 1);

    let middle = segments_of(&root.join("oplog").join("0")).swap_remove(1);
    let aside = root.join("lost-segment");
    let assert_refused_unchanged = |what: &str| {
        std::fs::rename(&middle, &aside).expect("lose a segment");
        let before = recovery_files(&config);
        for open in 0..2 {
            let refused =
                StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new())).err();
            assert!(
                matches!(
                    &refused,
                    Some(StorageError::CoverageUnprovable { tree, .. })
                        if *tree != records.to_string()
                ),
                "{what}, open {open}: {refused:?}"
            );
            assert!(
                recovery_files(&config) == before,
                "{what}, open {open}: the refused store changed"
            );
        }
        std::fs::rename(&aside, &middle).expect("bring the segment back");
    };

    assert_refused_unchanged("no rebuild on disk");
    assert!(
        super::read_kept_rows(&root, records)
            .expect("read the intent")
            .is_none(),
        "a refused open recorded a rebuild"
    );

    let (engine, _) = rig.open_with(&config);
    assert_eq!(engine.pending_rebuilds().expect("intents"), [records]);
    let kept = super::read_kept_rows(&root, records)
        .expect("read the intent")
        .expect("the intent keeps the store's own records");
    assert!(
        kept.iter().any(|(key, _)| key == b"meta:routing:node"),
        "the routes are not kept"
    );
    for i in 0..5 {
        let held = engine
            .get(Partition::Node, format!("node:00:k{i}").as_bytes())
            .expect("get");
        assert!(held.is_some(), "entry {i} is gone");
    }
    rig.cut(engine);

    assert_refused_unchanged("a rebuild on disk");
}

/// The same store with nothing lost opens: the torn tail is cut off, every
/// whole entry is there, and the marker records the layout the open read.
#[test]
fn an_open_that_succeeds_recovers_the_tail_and_records_the_layout() {
    for member in [true, false] {
        let rig = PowerRig::new();
        let mut config = rig.config();
        config.oplog_segment_max_entries = 2;
        a_cut_store_to_recover(&rig, &config, member);
        let engine = if member {
            rig.open_group(&config).expect("open")
        } else {
            rig.open_with(&config).0
        };
        for i in 0..5u8 {
            let name = format!("k{i}");
            let (part, key, value) = if member {
                (Partition::Raft, vec![b'k', i], b"x".to_vec())
            } else {
                let key = format!("node:00:{name}").into_bytes();
                (Partition::Node, key, name.clone().into_bytes())
            };
            assert_eq!(
                engine.get(part, &key).expect("get").as_deref(),
                Some(value.as_slice()),
                "member {member}: entry {i}"
            );
            if !member {
                assert_eq!(two_tree_state(&engine, &name), (true, vec![0, 1, 2, 3, 4]));
            }
        }
        assert_eq!(
            crate::format::marker_layout(&config.endpoints[0].path).expect("marker"),
            Some(crate::format::MarkerLayout::TimelineAndImplications),
            "member {member}"
        );
        rig.cut(engine);
    }
}

/// A namespace whose creation only the journal holds is known to the open by
/// its directory alone. While the directories cannot be listed its trees are
/// not taken for absent: the open is refused with the cause, before anything
/// it would repair or record, and with the listing back the store opens with
/// the namespace's record. Before, the open went on without those trees.
#[test]
fn an_open_that_cannot_list_the_namespaces_is_refused() {
    let rig = PowerRig::new();
    let config = rig.config();
    let root = config.endpoints[0].path.clone();
    let oracle = Arc::new(TimestampOracle::new());
    let deployment = Deployment::open_embedded(&config, Arc::clone(&oracle)).expect("open");
    let before_creation = deployment.next_seqno();
    let id = deployment.create_namespace("made").expect("made");
    let unit = coordinode_core::txn::proposal::in_namespace(
        id,
        [Mutation::Put {
            partition: PartitionId::Node,
            key: b"k".to_vec(),
            value: b"kept".to_vec(),
        }],
    );
    let engine = deployment.engine(id).expect("bind");
    commit_at(&engine, &oracle, &unit, Journal::Journal);
    drop(engine);
    let persisted = deployment
        .tree_of(TreeId::system(Partition::Deployment))
        .expect("the records tree")
        .get_highest_persisted_seqno();
    assert!(
        persisted.is_none_or(|seqno| seqno < before_creation),
        "the creation is in a table already"
    );
    rig.kill(deployment);
    assert_eq!(
        crate::format::marker_layout(&root).expect("marker"),
        Some(crate::format::MarkerLayout::TimelineAndImplications)
    );

    let dir = root.join(crate::engine::scope::NAMESPACES_DIR);
    let before = recovery_files(&config);
    // Listing a file as a directory fails for every user, unlike a
    // permission, and is not the absence of the directory.
    let aside = root.join("namespaces-aside");
    std::fs::rename(&dir, &aside).expect("take the directory away");
    std::fs::write(&dir, b"").expect("put a file in its place");
    let refused: Vec<_> = (0..2)
        .map(|_| Deployment::open_embedded(&config, Arc::new(TimestampOracle::new())).err())
        .collect();
    std::fs::remove_file(&dir).expect("remove the file");
    std::fs::rename(&aside, &dir).expect("bring the directory back");
    let cause = format!("list the namespace directories in {}: ", dir.display());
    for refused in refused {
        assert!(
            matches!(&refused, Some(StorageError::Io(message)) if message.starts_with(&cause)),
            "{refused:?}"
        );
    }
    assert!(
        recovery_files(&config) == before,
        "the refused store changed"
    );

    let deployment = Deployment::open_embedded(&config, Arc::new(TimestampOracle::new()))
        .expect("open with the listing back");
    let engine = deployment.engine(id).expect("bind");
    assert_eq!(
        engine.get(Partition::Node, b"k").expect("get").as_deref(),
        Some(b"kept".as_slice())
    );
}

/// The periodic fold of one namespace's tree past a journal segment proves
/// nothing about another namespace whose record in that segment is in no
/// table: with the segment lost, the store is refused instead of opening
/// without the record.
#[test]
fn a_fold_of_one_tree_does_not_excuse_another_from_a_lost_segment() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 1024;
    // Only the periodic fold runs, no compaction.
    config.local_journal_compact_entries = u64::MAX;
    let deployment = open_group_deployment(&config).expect("open");
    let folded = deployment.create_namespace("folded").expect("folded");
    let unproven = deployment.create_namespace("unproven").expect("unproven");
    deployment
        .engine(unproven)
        .expect("bind")
        .commit_local(vec![schema_put(b"guard", b"x")], LocalSync::BeforeUse)
        .expect("commit");
    let engine = deployment.engine(folded).expect("bind");
    for _ in 0..crate::engine::coverage::FOLD_EVERY {
        engine
            .commit_local(vec![schema_put(b"k", b"x")], LocalSync::Deferred)
            .expect("commit");
    }
    engine.persist_partition(Partition::Schema).expect("flush");
    drop(engine);
    rig.cut(deployment);
    lose_first_local_segment(&config);
    assert_beginning_unproven(&config, 1024, "after a periodic fold");
}

/// A base of the member's consensus tree that says nothing of the other
/// trees, as an earlier release's periodic fold left one, proves nothing for
/// them. The only record of a namespace was in the lost segment and in
/// memory, so its tree shows no trace of it: the store is refused, not taken
/// for one whose namespace never wrote.
#[test]
fn a_base_without_a_bound_excuses_no_tree_from_a_lost_segment() {
    use crate::engine::coverage::{Domain, write_fold};
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    config.local_journal_compact_entries = u64::MAX;
    let deployment = open_group_deployment(&config).expect("open");
    let engine = deployment
        .engine(deployment.create_namespace("unproven").expect("unproven"))
        .expect("bind");
    engine
        .commit_local(vec![schema_put(b"guard", b"x")], LocalSync::BeforeUse)
        .expect("commit");
    for i in 0..4u8 {
        engine
            .commit_local(vec![member_put(&[b'k', i], b"x")], LocalSync::BeforeUse)
            .expect("commit");
    }
    drop(engine);
    let tree = deployment
        .tree_of(TreeId::system(Partition::Raft))
        .expect("the consensus tree");
    write_fold(&tree, Domain::Local, 0, 5, &[], deployment.next_seqno());
    deployment.flush_memtables(&tree).expect("flush");
    drop(tree);
    rig.cut(deployment);
    lose_first_local_segment(&config);
    let before = recovery_files(&config);
    assert_beginning_unproven(&config, 2, "under a base without a bound");
    assert!(
        recovery_files(&config) == before,
        "a refused open changed the journals, the marker or the rebuilds owed"
    );
}

/// What a compaction recorded reaches no further than what it dropped: a
/// segment lost above it is a loss, though the hole starts where the purge's
/// does.
#[test]
fn a_segment_lost_above_what_a_compaction_recorded_is_refused() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    config.local_journal_compact_entries = 4;
    let engine = rig.open_group(&config).expect("open");
    // The fourth compacts all four; the next three stay in two segments.
    for i in 0..7u8 {
        engine
            .commit_local(vec![member_put(&[b'k', i], b"x")], LocalSync::BeforeUse)
            .expect("commit");
    }
    rig.cut(engine);
    lose_first_local_segment(&config);
    assert_beginning_unproven(&config, 6, "above a compaction");
}

/// A periodic fold after a compaction moves the consensus tree's own base
/// and keeps what the compaction recorded of every tree: neither forgotten,
/// which would refuse the store, nor raised, which would excuse a loss.
#[test]
fn a_periodic_fold_keeps_what_a_compaction_recorded() {
    use crate::engine::coverage::{Domain, FOLD_EVERY, TreeCoverage};
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 1024;
    config.local_journal_compact_entries = u64::MAX;
    let deployment = open_group_deployment(&config).expect("open");
    let written = deployment.create_namespace("written").expect("written");
    let engine = deployment.engine(written).expect("bind");
    for i in 0..3u8 {
        engine
            .commit_local(vec![schema_put(&[b'k', i], b"x")], LocalSync::BeforeUse)
            .expect("commit");
    }
    let compacted = deployment
        .local_journal
        .as_ref()
        .expect("a local journal")
        .compact(
            || deployment.trees_with_closing(),
            || deployment.next_seqno(),
            |_, tree| deployment.flush_memtables(tree),
        );
    compacted.expect("compact");
    for _ in 0..FOLD_EVERY {
        engine
            .commit_local(vec![member_put(b"m", b"x")], LocalSync::Deferred)
            .expect("commit");
    }
    let tree = deployment
        .tree_of(TreeId::system(Partition::Raft))
        .expect("the consensus tree");
    deployment.flush_memtables(&tree).expect("flush");
    let coverage = TreeCoverage::read(&tree, Domain::Local).expect("coverage");
    let (base, payload) = coverage.base().expect("a base");
    assert!(base >= FOLD_EVERY, "no fold after the compaction: {base}");
    assert_eq!(payload, 3u64.to_be_bytes());
    drop((engine, tree));
    rig.cut(deployment);
    let deployment = open_group_deployment(&config).expect("reopen");
    let engine = deployment.engine(written).expect("bind");
    for i in 0..3u8 {
        let held = engine.get(Partition::Schema, &[b'k', i]).expect("get");
        assert_eq!(held.as_deref(), Some(b"x".as_slice()), "record {i}");
    }
    drop(engine);
    rig.cut(deployment);
}

/// A member's store that ran on its own for a while drained its local
/// journal into the trees and removed it. Back in a group it numbers its
/// records on from there, and opens again after them.
#[test]
fn a_member_journal_begun_again_after_a_drain_reopens() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    let deployment = open_group_deployment(&config).expect("open");
    let id = deployment.create_namespace("kept").expect("kept");
    let write = |deployment: &Arc<Deployment>, key: &[u8]| {
        deployment
            .engine(id)
            .expect("bind")
            .commit_local(vec![schema_put(key, b"x")], LocalSync::BeforeUse)
            .expect("commit");
    };
    for i in 0..3u8 {
        write(&deployment, &[b'k', i]);
    }
    rig.cut(deployment);
    let (engine, _) = rig.open_with(&config);
    assert!(
        !local_journal_dir(&config).exists(),
        "the journal is drained"
    );
    rig.cut(engine);
    Deployment::retire_embedded_journal(&config).expect("retire the store's own journal");
    let deployment = open_group_deployment(&config).expect("open in a group again");
    write(&deployment, b"again");
    rig.cut(deployment);
    let deployment = open_group_deployment(&config).expect("reopen after the new record");
    let engine = deployment.engine(id).expect("bind");
    for key in [b"k\x00".as_slice(), b"k\x02", b"again"] {
        let held = engine.get(Partition::Schema, key).expect("get");
        assert_eq!(held.as_deref(), Some(b"x".as_slice()), "{key:?}");
    }
    drop(engine);
    rig.cut(deployment);
}

/// A compaction that stops after it wrote one tree to tables and before the
/// next recorded and dropped nothing: a segment lost afterwards is a loss,
/// and the store is refused.
#[test]
fn a_compaction_cut_between_two_trees_excuses_neither_from_a_lost_segment() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    let deployment = open_group_deployment(&config).expect("open");
    let reached = deployment.create_namespace("reached").expect("reached");
    let unreached = deployment.create_namespace("unreached").expect("unreached");
    for i in 0..4u8 {
        for id in [reached, unreached] {
            deployment
                .engine(id)
                .expect("bind")
                .commit_local(vec![schema_put(&[b'k', i], b"x")], LocalSync::BeforeUse)
                .expect("commit");
        }
    }
    let trees = [reached, unreached]
        .into_iter()
        .map(|id| TreeId::namespace(id, Partition::Schema))
        .chain([TreeId::system(Partition::Raft)])
        .map(|id| (id, deployment.tree_of(id).expect("tree")))
        .collect();
    let flushed = std::cell::Cell::new(false);
    let stopped = deployment
        .local_journal
        .as_ref()
        .expect("a local journal")
        .compact(
            || trees,
            || deployment.next_seqno(),
            |_, tree| {
                if flushed.replace(true) {
                    return Err(StorageError::Io("stopped".into()));
                }
                deployment.flush_memtables(tree)
            },
        );
    assert!(
        matches!(&stopped, Err(StorageError::Io(message)) if message == "stopped"),
        "{stopped:?}"
    );
    rig.cut(deployment);
    lose_first_local_segment(&config);
    assert_beginning_unproven(&config, 2, "after a cut compaction");
}

/// A namespace closed for being idle wrote its records to tables, and a
/// compaction of the member-local journal meanwhile gives it no base: the
/// store opens again and the namespace has every record, whether it closed
/// with markers alone or with markers above an older base.
#[test]
fn a_namespace_closed_over_a_member_journal_compaction_reopens() {
    // Every fourth record compacts: two leave markers, six a base below two.
    for records in [2u8, 6] {
        let rig = PowerRig::new();
        let mut config = rig.config();
        config.oplog_segment_max_entries = 2;
        config.local_journal_compact_entries = 4;
        let deployment = open_group_deployment(&config).expect("open");
        let idle = deployment.create_namespace("idle").expect("idle");
        let busy = deployment
            .engine(deployment.create_namespace("busy").expect("busy"))
            .expect("bind busy");
        for i in 0..records {
            deployment
                .engine(idle)
                .expect("bind idle")
                .commit_local(vec![schema_put(&[b'k', i], b"x")], LocalSync::BeforeUse)
                .expect("commit");
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while deployment.coordinator.sets().namespace(idle).is_some() {
            assert!(std::time::Instant::now() < deadline, "never closed");
            deployment.close_idle_namespaces().expect("pass");
        }
        // The second compacts past the closed namespace's records; the third
        // stays in the journal.
        for i in 0..3u8 {
            busy.commit_local(vec![schema_put(&[b'b', i], b"x")], LocalSync::BeforeUse)
                .expect("commit");
        }
        drop(busy);
        {
            let local = deployment.local_journal.as_ref().expect("a local journal");
            let log = local.log().lock().expect("journal lock");
            assert_eq!(log.first_index(), u64::from(records) + 2);
            assert_eq!(log.next_index(), u64::from(records) + 3);
        }
        rig.cut(deployment);
        let deployment = open_group_deployment(&config)
            .unwrap_or_else(|e| panic!("reopen after {records} records: {e}"));
        let engine = deployment.engine(idle).expect("bind idle");
        for i in 0..records {
            assert_eq!(
                engine
                    .get(Partition::Schema, &[b'k', i])
                    .expect("get")
                    .as_deref(),
                Some(b"x".as_slice()),
                "record {i} of {records}"
            );
        }
        drop(engine);
        rig.cut(deployment);
    }
}

/// A namespace being closed for idleness is out of the open sets before its
/// trees are written to tables. A compaction of the member-local journal due
/// in that moment writes them itself before it drops their record: whether
/// the close then succeeds or fails, a power cut after it loses nothing.
#[test]
fn a_compaction_during_an_idle_close_keeps_the_closing_namespaces_record() {
    use super::namespace_gates::AFTER_TAKEN;
    use lsm_tree::fs::{Fault, FaultOp, FaultRule};
    for close_fails in [true, false] {
        let case = format!("close fails {close_fails}");
        let rig = PowerRig::new();
        let mut config = rig.config();
        config.oplog_segment_max_entries = 2;
        config.local_journal_compact_entries = 4;
        let deployment = open_group_deployment(&config).expect("open");
        let idle = deployment.create_namespace("idle").expect("idle");
        let busy = deployment.create_namespace("busy").expect("busy");
        deployment
            .engine(idle)
            .expect("bind idle")
            .commit_local(vec![schema_put(b"kept", b"x")], LocalSync::BeforeUse)
            .expect("commit");
        let writer = deployment.engine(busy).expect("bind busy");
        let faults = Arc::clone(&rig.faults);
        AFTER_TAKEN.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                // Two compactions' worth.
                for i in 0..8u8 {
                    writer
                        .commit_local(vec![schema_put(&[b'b', i], b"x")], LocalSync::BeforeUse)
                        .expect("commit while closing");
                }
                // The compactions wrote the closing trees to tables, so the
                // device flush is what the close has left to fail in.
                if close_fails {
                    let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
                    faults.arm(FaultRule::new(FaultOp::SyncDevice, refuse));
                }
            }));
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let closed = loop {
            let closed = deployment.close_idle_namespaces();
            if AFTER_TAKEN.with(|hook| hook.borrow().is_none()) {
                break closed;
            }
            closed.expect("a pass that closed nothing");
            assert!(std::time::Instant::now() < deadline, "{case}: never taken");
        };
        rig.faults.clear();
        assert_eq!(closed.is_err(), close_fails, "{case}: {closed:?}");
        let first_index = {
            let local = deployment.local_journal.as_ref().expect("a local journal");
            local.log().lock().expect("journal lock").first_index()
        };
        assert_eq!(first_index, 8, "{case}: the closing set's record stayed");
        rig.cut(deployment);
        let deployment =
            open_group_deployment(&config).unwrap_or_else(|e| panic!("{case}: reopen: {e}"));
        for (id, key) in [(idle, b"kept".as_slice()), (busy, b"b\x07")] {
            let engine = deployment.engine(id).expect("bind");
            let held = engine.get(Partition::Schema, key).expect("get");
            assert_eq!(held.as_deref(), Some(b"x".as_slice()), "{case}: {key:?}");
        }
        rig.cut(deployment);
    }
}

/// A purge of the consensus log due while an idle namespace is being closed
/// sees its trees too: the floor stays at the bound they have, so an entry
/// only they lack is kept, and what lies below the floor is in tables whether
/// the close then succeeds or fails. Read off the open trees alone, the floor
/// passed an entry no table held yet.
#[test]
fn a_log_purge_during_an_idle_close_keeps_what_the_closing_trees_lack() {
    use super::namespace_gates::AFTER_TAKEN;
    use lsm_tree::fs::{Fault, FaultOp, FaultRule};
    for close_fails in [true, false] {
        let case = format!("close fails {close_fails}");
        let rig = PowerRig::new();
        let config = rig.config();
        let deployment = open_group_deployment(&config).expect("open");
        let idle = deployment.create_namespace("idle").expect("idle");
        let busy = deployment.create_namespace("busy").expect("busy");
        deployment.reset_raft_coverage(0, &[]).expect("establish");
        // Entry `index` writes its own key of the namespace, at a commit
        // timestamp past the resets and folds before it.
        let apply = |deployment: &Deployment, namespace: NamespaceId, index: u8| {
            let put = Mutation::Put {
                partition: PartitionId::Node,
                key: vec![b'k', index],
                value: b"x".to_vec(),
            };
            let unit = coordinode_core::txn::proposal::in_namespace(namespace, [put]);
            let at = deployment.next_seqno();
            deployment
                .apply_raft_proposal(&unit, at, u64::from(index), 0, |_| false)
                .expect("apply");
        };
        apply(&deployment, idle, 0);
        deployment.fold_raft_coverage(0, 1, b"id-of-0", |_| false);
        apply(&deployment, idle, 1);

        let floor = std::rc::Rc::new(std::cell::Cell::new(None));
        AFTER_TAKEN.with(|hook| {
            let (deployment, floor) = (Arc::clone(&deployment), std::rc::Rc::clone(&floor));
            let faults = Arc::clone(&rig.faults);
            *hook.borrow_mut() = Some(Box::new(move || {
                apply(&deployment, busy, 2);
                deployment.fold_raft_coverage(0, 3, b"id-of-2", |_| false);
                floor.set(Some(deployment.raft_durable_floor().expect("floor")));
                // The floor wrote the closing trees to tables, so the device
                // flush is what the close has left to fail in.
                if close_fails {
                    let refuse = Fault::Error(lsm_tree::io::ErrorKind::Other);
                    faults.arm(FaultRule::new(FaultOp::SyncDevice, refuse));
                }
            }));
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while floor.get().is_none() {
            assert!(std::time::Instant::now() < deadline, "{case}: never taken");
            let closed = deployment.close_idle_namespaces();
            assert!(
                closed.is_ok() || floor.get().is_some(),
                "{case}: {closed:?}"
            );
        }
        rig.faults.clear();
        assert_eq!(deployment.namespace_is_open(idle), close_fails, "{case}");
        assert_eq!(floor.get(), Some(1), "{case}: entry 1 is the closing one's");

        rig.cut(deployment);
        let deployment = open_group_deployment(&config).expect("reopen");
        for (namespace, index) in [(idle, 0u8), (idle, 1), (busy, 2)] {
            let engine = deployment.engine(namespace).expect("bind");
            let held = engine
                .get(Partition::Node, &[b'k', index])
                .expect("read the entry's key");
            assert_eq!(held.as_deref(), Some(b"x".as_slice()), "{case}: {index}");
            let tree = TreeId::namespace(namespace, Partition::Node);
            let coverage = deployment.raft_coverage().expect("coverage");
            assert!(coverage.holds(tree, u64::from(index), 0), "{case}: {index}");
        }
        rig.cut(deployment);
    }
}

/// Append to `deployment`'s member-local journal, durably, a record of a
/// namespace's Schema tree that names no namespace; nothing applies it.
fn append_unaddressed_record(deployment: &Deployment, key: &[u8]) {
    use coordinode_core::txn::write_concern::Journal;
    let seqno = deployment.next_seqno();
    deployment
        .local_journal
        .as_ref()
        .expect("a member-local journal")
        .log()
        .lock()
        .expect("journal lock")
        .append_ops(
            vec![crate::oplog::entry::OplogOp::Insert {
                partition: crate::placement::partition_wire_tag(Partition::Schema),
                key: key.to_vec(),
                value: b"unplaced".to_vec(),
            }],
            seqno,
            Journal::Journal,
            0,
        )
        .expect("append");
}

/// A record of a namespace's tree that names no namespace is neither guessed
/// into a tree nor left out quietly: the open refuses it.
#[test]
fn an_unaddressed_member_record_is_refused() {
    let rig = PowerRig::new();
    let config = rig.config();
    let deployment = open_group_deployment(&config).expect("open");
    deployment.create_namespace("a").expect("a");
    deployment.create_namespace("b").expect("b");
    append_unaddressed_record(&deployment, b"late");
    rig.cut(deployment);
    let refused = open_group_deployment(&config);
    assert!(
        matches!(&refused, Err(StorageError::Io(message)) if message.contains("without naming its namespace")),
        "{:?}",
        refused.err()
    );
}

/// A namespace created, and its record written, after a compaction listed the
/// trees it folds: the compaction drops no entry it did not take as applied
/// before listing, so that record, in no listed tree, survives a power cut.
#[test]
fn a_namespace_written_while_a_compaction_lists_its_trees_keeps_its_record() {
    use std::cell::Cell;
    use std::rc::Rc;
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.oplog_segment_max_entries = 2;
    config.local_journal_compact_entries = 4;
    let deployment = open_group_deployment(&config).expect("open");
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let late = Arc::clone(&deployment);
    let created: Rc<Cell<Option<NamespaceId>>> = Rc::new(Cell::new(None));
    let seen = Rc::clone(&created);
    crate::engine::local_journal::AFTER_LISTING.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            let id = late.create_namespace("b").expect("b");
            // Deferred: written inside the compaction, it must not start one.
            late.engine(id)
                .expect("bind b")
                .commit_local(vec![schema_put(b"late", b"of-b")], LocalSync::Deferred)
                .expect("commit b");
            seen.set(Some(id));
        }));
    });
    // The fourth record is due a compaction and, written before use, runs it.
    for i in 0..4u32 {
        a.commit_local(
            vec![schema_put(format!("a{i}").as_bytes(), b"x")],
            LocalSync::BeforeUse,
        )
        .expect("commit a");
    }
    let b_id = created.get().expect("the compaction ran the hook");
    // A record written before use syncs every entry before it, B's included.
    deployment
        .commit_local(vec![member_put(b"after", b"x")], LocalSync::BeforeUse)
        .expect("sync");
    drop(a);
    rig.cut(deployment);
    let deployment = open_group_deployment(&config).expect("reopen");
    assert_eq!(
        deployment
            .engine(b_id)
            .expect("bind b")
            .get(Partition::Schema, b"late")
            .expect("get")
            .as_deref(),
        Some(b"of-b".as_slice())
    );
    rig.cut(deployment);
}

/// A write of the second copy of the consensus records whose sync failed is
/// not taken as done: the bytes may read back and still never reach the
/// disk. The next refresh with the same records writes them again, and they
/// survive a power cut; a refresh after a write that did complete writes
/// nothing.
#[test]
fn a_promise_copy_whose_sync_failed_is_written_again() {
    use crate::engine::promise::PromiseCopy;
    use lsm_tree::fs::{Fault, FaultOp, FaultRule};
    let rig = PowerRig::new();
    let config = rig.config();
    let engine = rig.open_group(&config).expect("open");
    let incarnation = [5u8; 16];
    engine
        .write_promise_copy(&incarnation, b"given")
        .expect("first write");
    rig.faults.arm(
        FaultRule::new(
            FaultOp::SyncAll,
            Fault::Error(lsm_tree::io::ErrorKind::Other),
        )
        .times(1),
    );
    assert!(
        engine.write_promise_copy(&incarnation, b"next").is_err(),
        "the failed sync must fail the write"
    );
    rig.faults.clear();
    engine
        .refresh_promise_copy(&incarnation, || Ok(b"next".to_vec()))
        .expect("refresh");
    rig.cut(engine);
    let engine = rig.open_group(&config).expect("reopen");
    assert_eq!(
        engine.read_promise_copy().expect("read"),
        PromiseCopy::Held {
            incarnation,
            payload: b"next".to_vec()
        },
        "the records survive the cut"
    );
    rig.cut(engine);
}

/// Records this process already wrote durably are not written again: an
/// unchanged vote costs no file access at all.
#[test]
fn a_promise_copy_already_durable_is_not_written_again() {
    let rig = PowerRig::new();
    let config = rig.config();
    let engine = rig.open_group(&config).expect("open");
    let incarnation = [5u8; 16];
    engine
        .refresh_promise_copy(&incarnation, || Ok(b"given".to_vec()))
        .expect("write");
    let opened = rig.faults.open_count();
    engine
        .refresh_promise_copy(&incarnation, || Ok(b"given".to_vec()))
        .expect("refresh what is already durable");
    assert_eq!(
        rig.faults.open_count(),
        opened,
        "records already written durably are not touched again"
    );
    rig.cut(engine);
}

/// A store that ran in a group is refused when opened with a journal of its
/// own, as a store outside any group is: it would write outside the group's
/// log. The refusal changes nothing, and the store opens as a member again
/// with its records.
#[test]
fn a_member_store_is_refused_an_own_journal_and_left_as_it_was() {
    let rig = PowerRig::new();
    let config = rig.config();
    let engine = rig.open_group(&config).expect("open");
    engine
        .bind_consensus_log(&[3u8; 16])
        .expect("bind the consensus log");
    engine
        .commit_local(vec![member_put(b"vote", b"v3")], LocalSync::BeforeUse)
        .expect("commit");
    rig.cut(engine);
    let refused = StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new()));
    assert!(
        matches!(refused, Err(StorageError::GroupMemberStore { .. })),
        "a member's store opened with its own journal, got {:?}",
        refused.err()
    );
    assert!(
        !config.endpoints[0].path.join("oplog").join("0").exists(),
        "the refused open started a journal of its own"
    );
    let engine = rig.open_group(&config).expect("reopen as a member");
    assert_eq!(
        engine
            .get(Partition::Raft, b"vote")
            .expect("get")
            .as_deref(),
        Some(b"v3".as_slice())
    );
    rig.cut(engine);
}

/// A store opened without a journal by something that is not a group (an
/// offline check, a test harness) is still a store outside any group: no
/// consensus log was bound to it, so it opens with its own journal again.
#[test]
fn a_store_opened_without_a_journal_but_no_group_is_still_its_own() {
    let rig = PowerRig::new();
    let config = rig.config();
    let engine = rig.open_group(&config).expect("open without a journal");
    engine
        .commit_local(vec![member_put(b"mark", b"m")], LocalSync::BeforeUse)
        .expect("commit");
    rig.stop(engine);
    let (engine, _) = rig.open_with(&config);
    assert_eq!(
        engine
            .get(Partition::Raft, b"mark")
            .expect("get")
            .as_deref(),
        Some(b"m".as_slice())
    );
    rig.cut(engine);
}

/// The retirement of a journal into its store, cut short after it covered
/// every tree and removed the oldest segments (the order it removes them
/// in), is finished by the next one, and the store then opens with every
/// entry and a journal that starts above them.
#[test]
fn a_journal_retirement_cut_short_is_finished_by_the_next_one() {
    let dir = TempDir::new().expect("tmp");
    let mut config = durable_cfg(&dir);
    config.oplog_segment_max_entries = 2;
    let names = ["a", "b", "c", "d", "e"];
    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&config, Arc::clone(&oracle)).expect("open");
        for (n, name) in names.iter().enumerate() {
            commit_at(
                &engine,
                &oracle,
                &two_tree_commit(name, n as u64),
                Journal::Journal,
            );
        }
    }
    // The retirement's first step, then part of its removal.
    {
        let engine = StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new()))
            .expect("reopen");
        engine.persist_coverage_base().expect("cover every tree");
    }
    let mut segments: Vec<_> = std::fs::read_dir(dir.path().join("oplog").join("0"))
        .expect("journal")
        .map(|e| e.expect("entry").path())
        .collect();
    segments.sort();
    assert!(segments.len() >= 3, "segments: {segments:?}");
    for segment in &segments[..segments.len() / 2] {
        std::fs::remove_file(segment).expect("remove");
    }

    assert!(Deployment::retire_embedded_journal(&config).expect("retire"));
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&config, Arc::clone(&oracle)).expect("open");
    for name in names {
        assert_eq!(
            engine
                .get(Partition::Node, format!("node:00:{name}").as_bytes())
                .expect("get")
                .as_deref(),
            Some(name.as_bytes()),
            "{name}"
        );
    }
    commit_at(&engine, &oracle, &two_tree_commit("f", 5), Journal::Journal);
    drop(engine);
    let engine = StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new()))
        .expect("open after a write on the retired store");
    assert!(
        engine
            .get(Partition::Node, b"node:00:f")
            .expect("get")
            .is_some()
    );
}

/// A power cut after the retirement removed the journal's segments but
/// before the directory sync can bring any subset of them back: the removals
/// were not durable. Whichever come back, a gap among them included, the
/// next retirement finishes the job, and the store holds every entry and
/// takes writes again.
#[test]
fn retired_segments_that_come_back_after_a_cut_are_retired_again() {
    let names = ["a", "b", "c", "d", "e", "f", "g"];
    // Which of the removed segments the cut brings back, by position.
    let subsets: [fn(usize) -> bool; 4] = [|_| true, |i| i % 2 == 0, |i| i % 2 == 1, |i| i > 0];
    for (round, comes_back) in subsets.into_iter().enumerate() {
        let dir = TempDir::new().expect("tmp");
        let mut config = durable_cfg(&dir);
        config.oplog_segment_max_entries = 2;
        {
            let oracle = Arc::new(TimestampOracle::new());
            let engine = StorageEngine::open_embedded(&config, Arc::clone(&oracle)).expect("open");
            for (n, name) in names.iter().enumerate() {
                commit_at(
                    &engine,
                    &oracle,
                    &two_tree_commit(name, n as u64),
                    Journal::Journal,
                );
            }
        }
        let journal = dir.path().join("oplog").join("0");
        let mut segments: Vec<_> = std::fs::read_dir(&journal)
            .expect("journal")
            .map(|e| e.expect("entry").path())
            .collect();
        segments.sort();
        assert!(segments.len() >= 3, "segments: {segments:?}");
        let saved: Vec<(std::path::PathBuf, Vec<u8>)> = segments
            .iter()
            .map(|p| (p.clone(), std::fs::read(p).expect("read segment")))
            .collect();

        assert!(Deployment::retire_embedded_journal(&config).expect("retire"));
        // The cut: the removals were not durable, some segments are back.
        for (i, (path, bytes)) in saved.iter().enumerate() {
            if comes_back(i) {
                std::fs::write(path, bytes).expect("bring back");
            }
        }

        Deployment::retire_embedded_journal(&config)
            .unwrap_or_else(|e| panic!("round {round}: retire again: {e}"));
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&config, Arc::clone(&oracle))
            .unwrap_or_else(|e| panic!("round {round}: open: {e}"));
        for name in names {
            assert_eq!(
                engine
                    .get(Partition::Node, format!("node:00:{name}").as_bytes())
                    .expect("get")
                    .as_deref(),
                Some(name.as_bytes()),
                "round {round}: {name}"
            );
        }
        commit_at(
            &engine,
            &oracle,
            &two_tree_commit("z", 99),
            Journal::Journal,
        );
        drop(engine);
        let engine = StorageEngine::open_embedded(&config, Arc::new(TimestampOracle::new()))
            .unwrap_or_else(|e| panic!("round {round}: reopen after a write: {e}"));
        assert!(
            engine
                .get(Partition::Node, b"node:00:z")
                .expect("get")
                .is_some(),
            "round {round}"
        );
    }
}

/// A member's own record is written while client writes are refused for
/// space, out of the upper half of the reserve; once free space falls into
/// the lower half, which the flushes retiring those records need, it is
/// refused too.
#[test]
fn member_records_use_the_upper_half_of_the_space_reserve() {
    let rig = PowerRig::new();
    let config = rig.config();
    let engine = rig.open_group(&config).expect("open");
    let space = engine.space();
    let free = space.available_bytes();
    // Free space at two thirds of the reserve, under it and above its half:
    // client writes stop, records go on. The margin on either side is a
    // sixth of the free space, so other writers on the disk running the test
    // do not move free space across a threshold meanwhile.
    space.set_reserve(free + free / 2, u64::MAX);
    assert!(space.admit().is_err(), "client writes are admitted");
    engine
        .commit_local(vec![member_put(b"vote", b"v")], LocalSync::BeforeUse)
        .expect("a record within the recovery half");
    // Free space under half the reserve: the rest is the flushes' to use, so
    // a recovery record of another partition is refused.
    space.set_reserve(free.checked_mul(3).expect("a measured disk"), u64::MAX);
    let guard = LocalWrite::Put {
        partition: Partition::Schema,
        key: b"guard".to_vec(),
        value: b"g".to_vec(),
    };
    assert!(
        matches!(
            engine.commit_local(vec![guard], LocalSync::BeforeUse),
            Err(StorageError::OutOfSpace { .. })
        ),
        "a record took the space its retirement needs"
    );
    // The consensus state still goes on: a vote, commit or purge point the
    // consensus engine cannot save stops the group, and the records are a
    // few fixed keys rewritten in place.
    engine
        .commit_local(vec![member_put(b"vote", b"w")], LocalSync::BeforeUse)
        .expect("the consensus state is saved below half the reserve");
    space.set_reserve(0, 0);
    rig.cut(engine);
}

#[test]
fn coverage_keys_stay_out_of_user_scans() {
    // The reserved namespace is engine state: a fresh store holds no user
    // data, a whole-partition scan returns only user rows, and the changed-key
    // feed neither reports the markers nor trips over the fold's tombstone.
    let dir = TempDir::new().expect("temp dir");
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).expect("open");
    assert!(
        !engine.holds_user_data().expect("holds_user_data"),
        "a fresh store's coverage record is not user data"
    );
    let since = engine.current_seqno();
    write_batch(
        &engine,
        &oracle,
        &[Mutation::Put {
            partition: PartitionId::Blob,
            key: b"blob:aa".to_vec(),
            value: b"x".to_vec(),
        }],
    );
    engine.oplog_purge_expired(0, u64::MAX).expect("fold");
    let rows: Vec<Vec<u8>> = engine
        .prefix_scan(Partition::Blob, b"")
        .expect("scan")
        .map(|g| g.into_inner().expect("row").0.to_vec())
        .collect();
    assert_eq!(rows, vec![b"blob:aa".to_vec()]);
    assert_eq!(
        engine
            .changed_keys_since(Partition::Blob, since)
            .expect("changed keys"),
        vec![b"blob:aa".to_vec()]
    );
    assert!(engine.holds_user_data().expect("holds_user_data"));
}

#[cfg(feature = "columnar")]
#[test]
fn columnar_row_survives_crash_via_journal_replay() {
    // A columnar table write is journalled at its commit_ts before it touches
    // the table tree. With NO explicit flush, a crash loses the memtable — the
    // oplog must replay the row on reopen, exactly like the partition path.
    let dir = TempDir::new().expect("temp dir");

    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).expect("open");
        let ts = oracle.next().as_raw();
        engine
            .columnar_insert("Trade", b"row:0001".to_vec(), b"AAPL".to_vec(), ts)
            .expect("columnar_insert");
        // Crash: drop without flush_columnar_table / persist.
    }

    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle).expect("reopen");
        let rows = engine.columnar_scan("Trade", u64::MAX).expect("scan");
        assert_eq!(
            rows,
            vec![(b"row:0001".to_vec(), b"AAPL".to_vec())],
            "journal replay must restore an un-flushed columnar row"
        );
    }
}

#[cfg(feature = "columnar")]
#[test]
fn flushed_columnar_row_not_replayed_over_newer_state() {
    // A columnar row made durable (flushed to SST) before the crash must be
    // SKIPPED on recovery (entry.ts <= tree persisted seqno), while a later
    // un-flushed overwrite IS replayed — no stale resurrection of the old value.
    let dir = TempDir::new().expect("temp dir");

    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).expect("open");
        let ts1 = oracle.next().as_raw();
        engine
            .columnar_insert("Trade", b"row:0007".to_vec(), b"v1-durable".to_vec(), ts1)
            .expect("insert v1");
        engine.flush_columnar_table("Trade").expect("flush");

        let ts2 = oracle.next().as_raw();
        engine
            .columnar_insert(
                "Trade",
                b"row:0007".to_vec(),
                b"v2-journalled".to_vec(),
                ts2,
            )
            .expect("insert v2");
        // Crash: v2 lives only in the oplog.
    }

    {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_embedded(&durable_cfg(&dir), oracle).expect("reopen");
        let rows = engine.columnar_scan("Trade", u64::MAX).expect("scan");
        assert_eq!(
            rows,
            vec![(b"row:0007".to_vec(), b"v2-journalled".to_vec())],
            "recovery must skip the flushed row and replay only the un-flushed overwrite"
        );
    }
}

#[cfg(feature = "columnar")]
#[test]
fn late_finalized_columnar_row_survives_a_crash() {
    // The late-finalize order on a columnar table: the newer row reaches an
    // SST, the older-timestamped one is only in the memtable when power goes.
    // A table whose highest persisted seqno stands in for coverage skips it.
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        let t100 = oracle.next().as_raw();
        let t200 = oracle.next().as_raw();
        engine
            .columnar_insert("Trade", b"row:0200".to_vec(), b"t200".to_vec(), t200)
            .expect("insert t200");
        engine.flush_columnar_table("Trade").expect("flush t200");
        engine
            .columnar_insert("Trade", b"row:0100".to_vec(), b"t100".to_vec(), t100)
            .expect("insert t100");
        rig.cut(engine);
    }
    let (engine, _) = rig.open();
    assert_eq!(
        engine.columnar_scan("Trade", u64::MAX).expect("scan"),
        vec![
            (b"row:0100".to_vec(), b"t100".to_vec()),
            (b"row:0200".to_vec(), b"t200".to_vec()),
        ],
        "both rows, and nothing of the table's coverage record"
    );
}

#[cfg(feature = "columnar")]
#[test]
fn a_dropped_columnar_table_is_not_resurrected_by_replay() {
    // Rows journalled for a table that was then dropped belong to that table
    // alone: replay must not recreate it, and a new table under the same name
    // starts empty rather than inheriting them.
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        engine
            .columnar_insert(
                "Scratch",
                b"row:old".to_vec(),
                b"old".to_vec(),
                oracle.next().as_raw(),
            )
            .expect("insert");
        engine.drop_columnar_table("Scratch").expect("drop");
        engine.persist().expect("persist");
        rig.cut(engine);
    }
    {
        let (engine, _) = rig.open();
        assert!(
            engine.columnar_table_tree("Scratch").is_none(),
            "replay must not recreate a dropped table"
        );
        engine.create_columnar_table("Scratch").expect("recreate");
        rig.cut(engine);
    }
    let (engine, _) = rig.open();
    assert_eq!(
        engine.columnar_scan("Scratch", u64::MAX).expect("scan"),
        Vec::<(Vec<u8>, Vec<u8>)>::new(),
        "a table recreated under the old name starts empty"
    );
}

#[cfg(feature = "columnar")]
#[test]
fn folded_columnar_coverage_hides_its_record_and_replays_nothing_twice() {
    // After a fold the table's markers are gone and its base covers them; a
    // row committed after the fold and lost in a crash is replayed once, and
    // the scan never shows the record.
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        for i in 0..3u8 {
            engine
                .columnar_insert(
                    "Trade",
                    vec![b'r', b'0' + i],
                    vec![i],
                    oracle.next().as_raw(),
                )
                .expect("insert");
        }
        engine.oplog_purge_expired(0, u64::MAX).expect("fold");
        engine
            .columnar_insert("Trade", b"r9".to_vec(), vec![9], oracle.next().as_raw())
            .expect("insert after fold");
        rig.cut(engine);
    }
    for _ in 0..2 {
        let (engine, _) = rig.open();
        assert_eq!(
            engine.columnar_scan("Trade", u64::MAX).expect("scan"),
            vec![
                (b"r0".to_vec(), vec![0]),
                (b"r1".to_vec(), vec![1]),
                (b"r2".to_vec(), vec![2]),
                (b"r9".to_vec(), vec![9]),
            ]
        );
        rig.cut(engine);
    }
}

/// A commit writes two tables and a partition, its rows of the tables taking
/// turns. Whichever of the three has it on disk when the power goes, the
/// replay gives every other one the whole of what it lacks, and an open after
/// that finds nothing to add. Bug prevented: a table took the first of its
/// rows with the entry's marker, and the rest were passed over as held.
#[cfg(feature = "columnar")]
#[test]
fn a_replayed_commit_gives_each_table_all_its_rows() {
    let label = coordinode_core::schema::label_id::LabelId::new(1).expect("a label id");
    let row = |table: &str, key: &str| Mutation::TableRow {
        tree: crate::columnar::tree_id(table, label),
        label,
        key: key.as_bytes().to_vec(),
        value: b"v".to_vec(),
    };
    let node = Mutation::Put {
        partition: PartitionId::Node,
        key: b"node:00:1".to_vec(),
        value: b"n".to_vec(),
    };
    for on_disk in [None, Some("Trade"), Some("Quote"), Some("Node")] {
        let rig = PowerRig::new();
        let (engine, oracle) = rig.open();
        for table in ["Trade", "Quote"] {
            let tree = crate::columnar::tree_id(table, label);
            engine.create_columnar_table(&tree).expect("create");
        }
        write_batch(
            &engine,
            &oracle,
            &[
                row("Trade", "t1"),
                row("Quote", "q1"),
                node.clone(),
                row("Trade", "t2"),
                row("Quote", "q2"),
            ],
        );
        match on_disk {
            Some("Node") => engine
                .tree(Partition::Node)
                .expect("tree")
                .flush_active_memtable(0)
                .expect("flush"),
            Some(table) => engine
                .flush_columnar_table(&crate::columnar::tree_id(table, label))
                .expect("flush"),
            None => {}
        }
        rig.cut(engine);

        for open in 0..2 {
            let (engine, _) = rig.open();
            for (table, keys) in [("Trade", ["t1", "t2"]), ("Quote", ["q1", "q2"])] {
                let tree = crate::columnar::tree_id(table, label);
                let held = engine.columnar_scan(&tree, u64::MAX).expect("scan");
                let whole = keys.map(|key| (key.as_bytes().to_vec(), b"v".to_vec()));
                assert_eq!(held, whole, "{on_disk:?} on disk, open {open}: {table}");
            }
            let read = engine.get(Partition::Node, b"node:00:1").expect("read");
            assert!(read.is_some(), "{on_disk:?} on disk, open {open}");
            rig.cut(engine);
        }
    }
}

/// One commit of the crash campaign: a put naming it, an edge carrying its
/// number and a +1 on a shared counter, across three trees.
fn campaign_commit(i: u64) -> Vec<Mutation> {
    crate::engine::scope::store_unit([
        Mutation::Put {
            partition: PartitionId::Node,
            key: format!("node:00:c{i:04}").into_bytes(),
            value: b"x".to_vec(),
        },
        Mutation::Merge {
            partition: PartitionId::Adj,
            key: b"adj:C:out:1".to_vec(),
            operand: crate::engine::merge::encode_add(i),
        },
        Mutation::Merge {
            partition: PartitionId::Counter,
            key: b"counter:campaign".to_vec(),
            operand: crate::engine::merge::encode_counter_delta(1),
        },
    ])
}

const CAMPAIGN_COMMITS: u64 = 24;

/// Run the campaign workload until the first failure: late-finalized
/// timestamps, a full flush, a flush of one tree alone and a fold along the
/// way. Returns the commits acknowledged before the failure.
fn run_campaign(engine: &StorageEngine, oracle: &TimestampOracle) -> Vec<u64> {
    // Timestamps reserved up front and used in pairs out of order, so every
    // other commit finalizes behind a newer one.
    let ts: Vec<u64> = (0..CAMPAIGN_COMMITS)
        .map(|_| oracle.next().as_raw())
        .collect();
    let mut acked = Vec::new();
    for i in 0..CAMPAIGN_COMMITS {
        let slot = if i % 2 == 0 { i + 1 } else { i - 1 };
        if engine
            .commit_journaled(&campaign_commit(i), ts[slot as usize])
            .is_err()
        {
            return acked;
        }
        acked.push(i);
        let step = match i {
            7 => engine.persist(),
            // One tree's flush made durable alone.
            11 => engine.tree(Partition::Adj).and_then(|t| {
                t.flush_active_memtable(0)?;
                Ok(t.persist_flushes()?)
            }),
            // One tree's flush left to the next barrier, as the flush
            // workers leave it: the purge below is that barrier.
            13 => engine
                .tree(Partition::Node)
                .and_then(|t| Ok(t.flush_active_memtable(0)?)),
            15 => engine.oplog_purge_expired(0, u64::MAX).map(|_| ()),
            _ => Ok(()),
        };
        if step.is_err() {
            return acked;
        }
    }
    acked
}

/// What a recovered store must hold: every acknowledged commit, and every
/// commit that is there at all exactly once in every tree it touched.
fn check_campaign(engine: &StorageEngine, acked: &[u64], label: &str) {
    let present: Vec<u64> = (0..CAMPAIGN_COMMITS)
        .filter(|i| {
            engine
                .get(Partition::Node, format!("node:00:c{i:04}").as_bytes())
                .expect("get")
                .is_some()
        })
        .collect();
    for i in acked {
        assert!(present.contains(i), "{label}: acknowledged commit {i} lost");
    }
    let counter = engine
        .get(Partition::Counter, b"counter:campaign")
        .expect("get counter")
        .map(|v| crate::engine::merge::decode_counter(&v).expect("decode"))
        .unwrap_or(0);
    assert_eq!(
        counter,
        present.len() as i64,
        "{label}: the counter must count each present commit once (present {present:?})"
    );
    let edges: Vec<u64> = engine
        .get(Partition::Adj, b"adj:C:out:1")
        .expect("get adj")
        .map(|v| {
            coordinode_core::graph::edge::PostingList::from_bytes(&v)
                .expect("posting list")
                .iter()
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(
        edges, present,
        "{label}: the edges must be the present commits"
    );
}

/// One cut point: the k-th operation of `op` fails, the power goes, and the
/// store must reopen consistent, twice. Returns whether the workload reached
/// the cut (it completes untouched once `k` exceeds its operations).
fn cut_at(op: lsm_tree::fs::FaultOp, k: u64) -> bool {
    use lsm_tree::fs::{Fault, FaultRule};
    let rig = PowerRig::new();
    let (engine, oracle) = rig.open();
    rig.faults
        .arm(FaultRule::new(op, Fault::Error(lsm_tree::io::ErrorKind::Other)).skip(k));
    let acked = run_campaign(&engine, &oracle);
    let reached = (acked.len() as u64) < CAMPAIGN_COMMITS;
    rig.cut(engine);
    for round in 0..2 {
        let (engine, _) = rig.open();
        check_campaign(&engine, &acked, &format!("{op:?} cut at {k}, open {round}"));
        rig.cut(engine);
    }
    reached
}

/// A power cut at every operation of one kind the workload performs. The
/// cut points are independent stores, so they run on parallel threads in
/// windows until a whole window completes the workload untouched. Returns
/// how many cut points the workload reached.
fn cut_at_every(op: lsm_tree::fs::FaultOp) -> u64 {
    let window = std::thread::available_parallelism().map_or(4, |n| n.get() as u64);
    let mut reached = 0;
    let mut start = 0;
    loop {
        let hits: Vec<bool> = std::thread::scope(|s| {
            let handles: Vec<_> = (start..start + window)
                .map(|k| s.spawn(move || cut_at(op, k)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("cut point thread"))
                .collect()
        });
        let window_hits = hits.iter().filter(|&&hit| hit).count() as u64;
        reached += window_hits;
        if window_hits < window {
            return reached;
        }
        start += window;
    }
}

#[test]
fn a_power_cut_at_any_sync_leaves_every_commit_once() {
    // Every journal append and every table/manifest publish ends in a sync:
    // a full one, or a data sync where the trees order their writes with a
    // barrier. Cutting at both walks the whole durability order.
    let full = cut_at_every(lsm_tree::fs::FaultOp::SyncAll);
    let data = cut_at_every(lsm_tree::fs::FaultOp::SyncData);
    assert!(full + data > 0, "the workload reached no sync");
}

#[test]
fn a_power_cut_at_any_write_leaves_every_commit_once() {
    // A failed write leaves a torn record or table behind; recovery must
    // read past it exactly as past a cut at a sync.
    assert!(cut_at_every(lsm_tree::fs::FaultOp::Write) > 0);
}

/// A commit writing `name` into the node tree and an edge numbered `n` into
/// the adjacency tree: one entry, two trees, in the store's namespace.
fn two_tree_commit(name: &str, n: u64) -> Vec<Mutation> {
    crate::engine::scope::store_unit([
        Mutation::Put {
            partition: PartitionId::Node,
            key: format!("node:00:{name}").into_bytes(),
            value: name.as_bytes().to_vec(),
        },
        Mutation::Merge {
            partition: PartitionId::Adj,
            key: b"adj:V:out:1".to_vec(),
            operand: crate::engine::merge::encode_add(n),
        },
    ])
}

/// Whether `name`'s node row is there, and the edges the adjacency tree holds.
fn two_tree_state(engine: &StorageEngine, name: &str) -> (bool, Vec<u64>) {
    let node = engine
        .get(Partition::Node, format!("node:00:{name}").as_bytes())
        .expect("get node")
        .is_some();
    let edges = engine
        .get(Partition::Adj, b"adj:V:out:1")
        .expect("get adj")
        .map(|v| {
            coordinode_core::graph::edge::PostingList::from_bytes(&v)
                .expect("posting list")
                .iter()
                .collect()
        })
        .unwrap_or_default();
    (node, edges)
}

fn commit_at(engine: &StorageEngine, oracle: &TimestampOracle, m: &[Mutation], level: Journal) {
    engine
        .commit_logged(m, oracle.next().as_raw(), level)
        .expect("commit");
}

/// A volatile commit is visible as soon as it returns, and a power cut
/// before its sync takes it, never the journaled commit before it.
#[test]
fn a_volatile_commit_is_visible_at_once_and_a_power_cut_takes_only_it() {
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Journal);
        commit_at(&engine, &oracle, &two_tree_commit("b", 2), Journal::Memory);
        assert_eq!(
            two_tree_state(&engine, "b"),
            (true, vec![1, 2]),
            "a volatile commit reads back the moment it returns"
        );
        rig.cut(engine);
    }
    let (engine, _) = rig.open();
    assert_eq!(two_tree_state(&engine, "a"), (true, vec![1]));
    assert!(
        !two_tree_state(&engine, "b").0,
        "the unsynced commit is lost"
    );
}

/// A journaled commit syncs the journal up to itself, so the volatile
/// commits before it survive a power cut with it.
#[test]
fn a_journaled_commit_makes_the_volatile_commits_before_it_durable() {
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Memory);
        commit_at(&engine, &oracle, &two_tree_commit("b", 2), Journal::Cache);
        commit_at(&engine, &oracle, &two_tree_commit("c", 3), Journal::Journal);
        rig.cut(engine);
    }
    let (engine, _) = rig.open();
    for name in ["a", "b", "c"] {
        assert!(two_tree_state(&engine, name).0, "{name} must survive");
    }
    assert_eq!(two_tree_state(&engine, "c").1, vec![1, 2, 3]);
}

/// Log before data: flushing one tree syncs the journal first. Without that,
/// a volatile commit's node row reached a table while its journal entry, and
/// so its edge in the other tree, was lost to the cut: half a commit.
#[test]
fn a_table_flush_syncs_the_journal_before_it_writes() {
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Memory);
        engine
            .persist_partition(Partition::Node)
            .expect("flush the node tree");
        commit_at(&engine, &oracle, &two_tree_commit("b", 2), Journal::Memory);
        rig.cut(engine);
    }
    let (engine, _) = rig.open();
    let (a, edges) = two_tree_state(&engine, "a");
    assert!(
        a && edges.first() == Some(&1),
        "the commit whose row reached a table is whole: {edges:?}"
    );
    // A background flush may have synced the later commit too; either way it
    // is whole or absent.
    let (b, _) = two_tree_state(&engine, "b");
    assert_eq!(
        edges,
        if b { vec![1, 2] } else { vec![1] },
        "a commit is never half there"
    );
}

/// The background flusher syncs a volatile commit within its interval with
/// no other write to do it.
#[test]
fn the_flusher_syncs_a_volatile_commit_within_its_interval() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.volatile_flush_interval_ms = 10;
    {
        let (engine, oracle) = rig.open_with(&config);
        commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Memory);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while engine.journal_crash_point(CrashKind::PowerCut).is_some() {
            assert!(
                std::time::Instant::now() < deadline,
                "the flusher never synced the commit"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        rig.cut(engine);
    }
    let (engine, _) = rig.open();
    assert_eq!(two_tree_state(&engine, "a"), (true, vec![1]));
}

/// A killed process keeps what `cache` handed to the operating system and
/// loses what `memory` left in its own buffer, in log order.
#[test]
fn a_killed_process_keeps_cache_commits_and_loses_memory_ones() {
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Cache);
        commit_at(&engine, &oracle, &two_tree_commit("b", 2), Journal::Memory);
        rig.kill(engine);
    }
    let (engine, _) = rig.open();
    assert_eq!(two_tree_state(&engine, "a"), (true, vec![1]));
    assert!(
        !two_tree_state(&engine, "b").0,
        "the buffered commit is lost"
    );
}

/// A durable view stops below a volatile commit until the journal syncs it,
/// and choosing the view syncs nothing: the commit is still unsynced after
/// any number of choices, and a journaled commit, which syncs everything
/// before it, brings it into the view.
#[test]
fn a_durable_view_excludes_an_unsynced_commit_without_syncing() {
    let rig = PowerRig::new();
    let (engine, oracle) = rig.open();
    let ts = oracle.next().as_raw();
    engine
        .commit_logged(&two_tree_commit("a", 1), ts, Journal::Memory)
        .expect("commit");
    let fresh = oracle.next().as_raw();
    for _ in 0..3 {
        assert!(
            engine.durable_view(fresh) <= ts,
            "a durable view reaches past an unsynced commit"
        );
    }
    assert!(
        engine.journal_crash_point(CrashKind::PowerCut).is_some(),
        "choosing a view synced the journal"
    );
    commit_at(&engine, &oracle, &two_tree_commit("b", 2), Journal::Journal);
    let fresh = oracle.next().as_raw();
    assert_eq!(
        engine.durable_view(fresh),
        fresh,
        "everything is durable now"
    );
    rig.cut(engine);
}

/// Commit timestamps need not follow journal order: an unsynced commit
/// stamped lower than an earlier unsynced one bounds the view, and a sync
/// lifts the bound past both.
#[test]
fn a_durable_view_follows_the_lowest_unsynced_timestamp() {
    let rig = PowerRig::new();
    let (engine, oracle) = rig.open();
    let low = oracle.next().as_raw();
    let high = oracle.next().as_raw();
    engine
        .commit_logged(&two_tree_commit("high", 2), high, Journal::Memory)
        .expect("high");
    assert!(engine.durable_view(oracle.next().as_raw()) <= high);
    engine
        .commit_logged(&two_tree_commit("low", 1), low, Journal::Cache)
        .expect("low");
    assert!(engine.durable_view(oracle.next().as_raw()) <= low);
    crate::engine::oplog_journal::sync_journal(engine.oplog.as_ref().expect("journal"))
        .expect("sync");
    let fresh = oracle.next().as_raw();
    assert_eq!(engine.durable_view(fresh), fresh);
    rig.cut(engine);
}

/// The unsynced tail is bounded: past sixteen times the flush size the
/// writer syncs before it is answered, with the flusher held off.
#[test]
fn the_unsynced_tail_is_bounded() {
    let rig = PowerRig::new();
    let mut config = rig.config();
    config.volatile_flush_bytes = 1;
    let (engine, oracle) = rig.open_with(&config);
    commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Memory);
    assert!(
        engine.journal_crash_point(CrashKind::PowerCut).is_none(),
        "a write past the cap left the tail unsynced"
    );
    rig.cut(engine);
    let (engine, _) = rig.open();
    assert_eq!(two_tree_state(&engine, "a"), (true, vec![1]));
}

/// A journaled retry of an operation a volatile write already bound applies
/// nothing, and answers with the recorded commit: that answer promises the
/// binding is durable, so the retry syncs the journal before it returns.
/// Without that, a power cut lost the operation the retry reported
/// committed.
#[test]
fn a_journaled_retry_of_a_volatile_operation_makes_it_durable() {
    use coordinode_core::txn::operation::{
        DEFAULT_ADMISSION_WINDOW, INTENT_DIGEST_LEN, ISSUER_ID_LEN, IntentDigest, IssuerId,
        OperationBinding, OperationCommand, OperationId, OperationOutcome,
    };
    let issuer = IssuerId([0x6b; ISSUER_ID_LEN]);
    let op = OperationId {
        issuer,
        incarnation: 1,
        sequence: 1,
    };
    let bound = |attempt| {
        crate::engine::scope::store_unit([
            Mutation::Merge {
                partition: PartitionId::Counter,
                key: b"counter:retry".to_vec(),
                operand: crate::engine::merge::encode_counter_delta(1),
            },
            Mutation::Operation(OperationCommand::Bind(OperationBinding {
                op,
                intent: IntentDigest([7; INTENT_DIGEST_LEN]),
                attempt,
            })),
        ])
    };
    let rig = PowerRig::new();
    {
        let (engine, oracle) = rig.open();
        let enroll = Mutation::Operation(OperationCommand::Enroll {
            issuer,
            incarnation: 1,
            window: DEFAULT_ADMISSION_WINDOW,
        });
        commit_at(&engine, &oracle, &[enroll], Journal::Journal);
        commit_at(&engine, &oracle, &bound(1), Journal::Memory);
        commit_at(&engine, &oracle, &bound(2), Journal::Journal);
        assert!(matches!(
            crate::engine::operations::operation_outcome(&engine, &op).expect("outcome"),
            OperationOutcome::Committed { attempt: 1, .. }
        ));
        rig.cut(engine);
    }
    let (engine, _) = rig.open();
    assert!(
        matches!(
            crate::engine::operations::operation_outcome(&engine, &op).expect("outcome"),
            OperationOutcome::Committed { attempt: 1, .. }
        ),
        "the outcome the journaled retry reported survives"
    );
    let counter = engine
        .get(Partition::Counter, b"counter:retry")
        .expect("get")
        .map(|v| crate::engine::merge::decode_counter(&v).expect("decode"))
        .unwrap_or(0);
    assert_eq!(counter, 1, "applied once");
}

/// After a failed sync the journal takes no write and no table flush runs:
/// a later sync reporting success would not prove the lost pages durable.
#[test]
fn a_failed_journal_sync_refuses_every_later_write_and_flush() {
    let rig = PowerRig::new();
    let (engine, oracle) = rig.open();
    commit_at(&engine, &oracle, &two_tree_commit("a", 1), Journal::Memory);
    {
        let oplog = engine.oplog.as_ref().expect("journal");
        let mut journal = oplog.lock().expect("lock");
        let through = journal.next_index();
        assert!(
            journal
                .note_sync(through, Err(StorageError::Io("injected".into())))
                .is_err()
        );
    }
    for level in [Journal::Journal, Journal::Cache, Journal::Memory] {
        assert!(
            engine
                .commit_logged(&two_tree_commit("b", 2), oracle.next().as_raw(), level)
                .is_err(),
            "{level} write accepted after a failed sync"
        );
    }
    assert!(
        engine.persist().is_err(),
        "a table flush ran with the journal not durable"
    );
    rig.cut(engine);
}

#[test]
fn in_memory_engine_has_no_journal() {
    // A fully volatile (in-memory) config has no oplog-eligible endpoint, so
    // open_with_oracle / open_embedded must not create a journal.
    let config = StorageConfig::with_endpoints_no_persistence(vec![EndpointConfig::new(
        "mem",
        std::path::Path::new("/coordinode-test-in-memory"),
        Media::Ram,
        Durability::Volatile,
        Tier::Memory,
    )])
    .with_fs(Arc::new(lsm_tree::fs::MemFs::new()) as Arc<dyn lsm_tree::fs::Fs>);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(&config, oracle).expect("open in-memory");
    assert!(
        !engine.has_journal(),
        "a fully volatile config must not create a disk journal"
    );
}

mod derived {
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_core::graph::types::Value;
    use coordinode_core::index::derive::{IndexInterpretation, KEY_CODEC, PropertyRef};
    use coordinode_core::index::encoding::{encode_entry_key, encode_tuple};
    use coordinode_core::index::identity::GenerationId;
    use coordinode_core::txn::proposal::{
        DerivedIndexWork, DerivedSource, IndexBinding, Mutation, PartitionId,
    };
    use coordinode_core::txn::timestamp::TimestampOracle;
    use lsm_tree::AbstractTree;
    use std::sync::Arc;
    use tempfile::TempDir;

    use super::{PowerRig, durable_cfg, write_batch};
    use crate::engine::core::StorageEngine;
    use crate::engine::partition::Partition;

    /// The generation of the email index.
    const EMAIL_GEN: GenerationId = GenerationId::from_raw(1);

    fn email_index() -> IndexInterpretation {
        IndexInterpretation {
            codec: KEY_CODEC,
            generation: EMAIL_GEN,
            unique: false,
            sparse: false,
            properties: vec![PropertyRef {
                field: Some(1),
                name: "email".into(),
            }],
            filter: None,
        }
    }

    fn entry_key(email: &str, node_id: u64) -> Vec<u8> {
        let tuple = encode_tuple(&[Value::String(email.into())]).expect("tuple");
        encode_entry_key(EMAIL_GEN, &tuple, node_id)
    }

    /// A node record put for `email`, then the DERIVED work moving the node's
    /// entry from `old` to what that record holds: a unit of the store's
    /// namespace, the record at position 1 after the marker.
    fn unit(node_id: u64, email: &str, old: Option<&str>) -> Vec<Mutation> {
        let mut record = NodeRecord::new(coordinode_core::schema::label_id::FIRST_LABEL_ID);
        record.set(1, Value::String(email.into()));
        crate::engine::scope::store_unit([
            Mutation::Put {
                partition: PartitionId::Node,
                key: format!("node:00:{node_id:04}").into_bytes(),
                value: record.to_msgpack().expect("record"),
            },
            Mutation::Derive(DerivedIndexWork {
                binding: IndexBinding {
                    epoch: 1,
                    interpretation: email_index(),
                },
                node_id,
                valid_from: None,
                old: old.map(|o| vec![Value::String(o.into())]),
                new: DerivedSource::UnitRecord(1),
            }),
        ])
    }

    fn has(engine: &StorageEngine, key: &[u8]) -> bool {
        engine.get(Partition::Idx, key).expect("get").is_some()
    }

    /// The entries a unit's DERIVED work derives land with the unit: the
    /// new value's entry is there, the old value's is gone.
    #[test]
    fn derived_entries_land_with_their_unit() {
        let dir = TempDir::new().expect("temp dir");
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).expect("open");
        write_batch(&engine, &oracle, &unit(1, "a@x", None));
        assert!(has(&engine, &entry_key("a@x", 1)));
        write_batch(&engine, &oracle, &unit(1, "b@x", Some("a@x")));
        assert!(has(&engine, &entry_key("b@x", 1)));
        assert!(!has(&engine, &entry_key("a@x", 1)));
    }

    /// DERIVED work applied while a replacement of its generation is
    /// prepared reaches the replacement: once published, the entry it
    /// derived is there and the one it removed is gone, as in the copy it
    /// replaced.
    #[test]
    fn derived_entries_applied_during_a_replacement_reach_it() {
        let dir = TempDir::new().expect("temp dir");
        let oracle = Arc::new(TimestampOracle::new());
        let engine =
            StorageEngine::open_embedded(&durable_cfg(&dir), oracle.clone()).expect("open");
        write_batch(&engine, &oracle, &unit(1, "a@x", None));
        engine.stage_generation(EMAIL_GEN).expect("stage");
        write_batch(&engine, &oracle, &unit(1, "b@x", Some("a@x")));
        let history = engine.export_generation_history(EMAIL_GEN).expect("export");
        engine
            .import_generation_history(EMAIL_GEN, &history.entries)
            .expect("import");
        engine
            .finish_generation_import(EMAIL_GEN, history.covers_through, history.history_from)
            .expect("finish");
        engine.publish_generation(EMAIL_GEN).expect("publish");
        assert!(has(&engine, &entry_key("b@x", 1)));
        assert!(!has(&engine, &entry_key("a@x", 1)));
    }

    /// The node partition reaches disk, the index partition does not, and
    /// power is lost. Recovery skips the entry for the node partition, which
    /// holds it, yet still derives the index entry from the journalled node
    /// record: data already on disk must not cost the index its entry.
    #[test]
    fn an_index_behind_its_data_is_derived_again_from_the_journal() {
        let rig = PowerRig::new();
        {
            let (engine, oracle) = rig.open();
            write_batch(&engine, &oracle, &unit(7, "late@x", None));
            let node = engine.tree(Partition::Node).expect("node tree");
            node.flush_active_memtable(0)
                .expect("flush the node partition alone");
            node.persist_flushes()
                .expect("persist the node partition alone");
            rig.cut(engine);
        }
        for attempt in 0..2 {
            let (engine, _) = rig.open();
            assert!(
                engine
                    .get(Partition::Node, b"node:00:0007")
                    .expect("get")
                    .is_some(),
                "the node record was on disk"
            );
            assert!(
                has(&engine, &entry_key("late@x", 7)),
                "recovery {attempt} must derive the entry of a node already on disk"
            );
            rig.cut(engine);
        }
    }
}
