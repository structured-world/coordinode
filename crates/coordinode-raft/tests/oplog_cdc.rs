//! Integration tests: Oplog CDC consumer API.
//!
//! Tests verify that:
//!   - `OplogTailer` streams entries from sealed segments
//!   - Resume token resumes the stream from the correct position
//!   - `is_migration` filter excludes/includes entries correctly
//!   - `edge_types` filter only delivers entries touching the requested adj keys
//!   - After RaftNode writes proposals, OplogTailer delivers the committed log entries
//!   - Multiple segments across rotation boundaries are read in order

#![allow(clippy::unwrap_used, clippy::expect_used)]

/// A unit of the store's namespace: its marker, then the operations listed.
macro_rules! unit {
    ($($mutation:expr),* $(,)?) => {
        coordinode_storage::engine::scope::store_unit([$($mutation),*])
    };
}

use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::proposal::{
    Mutation, PartitionId, ProposalIdGenerator, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_raft::cluster::RaftNode;
use coordinode_raft::storage::raft_oplog_dirs;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::oplog::entry::{OplogEntry, OplogOp};
use coordinode_storage::oplog::manager::OplogManager;
use coordinode_storage::oplog::tailer::{CdcFilters, OplogTailer, ResumeToken};

// ── Helpers ───────────────────────────────────────────────────────────────────

fn open_engine(dir: &std::path::Path) -> Arc<StorageEngine> {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    Arc::new(StorageEngine::open(&config).expect("open engine"))
}

fn make_entry(index: u64, ts: u64, is_migration: bool) -> OplogEntry {
    OplogEntry {
        ts,
        term: 1,
        index,
        shard: 0,
        ops: vec![OplogOp::Insert {
            partition: 1,
            key: format!("node:k{index}").into_bytes(),
            value: b"v".to_vec(),
        }],
        is_migration,
        pre_images: None,
    }
}

/// A tailer of `engine`'s Raft log from `token`, told by the member which
/// units took no effect: a repeat of a proposal its apply skipped is not
/// delivered again.
fn raft_tailer(
    engine: &StorageEngine,
    dirs: &[std::path::PathBuf],
    token: ResumeToken,
) -> OplogTailer {
    OplogTailer::new(dirs, token)
        .expect("tailer")
        .with_unit_decisions(coordinode_storage::engine::operations::unit_decisions(
            Arc::clone(engine.deployment()),
        ))
}

fn open_manager(dir: &std::path::Path) -> OplogManager {
    OplogManager::open(dir, 0, 64 * 1024 * 1024, 50_000, 7 * 24 * 3600).expect("open manager")
}

// ── OplogTailer unit-level integration tests ──────────────────────────────────

/// After writing 5 entries to the oplog and sealing, OplogTailer delivers all 5.
#[test]
fn tailer_delivers_all_entries_from_oplog() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = open_manager(dir.path());

    for i in 0..5u64 {
        mgr.append(&make_entry(i, 1000 + i, false)).expect("append");
    }
    mgr.rotate().expect("seal");

    let token = ResumeToken::from_start(0);
    let mut tailer = OplogTailer::new(&[dir.path().to_path_buf()], token).expect("tailer");
    let batch = tailer
        .read_next(100, &CdcFilters::default(), u64::MAX)
        .expect("read");

    assert_eq!(batch.len(), 5, "all 5 entries must be delivered");
    for (i, (entry, _)) in batch.iter().enumerate() {
        assert_eq!(entry.index, i as u64, "entries in index order");
    }
}

/// Resume token correctly resumes after partial consumption.
#[test]
fn tailer_resume_continues_from_last_position() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = open_manager(dir.path());

    for i in 0..8u64 {
        mgr.append(&make_entry(i, 1000 + i, false)).expect("append");
    }
    mgr.rotate().expect("seal");

    // First consumer: read 3 entries
    let dirs = [dir.path().to_path_buf()];
    let mut tailer = OplogTailer::new(&dirs, ResumeToken::from_start(0)).expect("tailer");
    let first = tailer
        .read_next(3, &CdcFilters::default(), u64::MAX)
        .expect("read");
    assert_eq!(first.len(), 3);
    let resume = first[2].1.clone();
    assert_eq!(resume.entry_offset, 3, "token should point past 3rd entry");

    // Second consumer from resume: should get entries 3-7 (5 remaining)
    let mut tailer2 = OplogTailer::new(&dirs, resume).expect("tailer");
    let second = tailer2
        .read_next(100, &CdcFilters::default(), u64::MAX)
        .expect("read");
    assert_eq!(second.len(), 5, "resume delivers remaining 5 entries");
    assert_eq!(second[0].0.index, 3, "first remaining entry is index 3");
    assert_eq!(second[4].0.index, 7);
}

/// `is_migration=Some(false)` filter skips migration entries.
#[test]
fn tailer_filter_skips_migration_entries() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = open_manager(dir.path());

    mgr.append(&make_entry(0, 1000, false)).expect("append"); // normal
    mgr.append(&make_entry(1, 1001, true)).expect("append"); // migration
    mgr.append(&make_entry(2, 1002, false)).expect("append"); // normal
    mgr.append(&make_entry(3, 1003, true)).expect("append"); // migration
    mgr.rotate().expect("seal");

    let filters = CdcFilters {
        is_migration: Some(false),
        ..Default::default()
    };
    let mut tailer =
        OplogTailer::new(&[dir.path().to_path_buf()], ResumeToken::from_start(0)).expect("tailer");
    let batch = tailer.read_next(100, &filters, u64::MAX).expect("read");

    assert_eq!(batch.len(), 2, "only 2 non-migration entries");
    assert!(batch.iter().all(|(e, _)| !e.is_migration));
    assert_eq!(batch[0].0.index, 0);
    assert_eq!(batch[1].0.index, 2);
}

/// `edge_types` filter only delivers entries touching adj keys for that type.
#[test]
fn tailer_filter_edge_type_delivers_only_matching() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = open_manager(dir.path());

    // FOLLOWS adj entry
    mgr.append(&OplogEntry {
        ts: 1000,
        term: 1,
        index: 0,
        shard: 0,
        ops: vec![OplogOp::Insert {
            partition: 2,
            key: b"adj:FOLLOWS:out:\x00\x00\x00\x00\x00\x00\x00\x01".to_vec(),
            value: b"pl".to_vec(),
        }],
        is_migration: false,
        pre_images: None,
    })
    .expect("append");

    // LIKES adj entry
    mgr.append(&OplogEntry {
        ts: 1001,
        term: 1,
        index: 1,
        shard: 0,
        ops: vec![OplogOp::Insert {
            partition: 2,
            key: b"adj:LIKES:out:\x00\x00\x00\x00\x00\x00\x00\x01".to_vec(),
            value: b"pl".to_vec(),
        }],
        is_migration: false,
        pre_images: None,
    })
    .expect("append");

    // Node entry — not an adj key, should not match edge_types filter
    mgr.append(&make_entry(2, 1002, false)).expect("append");

    mgr.rotate().expect("seal");

    let filters = CdcFilters {
        edge_types: vec!["FOLLOWS".to_string()],
        ..Default::default()
    };
    let mut tailer =
        OplogTailer::new(&[dir.path().to_path_buf()], ResumeToken::from_start(0)).expect("tailer");
    let batch = tailer.read_next(100, &filters, u64::MAX).expect("read");

    assert_eq!(batch.len(), 1, "only FOLLOWS entry delivered");
    assert_eq!(batch[0].0.index, 0);
}

/// Tailer reads across segment rotation boundaries in order.
#[test]
fn tailer_reads_across_rotation_boundary() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut mgr = open_manager(dir.path());

    // Segment 1: entries 0-4
    for i in 0..5u64 {
        mgr.append(&make_entry(i, 1000 + i, false)).expect("append");
    }
    mgr.rotate().expect("seal segment 1");

    // Segment 2: entries 5-9
    for i in 5..10u64 {
        mgr.append(&make_entry(i, 1000 + i, false)).expect("append");
    }
    mgr.rotate().expect("seal segment 2");

    let mut tailer =
        OplogTailer::new(&[dir.path().to_path_buf()], ResumeToken::from_start(0)).expect("tailer");
    let all = tailer
        .read_next(100, &CdcFilters::default(), u64::MAX)
        .expect("read");

    assert_eq!(all.len(), 10, "all 10 entries across 2 segments");
    assert_eq!(all[0].0.index, 0);
    assert_eq!(all[9].0.index, 9);
}

// ── RaftNode-level integration test ───────────────────────────────────────────

/// After committing proposals through RaftNode, OplogTailer delivers the
/// corresponding oplog entries.
///
/// The oplog for shard 0 lives in the directories `raft_oplog_dirs` names.
/// After write proposals are committed, the active segment is sealed (either
/// via rotation or on shutdown). The tailer then reads back every applied
/// entry.
#[tokio::test(flavor = "multi_thread")]
async fn cdc_tailer_delivers_raft_proposals() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data_dir = dir.path().to_path_buf();

    let engine = open_engine(&data_dir);
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");

    // Wait for leadership.
    tokio::time::sleep(Duration::from_millis(500)).await;

    let pipeline = node.pipeline();
    let id_gen = ProposalIdGenerator::new();

    let n_proposals = 5u64;
    for i in 1..=n_proposals {
        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: format!("cdc-key-{i}").into_bytes(),
                value: format!("cdc-val-{i}").into_bytes(),
            }],
            commit_ts: Timestamp::from_raw(2000 + i),
            start_ts: Timestamp::from_raw(2000 + i - 1),
            bypass_rate_limiter: false,
        };
        pipeline.propose_and_wait(&proposal).expect("propose");
    }

    // Shutdown flushes and seals the active oplog segment.
    let applied = node.applied_through();
    node.shutdown().await.expect("shutdown");

    let dirs = raft_oplog_dirs(&engine, 0).expect("oplog dirs");
    assert!(
        dirs.active.exists(),
        "the active oplog directory must exist after Raft writes"
    );

    // Tail the oplog from the start.
    let mut tailer = raft_tailer(&engine, &dirs.all, ResumeToken::from_start(0));
    let batch = tailer
        .read_next(1000, &CdcFilters::default(), applied)
        .expect("read oplog entries");

    assert!(
        !batch.is_empty(),
        "tailer must deliver at least 1 entry (bootstrap + proposals)"
    );

    // The Raft oplog stores entries as OplogOp::RaftEntry { data } — each entry
    // carries the serialized openraft log entry (proposal + Raft metadata).
    // CDC consumers decode RaftEntry ops to extract the mutations.
    //
    // Verify that the expected number of RaftEntry ops is present (at least
    // n_proposals entries, plus openraft bootstrap/membership entries).
    let raft_entry_count = batch
        .iter()
        .filter(|(e, _)| {
            e.ops
                .iter()
                .any(|op| matches!(op, OplogOp::RaftEntry { .. }))
        })
        .count();

    // openraft adds: 1 bootstrap (blank) + 1+ membership entries.
    // We wrote n_proposals, so total should be at least n_proposals + 1.
    assert!(
        raft_entry_count >= n_proposals as usize,
        "expected ≥{n_proposals} RaftEntry ops in oplog, got {raft_entry_count}"
    );

    // Each proposal is delivered once, by the entry whose unit took effect,
    // carrying its commit timestamp and a real term. A proposal handed over
    // again after a slow first attempt sits in the log twice; the repeat's
    // entry carries no operation. The log also holds the entry the leader
    // records the group's version pair with, stamped from the clock rather
    // than in this test's range.
    let written = 2001..=2000 + n_proposals;
    let proposal_ts: Vec<u64> = batch
        .iter()
        .filter(|(e, _)| {
            written.contains(&e.ts)
                && e.ops
                    .iter()
                    .any(|op| !matches!(op, OplogOp::RaftEntry { .. }))
        })
        .map(|(e, _)| {
            assert!(e.term >= 1, "entry {} has term {}", e.index, e.term);
            e.ts
        })
        .collect();
    assert_eq!(proposal_ts, (2001..=2000 + n_proposals).collect::<Vec<_>>());

    // All entries must have monotonically increasing Raft indices.
    let indices: Vec<u64> = batch.iter().map(|(e, _)| e.index).collect();
    for w in indices.windows(2) {
        assert!(w[0] < w[1], "oplog entries must be in index order");
    }
}

/// CDC resume: read first half via tailer, then resume and get second half.
#[tokio::test(flavor = "multi_thread")]
async fn cdc_tailer_resume_after_partial_read() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data_dir = dir.path().to_path_buf();

    let engine = open_engine(&data_dir);
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");

    tokio::time::sleep(Duration::from_millis(500)).await;

    let pipeline = node.pipeline();
    let id_gen = ProposalIdGenerator::new();

    for i in 1u64..=10 {
        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: format!("resume-key-{i}").into_bytes(),
                value: format!("resume-val-{i}").into_bytes(),
            }],
            commit_ts: Timestamp::from_raw(3000 + i),
            start_ts: Timestamp::from_raw(3000 + i - 1),
            bypass_rate_limiter: false,
        };
        pipeline.propose_and_wait(&proposal).expect("propose");
    }

    let applied = node.applied_through();
    node.shutdown().await.expect("shutdown");

    let dirs = raft_oplog_dirs(&engine, 0).expect("oplog dirs").all;

    // First read: get all entries and find a midpoint.
    let mut tailer = raft_tailer(&engine, &dirs, ResumeToken::from_start(0));
    let all = tailer
        .read_next(1000, &CdcFilters::default(), applied)
        .expect("full read");
    assert!(!all.is_empty(), "must have entries");

    let mid = all.len() / 2;
    let resume_token = all[mid - 1].1.clone();

    // Second read from resume: must get exactly the second half.
    let mut tailer2 = raft_tailer(&engine, &dirs, resume_token);
    let second_half = tailer2
        .read_next(1000, &CdcFilters::default(), applied)
        .expect("resume read");

    assert_eq!(
        second_half.len(),
        all.len() - mid,
        "resume must deliver exactly the second half"
    );

    // Entries in second half must match the tail of the full read.
    for (i, (entry, _)) in second_half.iter().enumerate() {
        assert_eq!(
            entry.index,
            all[mid + i].0.index,
            "resumed entry at position {i} must match full read"
        );
    }
}

// ── CDC edge_type filter works through Raft path ────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn cdc_filter_edge_type_through_raft() {
    // Regression test: Raft proposals produce decoded
    // OplogOp::Insert/Delete/Merge alongside RaftEntry, enabling
    // server-side CDC filtering by edge_type.
    let dir = tempfile::tempdir().expect("tempdir");
    let data_dir = dir.path().to_path_buf();

    let engine = open_engine(&data_dir);
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");

    tokio::time::sleep(Duration::from_millis(500)).await;

    let pipeline = node.pipeline();
    let id_gen = ProposalIdGenerator::new();

    // Proposal 1: edge mutation on adj:FOLLOWS key
    pipeline
        .propose_and_wait(&RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Merge {
                partition: PartitionId::Adj,
                key: b"adj:FOLLOWS:out:00000001".to_vec(),
                operand: b"add:42".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(3001),
            start_ts: Timestamp::from_raw(3000),
            bypass_rate_limiter: false,
        })
        .expect("propose FOLLOWS edge");

    // Proposal 2: edge mutation on adj:LIKES key
    pipeline
        .propose_and_wait(&RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Merge {
                partition: PartitionId::Adj,
                key: b"adj:LIKES:out:00000001".to_vec(),
                operand: b"add:99".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(3003),
            start_ts: Timestamp::from_raw(3002),
            bypass_rate_limiter: false,
        })
        .expect("propose LIKES edge");

    // Proposal 3: node mutation (not an edge)
    pipeline
        .propose_and_wait(&RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"node:0:1".to_vec(),
                value: b"data".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(3005),
            start_ts: Timestamp::from_raw(3004),
            bypass_rate_limiter: false,
        })
        .expect("propose node write");

    let applied = node.applied_through();
    node.shutdown().await.expect("shutdown");

    let dirs = raft_oplog_dirs(&engine, 0).expect("oplog dirs").all;

    // Filter: only FOLLOWS edges
    let mut tailer = raft_tailer(&engine, &dirs, ResumeToken::from_start(0));
    let follows_only = tailer
        .read_next(
            1000,
            &CdcFilters {
                edge_types: vec!["FOLLOWS".to_string()],
                ..Default::default()
            },
            applied,
        )
        .expect("read with FOLLOWS filter");

    // Should find exactly 1 entry with FOLLOWS adj key
    let follows_count = follows_only
        .iter()
        .filter(|(e, _)| {
            e.ops.iter().any(|op| match op {
                OplogOp::Merge { key, .. } => key.starts_with(b"adj:FOLLOWS:"),
                _ => false,
            })
        })
        .count();
    assert_eq!(
        follows_count, 1,
        "filter should deliver exactly 1 FOLLOWS entry, got {follows_count}. Entries: {follows_only:?}"
    );

    // The LIKES and Node entries should NOT be in the filtered result
    let has_likes = follows_only.iter().any(|(e, _)| {
        e.ops.iter().any(|op| match op {
            OplogOp::Merge { key, .. } => key.starts_with(b"adj:LIKES:"),
            _ => false,
        })
    });
    assert!(!has_likes, "LIKES edges should be filtered out");
}

/// Commit `mutation` through `node` as a member's own write is: its timestamp
/// is drawn and registered in one step and stays registered until the answer,
/// so the leader closes no bound past it meanwhile.
fn commit_one(
    node: &RaftNode,
    engine: &StorageEngine,
    clock: &coordinode_core::txn::timestamp::TimestampOracle,
    ids: &ProposalIdGenerator,
    mutation: Mutation,
) {
    let (ts, held) = engine.pending_commits().obligate(|| clock.next().as_raw());
    let id = ids.next();
    held.seal(id);
    let written = node.pipeline().propose_and_wait(&RaftProposal {
        id,
        mutations: unit![mutation],
        commit_ts: Timestamp::from_raw(ts),
        start_ts: Timestamp::from_raw(ts),
        bypass_rate_limiter: false,
    });
    drop(held);
    written.expect("propose");
}

/// A fixed cut of a member applying its group's log: the view below the
/// cut's bound, then the log from `L` read unit by unit, the units the view
/// holds left out, give the member's state with every commit counted once,
/// a non-idempotent merge included. The cut's bound is above the commit
/// ceiling of the applied prefix it starts after.
#[tokio::test(flavor = "multi_thread")]
async fn a_fixed_cut_of_a_group_member_joins_its_log_once() {
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_storage::engine::partition::Partition;
    const KEY: &[u8] = b"counter:degree:9";
    let dir = tempfile::tempdir().expect("tempdir");
    // The store's own clock: the leader stamps closed bounds from it.
    let clock = Arc::new(TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(
            &StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]),
            Arc::clone(&clock),
        )
        .expect("open engine"),
    );
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");
    tokio::time::sleep(Duration::from_millis(500)).await;
    let ids = ProposalIdGenerator::new();
    let propose = |delta: i64| {
        let merge = Mutation::Merge {
            partition: PartitionId::Counter,
            key: KEY.to_vec(),
            operand: coordinode_storage::engine::merge::encode_counter_delta(delta),
        };
        commit_one(&node, &engine, &clock, &ids, merge);
    };
    let counter = |value: Option<bytes::Bytes>| {
        value.map_or(0, |v| {
            coordinode_storage::engine::merge::decode_counter(&v).expect("counter")
        })
    };
    propose(1);
    propose(10);
    let cutting = Arc::clone(&engine);
    let scope = coordinode_storage::engine::fixed_cut::CutScope::rows(
        Partition::Counter,
        b"counter:".to_vec(),
    )
    .expect("scope");
    let cut =
        tokio::task::spawn_blocking(move || cutting.fixed_cut(scope, Duration::from_secs(10)))
            .await
            .expect("join")
            .expect("cut");
    propose(100);

    let mut destination = counter(
        engine
            .snapshot_get(&cut.bound(), Partition::Counter, KEY)
            .expect("view"),
    );
    assert_eq!(destination, 11, "the view holds the commits before the cut");
    // Read as far as this member applied: the end its state cut reader
    // stops at.
    let until = engine.group_applied_through() + 1;
    let dirs = raft_oplog_dirs(&engine, 0).expect("oplog dirs").all;
    let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
    let (read, _) = engine
        .cut_read_log(&cut, &dirs, cut.first(), until, 1000, &budget)
        .expect("log");
    assert!(read.next > cut.join_end(), "the log reaches past the join");
    for unit in read.units.iter().filter(|u| !u.in_view) {
        for m in &unit.mutations {
            if let Mutation::Merge { operand, .. } = m {
                destination +=
                    coordinode_storage::engine::merge::decode_counter(operand).expect("delta");
            }
        }
    }
    let source = counter(engine.get(Partition::Counter, KEY).expect("source"));
    assert_eq!(source, 111);
    assert_eq!(destination, source, "every commit counted once");
    node.shutdown().await.expect("shutdown");
}

/// A partition installed from a peer ahead of this member's applies holds
/// its copy's entries as rows below every commit, so a view at any bound
/// would show them whatever their commit timestamps: no cut of it is given
/// until the applies pass the copy. And a cut whose scope is replaced while
/// it is copied gives no further page, rather than one of the new copy.
#[tokio::test(flavor = "multi_thread")]
async fn a_cut_of_a_partition_installed_ahead_or_replaced_is_refused() {
    use coordinode_storage::engine::core::{PartitionCopy, RaftPosition};
    use coordinode_storage::engine::fixed_cut::CutScope;
    use coordinode_storage::engine::partition::Partition;
    use coordinode_storage::error::StorageError;
    let dir = tempfile::tempdir().expect("tempdir");
    let clock = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(
            &StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]),
            Arc::clone(&clock),
        )
        .expect("open engine"),
    );
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");
    tokio::time::sleep(Duration::from_millis(500)).await;
    let ids = ProposalIdGenerator::new();
    // A write outside the scope: it moves the log and its closed bound on.
    let write = |n: u32| {
        let put = Mutation::Put {
            partition: PartitionId::Node,
            key: format!("node:{n}").into_bytes(),
            value: b"n".to_vec(),
        };
        commit_one(&node, &engine, &clock, &ids, put);
    };
    let scope = || CutScope::rows(Partition::Counter, b"counter:".to_vec()).expect("scope");
    let cut_of = |engine: &Arc<StorageEngine>| {
        let engine = Arc::clone(engine);
        let scope = scope();
        tokio::task::spawn_blocking(move || engine.fixed_cut(scope, Duration::from_secs(10)))
    };

    // Replaced while copied: the next page is refused.
    let cut = cut_of(&engine).await.expect("join").expect("cut");
    let copying = Arc::clone(&engine);
    let copy = tokio::task::spawn_blocking(move || copying.copy_partition(Partition::Counter))
        .await
        .expect("join")
        .expect("copy");
    let installing = Arc::clone(&engine);
    tokio::task::spawn_blocking(move || {
        installing.install_partition(Partition::Counter, &copy, true)
    })
    .await
    .expect("join")
    .expect("install at the applies");
    let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
    let page = engine
        .cut_page(&cut, None, 16, &budget)
        .map(|(rows, _)| rows);
    assert!(
        matches!(page, Err(StorageError::CutLost { .. })),
        "no page of a replaced view: {page:?}"
    );
    drop(cut);

    // Installed ahead of the applies: no cut until they pass it.
    let copying = Arc::clone(&engine);
    let mut ahead = tokio::task::spawn_blocking(move || copying.copy_partition(Partition::Counter))
        .await
        .expect("join")
        .expect("copy");
    let at = ahead.position.take().expect("a position");
    ahead.position = Some(RaftPosition {
        next: at.next + 1000,
        payload: at.payload,
    });
    let ahead = PartitionCopy {
        rows: vec![(b"counter:ahead".to_vec(), b"1".to_vec())],
        position: ahead.position,
    };
    let installing = Arc::clone(&engine);
    tokio::task::spawn_blocking(move || {
        installing.install_partition(Partition::Counter, &ahead, true)
    })
    .await
    .expect("join")
    .expect("install ahead");
    // Commits closed past the install, the view at the bound is readable
    // again; the applies are still far behind the copy.
    for n in 0..3 {
        write(n);
    }
    let refused = cut_of(&engine).await.expect("join");
    assert!(
        matches!(refused, Err(StorageError::CutNotReady { .. })),
        "no cut of a partition ahead of the applies: {refused:?}"
    );
    node.shutdown().await.expect("shutdown");
}

/// A cut of node rows reads the versions of temporal nodes from their own
/// tree, so that tree replaced between two pages loses the cut as the node
/// tree does. A cut taken after the replacement is served.
/// Bug prevented: a page of one copy followed by a page of another, handed
/// over as one view.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cut_of_nodes_is_lost_once_the_tree_of_their_versions_is_replaced() {
    use coordinode_storage::engine::fixed_cut::CutScope;
    use coordinode_storage::engine::partition::Partition;
    use coordinode_storage::error::StorageError;
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = Arc::new(
        StorageEngine::open_with_oracle(
            &StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]),
            Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new()),
        )
        .expect("open engine"),
    );
    let node = Arc::new(
        RaftNode::single_node(Arc::clone(&engine))
            .await
            .expect("bootstrap"),
    );
    let engine_of = Arc::clone(&engine);
    let rebuilder = Arc::clone(&node);
    tokio::task::spawn_blocking(move || {
        let engine = engine_of;
        let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
        let cut_of = || {
            let scope = CutScope::rows(Partition::Node, b"node:".to_vec()).expect("scope");
            engine
                .fixed_cut(scope, Duration::from_secs(10))
                .expect("cut")
        };
        let page = |cut| {
            engine
                .cut_page(cut, None, 16, &budget)
                .map(|(rows, _)| rows.len())
        };
        let cut = cut_of();
        assert_eq!(page(&cut).expect("the view stands"), 0);

        // An entry applied since the copy was taken leaves it behind: it is
        // refused with nothing changed, and a new one is taken.
        let replace = || {
            let installed = (0..100).find_map(|_| {
                let copy = engine
                    .copy_partition(Partition::NodeHistory)
                    .expect("copy the versions");
                match engine.install_partition(Partition::NodeHistory, &copy, true) {
                    Err(StorageError::PositionBehind { .. }) => None,
                    installed => Some(installed),
                }
            });
            installed
                .expect("a copy at the applies")
                .expect("install at the applies");
        };
        replace();
        let lost = page(&cut);
        assert!(
            matches!(lost, Err(StorageError::CutLost { .. })),
            "no page of a replaced view: {lost:?}"
        );
        let retaken = cut_of();
        assert_eq!(page(&retaken).expect("a new cut is served"), 0);

        // Not finished yet: the copy a page would read is not there.
        let base = engine
            .create_rebuild_base(1)
            .expect("a checkpoint while whole");
        let repair = engine
            .begin_partition_rebuild(Partition::NodeHistory, &Vec::new())
            .expect("begin");
        let refused = CutScope::rows(Partition::Node, b"node:".to_vec())
            .and_then(|scope| engine.fixed_cut(scope, Duration::from_secs(10)))
            .map(|cut| cut.bound());
        assert!(
            matches!(refused, Err(StorageError::CutNotReady { .. })),
            "no cut over a tree being replaced: {refused:?}"
        );
        // Given up half way, the tree is owed the rebuild: it hands out no
        // copy of itself, and is made whole from what was taken before.
        drop(repair);
        let copied = engine
            .copy_partition(Partition::NodeHistory)
            .map(|copy| copy.rows.len());
        assert!(
            matches!(copied, Err(StorageError::CutNotReady { .. })),
            "no copy of a tree owed a rebuild: {copied:?}"
        );
        rebuilder
            .rebuild_tree_from_checkpoint(&base, engine.tree_id(Partition::NodeHistory))
            .expect("rebuild the versions");
        let last = cut_of();
        assert_eq!(page(&last).expect("served once replaced"), 0);
    })
    .await
    .expect("join");
    node.shutdown().await.expect("shutdown");
}

/// Install a copy of the versions of temporal nodes standing `lead` entries
/// ahead of `node`'s applies, then write until the closed bound has passed
/// the install by the clock: the view at the bound is readable again, while
/// the applies still stand short of the copy. Returns the copy's position.
async fn install_versions_ahead(
    node: &RaftNode,
    engine: &Arc<StorageEngine>,
    clock: &coordinode_core::txn::timestamp::TimestampOracle,
    ids: &ProposalIdGenerator,
    lead: u64,
) -> u64 {
    use coordinode_storage::engine::core::{PartitionCopy, RaftPosition};
    use coordinode_storage::engine::partition::Partition;
    let installing = Arc::clone(engine);
    let next = tokio::task::spawn_blocking(move || {
        let copy = installing
            .copy_partition(Partition::NodeHistory)
            .expect("copy the versions");
        let at = copy.position.expect("a position");
        let next = at.next + lead;
        let ahead = PartitionCopy {
            rows: copy.rows,
            position: Some(RaftPosition {
                next,
                payload: at.payload,
            }),
        };
        installing
            .install_partition(Partition::NodeHistory, &ahead, true)
            .expect("install ahead");
        next
    })
    .await
    .expect("join");
    let mut writes = 0;
    while engine.closure_frontier() < engine.oldest_readable_seqno() {
        assert!(writes < lead / 2, "the bound never passed the install");
        count_one(node, engine, clock, ids);
        writes += 1;
    }
    assert!(
        engine.group_applied_through() + 1 < next,
        "the applies are still short of the copy"
    );
    next
}

/// Commit one write outside every node tree: it moves the log on.
fn count_one(
    node: &RaftNode,
    engine: &StorageEngine,
    clock: &coordinode_core::txn::timestamp::TimestampOracle,
    ids: &ProposalIdGenerator,
) {
    let merge = Mutation::Merge {
        partition: PartitionId::Counter,
        key: b"counter:degree:9".to_vec(),
        operand: coordinode_storage::engine::merge::encode_counter_delta(1),
    };
    commit_one(node, engine, clock, ids, merge);
}

/// A cut of node rows reads the versions of temporal nodes too, so the tree
/// that holds them installed ahead of the applies refuses the cut as the node
/// tree itself would, until the applies pass the copy.
/// Bug prevented: only the node tree was asked where it stands, and the cut
/// showed versions of entries past its bound.
#[tokio::test(flavor = "multi_thread")]
async fn a_cut_of_nodes_waits_for_the_applies_to_pass_the_versions_installed_ahead() {
    use coordinode_storage::engine::fixed_cut::CutScope;
    use coordinode_storage::engine::partition::Partition;
    use coordinode_storage::error::StorageError;
    let dir = tempfile::tempdir().expect("tempdir");
    let clock = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(
            &StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]),
            Arc::clone(&clock),
        )
        .expect("open engine"),
    );
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");
    let ids = ProposalIdGenerator::new();
    count_one(&node, &engine, &clock, &ids);
    let cut_of = || {
        let engine = Arc::clone(&engine);
        tokio::task::spawn_blocking(move || {
            let scope = CutScope::rows(Partition::Node, b"node:".to_vec()).expect("scope");
            engine.fixed_cut(scope, Duration::from_secs(10)).map(drop)
        })
    };

    let next = install_versions_ahead(&node, &engine, &clock, &ids, 64).await;
    let refused = cut_of().await.expect("join");
    let Err(StorageError::CutNotReady { reason }) = &refused else {
        unreachable!("no cut over versions ahead of the applies: {refused:?}");
    };
    assert!(
        reason.contains(Partition::NodeHistory.name()),
        "refused for the tree of versions: {reason}"
    );

    while engine.group_applied_through() + 1 < next {
        count_one(&node, &engine, &clock, &ids);
    }
    cut_of()
        .await
        .expect("join")
        .expect("a cut once the applies passed the copy");
    node.shutdown().await.expect("shutdown");
}

/// The same with no applies running: the store is qualified by the durable
/// coverage of every tree the cut reads.
#[tokio::test(flavor = "multi_thread")]
async fn an_offline_cut_of_nodes_is_refused_while_their_versions_stand_ahead() {
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_storage::engine::fixed_cut::CutScope;
    use coordinode_storage::engine::partition::Partition;
    use coordinode_storage::error::StorageError;
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    {
        let clock = Arc::new(TimestampOracle::new());
        let engine = Arc::new(
            StorageEngine::open_with_oracle(&config, Arc::clone(&clock)).expect("open engine"),
        );
        let node = RaftNode::single_node(Arc::clone(&engine))
            .await
            .expect("bootstrap");
        let ids = ProposalIdGenerator::new();
        count_one(&node, &engine, &clock, &ids);
        install_versions_ahead(&node, &engine, &clock, &ids, 64).await;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while engine.effects_past_closure() {
            assert!(
                std::time::Instant::now() < deadline,
                "the writes were never closed"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        node.shutdown().await.expect("shutdown");
    }
    let engine = Arc::new(
        StorageEngine::open_with_oracle(&config, Arc::new(TimestampOracle::new())).expect("reopen"),
    );
    assert!(engine.raft_fence().is_none(), "no applies running");
    let refused = tokio::task::spawn_blocking(move || {
        engine.set_log_group(coordinode_core::group::GroupId(1));
        let scope = CutScope::rows(Partition::Node, b"node:".to_vec()).expect("scope");
        engine.fixed_cut(scope, Duration::from_secs(10)).map(drop)
    })
    .await
    .expect("join");
    let Err(StorageError::CutNotReady { reason }) = &refused else {
        unreachable!("no offline cut over versions ahead: {refused:?}");
    };
    assert!(
        reason.contains(Partition::NodeHistory.name()),
        "refused for the tree of versions: {reason}"
    );
}

/// A member's store opened with no applies running is qualified by its
/// trees' durable coverage alone: its Schema tree's closed bound accounts
/// for entries another tree is no longer shown to hold, so no cut of that
/// tree is given, while a cut of the store as it was is.
#[tokio::test(flavor = "multi_thread")]
async fn an_offline_cut_of_a_tree_behind_the_closure_is_refused() {
    use coordinode_core::txn::timestamp::TimestampOracle;
    use coordinode_storage::engine::fixed_cut::CutScope;
    use coordinode_storage::engine::partition::Partition;
    use coordinode_storage::error::StorageError;
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    {
        let clock = Arc::new(TimestampOracle::new());
        let engine = Arc::new(
            StorageEngine::open_with_oracle(&config, Arc::clone(&clock)).expect("open engine"),
        );
        let node = RaftNode::single_node(Arc::clone(&engine))
            .await
            .expect("bootstrap");
        tokio::time::sleep(Duration::from_millis(500)).await;
        let ids = ProposalIdGenerator::new();
        for delta in [1, 10, 100] {
            let merge = Mutation::Merge {
                partition: PartitionId::Counter,
                key: b"counter:degree:9".to_vec(),
                operand: coordinode_storage::engine::merge::encode_counter_delta(delta),
            };
            commit_one(&node, &engine, &clock, &ids, merge);
        }
        // The store as it was is the store with its commits closed: the
        // leader closes an idle write shortly after it lands. Stopped before
        // that, its closure stands behind its trees, and an offline cut is
        // refused until it is opened as a member again.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while engine.effects_past_closure() {
            assert!(
                std::time::Instant::now() < deadline,
                "the writes were never closed"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        node.shutdown().await.expect("shutdown");
    }
    let offline = |engine: Arc<StorageEngine>| async move {
        tokio::task::spawn_blocking(move || {
            // An offline reader that knows the group the store's log is of.
            engine.set_log_group(coordinode_core::group::GroupId(1));
            let scope = CutScope::rows(Partition::Counter, b"counter:".to_vec()).expect("scope");
            engine.fixed_cut(scope, Duration::from_secs(10)).map(drop)
        })
        .await
        .expect("join")
    };
    let open = || {
        Arc::new(
            StorageEngine::open_with_oracle(&config, Arc::new(TimestampOracle::new()))
                .expect("reopen"),
        )
    };

    let engine = open();
    assert!(engine.raft_fence().is_none(), "no applies running");
    offline(Arc::clone(&engine))
        .await
        .expect("a cut of the store as it was");

    // The counter tree shown to hold the log only from its start, below what
    // the Schema tree's closure accounts for, its rows as they were.
    engine
        .lose_raft_coverage(
            coordinode_storage::engine::scope::TreeId::namespace(
                engine.namespace(),
                Partition::Counter,
            ),
            1,
        )
        .expect("behind the closure");
    let refused = offline(engine).await;
    assert!(
        matches!(refused, Err(StorageError::CutNotReady { .. })),
        "no cut of a tree behind the closure: {refused:?}"
    );
}
