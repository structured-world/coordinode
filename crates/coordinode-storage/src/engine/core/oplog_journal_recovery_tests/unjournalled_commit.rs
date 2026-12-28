//! A commit written straight to an engine that keeps no journal: the tables
//! are the only place its rows can be read back from, so the answer to a
//! caller that asked for a durable write waits for them.

use std::sync::Arc;

use coordinode_core::graph::node::NodeId;
use coordinode_core::txn::invariant::{Adjacency, Claim, ClaimPredicate, ClaimScope, ClaimSet};
use coordinode_core::txn::proposal::ProposalIdGenerator;
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::WriteConcern;
use lsm_tree::fs::{Fault, FaultOp, FaultRule};

use super::PowerRig;
use crate::engine::config::{FlushPolicy, StorageConfig};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;
use crate::engine::transaction::{CommitContext, CommitError, Transaction};

const KEY: &[u8] = b"node:00:0001";

fn config(rig: &PowerRig, policy: FlushPolicy) -> StorageConfig {
    let mut config = rig.config();
    config.flush_policy = policy;
    config
}

/// An engine without a journal over `rig`, and the clock its commits take
/// their timestamps from.
fn open(rig: &PowerRig, policy: FlushPolicy) -> (StorageEngine, Arc<TimestampOracle>) {
    let oracle = Arc::new(TimestampOracle::new());
    let engine =
        StorageEngine::open_with_oracle(&config(rig, policy), Arc::clone(&oracle)).expect("open");
    assert!(!engine.has_journal(), "the commits below have no journal");
    (engine, oracle)
}

/// Writes `value` under [`KEY`] in one transaction and commits it.
fn commit(
    engine: &StorageEngine,
    oracle: &TimestampOracle,
    ctx: &CommitContext<'_>,
    value: &[u8],
) -> Result<(), CommitError> {
    let view = engine.snapshot();
    let mut txn = Transaction::new(engine, Some(oracle), Timestamp::from_raw(view), Some(view));
    txn.put(Partition::Node, KEY, value).expect("stage");
    txn.commit(ctx).map(|_| ())
}

fn direct(concern: &WriteConcern) -> CommitContext<'_> {
    CommitContext {
        write_concern: concern,
        pipeline: None,
        id_gen: None,
    }
}

/// An answered durable commit is read back after a power cut, whatever the
/// engine's flush policy. Bug prevented: under the policy that syncs every
/// batch the commit took the sync for already done, though a transaction's
/// batch is applied without one, and the write was gone after the cut.
#[test]
fn an_answered_commit_survives_a_power_cut() {
    for policy in [
        FlushPolicy::SyncPerBatch,
        FlushPolicy::Periodic(u16::MAX),
        FlushPolicy::Manual,
    ] {
        let rig = PowerRig::new();
        let (engine, oracle) = open(&rig, policy);
        commit(&engine, &oracle, &direct(&WriteConcern::majority()), b"v1").expect("commit");
        rig.cut(engine);

        let (engine, _) = open(&rig, policy);
        assert_eq!(
            engine.get(Partition::Node, KEY).expect("get").as_deref(),
            Some(&b"v1"[..]),
            "{policy:?}"
        );
    }
}

/// A pipeline given without the ids its proposals need is not used: the
/// writes go straight to the engine, and the answer waits for their sync as
/// it does without a pipeline. Bug prevented: the sync was left to the
/// pipeline no write went through.
#[test]
fn a_commit_that_passes_its_pipeline_by_survives_a_power_cut() {
    let rig = PowerRig::new();
    let (engine, oracle) = open(&rig, FlushPolicy::Manual);
    let concern = WriteConcern::majority();
    {
        let pipeline = crate::engine::local_pipeline::LocalProposalPipeline::new(&engine);
        let ctx = CommitContext {
            write_concern: &concern,
            pipeline: Some(&pipeline),
            id_gen: None,
        };
        commit(&engine, &oracle, &ctx, b"v1").expect("commit");
    }
    rig.cut(engine);

    let (engine, _) = open(&rig, FlushPolicy::Manual);
    assert_eq!(
        engine.get(Partition::Node, KEY).expect("get").as_deref(),
        Some(&b"v1"[..])
    );
}

/// A commit whose sync fails is not answered as done, and does not hold its
/// key afterwards: the next write of it is admitted. That one is answered as
/// done only if it is on disk; it may be refused for the sync again, since a
/// second sync of a file whose sync failed proves nothing and no persist
/// names that file. The store then opens from what is durable, and a write
/// answered there is kept.
#[test]
fn a_commit_whose_sync_fails_is_not_answered_as_done() {
    let rig = PowerRig::new();
    let (engine, oracle) = open(&rig, FlushPolicy::SyncPerBatch);
    let concern = WriteConcern::majority();
    for op in [FaultOp::SyncAll, FaultOp::SyncData] {
        rig.faults.arm(FaultRule::new(
            op,
            Fault::Error(lsm_tree::io::ErrorKind::Other),
        ));
    }
    let unsynced = |answer: &Result<(), CommitError>| matches!(answer, Err(CommitError::Serialization(why)) if why.contains("fsync failed"));
    let refused = commit(&engine, &oracle, &direct(&concern), b"v1");
    rig.faults.clear();
    assert!(unsynced(&refused), "{refused:?}");

    let next = commit(&engine, &oracle, &direct(&concern), b"v2");
    assert!(
        next.is_ok() || unsynced(&next),
        "the key is still held: {next:?}"
    );
    assert_eq!(
        engine.get(Partition::Node, KEY).expect("get").as_deref(),
        Some(&b"v2"[..]),
        "the next write was admitted and applied"
    );
    rig.cut(engine);
    let (mut engine, oracle) = open(&rig, FlushPolicy::SyncPerBatch);
    if next.is_err() {
        commit(&engine, &oracle, &direct(&concern), b"v2").expect("on the reopened store");
        rig.cut(engine);
        (engine, _) = open(&rig, FlushPolicy::SyncPerBatch);
    }
    assert_eq!(
        engine.get(Partition::Node, KEY).expect("get").as_deref(),
        Some(&b"v2"[..])
    );
}

/// Nothing is flushed for a caller that does not wait for it: `w: 0`, or a
/// level of `j` that promises no disk.
#[test]
fn a_caller_that_asked_for_no_sync_is_not_held_for_one() {
    let rig = PowerRig::new();
    let (engine, oracle) = open(&rig, FlushPolicy::SyncPerBatch);
    let flushes = engine.memtable_flushes();
    for concern in [WriteConcern::w0(), WriteConcern::memory()] {
        commit(&engine, &oracle, &direct(&concern), b"v1").expect("commit");
        assert_eq!(engine.memtable_flushes(), flushes, "{concern:?}");
    }
}

/// A commit the engine's journal holds costs one sync of the journal and no
/// table, and a power cut right after keeps it: written straight to the
/// engine, or through the pipeline an embedded database commits by.
#[test]
fn a_journalled_commit_is_not_flushed_as_well() {
    let concern = WriteConcern::majority();
    for proposed in [false, true] {
        let what = format!("through the pipeline: {proposed}");
        let rig = PowerRig::new();
        let config = config(&rig, FlushPolicy::SyncPerBatch);
        let (engine, oracle) = rig.open_with(&config);
        let engine = Arc::new(engine);
        let syncs = engine.journal_syncs().expect("a journal");
        let flushes = engine.memtable_flushes();
        {
            let pipeline = crate::engine::local_pipeline::OwnedLocalProposalPipeline::new(&engine);
            let ids = ProposalIdGenerator::new();
            let through = CommitContext {
                write_concern: &concern,
                pipeline: Some(&pipeline),
                id_gen: Some(&ids),
            };
            let straight = direct(&concern);
            let ctx = if proposed { &through } else { &straight };
            commit(&engine, &oracle, ctx, b"v1").expect("commit");
        }
        assert_eq!(engine.journal_syncs(), Some(syncs + 1), "{what}: syncs");
        assert_eq!(engine.memtable_flushes(), flushes, "{what}: tables");

        rig.cut(Arc::into_inner(engine).expect("the pipeline is gone"));
        let (engine, _) = rig.open_with(&config);
        assert_eq!(
            engine.get(Partition::Node, KEY).expect("get").as_deref(),
            Some(&b"v1"[..]),
            "{what}: after the cut"
        );
    }
}

const SCHEMA_KEY: &[u8] = b"schema:label:Doc";

/// Commits a change of the schema, holding to `claims` too.
fn change_schema(
    engine: &StorageEngine,
    oracle: &TimestampOracle,
    claims: &[(ClaimScope, ClaimPredicate)],
) -> Result<(), CommitError> {
    let concern = WriteConcern::majority();
    let view = engine.snapshot();
    let mut txn = Transaction::new(engine, Some(oracle), Timestamp::from_raw(view), Some(view));
    txn.put(Partition::Schema, SCHEMA_KEY, b"{}")
        .expect("stage");
    txn.note_schema_change();
    for (scope, predicate) in claims {
        let generation = txn.schema_generation();
        txn.claim(Claim::new(scope.clone(), predicate.clone(), generation));
    }
    txn.commit(&direct(&concern)).map(|_| ())
}

/// The claim of an attempt opened now that node 1 is there to be referenced.
/// Any number of attempts hold it together, as far as they judged it under
/// one schema.
fn reference(engine: &StorageEngine, oracle: &TimestampOracle) -> ClaimSet {
    let view = engine.snapshot();
    let txn = Transaction::new(engine, Some(oracle), Timestamp::from_raw(view), Some(view));
    let mut claims = ClaimSet::new();
    claims.insert(Claim::new(
        ClaimScope::Node(NodeId::from_raw(1)),
        ClaimPredicate::EndpointAlive,
        txn.schema_generation(),
    ));
    claims
}

/// A schema change readers already see is announced though its sync failed:
/// what an attempt judged before it does not stand beside what one judges
/// after it. Bug prevented: the failed sync ended the commit before the
/// change was announced, and attempts of either schema went on as if both
/// had read the same one.
#[test]
fn a_visible_schema_change_is_announced_though_its_sync_failed() {
    let rig = PowerRig::new();
    // The policy under which such a commit has always synced.
    let (engine, oracle) = open(&rig, FlushPolicy::Manual);
    let generation = engine.schema_generation();
    let before = reference(&engine, &oracle);
    let held = engine
        .claim_registry()
        .reserve_attempt(&before)
        .expect("nothing else is held");
    for op in [FaultOp::SyncAll, FaultOp::SyncData] {
        rig.faults.arm(FaultRule::new(
            op,
            Fault::Error(lsm_tree::io::ErrorKind::Other),
        ));
    }
    let refused = change_schema(&engine, &oracle, &[]);
    rig.faults.clear();
    assert!(
        matches!(&refused, Err(CommitError::Serialization(why)) if why.contains("fsync failed")),
        "{refused:?}"
    );
    assert_eq!(
        engine
            .get(Partition::Schema, SCHEMA_KEY)
            .expect("get")
            .as_deref(),
        Some(&b"{}"[..]),
        "the change is visible"
    );

    assert!(
        engine.schema_generation() > generation,
        "a visible change is announced"
    );
    let after = reference(&engine, &oracle);
    assert!(
        engine.claim_registry().reserve_attempt(&after).is_err(),
        "a claim judged before the change stands beside one judged after it"
    );
    drop(held);
    assert!(engine.claim_registry().reserve_attempt(&after).is_ok());
}

/// A schema change refused before any of it is applied announces nothing: the
/// schema is the one attempts in flight judged under, and theirs stand.
#[test]
fn a_schema_change_refused_before_it_applies_announces_nothing() {
    let rig = PowerRig::new();
    let (engine, oracle) = open(&rig, FlushPolicy::Manual);
    let generation = engine.schema_generation();
    let before = reference(&engine, &oracle);
    let _held = engine
        .claim_registry()
        .reserve_attempt(&before)
        .expect("nothing else is held");
    // A pair that never was adjacent.
    let untrue = (
        ClaimScope::Pair {
            source: NodeId::from_raw(2),
            target: NodeId::from_raw(3),
            edge_type: "TAGGED".to_string(),
        },
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Present,
        },
    );
    let refused = change_schema(&engine, &oracle, &[untrue]);
    assert!(
        matches!(refused, Err(CommitError::InvariantRefused { .. })),
        "{refused:?}"
    );

    assert_eq!(
        engine.get(Partition::Schema, SCHEMA_KEY).expect("get"),
        None,
        "nothing applied"
    );
    assert_eq!(engine.schema_generation(), generation);
    let after = reference(&engine, &oracle);
    assert!(engine.claim_registry().reserve_attempt(&after).is_ok());
}
