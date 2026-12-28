//! A commit written straight to an engine that keeps no journal: the tables
//! are the only place its rows can be read back from, so the answer to a
//! caller that asked for a durable write waits for them.

use coordinode_core::txn::proposal::ProposalIdGenerator;
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_core::txn::write_concern::WriteConcern;
use lsm_tree::fs::{Fault, FaultOp, FaultRule};

use super::*;
use crate::engine::config::FlushPolicy;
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

/// A commit whose sync fails is not answered as done, and holds neither its
/// keys nor its conditions afterwards: the next write of the same key goes
/// through once the disk takes writes again.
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
    let refused = commit(&engine, &oracle, &direct(&concern), b"v1");
    rig.faults.clear();
    assert!(
        matches!(&refused, Err(CommitError::Serialization(why)) if why.contains("fsync failed")),
        "{refused:?}"
    );

    commit(&engine, &oracle, &direct(&concern), b"v2").expect("the next commit");
    rig.cut(engine);
    let (engine, _) = open(&rig, FlushPolicy::SyncPerBatch);
    assert_eq!(
        engine.get(Partition::Node, KEY).expect("get").as_deref(),
        Some(&b"v2"[..])
    );
}

/// Nothing is synced for a caller that does not wait for it: `w: 0`, or a
/// level of `j` that promises no disk. A flush opens the table it writes.
#[test]
fn a_caller_that_asked_for_no_sync_is_not_held_for_one() {
    let rig = PowerRig::new();
    let (engine, oracle) = open(&rig, FlushPolicy::SyncPerBatch);
    let before = rig.faults.open_count();
    for concern in [WriteConcern::w0(), WriteConcern::memory()] {
        commit(&engine, &oracle, &direct(&concern), b"v1").expect("commit");
        assert_eq!(rig.faults.open_count(), before, "{concern:?}");
    }
}

/// A commit whose log holds it is not flushed too: neither by the engine's
/// own journal, nor when a pipeline took the proposal.
#[test]
fn a_logged_commit_is_not_flushed_as_well() {
    let rig = PowerRig::new();
    let (engine, oracle) = rig.open_with(&config(&rig, FlushPolicy::SyncPerBatch));
    let concern = WriteConcern::majority();
    let before = rig.faults.open_count();
    commit(&engine, &oracle, &direct(&concern), b"v1").expect("journalled");
    assert_eq!(rig.faults.open_count(), before, "the engine's journal");

    let rig = PowerRig::new();
    let (engine, oracle) = open(&rig, FlushPolicy::SyncPerBatch);
    let pipeline = crate::engine::local_pipeline::LocalProposalPipeline::new(&engine);
    let ids = ProposalIdGenerator::new();
    let before = rig.faults.open_count();
    let ctx = CommitContext {
        write_concern: &concern,
        pipeline: Some(&pipeline),
        id_gen: Some(&ids),
    };
    commit(&engine, &oracle, &ctx, b"v1").expect("proposed");
    assert_eq!(rig.faults.open_count(), before, "the pipeline's to sync");
}
