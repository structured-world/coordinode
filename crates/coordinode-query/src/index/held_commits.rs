//! Commits in flight, and refusals of the log, for tests of the passes over
//! stored rows.

use coordinode_core::txn::proposal::{
    ProposalError, ProposalIdGenerator, ProposalOutcome, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_modality::LocalNodeStore;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::pending::{Admission, Refusal};
use coordinode_storage::engine::transaction::{CommitContext, CommitError, Transaction};

/// A log answering every proposal with one refusal.
struct Refusing(ProposalError);

impl ProposalPipeline for Refusing {
    fn propose_and_wait(&self, _: &RaftProposal) -> Result<ProposalOutcome, ProposalError> {
        Err(self.0.clone())
    }
}

/// Commit `txn` through a log that refuses it with `refusal`: the error is the
/// one a commit makes of that answer.
///
/// # Errors
///
/// Always.
pub(crate) fn commit_refused_with(
    txn: &mut Transaction<'_>,
    refusal: &ProposalError,
) -> Result<(), CommitError> {
    let concern = WriteConcern::majority();
    let ids = ProposalIdGenerator::new();
    txn.commit(&CommitContext {
        write_concern: &concern,
        pipeline: Some(&Refusing(refusal.clone())),
        id_gen: Some(&ids),
    })
    .map(drop)
}

/// Every answer of a log that took nothing of a proposal for a reason other
/// than a write of its keys or of what it read.
pub(crate) const REFUSED_BY_THE_LOG: [ProposalError; 4] = [
    ProposalError::LeaderNotReady { waited_ms: 1 },
    ProposalError::BelowClosedBound {
        commit_ts: 1,
        closed_below: 2,
    },
    ProposalError::CatalogBehind,
    ProposalError::LeadershipChanged { term: 2 },
];

/// A commit in flight writing every key `txn` has staged, until dropped: what
/// another writer of the same entries is between its admission and the landing
/// of its writes.
///
/// # Errors
///
/// Another commit in flight writes one of them.
pub(crate) fn writing_the_same<'e>(
    engine: &'e StorageEngine,
    oracle: &TimestampOracle,
    txn: &Transaction<'_>,
) -> Result<Admission<'e>, Refusal> {
    let keys: Vec<_> = txn
        .write_buffer()
        .keys()
        .map(|(part, key)| (engine.tree_id(*part), key.clone()))
        .collect();
    assert!(!keys.is_empty(), "the page staged nothing");
    engine
        .pending_commits()
        .admit_allocated(|| oracle.next().as_raw(), keys, Vec::new(), None)
        .map(|(_, admission)| admission)
}

/// A commit in flight writing a key no page reads or writes, until dropped:
/// every view taken meanwhile stays below it, and it refuses nobody.
///
/// # Errors
///
/// Another commit in flight writes that key.
pub(crate) fn writing_elsewhere<'e>(
    engine: &'e StorageEngine,
    oracle: &TimestampOracle,
) -> Result<Admission<'e>, Refusal> {
    let [nodes, _] = LocalNodeStore::row_trees(engine);
    let keys = vec![(nodes, b"elsewhere".to_vec())];
    engine
        .pending_commits()
        .admit_allocated(|| oracle.next().as_raw(), keys, Vec::new(), None)
        .map(|(_, admission)| admission)
}

/// Whether a thread waits for a commit in flight, asked until one does or
/// `ended` says none will.
pub(crate) fn waited_for(engine: &StorageEngine, ended: impl Fn() -> bool) -> bool {
    loop {
        if engine.pending_commits().wake_waiters() > 0 {
            return true;
        }
        if ended() {
            return false;
        }
        std::thread::yield_now();
    }
}
