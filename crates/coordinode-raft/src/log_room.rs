//! The writes of Raft entries as the log's room accounts for them
//! ([`coordinode_storage::oplog::room`]): which they are, and the most bytes
//! each takes in a segment.

use coordinode_core::txn::frame::{FrameError, check_proposal};
use coordinode_storage::oplog::{LogPosition, LogWrite};

use crate::storage::{Entry, LogId};

/// The most bytes a proposal's record takes in a segment beside its frame:
/// the framing of the segment and of the operation, and the envelope of its
/// entry, which the proposals of a batch share.
const RECORD_OVERHEAD: u64 = 256;

/// The most bytes the record of a proposal takes in a segment, its frame
/// taking at most `frame` ([`check_proposal`]).
pub(crate) fn record_bytes(frame: usize) -> u64 {
    frame as u64 + RECORD_OVERHEAD
}

/// The writes `entry` makes: its proposals, or itself when it carries none.
pub(crate) fn writes(entry: &Entry) -> impl Iterator<Item = LogWrite> {
    let proposals = match &entry.payload {
        openraft::entry::EntryPayload::Normal(request) => request.proposals.as_slice(),
        _ => &[],
    };
    let alone = proposals
        .is_empty()
        .then_some(LogWrite::Entry(entry.log_id.index));
    proposals
        .iter()
        .map(|proposal| LogWrite::Proposal(proposal.id))
        .chain(alone)
}

/// The most bytes the record of an entry without proposals takes.
///
/// # Errors
///
/// The entry does not encode.
pub(crate) fn bare_entry_bytes(entry: &Entry) -> Result<u64, rmp_serde::encode::Error> {
    Ok(rmp_serde::to_vec(entry)?.len() as u64 + RECORD_OVERHEAD)
}

/// The most bytes the record of `proposal` takes.
///
/// # Errors
///
/// The proposal does not encode as a frame.
pub(crate) fn proposal_bytes(
    proposal: &coordinode_core::txn::proposal::RaftProposal,
) -> Result<u64, FrameError> {
    check_proposal(proposal).map(record_bytes)
}

/// Where an entry stands in the log.
pub(crate) fn position(id: &LogId) -> LogPosition {
    LogPosition {
        term: id.committed_leader_id().term,
        index: id.index,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
