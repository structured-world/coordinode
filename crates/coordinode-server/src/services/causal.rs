//! Causal bounds and receipts on the wire: what a read concern names as its
//! lower bound, and what a finished statement tells its caller for the next.

use tonic::Status;

use coordinode_core::group::{DeploymentId, GroupId};
use coordinode_core::txn::read_concern::{CausalReceipt, HistoryId, HistoryPosition, Readiness};

use crate::proto::replication;

/// The causal position a request names, `None` when it names none.
pub(crate) fn position_from_proto(
    field: &str,
    position: Option<&replication::HistoryPosition>,
) -> Result<Option<HistoryPosition>, Status> {
    let Some(position) = position else {
        return Ok(None);
    };
    let history = position.history.as_ref().ok_or_else(|| {
        super::error_details::invalid_field(field, "a causal position names its history")
    })?;
    let deployment = <[u8; 16]>::try_from(history.deployment.as_slice()).map_err(|_| {
        super::error_details::invalid_field(
            format!("{field}.history.deployment"),
            "a deployment identity is 16 bytes",
        )
    })?;
    Ok(Some(HistoryPosition {
        history: HistoryId {
            deployment: DeploymentId(deployment),
            group: GroupId(history.group),
        },
        index: position.index,
    }))
}

/// A position as the wire carries it.
pub(crate) fn position_to_proto(position: HistoryPosition) -> replication::HistoryPosition {
    replication::HistoryPosition {
        history: Some(replication::HistoryId {
            deployment: position.history.deployment.0.to_vec(),
            group: position.history.group.raw(),
        }),
        index: position.index,
    }
}

/// The readiness a request names; `None` when it names none, which leaves it
/// to the session, then to the ordinary wait.
///
/// # Errors
///
/// `INVALID_ARGUMENT` for a value this server does not know: refused rather
/// than read as a wait or a refusal the caller did not ask for.
pub(crate) fn readiness_from_proto(readiness: i32) -> Result<Option<Readiness>, Status> {
    match replication::Readiness::try_from(readiness) {
        Ok(replication::Readiness::Unspecified) => Ok(None),
        Ok(replication::Readiness::Await) => Ok(Some(Readiness::Await)),
        Ok(replication::Readiness::Immediate) => Ok(Some(Readiness::Immediate)),
        Err(_) => Err(Status::invalid_argument(format!(
            "readiness {readiness} is not one this server knows"
        ))),
    }
}

/// The wire value a readiness travels as.
pub(crate) fn readiness_to_proto(readiness: Readiness) -> replication::Readiness {
    match readiness {
        Readiness::Await => replication::Readiness::Await,
        Readiness::Immediate => replication::Readiness::Immediate,
    }
}

/// The receipt of a statement that committed at `commit_ts` with its entry
/// at `applied_index`, and whose answer rests on the commits through
/// `read_ts`, on a member of `history`.
///
/// A write is answered by its own commit, or by a later one its answer rests
/// on: the one that put in force a definition it reports. On a replicated member a write
/// with a timestamp but no entry was answered before it reached the log (a
/// volatile journal, fewer acknowledgements than a majority): it may still be
/// lost, so it gives no operation time a later read could wait for. A read
/// is answered by what its view saw.
pub(crate) fn receipt(
    commit_ts: Option<u64>,
    applied_index: Option<u64>,
    read_ts: Option<u64>,
    history: Option<HistoryId>,
) -> CausalReceipt {
    let position = history
        .zip(applied_index.filter(|index| *index > 0))
        .map(|(history, index)| HistoryPosition { history, index });
    let operation_time = match (commit_ts, position, history) {
        (Some(ts), Some(_), _) | (Some(ts), None, None) => ts.max(read_ts.unwrap_or(0)),
        (Some(_), None, Some(_)) => 0,
        (None, _, _) => read_ts.unwrap_or(0),
    };
    CausalReceipt {
        operation_time,
        position,
    }
}

/// A receipt as the wire carries it.
pub(crate) fn receipt_to_proto(receipt: CausalReceipt) -> replication::CausalReceipt {
    replication::CausalReceipt {
        operation_time: receipt.operation_time,
        position: receipt.position.map(position_to_proto),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
