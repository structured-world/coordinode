//! When a node that is its group's only voter may be handed to its opener.
//!
//! Such a node elects itself, and nothing but itself holds it back: it takes
//! writes once its vote is durable and the entry opening its term is applied.
//! Returned before that, it would refuse its first writes as not the leader.
//! A group with other voters elects its leader without the open waiting.

use std::time::Duration;

use coordinode_storage::engine::core::StorageEngine;

use super::{RaftInstance, RaftNodeError};
use crate::storage::TypeConfig;

/// How long the open of a group's only voter waits for it by default: one
/// vote and one entry made durable, so seconds only on a stalled disk.
pub const DEFAULT_SOLE_VOTER_READY_TIMEOUT: Duration = Duration::from_secs(10);

/// What a node opened as its group's only voter had not reached when the time
/// to get ready ran out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum NotReady {
    /// The membership of its group did not show, so not even whether it is
    /// the only voter was known.
    #[error("the membership of its group has not shown")]
    MembershipMissing,
    /// It does not lead, or its own vote for it is not committed yet.
    #[error("its leadership is not confirmed")]
    LeadershipUnconfirmed,
    /// It leads, and its state is behind its log.
    #[error("it leads and has not applied its log: at {applied:?}, the log ends at {last_log}")]
    LogUnapplied {
        /// The last entry applied, if any was.
        applied: Option<u64>,
        /// The last entry of its log.
        last_log: u64,
    },
}

/// Whether `node_id` is the only voter of the membership in effect.
pub(super) fn is_sole_voter(metrics: &openraft::RaftMetrics<TypeConfig>, node_id: u64) -> bool {
    let joint = metrics.membership_config.membership().get_joint_config();
    matches!(joint.as_slice(), [voters] if voters.len() == 1 && voters.contains(&node_id))
}

/// What `node_id` lacks to take writes as its group's only voter; `None` for
/// one that lacks nothing, and in a group with other voters.
fn lacks(metrics: &openraft::RaftMetrics<TypeConfig>, node_id: u64) -> Option<NotReady> {
    let joint = metrics.membership_config.membership().get_joint_config();
    // The metrics catch up with a membership just initialized or restored.
    if joint.first().is_none_or(|voters| voters.is_empty()) {
        return Some(NotReady::MembershipMissing);
    }
    if !is_sole_voter(metrics, node_id) {
        return None;
    }
    if !metrics.state.is_leader() || !metrics.vote.is_committed() {
        return Some(NotReady::LeadershipUnconfirmed);
    }
    let applied = metrics.last_applied.map(|id| id.index);
    let last_log = metrics.last_log_index?;
    (applied < Some(last_log)).then_some(NotReady::LogUnapplied { applied, last_log })
}

/// Wait, for at most `within` in all, until `node_id` lacks nothing to serve;
/// whether it is its group's only voter, and so leads.
///
/// Such a node then shows every commit its log held when it opened: the last
/// of them can lie past the bound the log closed, when the node stopped before
/// it closed them, and its first read would miss them until the next closing
/// entry. No entry is written for it. Called before the node takes a write.
pub(super) async fn await_sole_voter(
    raft: &RaftInstance,
    engine: &StorageEngine,
    node_id: u64,
    within: Duration,
) -> Result<bool, RaftNodeError> {
    let alone = await_nothing_lacking(raft, node_id, within).await?;
    if alone {
        engine.note_led_apply();
    }
    Ok(alone)
}

/// [`await_sole_voter`], the wait alone.
async fn await_nothing_lacking(
    raft: &RaftInstance,
    node_id: u64,
    within: Duration,
) -> Result<bool, RaftNodeError> {
    use openraft::rt::watch::WatchReceiver;
    // The clock is kept here: openraft adds a bound to the present time, and
    // one a host means as no bound does not fit.
    let ready = raft.wait(None);
    let ready = ready.metrics(|m| lacks(m, node_id).is_none(), "the only voter is ready");
    if let Ok(ended) = tokio::time::timeout(within, ready).await {
        return ended
            .map(|metrics| is_sole_voter(&metrics, node_id))
            .map_err(|e| RaftNodeError::Init(format!("the node stopped as it opened: {e}")));
    }
    let metrics = raft.metrics().borrow_watched().clone();
    let Some(cause) = lacks(&metrics, node_id) else {
        return Ok(is_sole_voter(&metrics, node_id));
    };
    tracing::warn!(node_id, ?within, %cause, %metrics, "the node was not ready in time");
    Err(RaftNodeError::NotReady {
        waited: within,
        cause,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
