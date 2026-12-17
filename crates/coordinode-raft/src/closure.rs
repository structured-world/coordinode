//! The closed bound a leader stamps on each entry it hands to the log.
//!
//! A commit takes its timestamp before its entry reaches the log, and two
//! commits can reach it in the other order, so a member applying the log
//! applies timestamps out of order. The bound an entry carries tells it what
//! it may rely on: every commit timestamp below it is in an earlier entry, in
//! this one, or never will be. A member applies an entry's proposals before
//! its bound, so once it applied the entry every commit below the bound is
//! applied, which is what a cut through the log needs (a derived index
//! claiming freshness, a read waiting for a timestamp). A commit is closed by
//! its own entry only when it was sealed into one of that entry's proposals,
//! and by a later entry when its proposal was appended already under the
//! leadership that appends that entry ([`StampedUnder`]): anything else in
//! flight holds the bound below it.
//!
//! The leader takes the bound from the commits it still has in flight. A
//! timestamp is registered from its allocation until its entry is handed to
//! the log ([`PendingCommits::obligate`] and the commit admission), and the
//! log takes entries in the order they are handed over, so a timestamp below
//! the bound was handed over before the stamped entry, or refused before
//! anything was. A new leader stamps nothing until it has applied an entry of
//! its own term: from then on every entry of an earlier term that will ever
//! commit is applied, its bound included, and its clock is past them.
//!
//! [`PendingCommits::obligate`]: coordinode_storage::engine::pending::PendingCommits::obligate

use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::proposal::ProposalError;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::pending::Leadership;
use openraft::error::{ClientWriteError, RaftError};
use openraft::raft::ClientWriteResponse;

use crate::storage::{CommittedLeaderId, CoordinodeStateMachine, Request, TypeConfig};

type RaftInstance = openraft::Raft<TypeConfig, CoordinodeStateMachine>;

/// How long a proposal waits for a new leader to apply its term's first
/// entry. A leader commits that entry as soon as it is elected, one round
/// to a quorum; a wait past this is a leader without its quorum.
pub const LEADER_READY_WAIT: Duration = Duration::from_secs(5);

/// The leadership one report shows this node ready to stamp under: running
/// as the leader its granted vote names, and having applied an entry of that
/// very leadership (term and node), so every entry of an earlier leadership
/// that will ever commit is applied here. Read from a single report, so the
/// identity is the one that was ready, never a later election's.
fn ready_leadership(metrics: &openraft::RaftMetrics<TypeConfig>) -> Option<CommittedLeaderId> {
    let leader = metrics.vote.leader_id;
    let ready = metrics.vote.is_committed()
        && leader.node_id == metrics.id
        && metrics.state.is_leader()
        && metrics.running_state.is_ok()
        && metrics
            .last_applied
            .as_ref()
            .is_some_and(|applied| *applied.committed_leader_id() == leader);
    ready.then_some(leader)
}

/// The leadership an entry's bound was stamped under, the only one that may
/// append the entry: the bound relies on what that leadership appended
/// before it. Hand the entry over with [`Self::client_write`].
#[derive(Debug, Clone, Copy)]
#[must_use = "a stamped entry is handed over only under the leadership it was stamped under"]
pub(crate) struct StampedUnder(Option<CommittedLeaderId>);

impl StampedUnder {
    /// An entry carrying no bound, which any leader may append.
    pub(crate) const UNSTAMPED: Self = Self(None);

    /// Hand `request` to the log, appended only under the leadership it was
    /// stamped under. Another leader refuses it with the error a write to a
    /// node that does not lead gets, without appending it: a stamp is never
    /// reused under the next leadership, whose log need not hold what this
    /// one appended.
    pub(crate) async fn client_write(
        self,
        raft: &RaftInstance,
        request: Request,
    ) -> Result<ClientWriteResponse<TypeConfig>, RaftError<TypeConfig, ClientWriteError<TypeConfig>>>
    {
        let Self(Some(leader)) = self else {
            return raft.client_write(request).await;
        };
        let (responder, answered) = openraft::impls::ProgressResponder::complete_only();
        raft.write(request)
            .with_leader(leader)
            .responder(responder)
            .await
            .map_err(RaftError::Fatal)?;
        match answered.await {
            Ok(answer) => answer.map_err(RaftError::APIError),
            // The core dropped the write unanswered: it stopped.
            Err(_) => Err(RaftError::Fatal(openraft::errors::Fatal::Stopped)),
        }
    }
}

/// Stamp `request` with this leader's closed bound, once the leader may
/// vouch for its term's prefix. Returns the leadership the bound was
/// stamped under, which alone may append the entry.
///
/// A store without a clock stamps nothing: its entries carry no bound.
///
/// # Errors
///
/// [`ProposalError::NotLeader`], naming the leader this node knows, when
/// this node does not lead: an entry left unstamped here would carry no
/// leadership, so this node leading again could append it below a bound
/// already handed out, unchecked against it;
/// [`ProposalError::LeaderNotReady`] when the leader has not applied an
/// entry of its term within [`LEADER_READY_WAIT`];
/// [`ProposalError::BelowClosedBound`] when a proposal's timestamp is below
/// the bound already applied here: an entry before promises no such commit
/// follows.
pub(crate) async fn stamp(
    raft: &RaftInstance,
    engine: &StorageEngine,
    request: &mut Request,
) -> Result<StampedUnder, ProposalError> {
    use openraft::async_runtime::watch::WatchReceiver as _;

    let Some(oracle) = engine.oracle() else {
        return Ok(StampedUnder::UNSTAMPED);
    };
    let not_leading = {
        let metrics = raft.metrics();
        let current = metrics.borrow_watched();
        (!current.state.is_leader()).then_some(current.current_leader)
    };
    if let Some(leader_id) = not_leading {
        return Err(ProposalError::NotLeader { leader_id });
    }
    // The leadership that was ready, handed over below as the only one that
    // may append the entry: lost since, the entry is refused, never appended
    // under a later one.
    let leader = wait_ready(raft).await?;
    let closed = engine.closure_frontier();
    // A proposal below the bound is refused: the bound promised no commit
    // there follows. The exception is one that can only settle to the
    // commit it already made: applied here, or appended by this very
    // leadership before the entries that closed past it. A proposal still
    // held but appended only under an earlier leadership is refused: that
    // log may have lost it while another leader closed past it.
    let leading = leadership(&leader);
    if let Some(stale) = request.proposals.iter().find(|p| {
        p.commit_ts.as_raw() < closed
            && !engine
                .pending_commits()
                .settles_where_it_landed(p.id, leading)
    }) {
        return Err(ProposalError::BelowClosedBound {
            commit_ts: stale.commit_ts.as_raw(),
            closed_below: closed,
        });
    }
    // A member applies every proposal of the entry before its bound, so a
    // commit sealed into one of them may be closed by this very entry; and
    // one sealed into a proposal this leadership appended already is in the
    // log before it, since only this leadership appends it.
    let mut sealed: Vec<_> = request.proposals.iter().map(|p| p.id).collect();
    request.closed_below =
        engine
            .pending_commits()
            .stamp_closed_below_sealing(&mut sealed, Some(leading), || oracle.current().as_raw());
    Ok(StampedUnder(Some(leader)))
}

/// `leader` as the store records the leadership an entry was appended under.
pub(crate) fn leadership(leader: &CommittedLeaderId) -> Leadership {
    Leadership {
        term: leader.term,
        node: leader.node_id,
    }
}

/// Wait until this node leads and has applied an entry of its own
/// leadership; that leadership.
async fn wait_ready(raft: &RaftInstance) -> Result<CommittedLeaderId, ProposalError> {
    let not_ready = || ProposalError::LeaderNotReady {
        waited_ms: u64::try_from(LEADER_READY_WAIT.as_millis()).unwrap_or(u64::MAX),
    };
    let ready = raft
        .wait(Some(LEADER_READY_WAIT))
        .metrics(
            |m| ready_leadership(m).is_some(),
            "the leader applies its leadership's first entry",
        )
        .await
        .map_err(|_| not_ready())?;
    // The report that satisfied the wait, not a later one.
    ready_leadership(&ready).ok_or_else(not_ready)
}

/// Append a closing entry whenever commits handed to the log are not yet
/// covered by a bound and nothing else is coming to cover them: the last
/// entry of a burst carries a bound at or below its own commit, so without
/// this an idle group never tells its members the commit landed.
///
/// Wakes on each withdrawal, waits `settle` for a following entry to cover
/// it, and appends one entry for all that is still uncovered. A closing
/// entry carries no timestamp, so it makes no further one due.
pub(crate) fn spawn_closer(
    raft: Arc<RaftInstance>,
    engine: Arc<StorageEngine>,
    settle: Duration,
) -> tokio::task::JoinHandle<()> {
    let engine = crate::engine_hold::EngineHold::new(engine, "closure closer");
    tokio::spawn(async move {
        let mut seen = 0u64;
        loop {
            // Only the table waits on the blocking pool, so an aborted closer
            // leaves no hold on the store behind it.
            let pending = Arc::clone(engine.pending_commits());
            let woke = tokio::task::spawn_blocking(move || {
                pending.await_withdrawal(seen, Duration::from_secs(1))
            })
            .await;
            let Ok(count) = woke else {
                return;
            };
            // A committed entry here whose commit is not covered is closed
            // too: one a lost leader confirmed but never covered is in no
            // withdrawal here.
            if count == seen && !engine.effects_past_closure() {
                continue;
            }
            if count != seen {
                seen = count;
                tokio::time::sleep(settle).await;
            }
            let Some(oracle) = engine.oracle() else {
                continue;
            };
            // The leadership the closing entry would be stamped under: what
            // it appended already does not keep the entry from covering more.
            let leader = {
                use openraft::async_runtime::watch::WatchReceiver as _;
                let metrics = raft.metrics();
                ready_leadership(&metrics.borrow_watched())
            };
            let Some(leader) = leader else {
                continue;
            };
            let due = engine
                .pending_commits()
                .closure_due(Some(leadership(&leader)), || oracle.current().as_raw());
            if due.is_none() && !engine.effects_past_closure() {
                continue;
            }
            let mut request = Request::closing(0);
            match stamp(&raft, &engine, &mut request).await {
                Ok(stamped) if request.closed_below > 0 => {
                    if let Err(e) = stamped.client_write(&raft, request).await {
                        tracing::debug!(error = %e, "closing entry not appended");
                    }
                }
                Ok(_) => {}
                Err(e) => tracing::debug!(error = %e, "closing entry not stamped"),
            }
        }
    })
}

#[cfg(test)]
mod tests;
