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
//! leadership that appends that entry: anything else in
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
use openraft::error::ClientWriteError;
use openraft::raft::ClientWriteResponse;

use crate::storage::{CommittedLeaderId, CoordinodeStateMachine, Request, TypeConfig};

type RaftInstance = openraft::Raft<TypeConfig, CoordinodeStateMachine>;

/// How long a proposal waits for a new leader to apply its term's first
/// entry. A leader commits that entry as soon as it is elected, one round
/// to a quorum; a wait past this is a leader without its quorum.
pub const LEADER_READY_WAIT: Duration = Duration::from_secs(5);

/// How often the closer looks for a commit no withdrawal here announces: one
/// another leader left uncovered.
const CLOSER_LOOK: Duration = Duration::from_secs(1);

/// The leadership one report shows this node ready to stamp under: running
/// as the leader its granted vote names, and having applied an entry of that
/// very leadership (term and node), so every entry of an earlier leadership
/// that will ever commit is applied here. Read from a single report, so the
/// identity is the one that was ready, never a later election's.
pub(crate) fn ready_leadership(
    metrics: &openraft::RaftMetrics<TypeConfig>,
) -> Option<CommittedLeaderId> {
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
    ///
    /// `kept` lasts until the log answers for the entry, not until the caller
    /// stops waiting: a caller that gives up (a timeout, a lost leadership)
    /// proves nothing about an entry the log may still append and apply.
    ///
    /// # Errors
    ///
    /// [`ProposalError::NotLeader`] when nothing was appended, and
    /// [`ProposalError::LeadershipLost`] when the entry may have been: the
    /// log gave it up to another leader's, which may still commit it, or
    /// stopped without an answer.
    pub(crate) async fn client_write<K: Send + 'static>(
        self,
        raft: &RaftInstance,
        request: Request,
        kept: K,
    ) -> Result<ClientWriteResponse<TypeConfig>, ProposalError> {
        use openraft::async_runtime::watch::WatchReceiver as _;

        let term = match &self.0 {
            Some(leader) => leader.term,
            None => raft.metrics().borrow_watched().current_term,
        };
        let (responder, answered) = openraft::impls::ProgressResponder::complete_only();
        // Before the write is submitted: from here on the caller may be gone
        // at any await.
        let handed = HandedOver {
            waiting: Some((answered, kept)),
            runtime: tokio::runtime::Handle::current(),
        };
        let write = raft.write(request).responder(responder);
        let write = match self.0 {
            Some(leader) => write.with_leader(leader),
            None => write,
        };
        // A core that stopped before it took the write drops the responder,
        // which is the answer read below.
        if let Err(stopped) = write.await {
            tracing::warn!(error = %stopped, "the log stopped before it took an entry");
        }
        match handed.answer().await {
            Some(Ok(response)) => Ok(response),
            Some(Err(ClientWriteError::ForwardToLeader(to))) => {
                // A leader whose lease ran out refuses as a follower does and
                // names no leader: only the reason tells the two apart.
                tracing::debug!(
                    reason = ?to.reason,
                    leader = ?to.leader_id,
                    term,
                    "a write was refused before the log took it"
                );
                Err(ProposalError::NotLeader {
                    leader_id: to.leader_id,
                })
            }
            Some(Err(discarded @ ClientWriteError::LogEntryDiscarded(_))) => {
                tracing::warn!(error = %discarded, "an appended entry was given up");
                Err(ProposalError::LeadershipLost { term })
            }
            // Refused before it was appended, for what the request asks.
            Some(Err(refused)) => Err(ProposalError::Raft(refused.to_string())),
            None => Err(ProposalError::LeadershipLost { term }),
        }
    }
}

/// The log's answer for an entry given to it: applied here, refused, or
/// given up. The log drops it unanswered only when it stops.
type Answered = openraft::type_config::alias::OneshotReceiverOf<TypeConfig, WriteResult>;

/// What the log answers for one entry.
type WriteResult = openraft::raft::ClientWriteResult<TypeConfig>;

/// An entry given to the log and what its caller keeps until the log answers
/// for it. Dropped before the answer, it waits for it in a task of its own,
/// which ends with the entry's fate and never outlives the log.
struct HandedOver<K: Send + 'static> {
    /// Taken once answered.
    waiting: Option<(Answered, K)>,
    runtime: tokio::runtime::Handle,
}

impl<K: Send + 'static> HandedOver<K> {
    /// The log's answer, with everything kept let go; `None` when the log
    /// stopped without one.
    async fn answer(mut self) -> Option<WriteResult> {
        let (answered, _) = self.waiting.as_mut()?;
        let answer = answered.await.ok();
        drop(self.waiting.take());
        answer
    }
}

impl<K: Send + 'static> Drop for HandedOver<K> {
    fn drop(&mut self) {
        let Some((answered, kept)) = self.waiting.take() else {
            return;
        };
        if !core::mem::needs_drop::<K>() {
            return;
        }
        self.runtime.spawn(async move {
            if answered.await.is_err() {
                tracing::debug!("the log stopped without answering for an entry");
            }
            drop(kept);
        });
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
/// [`ProposalError::LeadershipChanged`] when a commit in the request, not
/// applied here, was decided in another term than the one this node leads in;
/// [`ProposalError::LeaderNotReady`] when the leader has not applied an
/// entry of its term within [`LEADER_READY_WAIT`];
/// [`ProposalError::BelowClosedBound`] when a proposal's timestamp is below
/// the bound already applied here, or below what the leaderships before this
/// one committed: an entry before promises no such commit follows, and a
/// member that led in one of them may have read there.
pub(crate) async fn stamp(
    raft: &RaftInstance,
    engine: &StorageEngine,
    request: &mut Request,
) -> Result<StampedUnder, ProposalError> {
    let Some(oracle) = engine.oracle() else {
        return Ok(StampedUnder::UNSTAMPED);
    };
    let mut sealed: Vec<_> = request.proposals.iter().map(|p| p.id).collect();
    // The leadership that was ready, handed over below as the only one that
    // may append the entry: lost since, the entry is refused, never appended
    // under a later one.
    let leader = match leading(raft)? {
        Leading::Ready(leader) => leader,
        // A commit not decided in the term this node is getting ready in
        // will be refused in it: it does not wait for that.
        Leading::Unready { term }
            if engine.pending_commits().any_decided_outside(&sealed, term) =>
        {
            return Err(ProposalError::LeadershipChanged { term });
        }
        Leading::Unready { .. } => wait_ready(raft).await?,
    };
    let closed = engine
        .closure_frontier()
        .max(engine.pending_commits().earlier_leaders_below());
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
    // log before it, since only this leadership appends it. A commit decided
    // in another term did not see what a leader in between wrote: no bound,
    // and nothing is handed over.
    let Some(bound) =
        engine
            .pending_commits()
            .stamp_closed_below_sealing(&mut sealed, Some(leading), || oracle.current().as_raw())
    else {
        return Err(ProposalError::LeadershipChanged { term: leader.term });
    };
    request.closed_below = bound;
    Ok(StampedUnder(Some(leader)))
}

/// `leader` as the store records the leadership an entry was appended under.
pub(crate) fn leadership(leader: &CommittedLeaderId) -> Leadership {
    Leadership {
        term: leader.term,
        node: leader.node_id,
    }
}

/// What a node that leads can stamp now.
enum Leading {
    /// Every entry, under this leadership.
    Ready(CommittedLeaderId),
    /// Nothing yet: it has not applied an entry of its leadership in `term`
    /// ([`wait_ready`]).
    Unready { term: u64 },
}

/// How this node leads, from its latest report.
///
/// # Errors
///
/// [`ProposalError::NotLeader`], naming the leader this node knows.
fn leading(raft: &RaftInstance) -> Result<Leading, ProposalError> {
    use openraft::async_runtime::watch::WatchReceiver as _;

    let metrics = raft.metrics();
    let current = metrics.borrow_watched();
    if current.state.is_leader() {
        Ok(match ready_leadership(&current) {
            Some(leader) => Leading::Ready(leader),
            None => Leading::Unready {
                term: current.current_term,
            },
        })
    } else {
        Err(ProposalError::NotLeader {
            leader_id: current.current_leader,
        })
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

/// Close everything the store held before its group formed, in an entry of
/// the log: the group's first bound, which the base snapshot taken after it
/// carries to every member. The entry's position; `None` for a store without
/// a clock, whose entries carry no bound.
///
/// Called by the only voter while it forms the group, before it serves. It
/// waits for its leadership without a clock, as the rest of the formation
/// does: a slow disk makes forming slower, never makes it fail.
///
/// # Errors
///
/// The node stopped, lost its leadership, or the entry was not applied.
pub(crate) async fn close_base(
    raft: &RaftInstance,
    engine: &StorageEngine,
) -> Result<Option<u64>, ProposalError> {
    raft.wait(None)
        .metrics(
            |m| ready_leadership(m).is_some() || m.running_state.is_err(),
            "the forming leader applies its leadership's first entry",
        )
        .await
        .map_err(|e| ProposalError::Raft(e.to_string()))?;
    let mut request = Request::closing(0);
    let stamped = stamp(raft, engine, &mut request).await?;
    if request.closed_below == 0 {
        return Ok(None);
    }
    let applied = stamped.client_write(raft, request, ()).await?;
    Ok(Some(applied.log_id.index))
}

/// Append a closing entry whenever commits handed to the log are not yet
/// covered by a bound and nothing else is coming to cover them: the last
/// entry of a burst carries a bound at or below its own commit, so without
/// this an idle group never tells its members the commit landed.
///
/// A leader closes, too, while its store has no settled view for want of a
/// bound, at once when it takes the lead of a group that has closed nothing:
/// no read is answered before the first bound, so it must not wait for a
/// write.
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
        // Uncovered: a commit a lost leader confirmed but never covered, which
        // is in no withdrawal here, or no bound to read at.
        let uncovered =
            |engine: &StorageEngine| engine.effects_past_closure() || engine.owes_first_bound();
        // A read waiting for an exact time an idle group has not closed past.
        let awaited = |engine: &StorageEngine| engine.pending_commits().awaits_a_time();
        // Until this node may close the first bound, or another did.
        let mut patience = if engine.settled_view().is_none() {
            let settled = engine.pending_commits().settled_above(0);
            let reports = raft.wait(None);
            tokio::select! {
                () = settled => {}
                _ = reports.metrics(
                    |m| ready_leadership(m).is_some() || m.running_state.is_err(),
                    "the leader applies its leadership's first entry",
                ) => {}
            }
            Duration::ZERO
        } else {
            CLOSER_LOOK
        };
        loop {
            let wait = std::mem::replace(&mut patience, CLOSER_LOOK);
            // Only the table waits on the blocking pool, so an aborted closer
            // leaves no hold on the store behind it.
            let pending = Arc::clone(engine.pending_commits());
            let woke =
                tokio::task::spawn_blocking(move || pending.await_withdrawal(seen, wait)).await;
            let Ok(count) = woke else {
                return;
            };
            if count == seen && !uncovered(&engine) && !awaited(&engine) {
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
            // The clock last handed out may be behind the time waited for;
            // the entry closing past it, not the clock, is what excludes a
            // later write there.
            if awaited(&engine) {
                oracle.next();
            }
            let due = engine
                .pending_commits()
                .closure_due(Some(leadership(&leader)), || oracle.current().as_raw());
            if due.is_none() && !uncovered(&engine) {
                continue;
            }
            let mut request = Request::closing(0);
            match stamp(&raft, &engine, &mut request).await {
                Ok(stamped) if request.closed_below > 0 => {
                    if let Err(e) = stamped.client_write(&raft, request, ()).await {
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
