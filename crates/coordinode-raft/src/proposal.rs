//! The replicated proposal pipeline.
//!
//! [`RaftProposalPipeline`] replicates mutations via openraft before
//! applying them, with rate limiting, retry with exponential backoff and
//! dedup tracking. The pipelines for a store with nothing to replicate to
//! live beside the engine, in `coordinode_storage::engine::local_pipeline`.

use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::frame::check_proposal;
use coordinode_core::txn::proposal::{
    PartitionId, ProposalError, ProposalOutcome, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::write_concern::{WriteAck, WriteConcern};
pub(crate) use coordinode_storage::engine::local_pipeline::storage_to_proposal_err;
use coordinode_storage::engine::partition::Partition;

use crate::closure::StampedUnder;
use crate::storage::{AppendNotifier, CoordinodeStateMachine, LogReach, Request, TypeConfig};

/// Base timeout for Raft proposal (first attempt).
/// Doubles on each retry: 4s → 8s → 16s.
const BASE_TIMEOUT: Duration = Duration::from_secs(4);

/// Maximum number of retry attempts before returning `ProposalError::Timeout`.
const MAX_RETRIES: u32 = 3;

/// Maximum concurrent pending proposals (rate limiter capacity).
/// Prevents overwhelming the Raft leader with unbounded proposal volume.
const MAX_PENDING_PROPOSALS: u32 = 256;

/// Type alias for the openraft Raft instance with our config + state machine.
type RaftInstance = openraft::Raft<TypeConfig, CoordinodeStateMachine>;

/// Convert `PartitionId` (core, no storage dependency) to `Partition` (storage).
pub fn to_partition(id: PartitionId) -> Partition {
    match id {
        PartitionId::Node => Partition::Node,
        PartitionId::Adj => Partition::Adj,
        PartitionId::EdgeProp => Partition::EdgeProp,
        PartitionId::Blob => Partition::Blob,
        PartitionId::BlobRef => Partition::BlobRef,
        PartitionId::Schema => Partition::Schema,
        PartitionId::Idx => Partition::Idx,
        PartitionId::Counter => Partition::Counter,
        PartitionId::VectorF32 => Partition::VectorF32,
        PartitionId::Registry => Partition::Registry,
        PartitionId::NodeHistory => Partition::NodeHistory,
        PartitionId::Deployment => Partition::Deployment,
    }
}

/// Convert `Partition` (storage) to `PartitionId` (core).
///
/// The `Raft` partition (Raft log entries and metadata) is internal to the
/// storage engine and has no corresponding `PartitionId` in the public API.
pub fn to_partition_id(p: Partition) -> PartitionId {
    match p {
        Partition::Node => PartitionId::Node,
        Partition::Adj => PartitionId::Adj,
        Partition::EdgeProp => PartitionId::EdgeProp,
        Partition::Blob => PartitionId::Blob,
        Partition::BlobRef => PartitionId::BlobRef,
        Partition::Schema => PartitionId::Schema,
        Partition::Idx => PartitionId::Idx,
        Partition::Raft => unreachable!("Raft partition is internal-only"),
        Partition::Counter => PartitionId::Counter,
        Partition::VectorF32 => PartitionId::VectorF32,
        Partition::Registry => PartitionId::Registry,
        Partition::NodeHistory => PartitionId::NodeHistory,
        Partition::Deployment => PartitionId::Deployment,
    }
}

// ── Rate Limiter ────────────────────────────────────────────────────

/// Feedback-based rate limiter for Raft proposals.
///
/// Uses a tokio Semaphore with weighted acquisition. Each retry attempt
/// acquires exponentially more permits (`1 << retry`), so a proposal that
/// keeps timing out claims a growing share of the budget and retries back
/// off under load instead of piling onto a struggling leader.
///
/// The limiter prevents overwhelming the Raft leader with unbounded
/// proposal volume. Delta/schema proposals can bypass the limiter.
pub struct RateLimiter {
    semaphore: Arc<tokio::sync::Semaphore>,
}

impl RateLimiter {
    /// Create a rate limiter with the given maximum pending proposals.
    pub fn new(max_pending: u32) -> Self {
        Self {
            semaphore: Arc::new(tokio::sync::Semaphore::new(max_pending as usize)),
        }
    }

    /// Acquire permits for a proposal attempt.
    ///
    /// Weight doubles on each retry: attempt 0 = 1 permit, attempt 1 = 2,
    /// attempt 2 = 4. This ensures retried proposals face increasing
    /// backpressure, preventing thundering herd on leader change.
    ///
    /// Returns a guard that releases permits on drop.
    pub async fn acquire(
        &self,
        retry: u32,
    ) -> Result<tokio::sync::OwnedSemaphorePermit, ProposalError> {
        let weight = 1u32 << retry.min(8); // cap at 256 to avoid overflow
        let permit = Arc::clone(&self.semaphore)
            .acquire_many_owned(weight)
            .await
            .map_err(|_| ProposalError::ShuttingDown)?;
        metrics::gauge!("coordinode_raft_rate_limiter_pending")
            .set(self.semaphore.available_permits() as f64);
        Ok(permit)
    }
}

impl Default for RateLimiter {
    fn default() -> Self {
        Self::new(MAX_PENDING_PROPOSALS)
    }
}

// ── Raft Proposal Pipeline ─────────────────────────────────────────

/// Distributed proposal pipeline using openraft.
///
/// Replicates mutations via Raft consensus before applying to storage.
/// Provides:
/// - **Rate limiting**: feedback-based semaphore prevents leader overload
/// - **Retry with exponential backoff**: 3 attempts (4s, 8s, 16s timeouts)
/// - **ForwardToLeader**: returns `NotLeader` error with leader hint
///
/// Deduplication is handled at the state machine level
/// ([`CoordinodeStateMachine`]) using proposal ID + size matching,
/// so Raft replay is idempotent.
///
/// ## Usage
///
/// Created once per Raft node. Shared via the `ProposalPipeline` trait.
/// Only the leader node can accept proposals; followers return `NotLeader`.
pub struct RaftProposalPipeline {
    raft: Arc<RaftInstance>,
    rate_limiter: RateLimiter,
    /// Runtime to fall back on when a caller reaches the pipeline from a plain
    /// OS thread. The volatile-write drain is one such caller: it runs on its
    /// own `std::thread`, where `Handle::current()` panics.
    runtime: Option<tokio::runtime::Handle>,
    /// The log store's local-append notifier. Without it `w:1` and `w:N`
    /// cannot be told apart from a majority and are served as one (a stronger
    /// wait, never a weaker one).
    append_notifier: Option<Arc<AppendNotifier>>,
    /// Refuses every write while this member does not run its group's
    /// version.
    version: Option<Arc<crate::cluster::version::VersionGate>>,
    /// Refuses every write while the disk is below its free-space reserve,
    /// before the write reaches the log: a log append that hit a full disk
    /// would fail its fsync and stop consensus for good.
    space: Option<Arc<coordinode_storage::engine::space::SpaceGuard>>,
    /// The store whose commits this leader stamps each entry's closed bound
    /// from (see [`crate::closure`]). Without it entries carry no bound, and
    /// a member applying them can vouch for no cut of the log.
    closure: Option<crate::engine_hold::EngineHold>,
}

impl RaftProposalPipeline {
    /// Create a pipeline backed by an openraft instance.
    pub fn new(raft: Arc<RaftInstance>) -> Self {
        Self {
            raft,
            rate_limiter: RateLimiter::default(),
            runtime: tokio::runtime::Handle::try_current().ok(),
            append_notifier: None,
            version: None,
            space: None,
            closure: None,
        }
    }

    /// Stamp every entry with the closed bound of `engine`'s commits, the
    /// store the group replicates.
    pub fn with_closure(
        mut self,
        engine: Arc<coordinode_storage::engine::core::StorageEngine>,
    ) -> Self {
        self.closure = Some(crate::engine_hold::EngineHold::new(
            engine,
            "proposal pipeline",
        ));
        self
    }

    /// `proposal` as the entry this leader hands to the log, stamped with
    /// its closed bound, the leadership that alone may append it, and the
    /// hand-over of the proposal to keep until the log answers for the entry
    /// ([`PendingCommits::hand_over`]): it holds the timestamp, and the keys
    /// of the commit sealed into the proposal, past a caller that is answered
    /// early or gives up. `attempt` counts the hand-overs of this proposal
    /// before this one.
    ///
    /// [`PendingCommits::hand_over`]: coordinode_storage::engine::pending::PendingCommits::hand_over
    async fn entry(
        &self,
        proposal: &RaftProposal,
        attempt: u32,
    ) -> Result<
        (
            Request,
            StampedUnder,
            Option<coordinode_storage::engine::pending::Unlogged>,
        ),
        ProposalError,
    > {
        let mut request = Request::single(proposal.clone());
        let Some(engine) = &self.closure else {
            return Ok((request, StampedUnder::UNSTAMPED, None));
        };
        let stamped = match crate::closure::stamp(&self.raft, engine, &mut request).await {
            Ok(stamped) => stamped,
            // An earlier attempt is in the log, where it may commit or has:
            // these refusals mean nothing was written only for a first one.
            Err(
                ProposalError::BelowClosedBound { .. }
                | ProposalError::LeaderNotReady { .. }
                | ProposalError::LeadershipChanged { .. }
                | ProposalError::NotLeader { .. },
            ) if attempt > 0 => {
                return Err(ProposalError::Timeout { retries: attempt });
            }
            Err(e) => return Err(e),
        };
        let handed = engine
            .pending_commits()
            .hand_over(proposal.id, proposal.commit_ts.as_raw());
        Ok((request, stamped, Some(handed)))
    }

    /// Refuse writes whenever `gate` says this member does not run its
    /// group's version.
    pub fn with_version_gate(mut self, gate: Arc<crate::cluster::version::VersionGate>) -> Self {
        self.version = Some(gate);
        self
    }

    /// Refuse writes while `guard` reports the disk below its reserve.
    pub fn with_space_guard(
        mut self,
        guard: Arc<coordinode_storage::engine::space::SpaceGuard>,
    ) -> Self {
        self.space = Some(guard);
        self
    }

    /// The refusals a write meets before it reaches the log: a member that
    /// does not run its group's version, a disk below its reserve, an
    /// endpoint's hard limit without room for it. The returned admission
    /// holds the write's room until it drops, which the caller keeps until
    /// the log answers for the entry, however long it waits itself: an append
    /// that met the limit inside its write would stop consensus here. The
    /// proposal's frame takes at most `frame` bytes ([`check_proposal`]).
    /// Control records (membership,
    /// commit decisions) are the group's own work and may use the reserve.
    fn check_admission(
        &self,
        proposal: &RaftProposal,
        frame: usize,
    ) -> Result<coordinode_storage::engine::footprint::Admitted, ProposalError> {
        use crate::cluster::version::MemberState;
        use coordinode_storage::engine::footprint::{Admit, Admitted, write_footprint};
        if let Some(MemberState::Mismatched(m)) = self.version.as_ref().map(|g| g.state()) {
            metrics::counter!("coordinode_version_refused_writes_total").increment(1);
            return Err(ProposalError::Mismatched(m));
        }
        let class = if proposal.bypass_rate_limiter {
            Admit::Recovery
        } else {
            Admit::Client
        };
        match (&self.closure, &self.space) {
            // The engine reclaims room before it refuses.
            (Some(engine), _) => engine
                .admit_proposal(proposal, crate::log_room::record_bytes(frame), class)
                .map_err(storage_to_proposal_err),
            (None, Some(space)) => space
                .reserve(write_footprint(&proposal.mutations), class)
                .map_err(storage_to_proposal_err),
            (None, None) => Ok(Admitted::default()),
        }
    }

    /// Create a pipeline that can wait for `w:1` / `w:N` through the log
    /// store's local-append notifier.
    pub fn with_append_notifier(raft: Arc<RaftInstance>, notifier: Arc<AppendNotifier>) -> Self {
        Self {
            append_notifier: Some(notifier),
            ..Self::new(raft)
        }
    }

    /// Create a pipeline with a custom rate limiter capacity.
    pub fn with_max_pending(raft: Arc<RaftInstance>, max_pending: u32) -> Self {
        Self {
            rate_limiter: RateLimiter::new(max_pending),
            ..Self::new(raft)
        }
    }

    /// This pipeline admitting at most `max_pending` proposals to Raft at
    /// once ([`Self::with_max_pending`]), its other settings kept. For tests
    /// of what the limit leaves free: a retry asks for more permits than a
    /// very small limit has.
    #[cfg(feature = "test-faults")]
    #[must_use]
    pub fn with_rate_limit(mut self, max_pending: u32) -> Self {
        self.rate_limiter = RateLimiter::new(max_pending);
        self
    }

    /// A handle to spawn the commit future on when the caller does not wait
    /// for the commit itself (`w:0`, `w:1`, `w:N` below a majority).
    fn spawn_handle(&self) -> Result<tokio::runtime::Handle, ProposalError> {
        tokio::runtime::Handle::try_current()
            .ok()
            .or_else(|| self.runtime.clone())
            .ok_or_else(|| {
                ProposalError::Raft(
                    "proposal pipeline has no tokio runtime to carry a write the caller does \
                     not wait for"
                        .to_string(),
                )
            })
    }

    /// Rate-limiter permits for one attempt at `proposal`, weighted by
    /// `attempt`, or none when the proposal bypasses the limiter. Every write
    /// concern admits through here, so the bypass holds for all of them.
    async fn admit(
        &self,
        proposal: &RaftProposal,
        attempt: u32,
    ) -> Result<Option<tokio::sync::OwnedSemaphorePermit>, ProposalError> {
        if proposal.bypass_rate_limiter {
            metrics::counter!("coordinode_raft_proposals_bypassed_total").increment(1);
            return Ok(None);
        }
        self.rate_limiter.acquire(attempt).await.map(Some)
    }

    /// Submit `proposal` without waiting for any member to hold it (`w:0`).
    ///
    /// Fire-and-forget: the write goes through the leader and the log like
    /// any other; only the waiting is skipped. A member that is not the
    /// leader still refuses, so the caller can route.
    async fn propose_unacked(
        &self,
        proposal: &RaftProposal,
    ) -> Result<ProposalOutcome, ProposalError> {
        let frame = check_proposal(proposal)?;
        let room = self.check_admission(proposal, frame)?;
        {
            use openraft::rt::watch::WatchReceiver;
            let rx = self.raft.metrics();
            let m = rx.borrow_watched();
            if !m.state.is_leader() {
                return Err(ProposalError::NotLeader {
                    leader_id: m.current_leader,
                });
            }
        }
        // Held while Raft works on the entry, as under any other concern: the
        // caller leaves at the hand-over, the work it caused is not done yet.
        let permit = self.admit(proposal, 0).await?;
        let raft = Arc::clone(&self.raft);
        let (request, stamped, handed) = self.entry(proposal, 0).await?;
        let id = proposal.id;
        let spawn = self.spawn_handle()?;
        spawn.spawn(async move {
            let written = stamped.client_write(&raft, request, handed).await;
            drop(room);
            drop(permit);
            if let Err(e) = written {
                tracing::warn!(proposal_id = %id, error = %e, "w:0 write did not commit");
            }
        });
        metrics::counter!("coordinode_raft_proposals_total", "status" => "ok").increment(1);
        Ok(ProposalOutcome::local())
    }

    /// Submit `proposal` and return once `n` members hold it, the leader
    /// counted first: the leader's copy as far as `reach`, followers' durably.
    ///
    /// The leader's own copy is known from the log store's append notifier;
    /// followers' copies from openraft's replication metrics (a follower's
    /// matched index covers the entry once its own log store has fsynced it).
    /// The commit itself is spawned and completes on its own, so returning
    /// early never cancels the write. `applied_index` is reported only once a
    /// majority holds the entry durably, since only then is it committed.
    async fn propose_acks(
        &self,
        proposal: &RaftProposal,
        n: u32,
        reach: LogReach,
        notifier: &AppendNotifier,
    ) -> Result<ProposalOutcome, ProposalError> {
        use openraft::rt::watch::WatchReceiver;

        let frame = check_proposal(proposal)?;
        let room = self.check_admission(proposal, frame)?;
        let mut metrics_rx = self.raft.metrics();
        let (members, majority, term) = {
            let m = metrics_rx.borrow_watched();
            if !m.state.is_leader() {
                return Err(ProposalError::NotLeader {
                    leader_id: m.current_leader,
                });
            }
            let members = m.membership_config.membership().voter_ids().count() as u32;
            (members, members / 2 + 1, m.current_term)
        };
        if n > members {
            return Err(ProposalError::InvalidWriteConcern(format!(
                "w:{n} asks for {n} members, the group has {members}"
            )));
        }

        // Held while Raft works on the entry, given back with the commit
        // below: the acks still to come after it ask nothing of the limiter.
        let permit = self.admit(proposal, 0).await?;
        let raft = Arc::clone(&self.raft);
        let (request, stamped, handed) = self.entry(proposal, 0).await?;
        let spawn = self.spawn_handle()?;
        // The commit registered for this proposal, to withdraw once its
        // entry applied here, while the caller still waits for more members
        // to hold it than commit it. A caller answered by a majority or
        // fewer withdraws it itself when it is answered, or leaves it to the
        // hand-over when the entry has not applied by then.
        let pending = (n > majority)
            .then(|| {
                self.closure
                    .as_ref()
                    .map(|engine| Arc::clone(engine.pending_commits()))
            })
            .flatten();
        let id = proposal.id;
        // Subscribed once nothing is left to refuse the hand-over, and before
        // it: the append may fire before this task runs again.
        let mut appended = notifier.subscribe(id, reach);
        let mut commit = spawn.spawn(async move {
            let written = stamped.client_write(&raft, request, handed).await;
            // Applied on this leader: the commit's writes are its state now,
            // so it holds no later view or bound back for the acks still to
            // come. Only this attempt's own apply says so.
            if written.is_ok()
                && let Some(pending) = &pending
            {
                pending.land_sealed(id);
            }
            // The log answered for the entry.
            drop(room);
            drop(permit);
            written
        });

        // Handed over: what ends without the log's own answer from here on
        // says nothing about the entry, which may be in the log.
        let unknown = |why: &str| {
            tracing::warn!(proposal_id = %id, why, "a write's outcome is unknown");
            ProposalError::LeadershipLost { term }
        };
        // The entry's index: from the local append, or from the commit if
        // that lands first (a one-member group commits on append).
        let index = tokio::select! {
            appended = &mut appended => appended
                .map_err(|_| unknown("the log store dropped the append notifier"))?,
            committed = &mut commit => match committed {
                Ok(written) => written?.log_id.index,
                Err(_) => return Err(unknown("the commit task failed")),
            },
        };

        // The entry is in this leader's log from here on, where it may commit
        // under another leader too: a lost leadership leaves its outcome
        // unknown, never "not written".
        let acks = async {
            loop {
                let followers = {
                    let m = metrics_rx.borrow_watched();
                    if !m.state.is_leader() || m.current_term != term {
                        return Err(ProposalError::LeadershipLost { term });
                    }
                    m.replication
                        .as_ref()
                        .map(|r| {
                            r.iter()
                                .filter(|(id, matched)| {
                                    **id != m.id && matched.is_some_and(|l| l.index >= index)
                                })
                                .count()
                        })
                        .unwrap_or(0) as u32
                };
                if let Some(outcome) = acks_outcome(index, followers, n, majority, reach) {
                    metrics::counter!("coordinode_raft_proposals_total", "status" => "ok")
                        .increment(1);
                    return Ok(outcome);
                }
                metrics_rx
                    .changed()
                    .await
                    .map_err(|_| unknown("the log stopped while the acks were awaited"))?;
            }
        };
        tokio::select! {
            biased;
            outcome = acks => outcome,
            lost = crate::authority::lost(&self.raft, term) => Err(lost),
        }
    }

    /// Drive `fut` to completion from a synchronous caller.
    ///
    /// Two kinds of caller reach the sync `ProposalPipeline` methods, and they
    /// need different bridges. A gRPC handler already runs on a runtime worker,
    /// where `block_in_place` is required so the runtime can move other tasks
    /// off this thread. An embedded host calls from its own `std::thread`,
    /// where there is no current runtime at all and `block_in_place` would
    /// panic; there we block on the handle captured at construction.
    fn block_on_runtime<F>(&self, fut: F) -> Result<ProposalOutcome, ProposalError>
    where
        F: std::future::Future<Output = Result<ProposalOutcome, ProposalError>>,
    {
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => tokio::task::block_in_place(|| handle.block_on(fut)),
            Err(_) => match &self.runtime {
                Some(handle) => handle.block_on(fut),
                // The pipeline was built outside a runtime and is now being
                // driven from outside one too, so there is nothing to block on.
                // Report it instead of panicking deep inside a worker thread.
                None => Err(ProposalError::Raft(
                    "proposal pipeline has no tokio runtime: build it from within a \
                     runtime so callers on plain threads can reach one"
                        .to_string(),
                )),
            },
        }
    }

    /// Async propose-and-wait: submit proposal through openraft and wait
    /// for it to be committed and applied by the state machine.
    async fn propose_async(
        &self,
        proposal: &RaftProposal,
    ) -> Result<ProposalOutcome, ProposalError> {
        let frame = check_proposal(proposal)?;
        #[cfg(feature = "stage-timing")]
        let admitting = std::time::Instant::now();
        let mut admitted = Some(self.check_admission(proposal, frame)?);
        #[cfg(feature = "stage-timing")]
        coordinode_storage::stage_timing::record("raft.admission", admitting);
        let start = std::time::Instant::now();

        for attempt in 0..MAX_RETRIES {
            let timeout = BASE_TIMEOUT * (1 << attempt);

            // Acquire rate limiter permits (weighted by retry count).
            // Delta/membership proposals bypass the limiter entirely —
            // they are latency-sensitive and must not be delayed by
            // backpressure from regular mutation proposals.
            let _permit = self.admit(proposal, attempt).await?;

            // Stamped per attempt: a retry is a new hand-over. One given up
            // on below lasts until the log answers for its entry.
            #[cfg(feature = "stage-timing")]
            let stamping = std::time::Instant::now();
            let (request, stamped, handed) = self.entry(proposal, attempt).await?;
            // Each attempt may put a copy of the entry in the log, and holds
            // its room until the log answers for that copy.
            let room = match admitted.take() {
                Some(room) => room,
                None => self
                    .check_admission(proposal, frame)
                    .map_err(|refused| retry_refused(&refused, attempt))?,
            };
            #[cfg(feature = "stage-timing")]
            coordinode_storage::stage_timing::record("raft.stamp", stamping);
            let leading = crate::authority::leading_term(&self.raft);
            let write = tokio::time::timeout(
                timeout,
                stamped.client_write(&self.raft, request, (handed, room)),
            );
            let result = match leading {
                // A definite answer wins a tie with the loss of authority.
                Some(term) => tokio::select! {
                    biased;
                    result = write => result,
                    lost = crate::authority::lost(&self.raft, term) => return Err(lost),
                },
                // Not leading: the write is refused at once and says where to.
                None => write.await,
            };

            match result {
                Ok(Ok(response)) => {
                    let elapsed = start.elapsed().as_secs_f64();
                    metrics::counter!("coordinode_raft_proposals_total", "status" => "ok")
                        .increment(1);
                    metrics::histogram!("coordinode_raft_proposal_duration_seconds")
                        .record(elapsed);
                    let committed_index = response.log_id.index;
                    #[cfg(feature = "stage-timing")]
                    coordinode_storage::stage_timing::trace::finish(committed_index, start);
                    tracing::debug!(
                        proposal_id = %proposal.id,
                        mutations = response.data.mutations_applied,
                        log_id = ?response.log_id,
                        committed_index,
                        "raft proposal committed"
                    );
                    // The entry carries this one proposal, at position 0.
                    if let Some(refusal) = response.data.refusal_of(0) {
                        return Err(ProposalError::AccessRefused(refusal));
                    }
                    if let Some(skip) = response.data.skip_of(0) {
                        return Err(skip_error(skip));
                    }
                    // The committed log index is this write's faithful causal
                    // `operationTime` — surfaced so the gRPC layer returns it
                    // instead of sampling the node's current applied index.
                    return Ok(ProposalOutcome::replicated(committed_index));
                }
                Ok(Err(refused)) => {
                    let elapsed = start.elapsed().as_secs_f64();
                    metrics::histogram!("coordinode_raft_proposal_duration_seconds")
                        .record(elapsed);
                    let status = match &refused {
                        // For a retry it says only that the retry wrote
                        // nothing: the earlier attempt is in the log, where
                        // it may commit.
                        ProposalError::NotLeader { .. } if attempt > 0 => {
                            return Err(ProposalError::Timeout { retries: attempt });
                        }
                        ProposalError::NotLeader { .. } => "not_leader",
                        ProposalError::LeadershipLost { .. } => "leadership_lost",
                        _ => "error",
                    };
                    metrics::counter!("coordinode_raft_proposals_total", "status" => status)
                        .increment(1);
                    return Err(refused);
                }
                Err(_elapsed) => {
                    // Timeout — retry with exponential backoff
                    #[cfg(test)]
                    ATTEMPT_TIMED_OUT.notify_one();
                    metrics::counter!("coordinode_raft_proposal_retries_total").increment(1);
                    tracing::warn!(
                        proposal_id = %proposal.id,
                        attempt = attempt + 1,
                        timeout_ms = timeout.as_millis() as u64,
                        "raft proposal timed out, retrying"
                    );
                    continue;
                }
            }
        }

        let elapsed = start.elapsed().as_secs_f64();
        metrics::counter!("coordinode_raft_proposals_total", "status" => "timeout").increment(1);
        metrics::histogram!("coordinode_raft_proposal_duration_seconds").record(elapsed);
        Err(ProposalError::Timeout {
            retries: MAX_RETRIES,
        })
    }
}

/// Told each time an attempt of [`RaftProposalPipeline::propose_async`] times
/// out after handing its entry over, so a test sees the unknown outcome
/// happen rather than infer it from time passing.
#[cfg(test)]
pub(crate) static ATTEMPT_TIMED_OUT: tokio::sync::Notify = tokio::sync::Notify::const_new();

/// The answer to a proposer whose attempt `attempt`, past the first, was
/// refused before it reached the log: the refusal speaks for that attempt
/// alone, an earlier one is in the log, where it may commit.
pub(crate) fn retry_refused(refused: &ProposalError, attempt: u32) -> ProposalError {
    tracing::warn!(attempt, %refused, "a retried proposal was refused");
    ProposalError::Timeout { retries: attempt }
}

/// The answer to a proposer whose unit the log left out: definite, nothing
/// of it applied.
pub(crate) fn skip_error(skip: coordinode_core::txn::proposal::UnitSkip) -> ProposalError {
    use coordinode_core::txn::proposal::UnitSkip;
    match skip {
        UnitSkip::NamespaceDropped(namespace) => ProposalError::NamespaceDropped(namespace),
        UnitSkip::CatalogBehind => ProposalError::CatalogBehind,
    }
}

impl ProposalPipeline for RaftProposalPipeline {
    fn propose_and_wait(&self, proposal: &RaftProposal) -> Result<ProposalOutcome, ProposalError> {
        self.block_on_runtime(self.propose_async(proposal))
    }

    fn propose_with_timeout(
        &self,
        proposal: &RaftProposal,
        timeout: Duration,
    ) -> Result<ProposalOutcome, ProposalError> {
        // True async timeout: if wtimeout fires before Raft commits,
        // the client gets an error immediately. The proposal is NOT
        // cancelled — openraft may still commit the entry after timeout.
        // Per MongoDB spec: data is NOT rolled back on wtimeout.
        self.block_on_runtime(async {
            match tokio::time::timeout(timeout, self.propose_async(proposal)).await {
                Ok(result) => result,
                Err(_elapsed) => {
                    metrics::counter!("coordinode_raft_write_concern_timeouts_total").increment(1);
                    Err(ProposalError::WriteConcernTimeout {
                        timeout_ms: timeout.as_millis() as u32,
                    })
                }
            }
        })
    }

    fn propose_with_concern(
        &self,
        proposal: &RaftProposal,
        concern: &WriteConcern,
    ) -> Result<ProposalOutcome, ProposalError> {
        #[cfg(feature = "stage-timing")]
        let called = std::time::Instant::now();
        let outcome = self.propose_with_concern_inner(proposal, concern);
        #[cfg(feature = "stage-timing")]
        coordinode_storage::stage_timing::record("raft.call", called);
        outcome
    }
}

impl RaftProposalPipeline {
    /// [`ProposalPipeline::propose_with_concern`] itself.
    fn propose_with_concern_inner(
        &self,
        proposal: &RaftProposal,
        concern: &WriteConcern,
    ) -> Result<ProposalOutcome, ProposalError> {
        let timeout =
            (concern.timeout_ms > 0).then(|| Duration::from_millis(u64::from(concern.timeout_ms)));
        // A volatile `j` answers at the leader's write; the commit still
        // waits for the durable log, as every commit does.
        let reach = if concern.journal.is_volatile() {
            LogReach::Written
        } else {
            LogReach::Durable
        };
        let n = match concern.w {
            WriteAck::Majority => {
                return match timeout {
                    Some(t) => self.propose_with_timeout(proposal, t),
                    None => self.propose_and_wait(proposal),
                };
            }
            WriteAck::Acks(n) => n,
        };
        if n == 0 {
            return self.block_on_runtime(self.propose_unacked(proposal));
        }
        let Some(notifier) = self.append_notifier.as_ref() else {
            // No way to see the leader's own append: wait for the majority,
            // which holds everything w:N asks for and more.
            return match timeout {
                Some(t) => self.propose_with_timeout(proposal, t),
                None => self.propose_and_wait(proposal),
            };
        };
        self.block_on_runtime(async {
            match timeout {
                Some(t) => {
                    let acks = self.propose_acks(proposal, n, reach, notifier);
                    match tokio::time::timeout(t, acks).await {
                        Ok(result) => result,
                        Err(_elapsed) => {
                            metrics::counter!("coordinode_raft_write_concern_timeouts_total")
                                .increment(1);
                            Err(ProposalError::WriteConcernTimeout {
                                timeout_ms: t.as_millis() as u32,
                            })
                        }
                    }
                }
                None => self.propose_acks(proposal, n, reach, notifier).await,
            }
        })
    }
}

/// The answer to a `w:n` proposal whose entry sits at `index`, once the
/// leader holds it as far as `reach` and `followers` followers hold it
/// durably; `None` while fewer than `n` members hold it. The leader's copy
/// counts toward `n` as far as `reach`, and toward the committing majority
/// only once durable: an answer carries the committed index only when a
/// majority holds the entry durably.
fn acks_outcome(
    index: u64,
    followers: u32,
    n: u32,
    majority: u32,
    reach: LogReach,
) -> Option<ProposalOutcome> {
    // Members of a group number far below u32::MAX.
    if 1 + followers < n {
        return None;
    }
    let durable = u32::from(reach == LogReach::Durable) + followers;
    Some(if durable >= majority {
        ProposalOutcome::replicated(index)
    } else {
        ProposalOutcome::local()
    })
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
