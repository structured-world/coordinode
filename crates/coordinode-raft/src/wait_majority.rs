//! Batched proposal submission for concurrent `w:majority` writers.
//!
//! When multiple writers submit proposals concurrently, each individual
//! `client_write()` call creates a separate Raft log entry and round-trip.
//! `WaitForMajorityService` coalesces proposals from multiple writers into
//! batched Raft entries, reducing N round-trips to ~1.
//!
//! ## Design
//!
//! A system that separates the local write from the replication wait can
//! share one wait among many writers. openraft bundles propose + commit +
//! apply in `client_write()`, so the sharing happens one level earlier: the
//! writers' proposals are coalesced into one entry.
//!
//! ```text
//! Writer 1 ──┐                       ┌── oneshot::send(Ok)
//! Writer 2 ──┼── mpsc ──→ drain ──→  │── oneshot::send(Ok)
//! Writer 3 ──┘            task       └── oneshot::send(Ok)
//!                          │
//!                   Request::batch([p1, p2, p3])
//!                          │
//!                   raft.client_write(batch)
//!                          │
//!                   single Raft round-trip
//! ```
//!
//! ## Batch window
//!
//! The drain task collects proposals using a two-phase strategy:
//! 1. **Wait** for the first proposal (blocks until work arrives)
//! 2. **Linger** for up to `linger` duration, collecting additional proposals
//!
//! This balances latency (single writer pays at most `linger` delay) with
//! throughput (concurrent writers are coalesced into fewer entries).

use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::proposal::{ProposalError, RaftProposal};
use coordinode_storage::engine::pending::Unlogged;
use tokio::sync::{mpsc, oneshot};

use crate::proposal::RateLimiter;
use crate::storage::{CoordinodeStateMachine, Request, TypeConfig};

/// Type alias for the openraft Raft instance with our config + state machine.
type RaftInstance = openraft::Raft<TypeConfig, CoordinodeStateMachine>;

/// Configuration for proposal batch coalescing.
#[derive(Debug, Clone)]
pub struct BatchConfig {
    /// Maximum proposals per batch entry.
    ///
    /// Larger batches reduce Raft round-trips but increase per-entry size.
    /// Default: 64 (matches typical concurrent writer count).
    pub max_batch_size: usize,

    /// Maximum time to wait for additional proposals after the first arrives.
    ///
    /// Lower values reduce latency for single writers; higher values improve
    /// throughput under concurrency. Default: 1ms.
    pub linger: Duration,

    /// Channel capacity for incoming proposals.
    ///
    /// When full, `submit()` awaits backpressure. Default: 1024.
    pub channel_capacity: usize,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 64,
            linger: Duration::from_millis(1),
            channel_capacity: 1024,
        }
    }
}

/// A proposal waiting to be batched and submitted.
struct BatchEntry {
    proposal: RaftProposal,
    response_tx: oneshot::Sender<Result<(), ProposalError>>,
    /// The most bytes its frame takes.
    frame: usize,
    /// The room its write was admitted for on this member, until the attempt
    /// that hands it to the log takes it.
    room: Option<coordinode_storage::engine::footprint::Admitted>,
    /// The hand-over of its proposal, taken while its submitter still held
    /// the commit: a queued entry goes to the log whether or not the
    /// submitter waits for it. `None` without a store to hold it in.
    handed: Option<Unlogged>,
}

/// The hand-overs of a batch's proposals, shared by its attempts: one given
/// up on keeps them until the log answers for its entry.
type HandedOver = Arc<Vec<Unlogged>>;

/// Take the hand-overs out of `batch`.
fn take_handed(batch: &mut [BatchEntry]) -> HandedOver {
    Arc::new(batch.iter_mut().filter_map(|e| e.handed.take()).collect())
}

/// The room each write of `batch` holds for attempt `attempt` at it: what it
/// was admitted for, and for an attempt after the one that took that, as much
/// again, since each may put a copy of the entry in the log.
fn take_rooms(
    batch: &mut [BatchEntry],
    closure: Option<&coordinode_storage::engine::core::StorageEngine>,
) -> Result<Vec<coordinode_storage::engine::footprint::Admitted>, ProposalError> {
    batch
        .iter_mut()
        .map(|entry| match (entry.room.take(), closure) {
            (Some(room), _) => Ok(room),
            (None, Some(engine)) => admit(engine, &entry.proposal, entry.frame),
            (None, None) => Ok(coordinode_storage::engine::footprint::Admitted::default()),
        })
        .collect()
}

/// Admit `proposal`, whose frame takes at most `frame` bytes, against the
/// hard limits of `engine`'s store.
fn admit(
    engine: &coordinode_storage::engine::core::StorageEngine,
    proposal: &RaftProposal,
    frame: usize,
) -> Result<coordinode_storage::engine::footprint::Admitted, ProposalError> {
    use coordinode_storage::engine::footprint::Admit;
    let class = if proposal.bypass_rate_limiter {
        Admit::Recovery
    } else {
        Admit::Client
    };
    engine
        .admit_proposal(proposal, crate::log_room::record_bytes(frame), class)
        .map_err(crate::proposal::storage_to_proposal_err)
}

/// Batched proposal service for concurrent `w:majority` writers.
///
/// Coalesces multiple proposals into single Raft log entries, reducing
/// N Raft round-trips to ~1 under high concurrency. Transparent to
/// callers: each writer gets an individual `Result` via oneshot channel.
///
/// ## Lifecycle
///
/// Created via [`WaitForMajorityService::spawn`]. The background drain
/// task runs until the service is dropped (channel closes) or
/// [`shutdown`](WaitForMajorityService::shutdown) is called.
pub struct WaitForMajorityService {
    tx: mpsc::Sender<BatchEntry>,
    handle: tokio::task::JoinHandle<()>,
    /// Refuses proposals while the disk is below its free-space reserve.
    space: Option<Arc<coordinode_storage::engine::space::SpaceGuard>>,
    /// The store whose hard limits admit each proposal before it is queued.
    admission: Option<crate::engine_hold::EngineHold>,
}

impl std::fmt::Debug for WaitForMajorityService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WaitForMajorityService")
            .field("active", &!self.tx.is_closed())
            .finish()
    }
}

impl WaitForMajorityService {
    /// Spawn the batching service with a background drain task.
    ///
    /// The drain task runs on the tokio runtime, collecting proposals
    /// from the channel and submitting batched Raft entries.
    pub fn spawn(raft: Arc<RaftInstance>, rate_limiter: RateLimiter, config: BatchConfig) -> Self {
        Self::spawn_stamping(raft, rate_limiter, config, None)
    }

    /// [`Self::spawn`], stamping every batched entry with the closed bound
    /// of `closure`'s commits when given (see [`crate::closure`]) and
    /// admitting each proposal against the hard limits of its store.
    pub fn spawn_stamping(
        raft: Arc<RaftInstance>,
        rate_limiter: RateLimiter,
        config: BatchConfig,
        closure: Option<Arc<coordinode_storage::engine::core::StorageEngine>>,
    ) -> Self {
        let (tx, rx) = mpsc::channel(config.channel_capacity);
        let closure =
            closure.map(|engine| crate::engine_hold::EngineHold::new(engine, "batch pipeline"));
        let admission = closure
            .as_ref()
            .map(|engine| engine.share("batch pipeline admission"));

        let handle = tokio::spawn(drain_loop(raft, rate_limiter, rx, config, closure));

        Self {
            tx,
            handle,
            space: None,
            admission,
        }
    }

    /// Refuse proposals while `guard` reports the disk below its reserve,
    /// before they reach the log.
    pub fn with_space_guard(
        mut self,
        guard: Arc<coordinode_storage::engine::space::SpaceGuard>,
    ) -> Self {
        self.space = Some(guard);
        self
    }

    /// Spawn with default configuration.
    pub fn spawn_default(raft: Arc<RaftInstance>, rate_limiter: RateLimiter) -> Self {
        Self::spawn(raft, rate_limiter, BatchConfig::default())
    }

    /// Submit a proposal for batched replication.
    ///
    /// Returns after the proposal is committed and applied by the Raft
    /// state machine (as part of a batched entry). The proposal may be
    /// coalesced with other concurrent submissions.
    ///
    /// ## Errors
    ///
    /// - [`ProposalError::ShuttingDown`] if the service is shutting down
    /// - [`ProposalError::NotLeader`] if this node lost leadership
    /// - [`ProposalError::Raft`] on consensus failure
    /// - [`ProposalError::Storage`] on state machine apply failure
    pub async fn submit(&self, proposal: RaftProposal) -> Result<(), ProposalError> {
        // Refused here, alone: in a batch it would fail the log write of
        // every proposal it shares an entry with.
        let frame = coordinode_core::txn::frame::check_proposal(&proposal)?;
        if let Some(space) = &self.space {
            space
                .admit()
                .map_err(crate::proposal::storage_to_proposal_err)?;
        }
        // Admitted alone too: the hard limit refuses this write, not the
        // batch it would share an entry with.
        let room = self
            .admission
            .as_ref()
            .map(|engine| admit(engine, &proposal, frame))
            .transpose()?;
        // Owned by the entry from here: dropped with it if it never gets into
        // the queue.
        let handed = self.admission.as_ref().map(|engine| {
            engine
                .pending_commits()
                .hand_over(proposal.id, proposal.commit_ts.as_raw())
        });
        let (response_tx, response_rx) = oneshot::channel();

        self.tx
            .send(BatchEntry {
                proposal,
                response_tx,
                frame,
                room,
                handed,
            })
            .await
            .map_err(|_| ProposalError::ShuttingDown)?;

        response_rx.await.map_err(|_| ProposalError::ShuttingDown)?
    }

    /// Gracefully shut down the service.
    ///
    /// Closes the channel (no new submissions accepted), waits for the
    /// drain task to finish processing any in-flight batch.
    pub async fn shutdown(self) {
        // Drop sender to signal drain loop to exit
        drop(self.tx);
        // Wait for drain task to complete
        let _ = self.handle.await;
    }

    /// Check if the service is still accepting proposals.
    pub fn is_active(&self) -> bool {
        !self.tx.is_closed()
    }
}

/// Background drain loop: collect proposals, batch, submit to Raft.
///
/// Runs until the channel is closed (all senders dropped) or the
/// Raft instance is shut down.
async fn drain_loop(
    raft: Arc<RaftInstance>,
    rate_limiter: RateLimiter,
    mut rx: mpsc::Receiver<BatchEntry>,
    config: BatchConfig,
    closure: Option<crate::engine_hold::EngineHold>,
) {
    loop {
        // Step 1: Wait for the first proposal (blocks until work arrives).
        let first = match rx.recv().await {
            Some(entry) => entry,
            None => {
                // Channel closed — all senders dropped, exit cleanly
                tracing::debug!("wait_majority drain loop: channel closed, exiting");
                return;
            }
        };

        // Step 2: Collect additional proposals within the linger window.
        // Non-blocking drain first, then linger for stragglers.
        let mut batch = Vec::with_capacity(config.max_batch_size);
        batch.push(first);

        // Drain any already-queued proposals (non-blocking)
        while batch.len() < config.max_batch_size {
            match rx.try_recv() {
                Ok(entry) => batch.push(entry),
                Err(_) => break,
            }
        }

        // If batch isn't full yet, wait briefly for more proposals
        if batch.len() < config.max_batch_size {
            let deadline = tokio::time::Instant::now() + config.linger;
            while batch.len() < config.max_batch_size {
                match tokio::time::timeout_at(deadline, rx.recv()).await {
                    Ok(Some(entry)) => batch.push(entry),
                    _ => break, // timeout or channel closed
                }
            }
        }

        // Step 3: Split bypass and normal proposals.
        //
        // bypass_rate_limiter proposals (delta/membership) are latency-sensitive
        // and must not be delayed by rate limiter backpressure. They get their
        // own batch submitted without acquiring a rate limiter permit.
        let (bypass, mut normal): (Vec<_>, Vec<_>) = batch
            .into_iter()
            .partition(|e| e.proposal.bypass_rate_limiter);

        // Submit bypass batch (if any) — no rate limiter.
        if !bypass.is_empty() {
            submit_batch(&raft, closure.as_deref(), bypass, "bypass").await;
        }

        // Submit normal batch (if any) — with rate limiter.
        if !normal.is_empty() {
            let _permit = match rate_limiter.acquire(0).await {
                Ok(permit) => permit,
                Err(e) => {
                    // Rate limiter shut down — notify all waiters
                    let handed = take_handed(&mut normal);
                    refuse_all(normal, handed, &e);
                    return;
                }
            };
            submit_batch(&raft, closure.as_deref(), normal, "normal").await;
        }
    }
}

/// Base timeout for batch Raft submission (first attempt).
/// Doubles on each retry: 4s → 8s → 16s.
/// Matches `RaftProposalPipeline::propose_async` constants.
const BATCH_BASE_TIMEOUT: Duration = Duration::from_secs(4);

/// Maximum retry attempts before returning error to all callers.
const BATCH_MAX_RETRIES: u32 = 3;

/// Submit a batch of proposals as a single Raft entry with retry.
///
/// Retries on timeout with exponential backoff (4s, 8s, 16s).
/// ForwardToLeader and fatal Raft errors are NOT retried — callers
/// get the error immediately.
///
/// Matches the retry strategy of `RaftProposalPipeline::propose_async`
/// but applied at the batch level: one retry loop for N proposals.
async fn submit_batch(
    raft: &RaftInstance,
    closure: Option<&coordinode_storage::engine::core::StorageEngine>,
    mut batch: Vec<BatchEntry>,
    kind: &str,
) {
    let batch_size = batch.len();
    let handed = take_handed(&mut batch);

    metrics::counter!("coordinode_raft_batch_proposals_total", "kind" => kind.to_owned())
        .increment(batch_size as u64);
    metrics::histogram!("coordinode_raft_batch_size", "kind" => kind.to_owned())
        .record(batch_size as f64);

    let start = std::time::Instant::now();

    for attempt in 0..BATCH_MAX_RETRIES {
        let timeout = BATCH_BASE_TIMEOUT * (1 << attempt);
        let proposals: Vec<RaftProposal> = batch.iter().map(|e| e.proposal.clone()).collect();
        let mut request = Request::batch(proposals);
        // The hand-overs hold every timestamp of the batch, its submitters
        // gone or not; sealed into its proposals, they do not hold its own
        // bound.
        let stamped = match closure {
            Some(engine) => match crate::closure::stamp(raft, engine, &mut request).await {
                Ok(stamped) => stamped,
                Err(e) => {
                    refuse_all(batch, handed, &stamp_refusal(e, attempt));
                    return;
                }
            },
            None => crate::closure::StampedUnder::UNSTAMPED,
        };
        let rooms = match take_rooms(&mut batch, closure) {
            Ok(rooms) => rooms,
            // Only a retry asks for room here.
            Err(refused) => {
                let refused = crate::proposal::retry_refused(&refused, attempt);
                refuse_all(batch, handed, &refused);
                return;
            }
        };

        let leading = crate::authority::leading_term(raft);
        let write = tokio::time::timeout(
            timeout,
            stamped.client_write(raft, request, (Arc::clone(&handed), rooms)),
        );
        let result = match leading {
            // A definite answer wins a tie with the loss of authority.
            Some(term) => tokio::select! {
                biased;
                result = write => result,
                lost = crate::authority::lost(raft, term) => {
                    refuse_all(batch, handed, &lost);
                    return;
                }
            },
            // Not leading: the batch is refused at once and says where to.
            None => write.await,
        };

        match result {
            Ok(Ok(response)) => {
                // Success — notify all callers
                let elapsed = start.elapsed().as_secs_f64();
                tracing::debug!(
                    batch_size,
                    kind,
                    attempt,
                    mutations = response.data.mutations_applied,
                    log_id = ?response.log_id,
                    elapsed_s = elapsed,
                    "batched proposal committed"
                );
                metrics::counter!(
                    "coordinode_raft_batch_entries_total",
                    "status" => "ok",
                    "kind" => kind.to_owned()
                )
                .increment(1);
                metrics::histogram!("coordinode_raft_batch_duration_seconds").record(elapsed);
                answer_committed(batch, handed, &response.data);
                return;
            }
            Ok(Err(refused)) => {
                // A refusal of a retry says nothing was written by it; the
                // earlier attempt is in the log, where it may commit, so its
                // outcome is unknown.
                let proposal_err = match refused {
                    ProposalError::NotLeader { .. } if attempt > 0 => {
                        ProposalError::Timeout { retries: attempt }
                    }
                    e => e,
                };
                // Neither a misdirected batch nor a fatal Raft error is
                // retried.
                let (status, message) = match &proposal_err {
                    ProposalError::NotLeader { .. } => {
                        ("not_leader", "batched proposal: not leader")
                    }
                    ProposalError::LeadershipLost { .. } => {
                        ("leadership_lost", "batched proposal: outcome unknown")
                    }
                    _ => ("error", "batched proposal: fatal raft error"),
                };
                tracing::warn!(batch_size, kind, error = %proposal_err, "{message}");
                metrics::counter!(
                    "coordinode_raft_batch_entries_total",
                    "status" => status,
                    "kind" => kind.to_owned()
                )
                .increment(1);
                refuse_all(batch, handed, &proposal_err);
                return;
            }
            Err(_elapsed) => {
                // Timeout — retry with exponential backoff
                metrics::counter!("coordinode_raft_batch_retries_total").increment(1);
                tracing::warn!(
                    batch_size,
                    kind,
                    attempt = attempt + 1,
                    timeout_ms = timeout.as_millis() as u64,
                    "batched proposal timed out, retrying"
                );
                continue;
            }
        }
    }

    // All retries exhausted
    let elapsed = start.elapsed().as_secs_f64();
    tracing::error!(
        batch_size,
        kind,
        retries = BATCH_MAX_RETRIES,
        elapsed_s = elapsed,
        "batched proposal: all retries exhausted"
    );
    metrics::counter!(
        "coordinode_raft_batch_entries_total",
        "status" => "timeout",
        "kind" => kind.to_owned()
    )
    .increment(1);
    metrics::histogram!("coordinode_raft_batch_duration_seconds").record(elapsed);
    refuse_all(
        batch,
        handed,
        &ProposalError::Timeout {
            retries: BATCH_MAX_RETRIES,
        },
    );
}

/// Answer every proposal of `batch` with `error`. This batch's share in
/// `handed` ends first, so a submitter refused for good can run again at once
/// without meeting its own attempt; one the log may still apply is held by
/// the attempt given up on.
fn refuse_all(batch: Vec<BatchEntry>, handed: HandedOver, error: &ProposalError) {
    drop(handed);
    for entry in batch {
        let _ = entry.response_tx.send(Err(error.clone()));
    }
}

/// A refusal to stamp attempt `attempt` of a batch, as its proposals are
/// answered: an earlier attempt is in the log, where it may commit or has,
/// so these refusals mean nothing was written only for a first one.
fn stamp_refusal(e: ProposalError, attempt: u32) -> ProposalError {
    match e {
        ProposalError::BelowClosedBound { .. }
        | ProposalError::LeaderNotReady { .. }
        | ProposalError::LeadershipChanged { .. }
        | ProposalError::NotLeader { .. }
            if attempt > 0 =>
        {
            ProposalError::Timeout { retries: attempt }
        }
        e => e,
    }
}

/// Answer each proposal of a committed batch: its refusal or its skip, if
/// the entry recorded one, else success. A proposal's position in the entry
/// is its place in the batch: the entry carries them in this order. The
/// batch's share in `handed` ends first, as in [`refuse_all`].
fn answer_committed(batch: Vec<BatchEntry>, handed: HandedOver, data: &crate::storage::Response) {
    drop(handed);
    for (sub, entry) in batch.into_iter().enumerate() {
        let sub = u32::try_from(sub).ok();
        let answer = match (
            sub.and_then(|sub| data.refusal_of(sub)),
            sub.and_then(|sub| data.skip_of(sub)),
        ) {
            (Some(refusal), _) => Err(ProposalError::AccessRefused(refusal)),
            (None, Some(skip)) => Err(crate::proposal::skip_error(skip)),
            (None, None) => Ok(()),
        };
        let _ = entry.response_tx.send(answer);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
