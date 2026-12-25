//! Read fence: consistency controls for follower reads.
//!
//! Implements the read-side consistency model: controls which node may serve
//! a read and what data the node must have applied before returning results.
//!
//! ## Read Preference
//!
//! Determines routing — which node is allowed to serve this read:
//! - `Primary`: leader only (default, always consistent)
//! - `PrimaryPreferred`: leader if available, else any follower
//! - `Secondary`: followers only (never leader)
//! - `SecondaryPreferred`: followers if available, else leader
//! - `Nearest`: lowest-latency node (CE: local node; EE: Vivaldi-based)
//!
//! ## Read Concern
//!
//! Determines the consistency guarantee of returned data:
//! - `Local`: whatever the node has applied (always safe in Raft — followers
//!   only apply committed entries)
//! - `Majority`: same as Local in CE Raft (all applied data is majority-committed);
//!   a causal bound on top of it is established by [`ReadFence::await_causal`]
//! - `Linearizable`: leader-only lease read — guarantees reading after all prior
//!   commits. Adds ~1 heartbeat RTT
//! - `Snapshot`: MVCC snapshot at current applied index (CE = same as Majority)
//!
//! ## Staleness Exclusion (CE)
//!
//! A follower is excluded from serving reads if it is more than
//! `CE_STALENESS_THRESHOLD_ENTRIES` log entries behind its last applied state.
//! EE adds configurable timing-based `max_staleness`.

use std::sync::Arc;
use std::time::Duration;

use crate::storage::{CoordinodeStateMachine, TypeConfig};

type RaftInstance = openraft::Raft<TypeConfig, CoordinodeStateMachine>;

/// Maximum lag in log entries before a CE follower is considered stale.
///
/// Corresponds to ~10s of write traffic at 1,000 writes/second. Followers
/// exceeding this threshold return `ReadFenceError::StaleReplica`.
/// EE replaces this with configurable `max_staleness_seconds` per connection.
pub const CE_STALENESS_THRESHOLD_ENTRIES: u64 = 10_000;

/// Default timeout for blocking fence operations (majority wait, linearizable).
pub const READ_FENCE_TIMEOUT: Duration = Duration::from_secs(10);

/// The reads of stored commit ceilings a member runs at once. A read is of
/// one small record; more than a few at once means the disk is not
/// answering, and more of them would only pile up behind it.
pub const STORED_CEILING_READS: usize = 4;

/// Where a member's read fences read the commit ceilings the store keeps on
/// disk: on a blocking thread, a few at a time. A read whose fence stopped
/// waiting (its deadline, its cancellation) still runs to its end, holding
/// its place and the engine as work the member's shutdown waits out, so a
/// disk that stops answering leaves at most [`STORED_CEILING_READS`] reads
/// behind however often fences give up.
#[derive(Clone)]
pub(crate) struct StoredCeilingReads {
    places: Arc<tokio::sync::Semaphore>,
    work: crate::storage::EngineWork,
}

impl StoredCeilingReads {
    pub(crate) fn new(work: crate::storage::EngineWork) -> Self {
        Self {
            places: Arc::new(tokio::sync::Semaphore::new(STORED_CEILING_READS)),
            work,
        }
    }

    /// Read `stored` from `engine`, waiting for a place first.
    async fn read(
        &self,
        engine: crate::engine_hold::EngineHold,
        stored: coordinode_storage::engine::core::StoredCeiling,
    ) -> Result<u64, String> {
        let place = Arc::clone(&self.places)
            .acquire_owned()
            .await
            .map_err(|e| e.to_string())?;
        let work = self.work.start();
        tokio::task::spawn_blocking(move || {
            let ceiling = engine.read_stored_ceiling(stored);
            drop((engine, work, place));
            ceiling
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
    }
}

/// Which node may serve this read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReadPreference {
    /// Route to the Raft leader only. Consistent reads. Default.
    #[default]
    Primary,
    /// Route to leader if alive, else any follower.
    PrimaryPreferred,
    /// Route to followers only (offloads leader from read traffic).
    Secondary,
    /// Route to followers if available, else leader (standard scale-out mode).
    SecondaryPreferred,
    /// Lowest latency node (CE: always local node; EE: Vivaldi coordinate-based).
    Nearest,
}

impl ReadPreference {
    /// Convert from the proto enum value.
    ///
    /// `UNSPECIFIED` (0) maps to `Primary` (default).
    pub fn from_proto(v: i32) -> Self {
        // Matches coordinode.v1.replication.ReadPreference enum values.
        match v {
            1 => Self::Primary,
            2 => Self::PrimaryPreferred,
            3 => Self::Secondary,
            4 => Self::SecondaryPreferred,
            5 => Self::Nearest,
            _ => Self::Primary, // UNSPECIFIED → Primary
        }
    }
}

/// What data this read is allowed to observe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReadConcern {
    /// Return whatever this node has applied. Fast, may lag leader.
    ///
    /// In Raft, followers only apply committed entries — "local" data is still
    /// majority-committed, but may not include the most recent writes.
    #[default]
    Local,
    /// Return data acknowledged by majority. In CE Raft, this is equivalent to
    /// `Local` (all applied data is already committed). A causal bound is the
    /// read's own setting, checked by [`ReadFence::await_causal`].
    Majority,
    /// Strongest guarantee: node must be leader and confirm lease before reading.
    /// Returns data after all prior commits. Adds ~1 heartbeat RTT.
    /// Only valid on the Raft leader; returns `LinearizableRequiresLeader` on followers.
    Linearizable,
    /// MVCC point-in-time snapshot at current applied index.
    /// CE: equivalent to `Majority` (snapshot taken at `applied_index`).
    Snapshot,
}

impl ReadConcern {
    /// Convert from the proto enum value.
    pub fn from_proto(v: i32) -> Self {
        match v {
            1 => Self::Local,
            2 => Self::Majority,
            3 => Self::Linearizable,
            4 => Self::Snapshot,
            _ => Self::Local, // UNSPECIFIED → Local
        }
    }
}

/// Errors from read fence application.
#[derive(Debug, thiserror::Error)]
pub enum ReadFenceError {
    /// Caller requested `Secondary` but this node is the Raft leader.
    ///
    /// Returned to the client, which retries on a follower.
    #[error(
        "readPreference=SECONDARY requires a follower node. \
         This node is the Raft leader. Use SECONDARY_PREFERRED for automatic fallback."
    )]
    NotFollower,

    /// Caller requested `Primary` but this node is not the Raft leader.
    ///
    /// The server forwards such a read to the leader once instead of
    /// returning this error.
    #[error(
        "readPreference=PRIMARY requires the Raft leader. \
         This node is a follower. Use PRIMARY_PREFERRED for automatic fallback."
    )]
    NotLeader,

    /// `readConcern=LINEARIZABLE` is only valid on the Raft leader.
    #[error(
        "readConcern=LINEARIZABLE is only valid on the Raft leader. \
         This node is a follower. Use MAJORITY for follower reads."
    )]
    LinearizableRequiresLeader,

    /// This follower is too far behind the leader's committed index.
    ///
    /// `lag` is the number of log entries between `last_applied` and `last_log_index`.
    /// Wait for the follower to catch up, or route to the leader.
    #[error(
        "This follower is {lag} log entries behind (CE threshold: {threshold}). \
         Wait for replication to catch up before issuing reads."
    )]
    StaleReplica { lag: u64, threshold: u64 },

    /// The majority wait-fence timed out before the applied index reached `target`.
    #[error(
        "Read fence timeout: applied index {current} did not reach target {target} \
         within the deadline"
    )]
    Timeout { target: u64, current: u64 },

    /// The leader could not confirm its lease for a linearizable read within
    /// the fence timeout.
    #[error("Read fence timeout: leadership not confirmed within {timeout_ms} ms")]
    LeaseTimeout { timeout_ms: u64 },

    /// Underlying Raft error (e.g., not initialized, fatal state).
    #[error("Raft error during read fence: {0}")]
    Raft(String),

    /// This member does not run its group's version: it serves reads only as
    /// of what it last applied, so a read that needs proof of currency (the
    /// leader, a majority or linearizable concern, a causal wait on a later
    /// position) is refused.
    #[error("this member is read-only and cannot prove its reads current: {0}")]
    ReadOnly(coordinode_core::version::Mismatch),

    /// The read's causal bound is not met here: not every commit at or below
    /// `after_ts` is applied yet, or the log has not reached the read's
    /// position. Refused at once unless the read asked to wait, and after
    /// its wait otherwise; never answered at an earlier point.
    #[error(
        "this member is not ready for the read's causal bound: {missing}. \
         Retry, read on another member, or allow the read to wait"
    )]
    NotReady {
        /// What is missing, for the message.
        missing: String,
        /// Whether the read waited for it.
        waited: bool,
    },

    /// The read's causal position counts entries of another history than
    /// this member's (another deployment or group): it cannot be compared
    /// with this member's log.
    #[error(
        "the read's causal position is in another history ({requested}) than this \
         member's ({serving}); positions of different histories are not comparable"
    )]
    ForeignHistory {
        /// The history the read's position names.
        requested: String,
        /// This member's history, or what is unknown about it.
        serving: String,
    },

    /// The read's wait ends past what the monotonic clock can represent: a
    /// refused argument, before any wait.
    #[error("a wait of {0:?} ends past what the clock can represent")]
    WaitUnrepresentable(Duration),
}

/// A history in text: its deployment and group.
fn history_text(history: &coordinode_core::txn::read_concern::HistoryId) -> String {
    format!("deployment {} {}", history.deployment, history.group)
}

/// Per-request read fence handle.
///
/// Created via [`RaftNode::read_fence()`](crate::cluster::RaftNode::read_fence). Apply before executing a query
/// to enforce read preference and concern guarantees.
///
/// ## Usage
///
/// ```ignore
/// let mut fence = raft_node.read_fence();
/// fence.apply(ReadPreference::SecondaryPreferred, ReadConcern::Local, timeout).await?;
/// // … execute query …
/// let applied = fence.applied_index();  // for response.applied_index
/// ```
pub struct ReadFence {
    /// Cloned receiver from the state machine's applied watermark.
    applied_rx: tokio::sync::watch::Receiver<u64>,
    /// Underlying openraft instance (for leader check + linearizable read).
    raft: Arc<RaftInstance>,
    /// Staleness threshold override. `None` → use `CE_STALENESS_THRESHOLD_ENTRIES`.
    ///
    /// EE sets this per-connection via `max_staleness_seconds` configuration.
    /// Tests use `with_staleness_threshold()` to inject a low value.
    staleness_threshold: Option<u64>,
    /// Inject a specific lag value instead of computing from openraft metrics.
    ///
    /// `None` → compute from live metrics (production path).
    /// `Some(n)` → return n from `staleness_entries()` (EE per-connection
    /// overrides and integration tests). Tests use this to trigger `StaleReplica`
    /// reliably without needing to write 10K+ log entries of real lag.
    staleness_lag_override: Option<u64>,
    /// This member's version view; a member that does not run its group's
    /// version serves only reads that need no proof of currency.
    version: Option<Arc<crate::cluster::version::VersionGate>>,
    /// The store, whose closed bound tells which commits are all applied.
    engine: Option<crate::engine_hold::EngineHold>,
    /// The commits in flight a causal bound waits for: those the read's view
    /// can see. The whole deployment's unless [`Self::in_scope`] narrows it.
    scope: coordinode_storage::engine::pending::ViewScope,
    /// Where a commit ceiling the store reads from disk is read.
    stored_ceilings: Option<StoredCeilingReads>,
    /// The history this member's log belongs to; `None` before its
    /// deployment is known.
    history: Option<coordinode_core::txn::read_concern::HistoryId>,
    /// The read point a linearizable read's authority barrier proved, set by
    /// [`Self::apply`]: the prefix its view must hold, whatever applies after.
    barrier: Option<u64>,
    /// Run when a causal wait for a timestamp has seen it not closed and is
    /// about to choose what to wait for: a test withdraws a commit there.
    #[cfg(feature = "test-faults")]
    before_causal_wait: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Run with its read point when a linearizable read is about to wait
    /// for the log to apply through it: a test releases a held apply there.
    #[cfg(feature = "test-faults")]
    before_apply_wait: Option<Arc<dyn Fn(u64) + Send + Sync>>,
}

/// What of a causal bound is not met here yet.
enum CausalShort {
    /// The commits at or below this timestamp are not all applied here.
    Closing(u64),
    /// The log is not applied through the position yet.
    Applying,
}

impl ReadFence {
    /// Create a new `ReadFence` from the node's applied watermark and raft instance.
    ///
    /// Called by [`RaftNode::read_fence()`].
    pub(crate) fn new(
        applied_rx: tokio::sync::watch::Receiver<u64>,
        raft: Arc<RaftInstance>,
    ) -> Self {
        Self {
            applied_rx,
            raft,
            staleness_threshold: None,
            staleness_lag_override: None,
            version: None,
            engine: None,
            scope: coordinode_storage::engine::pending::ViewScope::Deployment,
            stored_ceilings: None,
            history: None,
            barrier: None,
            #[cfg(feature = "test-faults")]
            before_causal_wait: None,
            #[cfg(feature = "test-faults")]
            before_apply_wait: None,
        }
    }

    /// Judge causal bounds for a view of `scope`: a commit in flight confined
    /// to another namespace changes nothing such a view reads, so it is
    /// neither waited for nor reported as what holds the bound back. The
    /// closed bound and the applied log stay the member's.
    #[must_use]
    pub fn in_scope(mut self, scope: coordinode_storage::engine::pending::ViewScope) -> Self {
        self.scope = scope;
        self
    }

    /// Run `hook` with the read point each time a linearizable read is about
    /// to wait for the log to apply through it.
    #[cfg(feature = "test-faults")]
    pub fn on_apply_wait(mut self, hook: Arc<dyn Fn(u64) + Send + Sync>) -> Self {
        self.before_apply_wait = Some(hook);
        self
    }

    /// Run `hook` each time a causal wait for a timestamp has seen it not
    /// closed and is about to choose what to wait for.
    #[cfg(feature = "test-faults")]
    pub fn on_causal_wait(mut self, hook: Arc<dyn Fn() + Send + Sync>) -> Self {
        self.before_causal_wait = Some(hook);
        self
    }

    /// Judge causal bounds against `engine`'s closed bound and this member's
    /// `history`, reading the commit ceilings it keeps on disk in
    /// `stored_ceilings`.
    pub(crate) fn with_causal_source(
        mut self,
        engine: crate::engine_hold::EngineHold,
        history: Option<coordinode_core::txn::read_concern::HistoryId>,
        stored_ceilings: StoredCeilingReads,
    ) -> Self {
        self.engine = Some(engine);
        self.history = history;
        self.stored_ceilings = Some(stored_ceilings);
        self
    }

    /// The last commit timestamp at or below which every commit is applied
    /// here; `None` while nothing is known complete. Taken as it stands, below
    /// the commits in flight: a causal wait waits for their withdrawal itself.
    pub fn complete_through(&self) -> Option<u64> {
        self.engine
            .as_ref()
            .and_then(|engine| engine.complete_cut_now_in(self.scope))
    }

    /// Whether this member's applied log has carried a closed bound its trees
    /// serve: until it has, no state here is proven complete, not even an
    /// empty one, and a read has no view to stand on.
    pub fn closed_bound_held(&self) -> bool {
        self.engine
            .as_ref()
            .is_none_or(|engine| !engine.is_unsettled_at(0, self.scope))
    }

    /// Wait, holding no thread, until [`Self::closed_bound_held`]; with no
    /// `until` only check it.
    ///
    /// # Errors
    ///
    /// [`ReadFenceError::NotReady`] while no bound is held: at once with no
    /// `until`, else once it passes or this member's state machine closes;
    /// [`ReadFenceError::ReadOnly`] on a member that receives nothing, which
    /// no wait brings a bound to.
    pub async fn await_closed_bound(
        &mut self,
        until: Option<std::time::Instant>,
    ) -> Result<(), ReadFenceError> {
        if self.closed_bound_held() {
            return Ok(());
        }
        let Some(engine) = self.engine.as_ref() else {
            return Ok(());
        };
        if let Some(m) = self.read_only() {
            metrics::counter!("coordinode_version_refused_reads_total").increment(1);
            return Err(ReadFenceError::ReadOnly(m));
        }
        if let Some(until) = until {
            let mut settled = engine.pending_commits().settled_above(0);
            let until = tokio::time::Instant::from_std(until);
            loop {
                tokio::select! {
                    biased;
                    () = &mut settled => return Ok(()),
                    applied = self.applied_rx.changed() => if applied.is_err() {
                        break;
                    },
                    () = tokio::time::sleep_until(until) => break,
                }
            }
            if self.closed_bound_held() {
                return Ok(());
            }
        }
        Err(ReadFenceError::NotReady {
            missing: "the log has carried no closed bound this member's trees serve".to_owned(),
            waited: until.is_some(),
        })
    }

    /// This member's history, `None` before its deployment is known.
    pub fn history(&self) -> Option<coordinode_core::txn::read_concern::HistoryId> {
        self.history
    }

    /// Hold reads to what `gate` says this member may serve.
    pub(crate) fn with_version_gate(
        mut self,
        gate: Arc<crate::cluster::version::VersionGate>,
    ) -> Self {
        self.version = Some(gate);
        self
    }

    /// Why this member is read-only, `None` while it runs its group's
    /// version.
    fn read_only(&self) -> Option<coordinode_core::version::Mismatch> {
        match self.version.as_ref()?.state() {
            crate::cluster::version::MemberState::Mismatched(m) => Some(m),
            crate::cluster::version::MemberState::Matched => None,
        }
    }

    /// The commit timestamp a read served here is as of, while this member
    /// is read-only; `None` while it runs its group's version and serves
    /// current reads.
    pub fn as_of(&self) -> Option<u64> {
        self.read_only().map(|m| m.as_of)
    }

    /// This member's locally observed role, for routing and response metadata.
    ///
    /// This is not proof of authority or freshness. Those checks belong to
    /// the requested read concern; asking them here would make even LOCAL
    /// reads wait for a committed entry that has not applied yet. A frozen
    /// member cannot serve as its group's leader.
    pub fn locally_leads(&self) -> bool {
        use openraft::async_runtime::watch::WatchReceiver as _;

        if self.read_only().is_some() {
            return false;
        }
        let receiver = self.raft.metrics();
        let metrics = receiver.borrow_watched();
        metrics.state.is_leader() && metrics.current_leader == Some(metrics.id)
    }

    /// Inject a specific lag value for `staleness_entries()`.
    ///
    /// Used by integration tests to trigger `StaleReplica` without needing
    /// to write 10K+ entries of real lag. Also available to EE for
    /// per-connection staleness budget enforcement.
    pub fn with_staleness_lag(mut self, lag: u64) -> Self {
        self.staleness_lag_override = Some(lag);
        self
    }

    /// Override the staleness threshold for this fence.
    ///
    /// Used by EE to apply per-connection `max_staleness_entries` limits.
    /// In tests, set to a low value to force `StaleReplica` without needing
    /// to write 10K log entries.
    pub fn with_staleness_threshold(mut self, threshold: u64) -> Self {
        self.staleness_threshold = Some(threshold);
        self
    }

    /// Apply read preference and concern checks before executing a query.
    ///
    /// Checks:
    /// 1. Whether this node's role satisfies the requested `ReadPreference`
    /// 2. Whether the node's applied index satisfies the requested `ReadConcern`
    /// 3. Whether the node exceeds the CE staleness threshold (for follower reads)
    ///
    /// Returns `Ok(())` when all checks pass and the read may proceed.
    ///
    /// A linearizable read proves authority (the leader's lease, or a quorum
    /// round) and then needs the log applied through the read point. Both are
    /// ready or not ready: they are waited for only when the read asked for a
    /// wait, until `apply_until`, the end of the read's wait fixed by its
    /// caller, one budget for the two; with none a read missing either is
    /// refused at once as [`ReadFenceError::NotReady`]. `timeout` is a bound
    /// on proving authority besides that wait, for a caller that wants one;
    /// `None` lets the proof take all of it.
    pub async fn apply(
        &mut self,
        preference: ReadPreference,
        concern: ReadConcern,
        timeout: impl Into<Option<Duration>>,
        apply_until: Option<std::time::Instant>,
    ) -> Result<(), ReadFenceError> {
        // Part of the trees may hold a snapshot and part what it replaces: no
        // state any read may see, whatever it asks for. A read past this
        // check binds a view below the install, never one of both.
        if self
            .engine
            .as_ref()
            .is_some_and(|engine| engine.deployment().install_unfinished())
        {
            return Err(ReadFenceError::NotReady {
                missing: "this member is installing a snapshot".to_owned(),
                waited: false,
            });
        }
        // A read-only member's consensus is a frozen view: what it believes
        // about leadership and lag says nothing current. It serves what it
        // holds, labelled as of (`as_of`), and refuses every read that needs
        // to be current.
        if let Some(m) = self.read_only() {
            let needs_currency = preference == ReadPreference::Primary
                || matches!(concern, ReadConcern::Majority | ReadConcern::Linearizable);
            if needs_currency {
                metrics::counter!("coordinode_version_refused_reads_total").increment(1);
                return Err(ReadFenceError::ReadOnly(m));
            }
            return Ok(());
        }
        let is_leader = self.locally_leads();

        // --- Step 1: read preference role check ---
        match preference {
            ReadPreference::Primary => {
                if !is_leader {
                    return Err(ReadFenceError::NotLeader);
                }
            }
            ReadPreference::Secondary => {
                if is_leader {
                    return Err(ReadFenceError::NotFollower);
                }
                // Check staleness before committing to serve from this follower.
                self.check_staleness()?;
            }
            ReadPreference::PrimaryPreferred => {
                // Prefer leader, fallback to follower — always OK.
                // If follower, check staleness.
                if !is_leader {
                    self.check_staleness()?;
                }
            }
            ReadPreference::SecondaryPreferred => {
                // Prefer follower, fallback to leader — always OK.
                // If follower, check staleness.
                if !is_leader {
                    self.check_staleness()?;
                }
            }
            ReadPreference::Nearest => {
                // CE: serve from this node regardless of role.
                // Check staleness if follower.
                if !is_leader {
                    self.check_staleness()?;
                }
            }
        }

        // --- Step 2: read concern fence ---
        match concern {
            ReadConcern::Local => {
                // No fence — serve current applied state immediately.
            }
            ReadConcern::Majority => {
                // In Raft, all applied entries on any node are already majority-committed.
                // No blocking fence: a causal bound is checked on its own.
                // CE: equivalent to Local.
            }
            ReadConcern::Snapshot => {
                // CE: MVCC snapshot at current applied index — equivalent to Majority.
                // No blocking fence needed.
            }
            ReadConcern::Linearizable => {
                // Must be leader; confirms leadership via heartbeat lease.
                if !is_leader {
                    return Err(ReadFenceError::LinearizableRequiresLeader);
                }
                let linearizer = self.prove_authority(timeout.into(), apply_until).await?;
                // What proving authority left of the wait, taken now: a zero
                // wait, or one already spent, only checks what is applied.
                let left = apply_until.map_or(Duration::ZERO, |until| {
                    until.saturating_duration_since(std::time::Instant::now())
                });
                #[cfg(feature = "test-faults")]
                if let Some(hook) = &self.before_apply_wait {
                    let point = linearizer.read_log_id_on(linearizer.node_id()).index();
                    if !left.is_zero() && linearizer.applied().map(|id| id.index) < Some(point) {
                        hook(point);
                    }
                }
                let ready = linearizer
                    .try_await_ready(&self.raft, Some(left))
                    .await
                    .map_err(|e| ReadFenceError::Raft(e.to_string()))?;
                if let Ok(state) = &ready {
                    self.barrier = Some(state.read_log_id().index());
                }
                if let Err(state) = ready {
                    return Err(ReadFenceError::NotReady {
                        missing: format!(
                            "the log is applied through {:?}, the read point is {}",
                            state.applied().map(|id| id.index),
                            state.read_log_id().index()
                        ),
                        waited: apply_until.is_some(),
                    });
                }
            }
        }

        Ok(())
    }

    /// Prove this leader's authority for a linearizable read: by the quorum
    /// acknowledgement its lease still covers, else by a heartbeat round sent
    /// at once, waited for until `until` and within `timeout` when one is
    /// given, the time the request waits for the consensus core included. A
    /// leader just elected has no acknowledgement yet, however healthy its
    /// group. A read that waits for nothing sends no round.
    async fn prove_authority(
        &self,
        timeout: Option<Duration>,
        until: Option<std::time::Instant>,
    ) -> Result<openraft::raft::linearizable_read::Linearizer<TypeConfig>, ReadFenceError> {
        let left = until.map_or(Duration::ZERO, |until| {
            until.saturating_duration_since(std::time::Instant::now())
        });
        // The caller's bound, when it ends the proof before the read's wait.
        let shorter = timeout.filter(|timeout| *timeout < left);
        let unproved = || match shorter {
            // The read's own wait ended, or it asked for none.
            None => ReadFenceError::NotReady {
                missing: "no quorum has confirmed this leader's authority".to_owned(),
                waited: !left.is_zero(),
            },
            Some(timeout) => ReadFenceError::LeaseTimeout {
                timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
            },
        };
        let wait = shorter.unwrap_or(left);
        // The time a request waits for the core to take it up is part of the
        // wait. A read that waits for nothing still has to hear from the
        // core, and is bounded only against one that does not answer.
        let answer_within = if wait.is_zero() {
            timeout.unwrap_or(READ_FENCE_TIMEOUT)
        } else {
            wait
        };
        let proof = async {
            match self.lease_proof().await? {
                None if !wait.is_zero() => self.next_lease_proof().await.map(Some),
                answered => Ok(answered),
            }
        };
        match tokio::time::timeout(answer_within, proof).await {
            Ok(Ok(Some(linearizer))) => Ok(linearizer),
            Ok(Err(refused)) => Err(refused),
            Ok(Ok(None)) | Err(_) => Err(unproved()),
        }
    }

    /// The consensus core's answer now: the read point, when a quorum
    /// acknowledgement within the lease proves this leader's authority;
    /// `None` when none does. The core keeps nothing of the request.
    async fn lease_proof(
        &self,
    ) -> Result<Option<openraft::raft::linearizable_read::Linearizer<TypeConfig>>, ReadFenceError>
    {
        use openraft::error::{LinearizableReadError, RaftError};

        match self
            .raft
            .get_read_linearizer(openraft::raft::ReadPolicy::LeaseRead)
            .await
        {
            Ok(linearizer) => Ok(Some(linearizer)),
            Err(RaftError::APIError(LinearizableReadError::QuorumNotEnough(_))) => Ok(None),
            // It does not lead, or is handing the lead over.
            Err(RaftError::APIError(LinearizableReadError::ForwardToLeader(_))) => {
                Err(ReadFenceError::LinearizableRequiresLeader)
            }
            Err(e) => Err(ReadFenceError::Raft(e.to_string())),
        }
    }

    /// Ask the group for a heartbeat round and wait, with no end of its own,
    /// until the core proves this leader's authority. The wait lives in this
    /// future alone: a request left waiting in the core would outlive a
    /// cancelled read, for as long as no quorum answers.
    async fn next_lease_proof(
        &self,
    ) -> Result<openraft::raft::linearizable_read::Linearizer<TypeConfig>, ReadFenceError> {
        use openraft::async_runtime::watch::WatchReceiver as _;

        // What the core's answer can turn on. The metrics are published for
        // much else (each such answer among it), so only a change here is a
        // reason to ask again; they never prove anything themselves.
        let grounds = |m: &openraft::RaftMetrics<TypeConfig>| {
            (
                m.current_term,
                m.state,
                m.current_leader,
                m.last_quorum_acked,
                *m.membership_config.log_id(),
            )
        };
        let mut metrics = self.raft.metrics();
        let mut round_asked = false;
        loop {
            // Read before asking: an acknowledgement that arrives after the
            // answer differs from it, and is not slept through.
            let seen = grounds(&metrics.borrow_watched());
            if let Some(linearizer) = self.lease_proof().await? {
                return Ok(linearizer);
            }
            if !round_asked {
                self.raft
                    .trigger()
                    .heartbeat()
                    .await
                    .map_err(|e| ReadFenceError::Raft(e.to_string()))?;
                round_asked = true;
            }
            while grounds(&metrics.borrow_watched()) == seen {
                metrics
                    .changed()
                    .await
                    .map_err(|e| ReadFenceError::Raft(e.to_string()))?;
            }
        }
    }

    /// Apply fence with the default CE authority timeout
    /// (`READ_FENCE_TIMEOUT`) and no wait for the log to apply.
    pub async fn apply_default(
        &mut self,
        preference: ReadPreference,
        concern: ReadConcern,
    ) -> Result<(), ReadFenceError> {
        self.apply(preference, concern, READ_FENCE_TIMEOUT, None)
            .await
    }

    /// Establish the read's causal bounds here: every commit at or below
    /// `after_ts` applied (the store's closed bound past it, which a later
    /// clock alone never gives), and the log applied through
    /// `after_position`, which must count entries of this member's history.
    ///
    /// A position is met once the log is applied through it, and is answered
    /// as the commit timestamp bound it amounts to, which the read's view must
    /// reach. Every view of a member stands under its closed bound, so with a
    /// `wait` the read also waits for that bound to cover the prefix; without
    /// one, or once the wait is over, the bound answered may still be open
    /// here, and the caller refuses the read or sends it on.
    ///
    /// A bound not met is refused at once as not ready, unless `wait` asks
    /// the read to wait for it: then it waits up to `wait` as entries apply,
    /// and is refused the same way if it is still not met. It is never
    /// answered at an earlier point.
    ///
    /// # Errors
    ///
    /// [`ReadFenceError::ForeignHistory`] for a position of another history,
    /// [`ReadFenceError::NotReady`] for a bound not met (after the wait),
    /// [`ReadFenceError::ReadOnly`] on a member that receives nothing.
    pub async fn await_causal(
        &mut self,
        after_ts: Option<u64>,
        after_position: Option<coordinode_core::txn::read_concern::HistoryPosition>,
        wait: Option<Duration>,
    ) -> Result<Option<u64>, ReadFenceError> {
        if let Some(position) = after_position
            && self.history != Some(position.history)
        {
            return Err(ReadFenceError::ForeignHistory {
                requested: history_text(&position.history),
                serving: self
                    .history
                    .as_ref()
                    .map_or_else(|| "not yet known".to_owned(), history_text),
            });
        }
        let deadline = wait
            .map(|wait| {
                tokio::time::Instant::now()
                    .checked_add(wait)
                    .ok_or(ReadFenceError::WaitUnrepresentable(wait))
            })
            .transpose()?;
        loop {
            #[cfg(feature = "stage-timing")]
            let looking = std::time::Instant::now();
            let gap = self.causal_gap(after_ts, after_position).await?;
            #[cfg(feature = "stage-timing")]
            coordinode_storage::stage_timing::record("causal.gap", looking);
            let missing = match gap {
                Ok(bound) => {
                    // The position is applied and its prefix not closed yet:
                    // no view of this member holds the prefix before it is,
                    // so a read allowed to wait waits for that too. Running
                    // out of the wait refuses nothing here: the bound goes
                    // back, and a view below it is refused where it is taken.
                    if let (Some(deadline), Some(ts)) = (deadline, bound)
                        && self.complete_through().is_none_or(|through| through < ts)
                        && self.progress_toward(ts, deadline).await
                    {
                        continue;
                    }
                    return Ok(bound);
                }
                Err(gap) => gap,
            };
            let (missing, short) = missing;
            // A read-only member receives nothing, so a later point never
            // arrives: refuse by name instead of waiting out the bound.
            if let Some(m) = self.read_only() {
                metrics::counter!("coordinode_version_refused_reads_total").increment(1);
                return Err(ReadFenceError::ReadOnly(m));
            }
            let Some(deadline) = deadline else {
                return Err(ReadFenceError::NotReady {
                    missing,
                    waited: false,
                });
            };
            // A closed state machine applies nothing more, like a passed
            // deadline. A position not applied yet waits for the applies
            // only; a timestamp not closed yet, for what closes it.
            let progressed = match short {
                CausalShort::Closing(ts) => self.progress_toward(ts, deadline).await,
                CausalShort::Applying => {
                    #[cfg(feature = "stage-timing")]
                    let waiting = std::time::Instant::now();
                    let applied = matches!(
                        tokio::time::timeout_at(deadline, self.applied_rx.changed()).await,
                        Ok(Ok(()))
                    );
                    #[cfg(feature = "stage-timing")]
                    coordinode_storage::stage_timing::record("causal.position_apply", waiting);
                    applied
                }
            };
            if !progressed {
                return Err(ReadFenceError::NotReady {
                    missing,
                    waited: true,
                });
            }
        }
    }

    /// Wait, until `deadline`, for what can next complete the commits at or
    /// below `ts` here; whether it came. While one of those commits is still
    /// registered in flight nothing completes them before it withdraws, and
    /// no apply need follow its withdrawal, so that is the wait. A commit
    /// that withdrew since the cut was last read may have completed them
    /// already, with no apply to wake a sleeper: they are looked at again,
    /// and only when still not complete does the wait take the next entry
    /// applied, with the state machine open.
    async fn progress_toward(&mut self, ts: u64, deadline: tokio::time::Instant) -> bool {
        #[cfg(feature = "test-faults")]
        if let Some(hook) = &self.before_causal_wait {
            hook();
        }
        let withdrawn = self.engine.as_ref().and_then(|engine| {
            let pending = engine.pending_commits();
            pending
                .in_flight_at(ts, self.scope)
                .is_some()
                .then(|| pending.complete_at(ts, self.scope))
        });
        #[cfg(feature = "stage-timing")]
        let waiting = std::time::Instant::now();
        if let Some(withdrawn) = withdrawn {
            let came = tokio::time::timeout_at(deadline, withdrawn).await.is_ok();
            #[cfg(feature = "stage-timing")]
            coordinode_storage::stage_timing::record("causal.withdrawal", waiting);
            return came;
        }
        // No commit at or below `ts` is in flight, so what raises the cut from
        // here is an apply, or the end of a write in flight whose namespace is
        // not known. Marked as seen before the look below, an apply
        // the look missed still wakes the wait, and one it took in does not.
        self.applied_rx.mark_unchanged();
        if self.complete_through().is_some_and(|through| through >= ts) {
            #[cfg(feature = "stage-timing")]
            coordinode_storage::stage_timing::record("causal.completed", waiting);
            return true;
        }
        let whole = self
            .engine
            .as_ref()
            .map(|engine| engine.pending_commits().whole_above(ts, self.scope));
        let whole = async {
            match whole {
                Some(whole) => whole.await,
                None => core::future::pending().await,
            }
        };
        let applied = tokio::select! {
            changed = self.applied_rx.changed() => changed.is_ok(),
            () = whole => true,
            () = tokio::time::sleep_until(deadline) => false,
        };
        #[cfg(feature = "stage-timing")]
        coordinode_storage::stage_timing::record("causal.next_apply", waiting);
        applied
    }

    /// The commit timestamp bound the causal bounds amount to when they are
    /// met here, or what of them is not; an error when the store could not
    /// tell.
    async fn causal_gap(
        &self,
        after_ts: Option<u64>,
        after_position: Option<coordinode_core::txn::read_concern::HistoryPosition>,
    ) -> Result<Result<Option<u64>, (String, CausalShort)>, ReadFenceError> {
        if let Some(ts) = after_ts {
            let complete = self.complete_through();
            if complete.is_none_or(|through| through < ts) {
                let missing = match complete {
                    Some(through) => format!(
                        "commits at or below {ts} are not all applied (complete through {through})"
                    ),
                    None => format!("commits at or below {ts} are not known to be applied"),
                };
                return Ok(Err((missing, CausalShort::Closing(ts))));
            }
        }
        let mut bound = after_ts;
        if let Some(position) = after_position {
            let applied = *self.applied_rx.borrow();
            if applied < position.index {
                let missing = format!(
                    "the log is applied through {applied}, the read needs {}",
                    position.index
                );
                return Ok(Err((missing, CausalShort::Applying)));
            }
            // Applied through the position, the prefix is stored here. A view
            // at the closed bound holds it once that bound passes the prefix's
            // commit ceiling, which the read carries on as the timestamp its
            // view must reach; whether it has is the caller's to ask.
            let prefix = self
                .prefix_ceiling(position.index)
                .await?
                .filter(|ceiling| *ceiling > 0);
            bound = bound.max(prefix);
        }
        Ok(Ok(bound))
    }

    /// The commit ceiling of the log applied here through `index`; `None`
    /// without a store to tell. A ceiling the store reads from disk is read
    /// off this task (see [`StoredCeilingReads`]): dropping the future stops
    /// the wait, not the read.
    async fn prefix_ceiling(&self, index: u64) -> Result<Option<u64>, ReadFenceError> {
        use coordinode_storage::engine::core::CommitCeiling;
        let failed = |e: String| ReadFenceError::Raft(format!("the log's commit ceilings: {e}"));
        let Some(engine) = &self.engine else {
            return Ok(None);
        };
        match engine
            .commit_ceiling_at(index)
            .map_err(|e| failed(e.to_string()))?
        {
            CommitCeiling::Known(ceiling) => Ok(Some(ceiling)),
            CommitCeiling::Stored(stored) => {
                let reads = self.stored_ceilings.as_ref().ok_or_else(|| {
                    failed("no reader for the ceilings the store keeps on disk".into())
                })?;
                reads
                    .read(engine.share("stored ceiling read"), stored)
                    .await
                    .map(Some)
                    .map_err(failed)
            }
        }
    }

    /// The commit timestamp bound a linearizable read amounts to once its
    /// authority barrier passed: the commits of the log applied here
    /// through the barrier, which the read's view must hold. `None` without
    /// a store to tell.
    ///
    /// # Errors
    ///
    /// The store could not read the log's commit ceilings.
    pub async fn barrier_bound(&self) -> Result<Option<u64>, ReadFenceError> {
        // The proved read point, not what has applied since: a view holding
        // the barrier's prefix suffices, and a later commit still unreadable
        // must not hold the read back. Without a barrier, what is applied.
        let point = self.barrier.unwrap_or_else(|| *self.applied_rx.borrow());
        self.prefix_ceiling(point).await
    }

    /// Return the current applied log index on this node, a position in
    /// [`Self::history`].
    pub fn applied_index(&self) -> u64 {
        *self.applied_rx.borrow()
    }

    /// Staleness lag: entries received from leader but not yet applied.
    ///
    /// `last_log_index - last_applied.index`
    ///
    /// Positive value means the state machine is catching up.
    /// CE threshold: `CE_STALENESS_THRESHOLD_ENTRIES`.
    pub fn staleness_entries(&self) -> u64 {
        if let Some(lag) = self.staleness_lag_override {
            return lag;
        }

        use openraft::async_runtime::watch::WatchReceiver as _;

        let metrics = self.raft.metrics().borrow_watched().clone();
        let last_log = metrics.last_log_index.unwrap_or(0);
        let last_applied = metrics
            .last_applied
            .as_ref()
            .map(|lid| lid.index)
            .unwrap_or(0);
        last_log.saturating_sub(last_applied)
    }

    // --- Internal helpers ---

    fn check_staleness(&self) -> Result<(), ReadFenceError> {
        let threshold = self
            .staleness_threshold
            .unwrap_or(CE_STALENESS_THRESHOLD_ENTRIES);
        let lag = self.staleness_entries();
        if lag > threshold {
            return Err(ReadFenceError::StaleReplica { lag, threshold });
        }
        Ok(())
    }
}
