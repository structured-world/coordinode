//! A database that is a member of a replicated group.
//!
//! Compiled only with the `replication` feature. A replicated database is a
//! single-member group from its first open, so growing to several machines
//! is a membership change on the same directory: add a learner, promote it,
//! remove a member. The directory format is the server's; the same directory
//! opens under an embedding host or under the server binary.
//!
//! [`Member`] is the assembly both consumers share: the storage engine, the
//! consensus node, the database over its replicated pipeline, and the work a
//! member keeps doing in the background. [`ReplicatedDatabase`] is what an
//! embedding host opens: a member serving its peers on a listener of its own
//! (the only network surface: consensus, snapshot and segment transfer), with
//! membership, leadership and version on the handle. The server consumes
//! [`Member`] and serves the same inter-node services on its shared port.
//!
//! Every write commits through the leader. A member that is not the leader
//! refuses a write with [`DatabaseError::NotLeader`] naming the leader, and
//! during an election, when there is none, names none; it never applies a
//! caller's write locally, whatever the write concern.

pub mod admission;
mod background;
pub mod executor;
mod follower;
mod index_copy;
pub mod ingress;
pub mod routing;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_raft::cluster::{
    DEFAULT_SOLE_VOTER_READY_TIMEOUT, GroupId, NodeOptions, RaftGrpcHandler,
};
use coordinode_replicate::SegmentInstaller;
use coordinode_storage::engine::config::StorageConfig;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::pending::ViewScope;
use parking_lot::RwLock;

use crate::{Database, DatabaseError};

pub use coordinode_raft::cluster::version::VersionReport;
pub use coordinode_raft::cluster::{
    DeploymentId, ElectionPreference, ElectionTiming, Enrollment, NotReady, RaftNode,
    RaftNodeError, SnapshotTriggerConfig, TimingError,
};
pub use coordinode_wire::peer::{PeerIdentity, PeerTarget, PeerTimeouts, SecurityContext};
pub use index_copy::segment_peers;

/// How often a leader looks at its AFTER COMMIT trigger queue at most.
pub const DEFAULT_TRIGGER_DISPATCH_INTERVAL: Duration = Duration::from_secs(1);

/// A failure to open or run a replicated database.
#[derive(Debug, thiserror::Error)]
pub enum ReplicationError {
    /// The store could not be opened.
    #[error("storage: {0}")]
    Storage(#[from] coordinode_storage::error::StorageError),
    /// The consensus node refused or failed: a store of another deployment,
    /// a joiner holding data of its own, no node identity where peers need
    /// one, a membership change without a quorum.
    #[error("consensus: {0}")]
    Consensus(#[from] RaftNodeError),
    /// The database over the store could not be built.
    #[error(transparent)]
    Database(#[from] DatabaseError),
    /// The bounds on commands peers route here cannot be kept.
    #[error(transparent)]
    Routing(#[from] routing::InvalidRoutingLimits),
    /// The inter-node listener could not be bound or configured.
    #[error("inter-node listener on {addr}: {reason}")]
    Listener {
        /// The address asked for.
        addr: SocketAddr,
        /// Why it failed.
        reason: String,
    },
}

/// Whether this member forms its group or joins an existing one.
pub enum Founding {
    /// The member the group is formed around, or one resuming its group:
    /// on a fresh store it is the group's only voter, and a store that
    /// already holds data becomes the group's base state. `deployment` names
    /// the deployment an existing deployment's group forms in; `None` founds
    /// a new one.
    Form {
        /// The deployment to form in, when it is not a new one.
        deployment: Option<DeploymentId>,
    },
    /// A member joining a group through its enrollment. A store holding data
    /// of its own is refused before anything is transferred: joining means
    /// receiving the group's history, and two pasts have no defined merge.
    Join(Enrollment),
}

/// How a member reaches its peers.
pub struct Peering {
    /// This database's security context: the node identity it proves and the
    /// trust its peers are verified under. Each database has its own; a host
    /// renews the credentials or replaces the trust on it without reopening.
    pub security: Arc<SecurityContext>,
    /// The address peers reach this member at.
    pub advertise: String,
    /// Whether the member forms its group or joins one.
    pub founding: Founding,
    /// Bounds on the inter-node channel.
    pub timeouts: PeerTimeouts,
}

/// How a member is opened.
pub struct MemberOptions {
    /// This member's id, unique within the deployment.
    pub node_id: u64,
    /// How it reaches its peers; `None` for a member alone, which needs no
    /// node certificate and grows once it is reopened with one.
    pub peering: Option<Peering>,
    /// The group's election and heartbeat timing.
    pub timing: ElectionTiming,
    /// When this member stands for election relative to the others.
    pub preference: ElectionPreference,
    /// How long opening a member that is its group's only voter waits for it
    /// to be ready to serve: its membership shows, it leads by a confirmed
    /// vote and has applied its log, all within this one time (10 s unless
    /// set). It is counted from when the member's consensus runs and, where
    /// the open forms the group, what the store held before is published as
    /// the group's base. Past it the open fails with [`RaftNodeError::NotReady`], which
    /// names the one it had not reached. A joining member and a group with
    /// other voters are not waited for under it, nor does it change when a
    /// member stands for election.
    pub sole_voter_ready_timeout: Duration,
    /// The host's format epoch: members are matched on the engine's format
    /// version and on this, and a member that matches neither is read-only.
    /// Raise it when the format of what the host stores changes.
    pub host_epoch: u64,
    /// When the member snapshots its state so the log before it can go.
    pub snapshots: SnapshotTriggerConfig,
    /// What commands its peers route here may hold.
    pub routing: routing::RoutingLimits,
    /// The tuning of the background service of the member's consumer
    /// registry, which serves its change-stream consumers from the group's
    /// log.
    pub consumers: coordinode_replicate::BackgroundConfig,
    /// Where the member's local checkpoints are written, whose newest usable
    /// one the group's log is kept for from the open on; `None` for
    /// `checkpoints` under the data directory.
    pub checkpoints: Option<PathBuf>,
}

impl MemberOptions {
    /// Member `node_id` alone, with the rack timing and host epoch zero.
    pub fn new(node_id: u64) -> Self {
        Self {
            node_id,
            peering: None,
            timing: ElectionTiming::default(),
            preference: ElectionPreference::default(),
            sole_voter_ready_timeout: DEFAULT_SOLE_VOTER_READY_TIMEOUT,
            host_epoch: 0,
            snapshots: SnapshotTriggerConfig::default(),
            routing: routing::RoutingLimits::default(),
            consumers: coordinode_replicate::BackgroundConfig::default(),
            checkpoints: None,
        }
    }
}

/// The databases a member serves, once it serves: shared with what answers
/// the calls peers route here, which may arrive before a joining member has
/// caught up.
pub type ServedDatabase = Arc<Served>;

/// Starts what a namespace's session of a member runs beside it (its
/// transaction tenure, idle reaper and leader-only work) and returns it
/// ready to serve, with that work.
type SessionStarter =
    Arc<dyn Fn(Database) -> (Arc<RwLock<Database>>, SessionRuntime) + Send + Sync>;

/// What a session of a member runs beside it, stopped when the session
/// closes: its own stop signal, so closing one session stops its work alone.
#[derive(Default)]
struct SessionRuntime {
    /// Tells the session's tasks to finish between passes.
    stop: Option<tokio::sync::watch::Sender<bool>>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
    followers: Vec<follower::IndexDefinitionFollower>,
    /// Where a closed session's work is seen through: closing happens on
    /// whatever thread a command runs on.
    runtime: Option<tokio::runtime::Handle>,
}

impl SessionRuntime {
    /// Signal the work to stop and see it through in the background.
    fn close(mut self) {
        if let Some(stop) = self.stop.take() {
            stop.send_replace(true);
        }
        let Some(runtime) = self.runtime.take() else {
            return;
        };
        runtime.spawn(self.finish());
    }

    /// Signal the work to stop and wait for it: each task finishes its pass
    /// and lets go of the session, and the followers are joined.
    async fn finish(mut self) {
        if let Some(stop) = self.stop.take() {
            stop.send_replace(true);
        }
        for task in self.tasks.drain(..) {
            if let Err(e) = task.await {
                tracing::error!(%e, "a session background task failed");
            }
        }
        let followers = std::mem::take(&mut self.followers);
        if !followers.is_empty()
            // Joining their threads blocks: off the async runtime.
            && let Err(e) = tokio::task::spawn_blocking(move || drop(followers)).await
        {
            tracing::error!(%e, "stopping a session's index definition followers failed");
        }
    }

    /// Stop the work at once, for a member going away without waiting.
    fn abort(&mut self) {
        if let Some(stop) = self.stop.take() {
            stop.send_replace(true);
        }
        for task in self.tasks.drain(..) {
            task.abort();
        }
    }
}

/// An open session of a further namespace.
struct ServedSession {
    database: Arc<RwLock<Database>>,
    runtime: SessionRuntime,
    /// When a command last reached it: the session idle longest closes
    /// first.
    used: std::time::Instant,
}

impl ServedSession {
    /// Whether the session may close now: no command holds it and it holds
    /// no open transaction, whose client would lose it.
    fn closable(&self) -> bool {
        Arc::strong_count(&self.database) == 1 && !self.database.read().holds_open_transactions()
    }
}

/// How long a session of a further namespace stays open with no command
/// reaching it, by default.
pub const DEFAULT_NAMESPACE_IDLE_CLOSE: Duration = Duration::from_secs(300);

/// How many sessions of further namespaces a member keeps open at once, by
/// default: each holds its namespace's trees and indexes open.
pub const DEFAULT_MAX_OPEN_NAMESPACES: usize = 1024;

/// How the sessions of further namespaces are bounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionLimits {
    /// A session no command reached for this long closes; reopened on the
    /// next command naming its namespace.
    pub idle_close: Duration,
    /// Sessions open at once at most: past it, the one idle longest closes,
    /// and a command naming another namespace while every open session is
    /// in use waits as a busy member's does.
    pub max_open: usize,
}

impl Default for SessionLimits {
    fn default() -> Self {
        Self {
            idle_close: DEFAULT_NAMESPACE_IDLE_CLOSE,
            max_open: DEFAULT_MAX_OPEN_NAMESPACES,
        }
    }
}

/// The member's database over the namespace it opened with, and a session
/// for each further namespace a command named, opened on first use and
/// closed once idle.
#[derive(Default)]
pub struct Served {
    /// The database the member opened, with the scope of the commits its
    /// view waits for, fixed for its life. no-std: once_cell::race::OnceBox
    primary: std::sync::OnceLock<(Arc<RwLock<Database>>, ViewScope)>,
    /// Sessions of further namespaces, and their bounds. no-std: spin::Mutex
    sessions: parking_lot::Mutex<OpenSessions>,
    /// How a session is started beside its member; a session of a store
    /// without a member needs nothing started.
    starter: std::sync::OnceLock<SessionStarter>,
}

/// The open sessions of further namespaces, by name, under their bounds.
#[derive(Default)]
struct OpenSessions {
    by_name: HashMap<String, ServedSession>,
    limits: SessionLimits,
    /// When idle sessions are looked for next: a pass walks every open
    /// session, so it runs a fraction of the idle bound apart rather than
    /// on every command.
    next_sweep: Option<std::time::Instant>,
}

impl OpenSessions {
    /// Close the idle sessions when a pass is due.
    fn sweep_if_due(&mut self, now: std::time::Instant) {
        if self.next_sweep.is_some_and(|due| now < due) {
            return;
        }
        // A quarter of the bound apart: a session closes at most a quarter
        // late. Not more often than a second, whatever the bound.
        let period = (self.limits.idle_close / 4).max(Duration::from_secs(1));
        self.next_sweep = now.checked_add(period);
        self.close_idle(now, 0);
    }

    /// Close every session idle past the bound that may close, and, while
    /// more than `room` sessions short of the bound are open, the closable
    /// one idle longest. Whether there is room for `room` more.
    fn close_idle(&mut self, now: std::time::Instant, room: usize) -> bool {
        let idle_close = self.limits.idle_close;
        let expired: Vec<String> = self
            .by_name
            .iter()
            .filter(|(_, s)| now.duration_since(s.used) >= idle_close && s.closable())
            .map(|(name, _)| name.clone())
            .collect();
        for name in expired {
            if let Some(session) = self.by_name.remove(&name) {
                tracing::debug!(namespace = %name, "idle namespace session closed");
                session.runtime.close();
            }
        }
        while self.by_name.len() + room > self.limits.max_open {
            let Some(name) = self
                .by_name
                .iter()
                .filter(|(_, s)| s.closable())
                .min_by_key(|(_, s)| s.used)
                .map(|(name, _)| name.clone())
            else {
                return false;
            };
            if let Some(session) = self.by_name.remove(&name) {
                tracing::debug!(namespace = %name, "namespace session closed for room");
                session.runtime.close();
            }
        }
        true
    }
}

impl Served {
    /// The database the member opened, once it serves.
    pub fn get(&self) -> Option<&Arc<RwLock<Database>>> {
        self.primary.get().map(|(database, _)| database)
    }

    /// The scope of the commits a view of the member's own database waits
    /// for, once it serves.
    fn primary_scope(&self) -> Option<ViewScope> {
        self.primary.get().map(|(_, scope)| *scope)
    }

    /// Serve `database` as the member's own.
    ///
    /// # Errors
    ///
    /// Gives `database` back when the member already serves one.
    pub fn set(&self, database: Arc<RwLock<Database>>) -> Result<(), Arc<RwLock<Database>>> {
        // Read once here: a database's engine stays bound to its namespace.
        let scope = database.read().engine().view_scope();
        self.primary
            .set((database, scope))
            .map_err(|(database, _)| database)
    }

    /// Start every session of a further namespace with `starter`.
    fn start_sessions_with(&self, starter: SessionStarter) {
        // Set once, by the member that serves: a second call keeps the first.
        let _ = self.starter.set(starter);
    }

    /// Bound the sessions of further namespaces by `limits` from here on.
    pub fn set_session_limits(&self, limits: SessionLimits) {
        let mut sessions = self.sessions.lock();
        sessions.limits = limits;
        // The next command looks for idle sessions under the new bound.
        sessions.next_sweep = None;
    }

    /// The bounds on the sessions of further namespaces.
    pub fn session_limits(&self) -> SessionLimits {
        self.sessions.lock().limits
    }

    /// The database serving the namespace named `namespace`: the member's
    /// own when it is that namespace, otherwise a session of it, opened on
    /// first use and closed once idle. A session is bound to its namespace
    /// for its whole life.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::NotServing`] before the member serves;
    /// [`DatabaseError::UnknownNamespace`] for a name the deployment holds
    /// no live namespace of; [`DatabaseError::MemberBusy`] when as many
    /// sessions as the bound allows are open and every one is in use; what
    /// opening the session refuses.
    pub fn in_namespace(&self, namespace: &str) -> Result<Arc<RwLock<Database>>, DatabaseError> {
        self.in_namespace_scoped(namespace)
            .map(|(database, _)| database)
    }

    /// [`Self::in_namespace`] with the scope of the commits a view of that
    /// database waits for, read under the hold that already checks which
    /// database serves the namespace.
    ///
    /// # Errors
    ///
    /// As [`Self::in_namespace`].
    fn in_namespace_scoped(
        &self,
        namespace: &str,
    ) -> Result<(Arc<RwLock<Database>>, ViewScope), DatabaseError> {
        let (primary, primary_scope) = self.primary.get().ok_or(DatabaseError::NotServing)?;
        let live = {
            let held = primary.read();
            if held.namespace() == namespace {
                return Ok((Arc::clone(primary), *primary_scope));
            }
            coordinode_storage::engine::metadata::namespace_by_name(
                held.engine_handle().deployment(),
                namespace,
            )?
        };
        let now = std::time::Instant::now();
        {
            let mut sessions = self.sessions.lock();
            sessions.sweep_if_due(now);
            if let Some(session) = sessions.by_name.get_mut(namespace) {
                // A session outlives its namespace only in this map: one
                // dropped since, or dropped and created again under its name,
                // is the session of another namespace and is not served.
                let held = session.database.read();
                if live == Some(held.engine_handle().namespace()) {
                    let scope = held.engine().view_scope();
                    drop(held);
                    session.used = now;
                    return Ok((Arc::clone(&session.database), scope));
                }
                drop(held);
                if let Some(stale) = sessions.by_name.remove(namespace) {
                    stale.runtime.close();
                }
            }
            if live.is_none() {
                return Err(DatabaseError::UnknownNamespace(namespace.to_owned()));
            }
            if !sessions.close_idle(now, 1) {
                return Err(DatabaseError::MemberBusy);
            }
        }
        // Opened outside the lock: an open reads the namespace's catalog and
        // brings its indexes up, and commands of other namespaces go on
        // meanwhile.
        let session = primary.read().session(namespace)?;
        // The session's own scope, read before it is shared; a session of the
        // same namespace opened by a racing command has the same one.
        let scope = session.engine().view_scope();
        let (database, runtime) = match self.starter.get() {
            Some(start) => start(session),
            None => (Arc::new(RwLock::new(session)), SessionRuntime::default()),
        };
        let mut sessions = self.sessions.lock();
        if let Some(raced) = sessions.by_name.get_mut(namespace)
            && raced.database.read().engine_handle().namespace()
                == database.read().engine_handle().namespace()
        {
            // Another command opened it first: that one serves.
            raced.used = now;
            let served = Arc::clone(&raced.database);
            drop(sessions);
            runtime.close();
            return Ok((served, scope));
        }
        if let Some(replaced) = sessions.by_name.insert(
            namespace.to_owned(),
            ServedSession {
                database: Arc::clone(&database),
                runtime,
                used: now,
            },
        ) {
            replaced.runtime.close();
        }
        Ok((database, scope))
    }

    /// Every database served now: the member's own first, then each open
    /// session.
    pub fn all(&self) -> Vec<Arc<RwLock<Database>>> {
        self.get()
            .into_iter()
            .cloned()
            .chain(
                self.sessions
                    .lock()
                    .by_name
                    .values()
                    .map(|s| Arc::clone(&s.database)),
            )
            .collect()
    }

    /// Run `f` over the open sessions with no session opening meanwhile.
    fn with_sessions(&self, f: impl FnOnce(&mut dyn Iterator<Item = &mut ServedSession>)) {
        let mut sessions = self.sessions.lock();
        f(&mut sessions.by_name.values_mut());
    }

    /// Close every open session, handing back the work each ran.
    fn close_sessions(&self) -> Vec<SessionRuntime> {
        self.sessions
            .lock()
            .by_name
            .drain()
            .map(|(_, session)| session.runtime)
            .collect()
    }
}

/// A database over a store that is a member of a replicated group: the
/// engine, the consensus node, the database over its replicated pipeline and
/// the member's background work.
///
/// A member that forms its group, runs alone or restarts serves its database
/// from the open. A member that joins serves none until the group has added
/// it and its namespace has arrived with the group's catalog
/// ([`Member::serve`]): its consensus runs meanwhile, so the group can catch
/// it up.
///
/// Opening does not start the background work, so a caller can configure the
/// database first; [`Member::start_background`] starts it.
pub struct Member {
    database: ServedDatabase,
    /// What opening the database needs, for a member that serves later.
    data_dir: std::path::PathBuf,
    oracle: Arc<TimestampOracle>,
    node: Arc<RaftNode>,
    engine: Arc<StorageEngine>,
    handler: Option<RaftGrpcHandler>,
    preference: ElectionPreference,
    routing: routing::CheckedRoutingLimits,
    /// The slots every command runs in here, routed by a peer or sent by
    /// this member's own clients.
    command_slots: routing::CommandSlots,
    follower: Option<follower::IndexDefinitionFollower>,
    background: Vec<tokio::task::JoinHandle<()>>,
    /// Tells the background tasks to finish: each stops between passes, so
    /// none is cut off holding the database.
    stop: tokio::sync::watch::Sender<bool>,
    /// What the sessions of further namespaces run beside them, started as
    /// each session opens.
    sessions: SessionWork,
    /// The tuning of the consumer registry the database opens over the
    /// group's log.
    consumers: coordinode_replicate::BackgroundConfig,
}

/// What the sessions of further namespaces start beside them.
#[derive(Clone, Default)]
struct SessionWork {
    /// Set once the member's background work started: a session opened
    /// from then on starts its own at once.
    trigger_interval: Arc<std::sync::OnceLock<Duration>>,
}

/// Make `database` ready to serve beside `node`: its idle reaper woken by
/// its begins, the size of its group, its peers as the source of index
/// copies, and the work no database of a member runs without (its
/// transaction tenure and idle reaper), returned with it.
fn serve_beside(
    node: &Arc<RaftNode>,
    mut database: Database,
    stop: &tokio::sync::watch::Receiver<bool>,
) -> (Arc<RwLock<Database>>, Vec<tokio::task::JoinHandle<()>>) {
    // The idle reaper sleeps while no transaction is open; a begin wakes it.
    let begun = Arc::new(tokio::sync::Notify::new());
    {
        let begun = Arc::clone(&begun);
        database.set_interactive_begun_hook(Arc::new(move || begun.notify_one()));
    }
    // Weak: the node outlives none of the database's users, and a node
    // that is gone answers as a group of unknown size.
    {
        let node = Arc::downgrade(node);
        database.set_group_members(Arc::new(move || {
            node.upgrade()
                .map_or(usize::MAX, |node| node.member_count())
        }));
    }
    // A copy of an index found damaged on this member alone is replaced from
    // a peer's copy of the same namespace's index; a member without peers
    // answers from its records instead.
    if node.connections().is_some() {
        database.set_index_copy_source(Arc::new(index_copy::PeerIndexCopy {
            installer: Arc::new(SegmentInstaller::new(database.engine_handle())),
            node: Arc::clone(node),
            runtime: tokio::runtime::Handle::current(),
        }));
    }
    let database = Arc::new(RwLock::new(database));
    let tasks = vec![
        // A member that is not told when it stops leading would keep
        // transactions of a lost lead.
        background::spawn_execution_tenure(Arc::clone(&database), Arc::clone(node), stop.clone()),
        // An idle transaction ends with its timeout outcome whether or not
        // anything else ever begins.
        background::spawn_idle_reaper(
            Arc::clone(&database),
            begun,
            background::REAPER_GRANULARITY,
            stop.clone(),
        ),
    ];
    (database, tasks)
}

/// Give `database`'s namespace its label lookup before it serves a command,
/// when this member leads: a lookup provisioned by the background work
/// instead would take its identities from the index allocator beside a
/// client's catalog change and refuse it. A member that does not lead, or a
/// provisioning that fails, leaves it to the first schema publication that
/// draws from the index allocator, which provisions it before it does, and to
/// that background work, which retries.
fn ensure_label_lookup_while_leading(node: &Arc<RaftNode>, database: &Arc<RwLock<Database>>) {
    if node.current_leader() != Some(node.node_id()) {
        return;
    }
    if let Err(e) = database.read().ensure_label_lookup() {
        tracing::warn!(%e, "the namespace's label lookup was not provisioned at open");
    }
}

/// Start what `database` does while its member leads (finishing interrupted
/// index builds, dispatching AFTER COMMIT triggers when the member has
/// peers) and the follower bringing its index definitions live.
fn leader_work(
    node: &Arc<RaftNode>,
    database: &Arc<RwLock<Database>>,
    has_peers: bool,
    trigger_interval: Duration,
    stop: &tokio::sync::watch::Receiver<bool>,
) -> (
    Vec<tokio::task::JoinHandle<()>>,
    follower::IndexDefinitionFollower,
) {
    let engine = database.read().engine_handle();
    let follower = follower::IndexDefinitionFollower::spawn(&engine, Arc::downgrade(database));
    let mut tasks = Vec::new();
    // With peers a body's writes go through the leader; a member alone runs
    // them as it commits.
    if has_peers {
        tasks.push(background::spawn_trigger_dispatch(
            Arc::clone(database),
            Arc::clone(node),
            trigger_interval,
            stop.clone(),
        ));
    }
    // A member with peers takes the leader's catalog where its own does not
    // know when a definition was written.
    let installer = node
        .connections()
        .is_some()
        .then(|| Arc::new(SegmentInstaller::new(Arc::clone(&engine))));
    tasks.push(background::spawn_index_build_resumer(
        Arc::clone(database),
        Arc::clone(node),
        installer,
        stop.clone(),
    ));
    (tasks, follower)
}

impl Member {
    /// Open the store `storage` describes as a member, as `options` say.
    ///
    /// Must be called within a multi-threaded tokio runtime: consensus runs on
    /// it.
    ///
    /// # Errors
    ///
    /// [`ReplicationError`] naming what refused: the store, the consensus
    /// node (another deployment's store, a joiner holding data, a missing
    /// enrollment) or the database.
    pub async fn open(
        storage: &StorageConfig,
        options: MemberOptions,
    ) -> Result<Self, ReplicationError> {
        // Refused before the store is touched: a member whose routing
        // bounds cannot be kept serves no peer.
        let checked_routing = options.routing.check()?;
        // A store the non-replicated build wrote keeps its history in a
        // journal where the consensus log is about to live: its entries are
        // brought into the store first, the cut the group starts from.
        // The open's phases at debug level under the start's target, so a
        // slow start says where it waits (store, consensus, leadership).
        tracing::debug!(target: "coordinode::startup", "store opening");
        coordinode_storage::engine::core::Deployment::retire_embedded_journal(storage)?;
        let oracle = Arc::new(TimestampOracle::new());
        let deployment = coordinode_storage::engine::core::Deployment::open_with_oracle(
            storage,
            Arc::clone(&oracle),
        )?;
        // A member that joins brings no namespace of its own: its namespaces
        // arrive with the group's catalog. A member that forms a group, or
        // runs alone, serves the namespaces its store holds, anchored at the
        // one of the lowest id; a fresh store starts its one namespace.
        let joins = matches!(
            options.peering.as_ref().map(|peering| &peering.founding),
            Some(Founding::Join(_))
        );
        let engine = Arc::new(if joins || !deployment.live_namespaces()?.is_empty() {
            deployment.member_engine()
        } else {
            deployment.single_store()?
        });
        tracing::debug!(target: "coordinode::startup", "store open; consensus opening");
        let MemberOptions {
            node_id,
            peering,
            timing,
            preference,
            sole_voter_ready_timeout,
            host_epoch,
            snapshots,
            routing: _,
            consumers,
            checkpoints,
        } = options;
        // Before consensus runs: its first purge may come at once.
        engine.keep_raft_log_for_checkpoints(
            &checkpoints.unwrap_or_else(|| crate::repair::checkpoint_root(storage.data_dir())),
        );
        let mut node_options = NodeOptions {
            snapshots,
            timing,
            preference,
            sole_voter_ready_timeout,
            host_epoch,
            group: GroupId::FORMING,
            ..NodeOptions::default()
        };
        let (node, handler) = match peering {
            None => {
                let node = RaftNode::open_with_oracle_and_options(
                    node_id,
                    Arc::clone(&engine),
                    Some(Arc::clone(&oracle)),
                    node_options,
                )
                .await?;
                (node, None)
            }
            Some(peering) => {
                node_options.connections = Some(Arc::new(
                    coordinode_raft::cluster::PeerConnections::new(peering.security)
                        .with_timeouts(peering.timeouts),
                ));
                let (node, handler) = match peering.founding {
                    Founding::Form { deployment } => {
                        node_options.deployment = deployment;
                        RaftNode::open_cluster_embedded_with_options(
                            node_id,
                            Arc::clone(&engine),
                            peering.advertise,
                            node_options,
                        )
                        .await?
                    }
                    Founding::Join(enrollment) => {
                        node_options.enrollment = Some(enrollment);
                        RaftNode::open_joining_embedded_with_options(
                            node_id,
                            Arc::clone(&engine),
                            node_options,
                        )
                        .await?
                    }
                };
                (node, Some(handler))
            }
        };
        let node = Arc::new(node);
        let mut member = Self {
            database: ServedDatabase::default(),
            data_dir: storage.data_dir().to_path_buf(),
            oracle,
            node,
            engine,
            handler,
            preference,
            command_slots: checked_routing.command_slots(),
            routing: checked_routing,
            follower: None,
            background: Vec::new(),
            stop: tokio::sync::watch::Sender::new(false),
            sessions: SessionWork::default(),
            consumers,
        };
        // A member whose store holds its namespace serves from the open; one
        // that joins serves once its namespace arrives (`serve`).
        if member.engine.try_bind()? {
            member.open_database().await?;
        }
        Ok(member)
    }

    /// Serve the member's database: at once for a member whose store holds
    /// its namespace, and for a member that joined, once the group has added
    /// it and its namespace has arrived with the group's catalog. Its
    /// consensus runs meanwhile; a caller serves the member's peers before
    /// waiting here, or the group cannot reach it to catch it up.
    ///
    /// # Errors
    ///
    /// The store's catalog holds several namespaces or cannot be read, the
    /// consensus node stopped before the namespace arrived, or the database
    /// cannot be opened.
    pub async fn serve(&mut self) -> Result<&Arc<RwLock<Database>>, ReplicationError> {
        if self.database.get().is_none() {
            tracing::debug!(target: "coordinode::startup", "awaiting the group's catalog");
            let mut applied = self.node.subscribe_applied();
            while !self.engine.try_bind()? {
                if applied.changed().await.is_err() {
                    return Err(RaftNodeError::Init(
                        "the consensus node stopped before the group's catalog arrived".into(),
                    )
                    .into());
                }
            }
            self.open_database().await?;
        }
        self.database
            .get()
            .ok_or_else(|| DatabaseError::NotServing.into())
    }

    /// Open the database over the member's namespace and start the work no
    /// database runs without: its execution tenure and its idle reaper.
    async fn open_database(&mut self) -> Result<(), ReplicationError> {
        tracing::debug!(target: "coordinode::startup", "consensus open; database opening");
        let node = &self.node;
        let pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline> =
            Arc::new(node.pipeline());
        // The member's consumers are served from its group's log: the one
        // registry over it takes up the registrations an earlier run
        // recorded, whose history stays held until it publishes their floors.
        let source: Arc<dyn coordinode_replicate::RetentionSource> = {
            let applied = Arc::clone(node);
            Arc::new(coordinode_replicate::LogRetentionSource::new(
                Arc::clone(&self.engine),
                coordinode_raft::storage::raft_oplog_dirs(&self.engine, 0)
                    .map_err(|e| DatabaseError::Other(format!("the group's log: {e}")))?
                    .all,
                node.retained_floor(),
                Arc::new(move || applied.applied_through()),
            ))
        };
        let database = Database::from_member_engine(
            &self.data_dir,
            Arc::clone(&self.engine),
            Arc::clone(&self.oracle),
            pipeline,
            crate::db::GroupConsumers {
                source,
                background: self.consumers,
            },
        )?;
        tracing::debug!(target: "coordinode::startup", "database open; awaiting leadership");
        // Before the database serves anything: a member that does not lead
        // opens no transaction, and one that leads opens them in its term.
        let (leader, term) = node.next_leadership_change((None, u64::MAX)).await;
        tracing::debug!(target: "coordinode::startup", ?leader, term, "leadership known");
        database.set_execution_tenure(node.node_id(), leader, term);
        let (database, tasks) = serve_beside(node, database, &self.stop.subscribe());
        ensure_label_lookup_while_leading(node, &database);
        self.background.extend(tasks);
        // The namespaces it serves close their trees once idle, on the
        // session bound's own idle time.
        {
            let served = Arc::clone(&self.database);
            self.background.push(background::spawn_namespace_closer(
                Arc::clone(self.engine.deployment()),
                move || served.session_limits().idle_close,
                self.stop.subscribe(),
            ));
        }
        if self.database.set(database).is_err() {
            return Err(DatabaseError::Other("the member's database opened twice".into()).into());
        }
        // A session of a further namespace, opened when a command names it,
        // runs the same work beside it.
        let starter: SessionStarter = {
            let node = Arc::clone(&self.node);
            let work = self.sessions.clone();
            let has_peers = self.handler.is_some();
            let runtime = tokio::runtime::Handle::current();
            Arc::new(move |session: Database| {
                // Opened on whatever thread the command runs on.
                let _runtime = runtime.enter();
                // Its own stop: a session closes alone, and the member's
                // stop closes every session.
                let (stop_tx, stop) = tokio::sync::watch::channel(false);
                let (session, mut tasks) = serve_beside(&node, session, &stop);
                ensure_label_lookup_while_leading(&node, &session);
                let mut followers = Vec::new();
                if let Some(interval) = work.trigger_interval.get() {
                    let (more, follower) =
                        leader_work(&node, &session, has_peers, *interval, &stop);
                    tasks.extend(more);
                    followers.push(follower);
                }
                (
                    session,
                    SessionRuntime {
                        stop: Some(stop_tx),
                        tasks,
                        followers,
                        runtime: Some(runtime.clone()),
                    },
                )
            })
        };
        self.database.start_sessions_with(starter);
        Ok(())
    }

    /// Start the member's background work: bring index definitions live as
    /// their entries apply, and, while it leads, finish interrupted index
    /// builds and dispatch AFTER COMMIT triggers no more often than
    /// `trigger_dispatch_interval`. The work is the database's: a member
    /// starts it once it serves ([`Member::serve`]); before, and when started
    /// twice, this does nothing.
    pub fn start_background(&mut self, trigger_dispatch_interval: Duration) {
        if self.follower.is_some() {
            return;
        }
        let Some(database) = self.database.get().map(Arc::clone) else {
            tracing::debug!("background work asked for before the member serves");
            return;
        };
        let stop = self.stop.subscribe();
        let has_peers = self.handler.is_some();
        let (tasks, follower) = leader_work(
            &self.node,
            &database,
            has_peers,
            trigger_dispatch_interval,
            &stop,
        );
        self.background.extend(tasks);
        self.follower = Some(follower);
        // Sessions opened before now start theirs here, later ones as they
        // open: decided under the lock sessions open under, so none is
        // started twice or missed.
        let (node, work) = (&self.node, &self.sessions);
        self.database.with_sessions(|sessions| {
            let _ = work.trigger_interval.set(trigger_dispatch_interval);
            for session in sessions {
                // Stopped with the session: under its own stop signal.
                let Some(session_stop) = session.runtime.stop.as_ref().map(|s| s.subscribe())
                else {
                    continue;
                };
                let (tasks, follower) = leader_work(
                    node,
                    &session.database,
                    has_peers,
                    trigger_dispatch_interval,
                    &session_stop,
                );
                session.runtime.tasks.extend(tasks);
                session.runtime.followers.push(follower);
            }
        });
        // A member that stands last leads only while no other member can, and
        // gives the lead back once another has caught up.
        if self.preference == ElectionPreference::Last && self.handler.is_some() {
            let node = Arc::clone(&self.node);
            let mut stop = self.stop.subscribe();
            self.background.push(tokio::spawn(async move {
                tokio::select! {
                    () = node.yield_leadership_when_caught_up() => {}
                    () = background::stopped(&mut stop) => {}
                }
            }));
        }
    }

    /// Stop the background work and wait for it: each task finishes the pass
    /// it is in and lets go of the database, and the index definition
    /// follower is joined.
    pub async fn stop_background(&mut self) {
        self.stop.send_replace(true);
        for session in self.database.close_sessions() {
            session.finish().await;
        }
        for task in self.background.drain(..) {
            if let Err(e) = task.await {
                tracing::error!(%e, "a member background task failed");
            }
        }
        let followers: Vec<_> = self.follower.take().into_iter().collect();
        if !followers.is_empty() {
            // Joining their threads blocks: off the async runtime.
            if let Err(e) = tokio::task::spawn_blocking(move || drop(followers)).await {
                tracing::error!(%e, "stopping the index definition followers failed");
            }
        }
    }

    /// The database, once the member serves ([`Member::serve`]).
    pub fn database(&self) -> Option<&Arc<RwLock<Database>>> {
        self.database.get()
    }

    /// The database as the calls peers route here reach it: empty until the
    /// member serves.
    pub fn served_database(&self) -> &ServedDatabase {
        &self.database
    }

    /// The consensus node.
    pub fn node(&self) -> &Arc<RaftNode> {
        &self.node
    }

    /// The storage engine.
    pub fn engine(&self) -> &Arc<StorageEngine> {
        &self.engine
    }

    /// Add the services peers call (the version handshake, consensus and
    /// segment transfer) to `routes`, each refusing a caller that is not an
    /// admitted node before it reads the message. Messages above
    /// `max_decoding_bytes` are refused. Returns `false`, adding nothing, for
    /// a member without peers.
    pub fn add_inter_node_services(
        &self,
        routes: &mut tonic::service::RoutesBuilder,
        max_decoding_bytes: usize,
    ) -> bool {
        use coordinode_raft::cluster::admission::nodes_only;
        use coordinode_raft::proto::replication::raft_service_server::RaftServiceServer;
        use coordinode_replicate::transfer::SegmentTransferHandler;
        use coordinode_replicate::transfer::proto::segment_transfer_service_server::SegmentTransferServiceServer;
        use tonic::service::interceptor::InterceptedService;

        let (Some(handler), Some(admission)) = (&self.handler, self.node.admission()) else {
            return false;
        };
        // The frozen exchange a member of another version is answered with.
        routes.add_service(InterceptedService::new(
            handler.handshake_service(),
            nodes_only,
        ));
        routes.add_service(InterceptedService::new(
            RaftServiceServer::new(handler.clone()),
            nodes_only,
        ));
        let segments = SegmentTransferHandler::new(
            Arc::new(SegmentInstaller::new(Arc::clone(&self.engine))),
            Arc::clone(admission) as _,
        );
        routes.add_service(InterceptedService::new(
            SegmentTransferServiceServer::new(segments)
                .max_decoding_message_size(max_decoding_bytes),
            nodes_only,
        ));
        true
    }

    /// Add the service peers route their clients' commands to, run here by
    /// `executor` for `actors`, refusing a caller that is not an admitted
    /// node before it reads the message. Returns `false`, adding nothing, for
    /// a member without peers.
    pub fn add_command_routing<E: routing::CommandExecutor>(
        &self,
        routes: &mut tonic::service::RoutesBuilder,
        executor: Arc<E>,
        actors: routing::RoutedActors,
    ) -> bool {
        use coordinode_raft::cluster::admission::routing_nodes_only;
        use tonic::service::interceptor::InterceptedService;

        let (Some(_), Some(admission)) = (&self.handler, self.node.admission()) else {
            return false;
        };
        // A session as it opens: the sender proved a node identity (refused
        // before the session is read otherwise), names this deployment, and
        // one membership this member installed both seats it and binds the
        // sender. Each command after: all of it still holds.
        let admission = Arc::clone(admission);
        let admit: routing::SessionAdmission = Arc::new(move |extensions, metadata| {
            let sender = admission.admit_routing_session(extensions, metadata)?;
            let admission = Arc::clone(&admission);
            let readmit: routing::CommandAdmission =
                Arc::new(move |info| admission.readmit_routed_command(&sender, info));
            Ok(readmit)
        });
        routes.add_service(InterceptedService::new(
            routing::CommandRoutingHandler::limited(executor, self.routing)
                .sharing(self.command_slots.clone())
                .admitting(admit)
                .running_for(actors)
                .into_service(routing::MAX_ROUTED_MESSAGE),
            routing_nodes_only,
        ));
        true
    }

    /// The slots every command runs in on this member: a server takes one
    /// for each command its own clients send, from the same slots the
    /// commands its peers route here take theirs.
    pub fn command_slots(&self) -> &routing::CommandSlots {
        &self.command_slots
    }
}

impl Drop for Member {
    fn drop(&mut self) {
        // The tasks hold the node, so they would keep it alive and never see
        // it go: they are stopped here.
        for task in self.background.drain(..) {
            task.abort();
        }
        for mut session in self.database.close_sessions() {
            session.abort();
        }
    }
}

/// The largest inter-node message a [`ReplicatedDatabase`] accepts: a
/// segment piece and its framing.
const MAX_INTER_NODE_MESSAGE: usize = 64 << 20;

/// How long a stopping listener lets calls in flight finish.
const LISTENER_DRAIN: Duration = Duration::from_millis(500);

/// What changed in who leads: the leader, if one is known, and the term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Leadership {
    /// The member that leads; `None` while an election is in progress.
    pub leader: Option<u64>,
    /// The term the leader leads in.
    pub term: u64,
}

/// A stream of leadership changes: each [`LeadershipChanges::next`] waits
/// until who leads, or in which term, differs from the last one returned.
pub struct LeadershipChanges {
    node: Arc<RaftNode>,
    seen: (Option<u64>, u64),
}

impl LeadershipChanges {
    /// The next change, or the current leadership once it differs from the
    /// last one returned. A member shutting down returns what it last knew.
    pub async fn next(&mut self) -> Leadership {
        self.seen = self.node.next_leadership_change(self.seen).await;
        Leadership {
            leader: self.seen.0,
            term: self.seen.1,
        }
    }
}

/// A replicated database an embedding host opens: a [`Member`] serving its
/// peers on a listener of its own, with membership, leadership and version on
/// the handle.
pub struct ReplicatedDatabase {
    member: Member,
    /// The member's database: a handle opens once its member serves.
    database: Arc<RwLock<Database>>,
    ingress: ingress::Ingress,
    timing: ElectionTiming,
    security: Option<Arc<SecurityContext>>,
    local_addr: Option<SocketAddr>,
    listener: Option<(
        tokio::sync::oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    )>,
}

impl ReplicatedDatabase {
    /// Open the store `storage` describes as a member and, when it has peers,
    /// serve them on `listen`.
    ///
    /// The listener is the database's only network surface: node identity is
    /// required of every connection, and no client protocol is served. It is
    /// bound before this returns, so a busy port fails the open rather than
    /// leaving a member deaf to its group.
    ///
    /// A member that joins its group returns once it serves: the group's
    /// leader has added it and its namespace has arrived
    /// ([`Member::serve`]). Its peers are served from the listener's bind,
    /// so the group can catch it up meanwhile.
    ///
    /// # Errors
    ///
    /// As [`Member::open`] and [`Member::serve`]; a member with peers and no
    /// `listen`, or a listener that cannot be bound, is
    /// [`ReplicationError::Listener`].
    pub async fn open(
        storage: &StorageConfig,
        options: MemberOptions,
        listen: Option<SocketAddr>,
    ) -> Result<Self, ReplicationError> {
        let timing = options.timing;
        let security = options.peering.as_ref().map(|p| Arc::clone(&p.security));
        let timeouts = options.peering.as_ref().map(|p| p.timeouts);
        // Refused before the store is opened: nothing would serve the peers.
        let listen = match (&security, listen) {
            (Some(_), None) => {
                return Err(ReplicationError::Listener {
                    addr: SocketAddr::from(([0, 0, 0, 0], 0)),
                    reason: "a member with peers needs an address to serve them on".to_string(),
                });
            }
            (_, listen) => listen,
        };
        let mut member = Member::open(storage, options).await?;
        // A member that joins serves its peers before it serves data: the
        // calls they route here are refused until it has caught up.
        let admitter = admission::Admitter::serving(Arc::clone(member.served_database()))
            .with_node(Arc::clone(member.node()));
        let ingress = ingress::Ingress::new(admitter.clone());

        let (mut local_addr, mut listener) = (None, None);
        if let (Some(security), Some(timeouts), Some(addr)) = (&security, timeouts, listen) {
            let bound = tokio::net::TcpListener::bind(addr).await.map_err(|e| {
                ReplicationError::Listener {
                    addr,
                    reason: e.to_string(),
                }
            })?;
            local_addr = bound.local_addr().ok();
            let incoming = coordinode_wire::peer::incoming(
                bound,
                Some(security),
                coordinode_wire::peer::Accept {
                    clients: None,
                    handshake_timeout: timeouts.handshake,
                    keepalive: timeouts.keepalive,
                },
            )
            .map_err(|e| ReplicationError::Listener {
                addr,
                reason: e.to_string(),
            })?;
            let mut routes = tonic::service::Routes::builder();
            member.add_inter_node_services(&mut routes, MAX_INTER_NODE_MESSAGE);
            // Commands its peers' hosts route here run as this member's own
            // host's calls do: the embedding hosts of one deployment are one
            // trust domain, and serve no client listener of their own.
            member.add_command_routing(
                &mut routes,
                Arc::new(executor::MemberCommandExecutor::new(
                    admitter,
                    tokio::runtime::Handle::current(),
                )),
                routing::RoutedActors::TrustedAndPrincipals,
            );
            let router = tonic::transport::Server::builder().add_routes(routes.routes());
            let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
            let task = tokio::spawn(async move {
                let served = router
                    .serve_with_incoming_shutdown(incoming, async {
                        // Either outcome is the signal to stop: a value sent,
                        // or the handle holding the sender dropped.
                        if stopped.await.is_err() {
                            tracing::debug!("inter-node listener stopped with its handle");
                        }
                    })
                    .await;
                if let Err(e) = served {
                    tracing::error!(%e, "inter-node listener failed");
                }
            });
            listener = Some((stop, task));
        }
        // With its peers served, a joining member waits here until the group
        // has added it and its namespace has arrived. The handle's database
        // works in the store's anchor namespace; a host reaches the others
        // through the member's served databases, by name.
        let served = member.serve().await.map(Arc::clone);
        let database = match served {
            Ok(database) => database,
            Err(err) => {
                if let Some((stop, task)) = listener.take() {
                    drop(stop);
                    task.abort();
                }
                return Err(err);
            }
        };
        member.start_background(DEFAULT_TRIGGER_DISPATCH_INTERVAL);
        Ok(Self {
            member,
            database,
            ingress,
            timing,
            security,
            local_addr,
            listener,
        })
    }

    /// Turn an open, non-replicated database into a member of a replicated
    /// group on the same store: the operating-mode transition a host requests
    /// while running, with no export and no reimport.
    ///
    /// Taking the handle is the fence: no statement is admitted on the old
    /// path while the store changes mode, and the handle's background work
    /// (volatile drain, index builds, index workers) is stopped and joined as
    /// it is dropped. The store's journal is then brought into the store, the
    /// cut the group starts from, and the store opens as the member a group is
    /// formed around. `storage` is the configuration `database` was opened
    /// with. A store that holds data cannot join another group, so
    /// `options` names a member that forms one.
    ///
    /// # Errors
    ///
    /// As [`ReplicatedDatabase::open`].
    pub async fn from_database(
        database: Database,
        storage: &StorageConfig,
        options: MemberOptions,
        listen: Option<SocketAddr>,
    ) -> Result<Self, ReplicationError> {
        // Dropping joins the handle's threads: off the async runtime.
        tokio::task::spawn_blocking(move || drop(database))
            .await
            .map_err(|e| {
                ReplicationError::Database(DatabaseError::Other(format!(
                    "closing the database before its transition: {e}"
                )))
            })?;
        Self::open(storage, options, listen).await
    }

    /// The database. Its calls run on this member only: a write on a member
    /// that does not lead is refused with [`DatabaseError::NotLeader`]. Use
    /// [`ReplicatedDatabase::execute`] or [`ReplicatedDatabase::ingress`] to
    /// have commands run wherever they must.
    pub fn database(&self) -> &Arc<RwLock<Database>> {
        &self.database
    }

    /// Where a host's commands enter the group through this member: each
    /// runs here when this member may run it and at the leader otherwise,
    /// transactions and operation records included.
    pub fn ingress(&self) -> &ingress::Ingress {
        &self.ingress
    }

    /// Run `statement` here or at the leader, as it needs.
    ///
    /// # Errors
    ///
    /// As [`ingress::Ingress::execute`].
    pub async fn execute(
        &self,
        statement: ingress::Statement,
    ) -> Result<ingress::Routed<routing::RoutedAnswer>, DatabaseError> {
        self.ingress.execute(statement).await
    }

    /// This member's id.
    pub fn node_id(&self) -> u64 {
        self.member.node.node_id()
    }

    /// The address the inter-node listener is bound to; `None` for a member
    /// without peers.
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.local_addr
    }

    /// The node identity this member proves; `None` for a member without
    /// peers.
    pub fn identity(&self) -> Option<PeerIdentity> {
        self.member.node.node_identity()
    }

    /// The security context this database's peers are authenticated under,
    /// where the host renews its credentials or replaces its trust without
    /// reopening; `None` for a member without peers.
    pub fn security(&self) -> Option<&Arc<SecurityContext>> {
        self.security.as_ref()
    }

    /// The election and heartbeat timing this member was opened with.
    pub fn timing(&self) -> ElectionTiming {
        self.timing
    }

    /// What a node joining this member's group through it enrolls with, this
    /// member being reachable at `addr`. `None` for a member without peers or
    /// before its deployment is recorded.
    pub fn enrollment(&self, addr: impl Into<String>) -> Option<Enrollment> {
        self.member.node.enrollment(addr)
    }

    /// The member that leads, if one is known.
    pub fn leader(&self) -> Option<u64> {
        self.member.node.current_leader()
    }

    /// Whether this member leads, confirmed by a quorum.
    pub async fn is_leader(&self) -> bool {
        self.member.node.is_leader().await
    }

    /// Leadership changes from now on.
    pub fn leadership(&self) -> LeadershipChanges {
        LeadershipChanges {
            node: Arc::clone(&self.member.node),
            // The first `next` returns the current leadership.
            seen: (None, u64::MAX),
        }
    }

    /// Hand leadership to member `target`. Returns once `target` leads and has
    /// committed in its term, so it serves writes; refused when it has not
    /// within the transfer timeout. A member that does not lead does nothing.
    ///
    /// # Errors
    ///
    /// [`ReplicationError::Consensus`] with the transfer's outcome.
    pub async fn transfer_leadership(&self, target: u64) -> Result<(), ReplicationError> {
        Ok(self.member.node.transfer_leadership_to(target).await?)
    }

    /// Add member `node_id`, reachable at `addr` and bound to `identity`, as
    /// a learner: it replicates the group's log without a vote.
    ///
    /// # Errors
    ///
    /// [`ReplicationError::Consensus`]: not the leader, an identity already
    /// bound or retired, no quorum to commit the change.
    pub async fn add_learner(
        &self,
        node_id: u64,
        addr: impl Into<String>,
        identity: PeerIdentity,
    ) -> Result<(), ReplicationError> {
        self.member
            .node
            .add_node(node_id, addr.into(), identity)
            .await?;
        Ok(())
    }

    /// Make learner `node_id` a voter once it has caught up.
    ///
    /// # Errors
    ///
    /// [`ReplicationError::Consensus`]: not the leader, not a learner, no
    /// quorum to commit the change.
    pub async fn promote(&self, node_id: u64) -> Result<(), ReplicationError> {
        self.member.node.promote_to_voter(node_id).await?;
        Ok(())
    }

    /// Make voter `node_id` a learner: it keeps replicating without a vote.
    ///
    /// # Errors
    ///
    /// [`ReplicationError::Consensus`]: not the leader, a change that would
    /// leave the group below its quorum floor.
    pub async fn demote(&self, node_id: u64) -> Result<(), ReplicationError> {
        self.member.node.demote_to_learner(node_id).await?;
        Ok(())
    }

    /// Remove member `node_id` from the group.
    ///
    /// # Errors
    ///
    /// [`ReplicationError::Consensus`]: not the leader, a change that would
    /// leave the group below its quorum floor.
    pub async fn remove(&self, node_id: u64) -> Result<(), ReplicationError> {
        self.member.node.remove_node(node_id).await?;
        Ok(())
    }

    /// Replace member `old` with member `new`, reachable at `addr` and bound
    /// to `identity`: the way back for a member that can no longer take part,
    /// such as one whose vote no copy proves
    /// ([`RaftNodeError::PromiseUnqualified`]). `new` runs on its own, empty
    /// store; `old`'s store is left as it was. `new` joins as a learner, and
    /// once it has caught up one membership change makes it a voter and
    /// retires `old`. A call that failed or was cut short is resumed by
    /// calling again with the same arguments; a repeated call adds no second
    /// member.
    ///
    /// # Errors
    ///
    /// [`ReplicationError::Consensus`]: `new` equals `old` (a member is never
    /// let back under the identity it may have broken a promise under), not
    /// the leader, `new` already bound to another identity or not caught up
    /// within the join timeout, `old` now another member than the one the
    /// call found, the voters changed under the call (calling again resumes
    /// it), no quorum to commit the change.
    pub async fn replace(
        &self,
        old: u64,
        new: u64,
        addr: impl Into<String>,
        identity: PeerIdentity,
    ) -> Result<(), ReplicationError> {
        // No one here follows the catch-up; the call returns when it is done.
        let (progress, _) = tokio::sync::broadcast::channel(1);
        self.member
            .node
            .replace_member(old, new, addr.into(), identity, progress)
            .await?;
        Ok(())
    }

    /// This member's version report: its version pair, its group's, whether
    /// it serves writes and why not.
    pub fn version_report(&self) -> VersionReport {
        self.member.node.version_report()
    }

    /// The member assembly underneath, for what the handle does not cover.
    pub fn member(&self) -> &Member {
        &self.member
    }

    /// Stop the member: hand leadership over when it leads and other voters
    /// can take it, stop consensus, then the listener, then the background
    /// work, and close the store. Once this returns the store is released,
    /// so the host can reopen the same directory at once.
    ///
    /// # Errors
    ///
    /// [`ReplicationError::Consensus`] when consensus does not stop cleanly;
    /// the store is released either way.
    pub async fn shutdown(mut self) -> Result<(), ReplicationError> {
        let stopped = self.member.node.shutdown().await;
        if let Some((stop, mut task)) = self.listener.take() {
            // Dropping the sender stops the accept loop, but the server then
            // holds the listener until every open connection closes, and
            // peers keep idle channels open indefinitely. A short grace for
            // calls in flight, then the task is aborted and awaited, which
            // drops the listener (freeing the port) and the services it
            // routes to, which hold the store.
            drop(stop);
            if tokio::time::timeout(LISTENER_DRAIN, &mut task)
                .await
                .is_err()
            {
                task.abort();
                match task.await {
                    Err(e) if !e.is_cancelled() => {
                        tracing::error!(%e, "the inter-node listener failed while stopping");
                    }
                    _ => {}
                }
            }
        }
        self.member.stop_background().await;
        // The last handles on the store: closing the database joins its
        // threads, which blocks, so it runs off the async runtime.
        if let Err(e) = tokio::task::spawn_blocking(move || drop(self)).await {
            tracing::error!(%e, "closing the database failed");
        }
        Ok(stopped?)
    }
}

impl Drop for ReplicatedDatabase {
    fn drop(&mut self) {
        if let Some((stop, task)) = self.listener.take() {
            drop(stop);
            task.abort();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
