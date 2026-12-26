//! Admission of a statement on a member: the settings it arrived with
//! resolved against the member's defaults and checked, then the read fenced.
//! A statement this member cannot serve is named for the leader instead.
//!
//! The same checks run whichever way a statement arrives: a host's call on
//! an embedded member, a server's client, or a command another member routed
//! here. The server's statement path consumes this one.

use std::sync::Arc;
use std::time::{Duration, Instant};

use coordinode_core::budget::{BudgetStop, CancelFlag};
use coordinode_core::graph::types::{Value, VectorConsistencyMode};
use coordinode_core::txn::operation::OperationDescriptor;
use coordinode_core::txn::read_concern::{
    HistoryId, HistoryPosition, ReadConcern, ReadConcernLevel, Readiness,
};
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_query::executor::runner::NamedTime;
use coordinode_raft::cluster::RaftNode;
use coordinode_raft::read_fence::{ReadConcern as FenceConcern, ReadFenceError, ReadPreference};
use coordinode_wire::peer::PeerTarget;
// no-std: spin::RwLock (drop-in).
use parking_lot::RwLock;

use super::routing::CommandRouter;
use crate::db::{ReadFenceFailure, StatementOptions};
use crate::{Database, DatabaseError};

/// What a statement falls back to for a setting neither it nor its session
/// named.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AdmissionDefaults {
    /// What a read may observe.
    pub read_concern: ReadConcernLevel,
    /// Which member may serve a read.
    pub read_preference: ReadPreference,
}

/// The consistency settings a statement arrived with, after its session's
/// were folded in. `None` leaves the setting to the member's default.
#[derive(Debug, Clone, Default)]
pub struct Requested {
    /// What the read may observe.
    pub read_concern: Option<ReadConcernLevel>,
    /// Causal lower bound: the read is taken where every commit at or below
    /// this timestamp is applied; zero is no bound.
    pub after_ts: u64,
    /// Causal position in one history's log; `None` is no bound.
    pub after_position: Option<HistoryPosition>,
    /// What the read does while the state it needs is not ready here: wait
    /// within the statement's lifetime, or refuse at once.
    pub readiness: Readiness,
    /// Snapshot timestamp the read is pinned to; zero pins none.
    pub at_timestamp: u64,
    /// Which member may serve the read.
    pub read_preference: Option<ReadPreference>,
    /// When the write is acknowledged; `None` takes the database's default.
    pub write_concern: Option<WriteConcern>,
    /// Vector consistency below a hint in the query; `None` takes what the
    /// query's read consistency implies.
    pub vector_consistency: Option<VectorConsistencyMode>,
    /// Bound on waiting for a vector index still being built, below a hint in
    /// the query; `None` takes the database's.
    pub vector_build_wait: Option<Duration>,
    /// Memory limit of the statement in bytes; `None` takes the database's.
    pub query_memory_limit: Option<u64>,
    /// When the caller stops waiting for the statement.
    pub deadline: Option<Instant>,
    /// How long the statement may run from its admission; the database's
    /// when `None`. The earlier of this and `deadline` ends it.
    pub statement_timeout: Option<coordinode_core::txn::command::StatementTimeout>,
    /// Thrown when the caller cancels the statement or goes away.
    pub cancel: Option<CancelFlag>,
    /// The client operation the statement carries out; `None` runs it
    /// unbound.
    pub operation: Option<OperationDescriptor>,
}

/// A statement as its admission reads it: the text, and the value each of its
/// parameters is given.
#[derive(Clone, Copy)]
pub struct Submitted<'a> {
    query: &'a str,
    value_of: &'a (dyn Fn(&str) -> Option<Value> + Sync),
}

impl<'a> Submitted<'a> {
    /// `query` with its parameters answered by `value_of`, asked only for
    /// those admission depends on: the time an `AS OF TIMESTAMP` names. One
    /// it has no value for is left to the run, which says what is wrong.
    pub fn new(query: &'a str, value_of: &'a (dyn Fn(&str) -> Option<Value> + Sync)) -> Self {
        Self { query, value_of }
    }
}

/// A statement that takes no parameters.
impl<'a> From<&'a str> for Submitted<'a> {
    fn from(query: &'a str) -> Self {
        Self::new(query, &|_| None)
    }
}

/// A statement whose settings are resolved and consistent, not yet fenced.
#[derive(Debug, Clone)]
pub struct Checked {
    read_concern: ReadConcern,
    read_preference: ReadPreference,
    write_concern: Option<WriteConcern>,
    vector_consistency: Option<VectorConsistencyMode>,
    vector_build_wait: Option<Duration>,
    query_memory_limit: Option<u64>,
    deadline: Option<Instant>,
    cancel: Option<CancelFlag>,
    operation: Option<OperationDescriptor>,
    /// The statement writes, so only the leader can take it.
    writes: bool,
    /// The statement reports this member's own live operations: it runs
    /// here, unfenced and never routed.
    inspects_member: bool,
    /// Shaped as an exact read of one B-tree index.
    index_point_shape: bool,
    /// The latest time the statement names to read at exactly, by its read
    /// concern or its own `AS OF TIMESTAMP`.
    named_time: Option<NamedTime>,
}

impl Checked {
    /// Sends the read to the member named, with what of its fence travels.
    fn read_route(&self) -> impl Fn(u64) -> Admission + Send + use<> {
        let (preference, readiness) = (self.read_preference, self.read_concern.readiness);
        move |to| {
            Admission::ForwardRead(ReadForward {
                to,
                preference,
                readiness,
            })
        }
    }

    /// Whether the statement writes, as its plan says before it runs.
    pub fn writes(&self) -> bool {
        self.writes
    }

    /// The causal bound the statement's fence waits for, for a test watching
    /// that wait.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn causal_bound(&self) -> Option<u64> {
        self.read_concern.after_ts
    }
}

/// A statement this member may run, with what the fence learned about it.
#[derive(Debug, Clone)]
pub struct Admitted {
    /// The read concern the engine executes under.
    pub read_concern: ReadConcern,
    /// The write concern the engine executes under; `None` = the database's.
    pub write_concern: Option<WriteConcern>,
    /// Vector consistency below a hint in the query; `None` = the database's.
    pub vector_consistency: Option<VectorConsistencyMode>,
    /// Vector build-wait bound below a hint in the query; `None` = the
    /// database's.
    pub vector_build_wait: Option<Duration>,
    /// Memory limit of the statement in bytes; `None` = the database's.
    pub query_memory_limit: Option<u64>,
    /// When the caller stops waiting for the statement.
    pub deadline: Option<Instant>,
    /// Thrown when the caller cancels the statement or goes away.
    pub cancel: Option<CancelFlag>,
    /// The client operation the statement carries out.
    pub operation: Option<OperationDescriptor>,
    /// The statement writes, as its plan says before it runs: its answer
    /// carries an outcome that must reach its client whole. One that does
    /// not is a read, whose answer ends with its time.
    pub writes: bool,
    /// Shaped as an exact read of one B-tree index, as its plan says before
    /// it runs: a read a first step may answer whole.
    pub index_point_shape: bool,
    /// The applied log index the read was served at; zero outside a group.
    pub applied_index: u64,
    /// The history `applied_index` counts entries of; `None` outside a group.
    pub history: Option<HistoryId>,
    /// Whether this member led when it served the statement.
    pub served_by_leader: bool,
    /// What a read on a read-only member is as of; zero otherwise.
    pub read_as_of_ts: u64,
}

impl Admitted {
    /// The per-statement settings the engine runs this statement under.
    pub fn options(&self) -> StatementOptions {
        StatementOptions {
            read_concern: Some(self.read_concern.clone()),
            write_concern: self.write_concern,
            vector_consistency: self.vector_consistency,
            vector_build_wait: self.vector_build_wait,
            query_memory_limit: self.query_memory_limit,
            deadline: self.deadline,
            cancel: self.cancel.clone(),
            operation: self.operation,
            ..StatementOptions::default()
        }
    }
}

/// What to do with a checked statement.
#[derive(Debug)]
pub enum Admission {
    /// Run it here. Boxed: the admission is moved through every statement's
    /// path, and the settings it carries dwarf the other variant.
    Run(Box<Admitted>),
    /// It needs the leader, which is another member: route it there.
    Forward(u64),
    /// A read this member is behind for, or has no complete view for at all:
    /// route it once, before anything of it runs, to a member its preference
    /// permits.
    ForwardRead(ReadForward),
}

/// Where a read this member is behind for goes, and what it takes there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadForward {
    /// The member it goes to.
    pub to: u64,
    /// The members it may be served by, which the target checks against its
    /// own role.
    pub preference: ReadPreference,
    /// The read's readiness. A waiting read goes on to the statement's
    /// deadline, which travels with it.
    pub readiness: Readiness,
}

/// The database serving one namespace with the scope of the commits its
/// view waits for, resolved together by [`Admitter::bind_namespace`] and
/// taken by [`Admitter::in_namespace`]: a scope cannot be paired with a
/// database it does not belong to.
pub struct NamespaceBinding {
    database: Arc<RwLock<Database>>,
    scope: coordinode_storage::engine::pending::ViewScope,
}

impl NamespaceBinding {
    /// The database serving the namespace.
    pub fn database(&self) -> &Arc<RwLock<Database>> {
        &self.database
    }
}

/// Resolves, checks and fences statements on one member.
///
/// Cheap to clone: the database and the consensus node are shared.
#[derive(Clone)]
pub struct Admitter {
    database: super::ServedDatabase,
    /// The database of the namespace a session named, when it is bound to
    /// one ([`Self::in_namespace`]): its statements run there, so their
    /// waits are for the commits that namespace's view can see.
    bound: Option<(
        Arc<RwLock<Database>>,
        coordinode_storage::engine::pending::ViewScope,
    )>,
    node: Option<Arc<RaftNode>>,
    defaults: AdmissionDefaults,
    /// The router to each member commands were routed to, kept with where
    /// it was found, so its session carries every later command there.
    // no-std: spin::Mutex; taken once per routed command.
    routers: Arc<parking_lot::Mutex<rustc_hash::FxHashMap<u64, (PeerTarget, CommandRouter)>>>,
}

impl Admitter {
    /// An admitter over a standalone `database`, with the built-in defaults:
    /// every statement runs here, unfenced.
    pub fn new(database: Arc<RwLock<Database>>) -> Self {
        let served = super::ServedDatabase::default();
        // A fresh registry serves nothing yet: the set cannot fail.
        let _ = served.set(database);
        Self::serving(served)
    }

    /// An admitter over the database a member serves once it has caught up
    /// with its group ([`super::Member::served_database`]): statements are
    /// refused with [`DatabaseError::NotServing`] until then.
    pub fn serving(database: super::ServedDatabase) -> Self {
        Self {
            database,
            bound: None,
            node: None,
            defaults: AdmissionDefaults::default(),
            routers: Arc::default(),
        }
    }

    /// This admitter for the statements of a session bound to `database`,
    /// the one serving its namespace ([`Self::database_in`]): they are
    /// fenced and wait for their causal bounds as reads of that namespace.
    /// The node, defaults and routers are shared.
    #[must_use]
    pub fn in_namespace(&self, binding: NamespaceBinding) -> Self {
        Self {
            bound: Some((binding.database, binding.scope)),
            ..self.clone()
        }
    }

    /// Fence reads and name the leader through this consensus node.
    #[must_use]
    pub fn with_node(mut self, node: Arc<RaftNode>) -> Self {
        self.node = Some(node);
        self
    }

    /// Resolve a setting a statement and its session left out with these.
    #[must_use]
    pub fn with_defaults(mut self, defaults: AdmissionDefaults) -> Self {
        self.defaults = defaults;
        self
    }

    /// The database statements run against.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::NotServing`] on a member that has not caught up with
    /// its group yet.
    pub fn database(&self) -> Result<&Arc<RwLock<Database>>, DatabaseError> {
        if let Some((bound, _)) = &self.bound {
            return Ok(bound);
        }
        self.database.get().ok_or(DatabaseError::NotServing)
    }

    /// The read fence of this member's node for the statements admitted
    /// here: their causal bounds wait for the commits their database's view
    /// can see, not for one confined to another namespace.
    fn read_fence(
        &self,
        node: &RaftNode,
    ) -> Result<coordinode_raft::read_fence::ReadFence, DatabaseError> {
        let scope = match &self.bound {
            Some((_, scope)) => *scope,
            None => self
                .database
                .primary_scope()
                .ok_or(DatabaseError::NotServing)?,
        };
        Ok(node.read_fence().in_scope(scope))
    }

    /// The database serving the namespace named `namespace`: a command of a
    /// session bound to it runs there and nowhere else.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::NotServing`] on a member that has not caught up with
    /// its group yet; [`DatabaseError::UnknownNamespace`] for a namespace the
    /// deployment does not hold.
    pub fn database_in(&self, namespace: &str) -> Result<Arc<RwLock<Database>>, DatabaseError> {
        self.database.in_namespace(namespace)
    }

    /// The binding of the namespace named `namespace` for
    /// [`Self::in_namespace`]: the database serving it and the scope of its
    /// view, resolved together, as [`Self::database_in`] resolves the name.
    ///
    /// # Errors
    ///
    /// As [`Self::database_in`].
    pub fn bind_namespace(&self, namespace: &str) -> Result<NamespaceBinding, DatabaseError> {
        let (database, scope) = self.database.in_namespace_scoped(namespace)?;
        Ok(NamespaceBinding { database, scope })
    }

    /// The consensus node, when this member has one.
    pub fn node(&self) -> Option<&Arc<RaftNode>> {
        self.node.as_ref()
    }

    /// The history this member's log positions count entries of; `None`
    /// standalone and before the deployment is known.
    pub fn history(&self) -> Option<HistoryId> {
        self.node.as_ref().and_then(|node| node.history())
    }

    /// Whether a fence has to wait on the consensus node, which needs a
    /// runtime; a standalone statement is admitted without waiting.
    pub fn needs_fence(&self) -> bool {
        self.node.is_some()
    }

    /// Resolve `requested` against the defaults and refuse a combination
    /// that cannot be served, before anything waits or runs.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::SettingsRefused`] naming the inconsistency.
    pub fn check<'a>(
        &self,
        statement: impl Into<Submitted<'a>>,
        requested: &Requested,
    ) -> Result<Checked, DatabaseError> {
        let Submitted { query, value_of } = statement.into();
        let refused = |reason: &str| DatabaseError::SettingsRefused(reason.to_owned());
        // A session SET changes the settings of the session that sends it.
        // A session takes it before it gets here; on this path there is no
        // session, and the database's own setting is every client's.
        if Database::parse_session_set(query).is_some() {
            return Err(refused(
                "SET changes the settings of a session, and this request has none: \
                 send it on a Session, or name the setting for one query in a hint",
            ));
        }
        let level = requested.read_concern.unwrap_or(self.defaults.read_concern);
        let causal = requested.after_ts > 0 || requested.after_position.is_some();
        // Known before it runs, from the parse execution reuses. A query that
        // does not parse runs on and fails there with the richer error.
        let (traits, deadline) = {
            let database = self.database()?.read();
            (
                database.statement_traits(query, value_of),
                // Its time counts from its admission: every wait below is
                // within it.
                database.statement_deadline(
                    Instant::now(),
                    requested.statement_timeout,
                    requested.deadline,
                ),
            )
        };
        // A query that does not parse is none of these.
        let crate::db::StatementTraits {
            writes,
            inspects_this_member: inspects_member,
            index_point_shape,
            named_time,
        } = traits.unwrap_or(crate::db::StatementTraits {
            writes: false,
            inspects_this_member: false,
            index_point_shape: false,
            named_time: None,
        });

        // A causal read is bounded by what a majority committed. A LOCAL
        // read promises nothing about majority, so a bound on top of it is
        // unsound; LINEARIZABLE already reads the latest committed state, so
        // a bound adds nothing and asking for both is a client error.
        if causal {
            match level {
                ReadConcernLevel::Local => {
                    return Err(refused(
                        "readConcern=LOCAL is incompatible with afterClusterTime. \
                         Causal reads require readConcern=MAJORITY.",
                    ));
                }
                ReadConcernLevel::Linearizable => {
                    return Err(refused(
                        "readConcern=LINEARIZABLE is incompatible with afterClusterTime. \
                         Use readConcern=MAJORITY for causal reads.",
                    ));
                }
                ReadConcernLevel::Majority | ReadConcernLevel::Snapshot => {}
            }
            // A write in a causal session must be majority-committed and
            // journaled before its position is handed out: a weaker write can
            // be lost on failover, leaving a position no follower ever reaches.
            // Refused before execution, so nothing is written to be refused
            // afterwards.
            if writes {
                // Unnamed, it runs under the database's default, so that is
                // the one to check.
                let concern = requested
                    .write_concern
                    .map_or_else(|| self.database().map(|db| db.read().write_concern()), Ok)?;
                if !concern.is_causal_safe() {
                    return Err(refused(
                        "Causal sessions require writeConcern w:majority with \
                         j:journal for write statements. A weaker write (w:1, w:0, \
                         or a volatile journal level) may be lost before replication: \
                         the resulting operation time would be a dangling causal \
                         dependency that followers can never satisfy. Use a \
                         non-causal session for such writes, or upgrade to \
                         w:majority.",
                    ));
                }
            }
        }

        // A pinned timestamp means something only to a snapshot read; any
        // other level would ignore it silently.
        if requested.at_timestamp > 0 && level != ReadConcernLevel::Snapshot {
            return Err(refused(
                "readConcern.at_timestamp is only valid with level=SNAPSHOT",
            ));
        }

        Ok(Checked {
            read_concern: ReadConcern {
                level,
                after_ts: (requested.after_ts > 0).then_some(requested.after_ts),
                after_position: requested.after_position,
                at_timestamp: (requested.at_timestamp > 0).then_some(requested.at_timestamp),
                readiness: requested.readiness,
            },
            read_preference: requested
                .read_preference
                .unwrap_or(self.defaults.read_preference),
            write_concern: requested.write_concern,
            vector_consistency: requested.vector_consistency,
            vector_build_wait: requested.vector_build_wait,
            query_memory_limit: requested.query_memory_limit,
            deadline,
            cancel: requested.cancel.clone(),
            operation: requested.operation,
            writes,
            inspects_member,
            index_point_shape,
            named_time: named_time.max((requested.at_timestamp > 0).then_some(NamedTime {
                ts: requested.at_timestamp,
                from_history: false,
            })),
        })
    }

    /// Admit a checked statement without a fence: the standalone case, where
    /// every write is visible at once and there is no log position to report.
    pub fn admit_standalone(&self, checked: Checked) -> Admitted {
        Admitted {
            read_concern: checked.read_concern,
            write_concern: checked.write_concern,
            vector_consistency: checked.vector_consistency,
            vector_build_wait: checked.vector_build_wait,
            query_memory_limit: checked.query_memory_limit,
            deadline: checked.deadline,
            cancel: checked.cancel,
            operation: checked.operation,
            writes: checked.writes,
            index_point_shape: checked.index_point_shape,
            applied_index: 0,
            history: None,
            served_by_leader: false,
            read_as_of_ts: 0,
        }
    }

    /// What a read on a store without a group waits for before it runs, within
    /// `waited`: its causal bound, then the time it names.
    async fn await_standalone(
        &self,
        checked: &Checked,
        waited: Option<WaitEnd>,
    ) -> Result<(), DatabaseError> {
        self.refuse_time_no_wait_brings(checked)?;
        // A causal bound a read allows a wait for is waited for here, holding
        // no thread, as its level needs it met: a durable read until the
        // journal has synced it too. The store then finds it met.
        if let (Some(after_ts), Some(waited)) = (checked.read_concern.after_ts, waited) {
            let durable = checked.read_concern.level.is_durable();
            self.await_in_flight_bound(after_ts, durable, waited, checked.cancel.as_ref())
                .await?;
        }
        if let (Some(at), Some(waited)) = (checked.named_time, waited) {
            self.await_named_time(at, waited, checked.cancel.as_ref())
                .await?;
        }
        Ok(())
    }

    /// Bring the member's log as far as the statement's read preference and
    /// concern ask, within `waited`. Answers where the statement goes instead
    /// when this member cannot serve it and another may; `None` when it goes
    /// on here.
    async fn apply_or_route(
        &self,
        node: &RaftNode,
        fence: &mut coordinode_raft::read_fence::ReadFence,
        checked: &Checked,
        waited: Option<WaitEnd>,
        already_forwarded: bool,
    ) -> Result<Option<Admission>, DatabaseError> {
        // Proving authority for a linearizable read waits on the group, and
        // then for the log applied through its read point: both only as the
        // read allows, with no shorter bound of the fence's own. The fixed
        // end, not a duration: what the proof spends comes out of the same
        // budget.
        let apply_until = waited.map(|w| w.at);
        loop {
            let applied = within_deadline_and_cancel(
                checked.deadline,
                checked.cancel.as_ref(),
                fence.apply(
                    checked.read_preference,
                    fence_concern(checked.read_concern.level),
                    None,
                    apply_until,
                ),
            )
            .await?;
            let refused = match applied {
                Ok(()) => return Ok(None),
                Err(refused) => refused,
            };
            if let ReadFenceError::NotReady { waited: spent, .. } = refused {
                if let Some(to) = unready_route(node, fence, checked, already_forwarded) {
                    return Ok(Some(checked.read_route()(to)));
                }
                self.refuse_time_no_wait_brings(checked)?;
                match waited {
                    Some(waited) if waited.passed_deadline() => {
                        return Err(DatabaseError::Budget(BudgetStop::Deadline));
                    }
                    // Refused with nothing waited for: a snapshot is being
                    // installed. No view is settled from before it is told
                    // until after it is over, so one settled now says it is
                    // over already, and one settled later wakes this wait:
                    // either way the fence looks again.
                    Some(waited) if waited.cut && !spent => {
                        self.await_closed_bound(
                            fence,
                            Some(waited),
                            checked.cancel.as_ref(),
                            checked.read_concern.after_ts,
                        )
                        .await?;
                        continue;
                    }
                    _ => {}
                }
            }
            // A leader handing its lead over still names itself: the read is
            // refused for the caller to retry, never sent back here.
            let elsewhere = node.current_leader().filter(|l| *l != node.node_id());
            return fence_refusal(refused, elsewhere, already_forwarded).map(Some);
        }
    }

    /// Fence a checked statement: the read preference and concern, then the
    /// causal position. A statement that needs the leader, on a member that
    /// knows who leads, is named for it unless it was routed once already.
    ///
    /// # Errors
    ///
    /// The fence's refusal: the wrong role, a stale replica, a timeout.
    pub async fn fence(
        &self,
        checked: Checked,
        already_forwarded: bool,
    ) -> Result<Admission, DatabaseError> {
        // One end for the read's whole wait, every stage below within it; a
        // wait whose end the clock cannot represent is refused before any.
        let waited = WaitEnd::of(checked.read_concern.readiness, checked.deadline)?;
        let Some(node) = self.node.as_ref() else {
            self.await_standalone(&checked, waited).await?;
            return Ok(Admission::Run(Box::new(self.admit_standalone(checked))));
        };
        // A statement reporting this member's live operations answers here:
        // what it reports lives on this member, and it reads no data a fence
        // would bring up to date, so no preference or lag sends it elsewhere.
        if checked.inspects_member {
            let mut admitted = self.admit_standalone(checked);
            admitted.served_by_leader = node.current_leader() == Some(node.node_id());
            admitted.applied_index = node.read_fence().applied_index();
            admitted.history = node.history();
            return Ok(Admission::Run(Box::new(admitted)));
        }
        // A write only the leader can take goes there before anything of it
        // runs here, whatever the read preference says: run here, it would be
        // refused by consensus after doing all its work. A member just
        // elected waits here for what the leaders before it committed: a
        // write that ran before that would be refused for its stale view.
        if checked.writes {
            match ready_leader(node, checked.deadline, checked.cancel.as_ref()).await? {
                Some(leader) if leader == node.node_id() => {}
                Some(leader) if !already_forwarded => return Ok(Admission::Forward(leader)),
                leader_id => return Err(DatabaseError::NotLeader { leader_id }),
            }
        }
        let mut fence = self.read_fence(node)?;
        #[cfg(feature = "stage-timing")]
        let applying = std::time::Instant::now();
        if let Some(settled) = self
            .apply_or_route(node, &mut fence, &checked, waited, already_forwarded)
            .await?
        {
            return Ok(settled);
        }
        let send_to = checked.read_route();
        #[cfg(feature = "stage-timing")]
        coordinode_storage::stage_timing::record("admit.apply", applying);
        // A member whose log has carried no closed bound yet proves nothing
        // complete, not even an empty store: every statement stands on a view
        // under that bound. A read that may be served elsewhere goes there
        // rather than wait for the first one; any other waits for it here,
        // within the same budget.
        #[cfg(feature = "stage-timing")]
        let bounding = std::time::Instant::now();
        if !fence.closed_bound_held() {
            if let Some(to) = unready_route(node, &fence, &checked, already_forwarded) {
                match fence.await_closed_bound(None).await {
                    Ok(()) => {}
                    Err(ReadFenceError::NotReady { .. }) => return Ok(send_to(to)),
                    Err(e) => return Err(fence_error(e)),
                }
            } else {
                self.refuse_time_no_wait_brings(&checked)?;
                self.await_closed_bound(
                    &mut fence,
                    waited,
                    checked.cancel.as_ref(),
                    checked
                        .read_concern
                        .after_ts
                        .or(checked.named_time.map(|at| at.ts)),
                )
                .await?;
            }
        }
        #[cfg(feature = "stage-timing")]
        coordinode_storage::stage_timing::record("admit.closed_bound", bounding);
        // A read at an exact time this member does not answer now, for not
        // holding all of it yet or having collected its history, goes to one
        // that may, by the rule for a member with no view at all; kept here,
        // it waits or is refused. No causal bound comes with one.
        if let (Some(at), Some(waited)) = (checked.named_time, waited)
            && !self.database()?.read().answers_time_now(at)
        {
            if let Some(to) = unready_route(node, &fence, &checked, already_forwarded) {
                return Ok(send_to(to));
            }
            self.await_named_time(at, waited, checked.cancel.as_ref())
                .await?;
        }
        let mut read_concern = checked.read_concern;
        // The caller's own minimum: the bound its token names, before the
        // causal wait turns a position into the bound its prefix needs.
        #[cfg(feature = "stage-timing")]
        let own_bound = read_concern.after_ts;
        #[cfg(feature = "stage-timing")]
        let causing = std::time::Instant::now();
        if read_concern.is_causal() {
            // A position becomes the commit timestamp bound its prefix needs,
            // which the database's view must reach; the position itself is
            // established here.
            let (after_ts, after_position) = (read_concern.after_ts, read_concern.after_position);
            // A member behind the bound with somewhere to send the read sends
            // it, once and before anything of it runs, rather than wait out
            // the budget here; a zero wait still goes. With nowhere to send
            // it, or once routed, the wait is spent here.
            let route = (!already_forwarded && !checked.writes)
                .then(|| behind_route(node, checked.read_preference))
                .flatten();
            if let Some(to) = route {
                match fence.await_causal(after_ts, after_position, None).await {
                    // A position is met once it is applied here; its commits
                    // may still be open, and no view holds them until they
                    // are closed. The leader closes them itself, before any
                    // follower learns of it, so it keeps its read. A bound no
                    // higher than the timestamp asked for is closed already:
                    // the call above found it so.
                    Ok(Some(bound))
                        if after_ts < Some(bound)
                            && !fence.locally_leads()
                            && fence
                                .complete_through()
                                .is_none_or(|through| through < bound) =>
                    {
                        return Ok(send_to(to));
                    }
                    Ok(bound) => read_concern.after_ts = bound,
                    Err(ReadFenceError::NotReady { .. }) => return Ok(send_to(to)),
                    Err(e) => return Err(fence_error(e)),
                }
            } else {
                // What the apply stage left of the wait: one budget for both.
                read_concern.after_ts = within_operation(waited, checked.cancel.as_ref(), |wait| {
                    fence.await_causal(after_ts, after_position, wait)
                })
                .await?;
            }
        } else if read_concern.level == ReadConcernLevel::Linearizable {
            // The barrier proved authority and applied the log through it;
            // what is left is a view holding that prefix, the same bound a
            // causal majority read meets, never an older cut.
            read_concern.level = ReadConcernLevel::Majority;
            let bound = within_deadline_and_cancel(
                checked.deadline,
                checked.cancel.as_ref(),
                fence.barrier_bound(),
            )
            .await?
            .map_err(fence_error)?;
            // That bound fixed, the view must close it as a causal read's
            // does: waited for within the one budget, refused once it ends.
            read_concern.after_ts = within_operation(waited, checked.cancel.as_ref(), |wait| {
                fence.await_causal(bound, None, wait)
            })
            .await?;
        }
        #[cfg(feature = "stage-timing")]
        coordinode_storage::stage_timing::record("admit.causal", causing);
        // A commit of the bound's prefix is applied through the log before
        // its writer withdraws its registration: the read waits out that
        // moment here, holding no thread, and the store then finds the bound
        // met, within the same wait as every stage before.
        // A durable read waits, besides, until the journal has synced the
        // bound.
        if let (Some(bound), Some(waited)) = (read_concern.after_ts, waited) {
            let durable = read_concern.level.is_durable();
            #[cfg(feature = "stage-timing")]
            let (holding, held_by) = (
                std::time::Instant::now(),
                self.in_flight_holder(bound, own_bound, durable),
            );
            self.await_in_flight_bound(bound, durable, waited, checked.cancel.as_ref())
                .await?;
            #[cfg(feature = "stage-timing")]
            coordinode_storage::stage_timing::record(held_by, holding);
        }
        let applied_index = fence.applied_index();
        let history = fence.history();
        let served_by_leader = fence.locally_leads();
        Ok(Admission::Run(Box::new(Admitted {
            read_concern,
            write_concern: checked.write_concern,
            vector_consistency: checked.vector_consistency,
            vector_build_wait: checked.vector_build_wait,
            query_memory_limit: checked.query_memory_limit,
            deadline: checked.deadline,
            cancel: checked.cancel,
            operation: checked.operation,
            writes: checked.writes,
            index_point_shape: checked.index_point_shape,
            applied_index,
            history,
            served_by_leader,
            read_as_of_ts: fence.as_of().unwrap_or(0),
        })))
    }

    /// Admit here a read whose forward ([`Admission::ForwardRead`]) was
    /// proven not sent: it waits what is left of its budget for its bound
    /// on this member and is never routed on.
    ///
    /// # Errors
    ///
    /// As [`Self::admit`]; a read still not ready is refused as such.
    pub async fn admit_unsent(
        &self,
        statement: impl Into<Submitted<'_>>,
        requested: &Requested,
        forward: &ReadForward,
    ) -> Result<Box<Admitted>, DatabaseError> {
        let mut requested = requested.clone();
        requested.readiness = forward.readiness;
        match self.admit(statement, &requested, true).await? {
            Admission::Run(admitted) => Ok(admitted),
            Admission::Forward(to) | Admission::ForwardRead(ReadForward { to, .. }) => {
                Err(DatabaseError::NotLeader {
                    leader_id: Some(to),
                })
            }
        }
    }

    /// Establish a transaction start's causal bound on this member's log, as
    /// a causal read's: met at once, after waiting as its `readiness` says,
    /// or refused as not ready. The wait ends with the start's `deadline` or
    /// `cancel`, as a read's does; an ordinary start with neither only
    /// checks its bound, never waiting for it without an end. For the first
    /// closed bound of a member, which its group closes by itself, it does
    /// wait.
    ///
    /// # Errors
    ///
    /// The read fence's refusal, as for a read; the deadline's or the
    /// cancel's outcome when either ends the wait.
    pub async fn await_start_bound(
        &self,
        after_ts: Option<u64>,
        level: Option<ReadConcernLevel>,
        readiness: Readiness,
        deadline: Option<Instant>,
        cancel: Option<&CancelFlag>,
    ) -> Result<(), DatabaseError> {
        // The group closes its first bound by itself, so this wait has an end
        // without a deadline too.
        let settling = WaitEnd::of(readiness, deadline)?;
        let readiness = match (readiness, deadline, cancel) {
            (Readiness::Await, None, None) => Readiness::Immediate,
            (readiness, ..) => readiness,
        };
        let waited = WaitEnd::of(readiness, deadline)?;
        // The start's own level, else this member's default, as the
        // transaction opens under it: a durable one views only what the
        // journal has synced, so its bound is met once that is synced too.
        let durable = match level {
            Some(level) => level.is_durable(),
            None => self.database()?.read().read_concern().is_durable(),
        };
        let Some(node) = self.node.as_ref() else {
            // Standalone, a start waits for its bound here, as a read does.
            return match (after_ts, waited) {
                (Some(after_ts), Some(waited)) => {
                    self.await_in_flight_bound(after_ts, durable, waited, cancel)
                        .await
                }
                _ => Ok(()),
            };
        };
        let mut fence = self.read_fence(node)?;
        // The view a start takes stands on the closed bound: a member whose
        // log has carried none yet waits for one first.
        self.await_closed_bound(&mut fence, settling, cancel, after_ts)
            .await?;
        let Some(after_ts) = after_ts else {
            return Ok(());
        };
        let bound = within_operation(waited, cancel, |wait| {
            fence.await_causal(Some(after_ts), None, wait)
        })
        .await?;
        // As for a read: the bound's commits withdraw their registration
        // after they are applied, and a durable start waits for their sync.
        match (bound, waited) {
            (Some(bound), Some(waited)) => {
                self.await_in_flight_bound(bound, durable, waited, cancel)
                    .await
            }
            _ => Ok(()),
        }
    }

    /// Wait, holding no thread, until `fence`'s member has a closed bound its
    /// trees serve, within `waited` and until `cancel` is thrown: what every
    /// view of data stands on. `after_ts` is the read's own bound, for the
    /// refusal to name.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::Budget`] when the operation's deadline or its cancel
    /// ends the wait; [`DatabaseError::ReadNotReady`] for an immediate read
    /// with no bound held.
    async fn await_closed_bound(
        &self,
        fence: &mut coordinode_raft::read_fence::ReadFence,
        waited: Option<WaitEnd>,
        cancel: Option<&CancelFlag>,
        after_ts: Option<u64>,
    ) -> Result<(), DatabaseError> {
        // An immediate read only checks.
        let until = waited.filter(|w| w.cut).map(|w| w.at);
        match within_deadline_and_cancel(None, cancel, fence.await_closed_bound(until)).await? {
            Ok(()) => Ok(()),
            Err(ReadFenceError::NotReady { .. })
                if waited.is_some_and(WaitEnd::passed_deadline) =>
            {
                Err(DatabaseError::Budget(BudgetStop::Deadline))
            }
            Err(ReadFenceError::NotReady { .. }) => Err(DatabaseError::ReadNotReady {
                requested: match after_ts {
                    Some(after_ts) => after_ts,
                    None => self.database()?.read().causal_receipt(),
                },
                ready_through: None,
            }),
            Err(e) => Err(fence_error(e)),
        }
    }

    /// Whether a view chosen at this member's closed bound has one to stand
    /// on now: always standalone, on a replicated member once its log has
    /// carried one. A start on a member without one waits in
    /// [`Self::await_start_bound`].
    pub fn closed_bound_held(&self) -> bool {
        self.node
            .as_ref()
            .is_none_or(|node| node.read_fence().closed_bound_held())
    }

    /// Whether a transaction start with the causal bound `after_ts` waits on
    /// the runtime before it opens here, in [`Self::await_start_bound`]: for
    /// that bound, or for the closed bound its view stands on.
    pub fn start_waits(&self, after_ts: Option<u64>) -> bool {
        self.needs_fence() && (after_ts.is_some() || !self.closed_bound_held())
    }

    /// The stage a wait for `bound` is timed under: nothing holding it (or
    /// only the first timestamp there is, which reports no position), the
    /// caller's own minimum (`own`, the bound its token names) holding it,
    /// or another commit stamped at or below the bound still on its way.
    #[cfg(feature = "stage-timing")]
    fn in_flight_holder(&self, bound: u64, own: Option<u64>, durable: bool) -> &'static str {
        let Ok(database) = self.database() else {
            return "admit.in_flight.none";
        };
        let through = database.read().causal_ready_through(bound, durable);
        // The first timestamp still holding the bound back.
        let holder = through.and_then(|through| through.checked_add(1));
        match (holder, durable) {
            (None, _) => "admit.in_flight.none",
            (Some(at), true) if Some(at) == own => "admit.durable.own",
            (Some(_), true) => "admit.durable.foreign",
            (Some(at), false) if Some(at) == own => "admit.in_flight.own",
            (Some(_), false) => "admit.in_flight.foreign",
        }
    }

    /// Wait, holding no thread, until no commit at or below `after_ts` is in
    /// flight here, and for a `durable` read until every journal entry at or
    /// below it is synced: until `waited` ends, and given up once `cancel` is
    /// thrown, each ending with its own outcome (a wait the operation's
    /// deadline cut ends as the deadline does). An immediate read waits for
    /// nothing: unless it is cancelled already, where its bound stands now is
    /// its answer.
    async fn await_in_flight_bound(
        &self,
        after_ts: u64,
        durable: bool,
        waited: WaitEnd,
        cancel: Option<&CancelFlag>,
    ) -> Result<(), DatabaseError> {
        let database = self.database()?;
        if !waited.cut {
            if cancel.is_some_and(CancelFlag::is_cancelled) {
                return Err(DatabaseError::Budget(BudgetStop::Cancelled));
            }
            // A bound held back by the first timestamp there is has nothing
            // ready to name; the choice of the view refuses that one.
            return match database.read().causal_ready_through(after_ts, durable) {
                None => Ok(()),
                through => Err(DatabaseError::ReadNotReady {
                    requested: after_ts,
                    ready_through: through,
                }),
            };
        }
        let met = database.read().causal_bound_met(after_ts, durable);
        let outcome = within_deadline_and_cancel(
            None,
            cancel,
            tokio::time::timeout_at(tokio::time::Instant::from_std(waited.at), met),
        )
        .await?;
        match outcome {
            Ok(()) => Ok(()),
            Err(_elapsed) => Err(DatabaseError::Budget(BudgetStop::Deadline)),
        }
    }

    /// Refuse, before a read kept here waits for this member's view, one at
    /// exactly a time that no wait brings to it ([`Database::awaits_time`]).
    /// A read another member may serve goes there first: what this member
    /// collected, that one can still hold.
    fn refuse_time_no_wait_brings(&self, checked: &Checked) -> Result<(), DatabaseError> {
        if let Some(at) = checked.named_time {
            self.database()?.read().awaits_time(at)?;
        }
        Ok(())
    }

    /// Wait, holding no thread, until this member holds all that a read at
    /// exactly `at` covers, until `waited` ends or `cancel` is thrown. An
    /// immediate read is left to the choice of its view, which refuses it.
    ///
    /// # Errors
    ///
    /// The refusal of a time no wait brings; [`DatabaseError::Budget`] when the
    /// operation's deadline or its cancel ends the wait.
    async fn await_named_time(
        &self,
        at: NamedTime,
        waited: WaitEnd,
        cancel: Option<&CancelFlag>,
    ) -> Result<(), DatabaseError> {
        if !waited.cut {
            return Ok(());
        }
        let held = {
            let database = self.database()?.read();
            if !database.awaits_time(at)? {
                return Ok(());
            }
            database.time_held(at)
        };
        within_deadline_and_cancel(Some(waited.at), cancel, held).await
    }

    /// Check and fence in one step.
    ///
    /// # Errors
    ///
    /// As [`Admitter::check`] and [`Admitter::fence`].
    pub async fn admit(
        &self,
        statement: impl Into<Submitted<'_>>,
        requested: &Requested,
        already_forwarded: bool,
    ) -> Result<Admission, DatabaseError> {
        #[cfg(feature = "stage-timing")]
        let checking = std::time::Instant::now();
        let checked = self.check(statement, requested)?;
        #[cfg(feature = "stage-timing")]
        coordinode_storage::stage_timing::record("admit.check", checking);
        self.fence(checked, already_forwarded).await
    }

    /// A router to `member` over this member's authenticated connection to
    /// it: the same one, and so the same session, for as long as the member
    /// is found at the same place under the same identity.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::PeerUnreachable`] when this member has no peers or
    /// no connection to `member`.
    pub fn router(&self, member: u64) -> Result<CommandRouter, DatabaseError> {
        let node = self
            .node
            .as_ref()
            .ok_or_else(|| DatabaseError::PeerUnreachable {
                member,
                message: "this node has no peers".to_owned(),
            })?;
        let Some(target) = node.member_target(member) else {
            return Err(DatabaseError::PeerUnreachable {
                member,
                message: "this node does not know how to reach it".to_owned(),
            });
        };
        let mut routers = self.routers.lock();
        if let Some((found, router)) = routers.get(&member)
            && *found == target
        {
            return Ok(router.clone());
        }
        let (target, channel) = CommandRouter::member_channel(node, member)?;
        let router = match node.admission() {
            Some(admission) => CommandRouter::stamped_by(member, channel, Arc::clone(admission)),
            None => CommandRouter::new(member, channel),
        };
        routers.insert(member, (target, router.clone()));
        Ok(router)
    }

    /// Whether this member knows where `member` is.
    pub fn knows_member(&self, member: u64) -> bool {
        self.node
            .as_ref()
            .is_some_and(|node| node.member_target(member).is_some())
    }

    /// Wait until this member knows where `member` is, at most `timeout`:
    /// woken as the membership it applies names the address. Whether it
    /// does; `false` at once standalone.
    pub async fn learn_member(&self, member: u64, timeout: Duration) -> bool {
        match self.node.as_ref() {
            Some(node) => node.wait_for_member_target(member, timeout).await,
            None => false,
        }
    }

    /// The member every command of a transaction runs at, the leader: `None`
    /// when it is this one, standalone or leading.
    ///
    /// # Errors
    ///
    /// The refusal a write gets during an election, when no member leads.
    pub fn transaction_leader(&self) -> Result<Option<u64>, DatabaseError> {
        let Some(node) = self.node.as_ref() else {
            return Ok(None);
        };
        match node.current_leader() {
            Some(leader) if leader == node.node_id() => Ok(None),
            Some(leader) => Ok(Some(leader)),
            None => Err(DatabaseError::NotLeader { leader_id: None }),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

/// The leader named by a failure that says this member cannot take the
/// write.
///
/// `None` for any other failure, and also during an election, when there is
/// no member to route to and the caller has to be told to try again.
pub fn leader_hint(err: &DatabaseError) -> Option<u64> {
    match err {
        DatabaseError::NotLeader { leader_id } => *leader_id,
        _ => None,
    }
}

/// The read fence's view of a read concern level: the same four levels,
/// checked before the statement runs.
fn fence_concern(level: ReadConcernLevel) -> FenceConcern {
    match level {
        ReadConcernLevel::Local => FenceConcern::Local,
        ReadConcernLevel::Majority => FenceConcern::Majority,
        ReadConcernLevel::Linearizable => FenceConcern::Linearizable,
        ReadConcernLevel::Snapshot => FenceConcern::Snapshot,
    }
}

/// What a statement the fence refused becomes, `leader` being the member
/// this one believes leads.
///
/// Rather than make every client learn the topology, the member that knows
/// who leads routes a statement that needs the leader there. Once routed, it
/// is answered rather than routed again: two members with stale hints would
/// otherwise trade it back and forth, so a member reached by a routed
/// statement it cannot run refuses it naming the leader it knows. With no
/// leader known the answer is the explicit no-leader refusal, which a client
/// retries after the election.
fn fence_refusal(
    err: ReadFenceError,
    leader: Option<u64>,
    already_forwarded: bool,
) -> Result<Admission, DatabaseError> {
    let needs_leader = matches!(
        err,
        ReadFenceError::NotLeader | ReadFenceError::LinearizableRequiresLeader
    );
    match leader {
        Some(leader) if needs_leader && !already_forwarded => Ok(Admission::Forward(leader)),
        // Routed once already: the refusal names the leader this member
        // knows, and the ingress decides what to do with it.
        leader_id if needs_leader => Err(DatabaseError::NotLeader { leader_id }),
        _ => Err(fence_error(err)),
    }
}

/// Wait for a causal bound through `wait_for`, which waits at most the
/// duration it is handed: what is left of the request's wait (`waited`, see
/// [`WaitEnd`]), and given up once `cancel` is thrown. A wait the deadline
/// cut short ends with the deadline's outcome, as the statement itself
/// would; one that ran its own course is refused as not ready. Neither is
/// answered below the bound.
async fn within_operation<T, F>(
    waited: Option<WaitEnd>,
    cancel: Option<&CancelFlag>,
    wait_for: impl FnOnce(Option<Duration>) -> F,
) -> Result<T, DatabaseError>
where
    F: std::future::Future<Output = Result<T, ReadFenceError>>,
{
    let end = waited;
    let waited = wait_for(waited.map(WaitEnd::left));
    let outcome = match cancel {
        Some(cancel) => tokio::select! {
            biased;
            () = cancel.thrown() => return Err(DatabaseError::Budget(BudgetStop::Cancelled)),
            outcome = waited => outcome,
        },
        None => waited.await,
    };
    match outcome {
        Err(ReadFenceError::NotReady { .. }) if end.is_some_and(WaitEnd::passed_deadline) => {
            Err(DatabaseError::Budget(BudgetStop::Deadline))
        }
        outcome => outcome.map_err(fence_error),
    }
}

/// The member a read this member is behind for goes to, from what the group
/// already knows, without probing anyone: the leader when the preference
/// permits it and this member knows it; for a read only a follower may
/// serve, another member it does not know to lead. A member cut off from its
/// group may know no leader: another voter then, which checks its own role
/// and view and never sends the read on. `None` when no other voter is known.
fn behind_route(node: &RaftNode, preference: ReadPreference) -> Option<u64> {
    let me = node.node_id();
    let leader = node.current_leader().filter(|&leader| leader != me);
    let other = |skip: Option<u64>| {
        node.voter_ids()
            .into_iter()
            .find(|&id| id != me && Some(id) != skip)
    };
    match preference {
        ReadPreference::Secondary => other(leader),
        // Only the leader may serve it: the leader itself waits for its own
        // bound, since no follower may take the read.
        ReadPreference::Primary => leader,
        ReadPreference::PrimaryPreferred
        | ReadPreference::SecondaryPreferred
        | ReadPreference::Nearest => leader.or_else(|| other(None)),
    }
}

/// Where a read goes that this member has no complete view for at all, its
/// log having closed nothing yet or a snapshot being installed: to a member
/// its preference permits, once ([`behind_route`]). `None` keeps it here: a
/// write, a read routed once already, and every read of the leader, which
/// closes its first bound itself and before any follower holds it.
fn unready_route(
    node: &RaftNode,
    fence: &coordinode_raft::read_fence::ReadFence,
    checked: &Checked,
    already_forwarded: bool,
) -> Option<u64> {
    if already_forwarded || checked.writes || fence.locally_leads() {
        return None;
    }
    // Only a leader answers a linearizable read, whatever the preference.
    let preference = match checked.read_concern.level {
        ReadConcernLevel::Linearizable => ReadPreference::Primary,
        _ => checked.read_preference,
    };
    behind_route(node, preference)
}

/// When a request's wait ends: fixed once, so every stage of a causal read
/// waits within the one deadline.
#[derive(Debug, Clone, Copy)]
struct WaitEnd {
    at: Instant,
    /// Whether the operation's deadline cut the wait: a wait that ends at
    /// the deadline answers with the deadline's outcome, not as not ready.
    cut: bool,
}

impl WaitEnd {
    /// When a read with `readiness` stops waiting, `deadline` being the
    /// statement's. An ordinary read waits to the deadline, which ends it as
    /// the deadline does; an immediate one checks readiness at once and is
    /// refused as not ready. Always `Some`; the option is what every stage
    /// takes.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::SettingsRefused`] when the monotonic clock cannot
    /// represent the wait's end, before anything waits.
    fn of(readiness: Readiness, deadline: Option<Instant>) -> Result<Option<Self>, DatabaseError> {
        let now = Instant::now();
        let (at, cut) = match (readiness, deadline) {
            (Readiness::Immediate, _) => (now, false),
            (Readiness::Await, Some(at)) => (at, true),
            // A statement without a time limit: only progress or its
            // cancellation ends the wait.
            (Readiness::Await, None) => (
                now.checked_add(crate::db::UNLIMITED_WAIT).ok_or_else(|| {
                    DatabaseError::SettingsRefused(
                        "an unlimited wait ends past what the clock can represent".to_owned(),
                    )
                })?,
                true,
            ),
        };
        Ok(Some(Self { at, cut }))
    }

    /// Whether the wait is over because the operation's deadline passed. A
    /// wait may end before that with its condition unmet, its member closing:
    /// that is not ready, not out of time.
    fn passed_deadline(self) -> bool {
        self.cut && Instant::now() >= self.at
    }

    /// What is left of the wait now.
    fn left(self) -> Duration {
        self.at.saturating_duration_since(Instant::now())
    }
}

/// Wait, holding no thread, until this member may run a write: it leads and
/// has applied what the leaders before it committed. For a write that does
/// not go through an [`Admitter`]; called before the database is locked.
///
/// # Errors
///
/// [`DatabaseError::NotLeader`], naming the leader this member knows, when it
/// does not lead or stops leading meanwhile; [`DatabaseError::Budget`] once
/// `deadline` passes or `cancel` is thrown.
pub async fn await_write_authority(
    node: &RaftNode,
    deadline: Option<Instant>,
    cancel: Option<&CancelFlag>,
) -> Result<(), DatabaseError> {
    match ready_leader(node, deadline, cancel).await? {
        Some(leader) if leader == node.node_id() => Ok(()),
        leader_id => Err(DatabaseError::NotLeader { leader_id }),
    }
}

/// [`RaftNode::ready_leader`] within the operation's `deadline` and `cancel`.
/// One that answers at once, as it does unless this member was just elected,
/// sets no timer.
async fn ready_leader(
    node: &RaftNode,
    deadline: Option<Instant>,
    cancel: Option<&CancelFlag>,
) -> Result<Option<u64>, DatabaseError> {
    use core::future::{Future as _, poll_fn};
    use core::task::Poll;

    let mut leader = core::pin::pin!(node.ready_leader());
    let at_once = poll_fn(|cx| Poll::Ready(leader.as_mut().poll(cx))).await;
    if let Poll::Ready(leader) = at_once {
        return Ok(leader);
    }
    within_deadline_and_cancel(deadline, cancel, leader).await
}

/// Run `step` until it ends, the operation's `deadline` passes or its `cancel`
/// is thrown, whichever comes first; the last two end it with their own
/// outcome.
async fn within_deadline_and_cancel<T>(
    deadline: Option<Instant>,
    cancel: Option<&CancelFlag>,
    step: impl std::future::Future<Output = T>,
) -> Result<T, DatabaseError> {
    let passed = async {
        match deadline {
            Some(at) => tokio::time::sleep_until(tokio::time::Instant::from_std(at)).await,
            None => std::future::pending().await,
        }
    };
    let thrown = async {
        match cancel {
            Some(cancel) => cancel.thrown().await,
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        biased;
        () = thrown => Err(DatabaseError::Budget(BudgetStop::Cancelled)),
        () = passed => Err(DatabaseError::Budget(BudgetStop::Deadline)),
        done = step => Ok(done),
    }
}

/// A read fence refusal in the library's error contract.
fn fence_error(err: ReadFenceError) -> DatabaseError {
    let message = err.to_string();
    let fence = |kind| DatabaseError::ReadFence { kind, message };
    match err {
        ReadFenceError::NotFollower
        | ReadFenceError::NotLeader
        | ReadFenceError::LinearizableRequiresLeader => fence(ReadFenceFailure::Role),
        ReadFenceError::StaleReplica { .. } => fence(ReadFenceFailure::Stale),
        ReadFenceError::Timeout { .. } | ReadFenceError::LeaseTimeout { .. } => {
            fence(ReadFenceFailure::Timeout)
        }
        ReadFenceError::NotReady { .. } => fence(ReadFenceFailure::NotReady),
        // The request names a position that cannot be compared here: a
        // refused setting, not a state of this member.
        refused @ (ReadFenceError::ForeignHistory { .. }
        | ReadFenceError::WaitUnrepresentable(_)) => {
            DatabaseError::SettingsRefused(refused.to_string())
        }
        ReadFenceError::Raft(e) => DatabaseError::Other(format!("Raft error: {e}")),
        // Named like a refused write: the same fields say why this member is
        // read-only and where the current reads are.
        ReadFenceError::ReadOnly(m) => DatabaseError::Mismatched(m),
    }
}
