//! The one path a Cypher statement takes from a client to the engine, shared
//! by the unary RPC and the session.
//!
//! A statement names some of its consistency settings and leaves the rest to
//! its session, then to the server's defaults. Resolving them, checking them,
//! fencing the read, waiting for a causal position, passing a statement this
//! node cannot serve to the leader and executing it all happen here, so a
//! client gets the same answer over either transport.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::writer::ReplicatedWriter;
use coordinode_core::graph::types::Value;
use coordinode_core::txn::command::StatementTimeout;
use coordinode_embed::db::{AdmittedRun, CypherResult};
pub(crate) use coordinode_embed::replication::admission::{
    Admission, Admitted, Checked, ReadForward, Requested, Submitted, leader_hint,
};
use coordinode_embed::replication::admission::{AdmissionDefaults, Admitter};
pub(crate) use coordinode_embed::replication::executor::columns_and_values;
use coordinode_embed::replication::routing::{
    CheckedRoutingLimits, CommandRouter, CommandSlots, RoutedAnswer, RoutedRows, RoutedStatement,
};
use coordinode_embed::{Database, DatabaseError};
use coordinode_query::advisor::source::SourceContext;
use coordinode_raft::cluster::RaftNode;
// no-std: spin::RwLock (drop-in).
use parking_lot::RwLock;

use crate::config::StatementDefaults;

/// Resolves, checks, fences and runs Cypher statements. The database that
/// runs a statement records it for the advisor, at the client's call site.
///
/// Cheap to clone: every part is shared, so the unary service and the session
/// hold the same database, consensus node and defaults. A statement
/// passed to the leader goes over the consensus node's peer connections. The
/// checks and the fence are the library's, the ones an embedded member runs.
#[derive(Clone)]
pub struct StatementExecutor {
    writer: Arc<ReplicatedWriter>,
    admitter: Admitter,
    /// Statements running at least this long are logged; `None` logs none.
    slow_query: Option<Duration>,
    /// The member's slots every command runs in, whichever way it arrives.
    slots: CommandSlots,
    /// How long a statement that names no timeout, on a session that set
    /// none, may run, in milliseconds; 0 sets no limit. Shared by every
    /// clone, so a change reaches the next statement of every session.
    statement_timeout_ms: Arc<std::sync::atomic::AtomicU64>,
    /// The query metrics' handles, shared by every clone.
    metrics: Arc<QueryMetrics>,
    /// Who the client requests of this executor act as, chosen by the
    /// deployment.
    access: Arc<crate::client_access::ClientAccess>,
    /// Who this executor's statements act as: the principal of the request
    /// or session bound to its namespace, or explicitly chosen full trust;
    /// `None` until a request under principal access binds it.
    actor: Option<coordinode_core::txn::command::ActingContext>,
    /// Told the causal bound of each transaction start that has to wait for
    /// it, as the wait begins: a test then knows the start is waiting.
    #[cfg(test)]
    start_waiting: Option<tokio::sync::mpsc::UnboundedSender<u64>>,
    /// Told the causal bound of each statement of a session whose fence has
    /// to wait, as the wait begins.
    #[cfg(test)]
    statement_waiting: Option<tokio::sync::mpsc::UnboundedSender<u64>>,
    /// Told when a unary statement is handed to the blocking pool: a test then
    /// knows it waits there for a thread.
    #[cfg(test)]
    pool_queued: Option<tokio::sync::mpsc::UnboundedSender<()>>,
    /// Counts the tasks a unary statement actually puts on the blocking
    /// pool, apart from the statements handed to one already there.
    #[cfg(test)]
    pool_spawned: Arc<std::sync::atomic::AtomicUsize>,
    /// Where a statement stops as it starts to execute, until the test lets
    /// it on, its cancel is thrown or its deadline passes: a wait like any
    /// other a read meets, marked as one that may block.
    #[cfg(test)]
    stop: Option<Arc<tests::Stop>>,
    /// Where the rest of a read that stopped in place stops as it starts on
    /// the pool, until the test lets it on.
    #[cfg(test)]
    rest_stop: Option<Arc<tests::Stop>>,
}

/// `wait`, telling `waiting` the causal `bound` it is for once it is first
/// polled without an outcome: one that ends at once tells nothing.
#[cfg(test)]
async fn telling_when_it_waits<T>(
    waiting: Option<&tokio::sync::mpsc::UnboundedSender<u64>>,
    bound: Option<u64>,
    wait: impl Future<Output = T>,
) -> T {
    let mut wait = std::pin::pin!(wait);
    let mut untold = waiting.zip(bound);
    std::future::poll_fn(|cx| {
        let polled = wait.as_mut().poll(cx);
        if polled.is_pending()
            && let Some((waiting, bound)) = untold.take()
        {
            // A test that stopped listening needs no word.
            waiting.send(bound).ok();
        }
        polled
    })
    .await
}

impl StatementExecutor {
    /// How many clones of this executor are alive, itself included: a test
    /// sees what a finished call still holds.
    #[cfg(test)]
    pub(crate) fn clones(&self) -> usize {
        Arc::strong_count(&self.metrics)
    }

    /// An executor over `database`, standalone, with the built-in defaults,
    /// for one trust domain: every request acts with explicitly chosen full
    /// trust, as for an embedding host that answers for all its callers.
    pub fn new(database: Arc<RwLock<Database>>) -> Self {
        Self {
            admitter: Admitter::new(Arc::clone(&database)),
            writer: Arc::new(ReplicatedWriter::new(database)),
            slow_query: Some(DEFAULT_SLOW_QUERY),
            slots: CheckedRoutingLimits::default().command_slots(),
            statement_timeout_ms: default_statement_timeout(),
            metrics: Arc::default(),
            access: Arc::new(crate::client_access::ClientAccess::Trusted),
            actor: Some(coordinode_core::txn::command::ActingContext::Trusted),
            #[cfg(test)]
            start_waiting: None,
            #[cfg(test)]
            pool_queued: None,
            #[cfg(test)]
            statement_waiting: None,
            #[cfg(test)]
            pool_spawned: Arc::default(),
            #[cfg(test)]
            stop: None,
            #[cfg(test)]
            rest_stop: None,
        }
    }

    /// Stop every statement at `stop` as it starts to execute.
    #[cfg(test)]
    pub(crate) fn stopping_at(mut self, stop: Arc<tests::Stop>) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Stop the rest of every read that stopped in place at `stop` as it
    /// starts on the pool.
    #[cfg(test)]
    pub(crate) fn stopping_rests_at(mut self, stop: Arc<tests::Stop>) -> Self {
        self.rest_stop = Some(stop);
        self
    }

    /// How many tasks unary statements have put on the blocking pool.
    #[cfg(test)]
    pub(crate) fn pool_spawned(&self) -> &Arc<std::sync::atomic::AtomicUsize> {
        &self.pool_spawned
    }

    /// Tell `queued` each time a unary statement is handed to the blocking
    /// pool.
    #[cfg(test)]
    pub(crate) fn telling_pool_queued(
        mut self,
        queued: tokio::sync::mpsc::UnboundedSender<()>,
    ) -> Self {
        self.pool_queued = Some(queued);
        self
    }

    /// Who is told when a unary statement is handed to the blocking pool.
    #[cfg(test)]
    pub(crate) fn pool_queued(&self) -> Option<tokio::sync::mpsc::UnboundedSender<()>> {
        self.pool_queued.clone()
    }

    /// Tell `waiting` the causal bound of each transaction start that has to
    /// wait for it, once its wait begins.
    #[cfg(test)]
    pub(crate) fn telling_start_waits(
        mut self,
        waiting: tokio::sync::mpsc::UnboundedSender<u64>,
    ) -> Self {
        self.start_waiting = Some(waiting);
        self
    }

    /// Tell `waiting` the causal bound of each autonomous statement of a
    /// session whose fence has to wait, once its wait begins.
    #[cfg(test)]
    pub(crate) fn telling_statement_waits(
        mut self,
        waiting: tokio::sync::mpsc::UnboundedSender<u64>,
    ) -> Self {
        self.statement_waiting = Some(waiting);
        self
    }

    /// An executor over the databases a member serves: its own, and a
    /// session of each further namespace a client names, started beside the
    /// member as it opens. Client requests act as `access` says.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::NotServing`] before the member serves.
    pub(crate) fn serving(
        served: coordinode_embed::replication::ServedDatabase,
        access: Arc<crate::client_access::ClientAccess>,
    ) -> Result<Self, DatabaseError> {
        let database = Arc::clone(served.get().ok_or(DatabaseError::NotServing)?);
        Ok(Self {
            admitter: Admitter::serving(served),
            writer: Arc::new(ReplicatedWriter::new(database)),
            slow_query: Some(DEFAULT_SLOW_QUERY),
            slots: CheckedRoutingLimits::default().command_slots(),
            statement_timeout_ms: default_statement_timeout(),
            metrics: Arc::default(),
            // Under principal access, bound to a request's principal with
            // `bound_as` before any statement runs; never inferred.
            actor: match *access {
                crate::client_access::ClientAccess::Trusted => {
                    Some(coordinode_core::txn::command::ActingContext::Trusted)
                }
                crate::client_access::ClientAccess::Principals(_) => None,
            },
            access,
            #[cfg(test)]
            start_waiting: None,
            #[cfg(test)]
            statement_waiting: None,
            #[cfg(test)]
            pool_queued: None,
            #[cfg(test)]
            pool_spawned: Arc::default(),
            #[cfg(test)]
            stop: None,
            #[cfg(test)]
            rest_stop: None,
        })
    }

    /// This executor bound to the namespace a client session named: every
    /// statement of the session runs there. A tenant-data session names its
    /// namespace explicitly, however many the deployment holds; none is
    /// derived from the catalog. The settings, slots and consensus node are
    /// shared.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::NamespaceRequired`] when the session named none;
    /// [`DatabaseError::UnknownNamespace`] for a namespace the deployment
    /// does not hold.
    pub fn in_namespace(&self, namespace: Option<&str>) -> Result<Self, DatabaseError> {
        let namespace = namespace.ok_or(DatabaseError::NamespaceRequired)?;
        let binding = self.admitter.bind_namespace(namespace)?;
        // The writer and the admitter are bound together, so the same live
        // database (the member's own included, whose scope its registry
        // keeps) needs no new binding.
        if Arc::ptr_eq(binding.database(), self.writer.database()) {
            return Ok(self.clone());
        }
        // Admitted where they run: a statement's causal wait is for the
        // commits its namespace's view can see.
        let writer = Arc::new(ReplicatedWriter::new(Arc::clone(binding.database())));
        Ok(Self {
            admitter: self.admitter.in_namespace(binding),
            writer,
            ..self.clone()
        })
    }

    /// What a client request acts as: its connection's verified client
    /// certificate or the API key its metadata carries, as the deployment's
    /// access requires.
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` under principal access for a request that proves no
    /// principal.
    pub(crate) fn authenticate<T>(
        &self,
        request: &tonic::Request<T>,
    ) -> Result<crate::client_access::Authenticated, tonic::Status> {
        self.access.authenticate_request(request)
    }

    /// This executor bound to `namespace`, a client request or session
    /// names, acting as `authenticated` there: every statement, transaction
    /// and routed command it runs carries that context.
    ///
    /// # Errors
    ///
    /// As [`Self::in_namespace`].
    pub(crate) fn bound_as(
        &self,
        namespace: &str,
        authenticated: &crate::client_access::Authenticated,
    ) -> Result<Self, DatabaseError> {
        let mut bound = self.in_namespace(Some(namespace))?;
        bound.actor = Some(authenticated.acting(namespace));
        Ok(bound)
    }

    /// Who this executor's statements act as.
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` for an executor no request bound to a principal
    /// under principal access: it runs nothing.
    pub(crate) fn actor(
        &self,
    ) -> Result<&coordinode_core::txn::command::ActingContext, tonic::Status> {
        self.actor.as_ref().ok_or_else(|| {
            tonic::Status::unauthenticated("the request is bound to no verified principal")
        })
    }

    /// The name of the namespace this executor's statements run in.
    pub(crate) fn namespace(&self) -> String {
        self.writer.database().read().namespace().to_owned()
    }

    /// Run commands in `slots`, the member's: the ones its peers' routed
    /// commands take theirs from too.
    pub fn with_command_slots(mut self, slots: CommandSlots) -> Self {
        self.slots = slots;
        self
    }

    /// The member's slots every command runs in.
    pub(crate) fn command_slots(&self) -> &CommandSlots {
        &self.slots
    }

    /// Log statements that run at least `threshold`; `None` logs none.
    pub fn with_slow_query_threshold(mut self, threshold: Option<Duration>) -> Self {
        self.slow_query = threshold;
        self
    }

    /// Fence reads and route statements through this consensus node.
    pub fn with_raft_node(mut self, raft_node: Arc<RaftNode>) -> Self {
        self.admitter = self.admitter.with_node(raft_node);
        self
    }

    /// Resolve a setting a statement and its session left out with these.
    pub fn with_statement_defaults(mut self, defaults: StatementDefaults) -> Self {
        self.admitter = self.admitter.with_defaults(AdmissionDefaults {
            read_concern: defaults.read_concern,
            read_preference: defaults.read_preference,
        });
        self.set_statement_timeout(defaults.statement_timeout);
        self
    }

    /// How long a statement that names no timeout, on a session that set
    /// none, may run from now on. Statements already running keep theirs.
    pub fn set_statement_timeout(&self, timeout: StatementTimeout) {
        self.statement_timeout_ms
            .store(timeout.as_millis(), std::sync::atomic::Ordering::Relaxed);
    }

    /// How long a statement that names no timeout, on a session that set
    /// none, may run.
    pub fn statement_timeout(&self) -> StatementTimeout {
        StatementTimeout::from_millis(
            self.statement_timeout_ms
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// When a statement received at `received` must end: its own timeout, or
    /// this server's when it names none, counted from its receipt, or an
    /// earlier `transport` deadline. `None` when neither limits it.
    pub(crate) fn statement_deadline(
        &self,
        received: Instant,
        named: Option<StatementTimeout>,
        transport: Option<Instant>,
    ) -> Option<Instant> {
        let own = named
            .unwrap_or_else(|| self.statement_timeout())
            .limit()
            // A limit past what the clock can name limits nothing.
            .and_then(|limit| received.checked_add(limit));
        match (own, transport) {
            (Some(own), Some(transport)) => Some(own.min(transport)),
            (own, transport) => own.or(transport),
        }
    }

    /// The database statements run against.
    pub fn database(&self) -> &Arc<RwLock<Database>> {
        self.writer.database()
    }

    /// The history this member's log positions count entries of; `None`
    /// outside a cluster.
    pub(crate) fn history(&self) -> Option<coordinode_core::txn::read_concern::HistoryId> {
        self.admitter.history()
    }

    /// Establish a transaction start's causal bound on this member's log;
    /// see [`coordinode_embed::replication::admission::Admitter::await_start_bound`].
    pub(crate) async fn await_start_bound(
        &self,
        after_ts: Option<u64>,
        level: Option<coordinode_core::txn::read_concern::ReadConcernLevel>,
        readiness: coordinode_core::txn::read_concern::Readiness,
        deadline: Option<Instant>,
        cancel: Option<&coordinode_core::budget::CancelFlag>,
    ) -> Result<(), DatabaseError> {
        let wait = self
            .admitter
            .await_start_bound(after_ts, level, readiness, deadline, cancel);
        #[cfg(test)]
        let wait = telling_when_it_waits(self.start_waiting.as_ref(), after_ts, wait);
        wait.await
    }

    /// Whether a fence has to wait on the consensus node, which needs a
    /// runtime; outside a cluster a statement is admitted without waiting.
    pub(crate) fn needs_fence(&self) -> bool {
        self.admitter.needs_fence()
    }

    /// The consensus node statements are fenced through; `None` outside a
    /// group.
    pub(crate) fn node(&self) -> Option<&Arc<RaftNode>> {
        self.admitter.node()
    }

    /// Whether a transaction start with a causal bound `after_ts` has to
    /// wait on the runtime before it opens: for its bound, or for the
    /// closed bound its view stands on.
    pub(crate) fn start_waits(&self, after_ts: Option<u64>) -> bool {
        self.admitter.start_waits(after_ts)
    }

    /// Resolve `requested` against the defaults and refuse a combination
    /// that cannot be served, before anything waits or runs.
    pub(crate) fn check<'a>(
        &self,
        statement: impl Into<Submitted<'a>>,
        requested: &Requested,
    ) -> Result<Checked, DatabaseError> {
        self.admitter.check(statement, requested)
    }

    /// Admit a checked statement without a fence: the standalone case.
    pub(crate) fn admit_standalone(&self, checked: Checked) -> Admitted {
        self.admitter.admit_standalone(checked)
    }

    /// Fence a checked statement. A statement that needs the leader, on a
    /// node that knows who leads, is passed there unless it was passed once
    /// already.
    pub(crate) async fn fence(
        &self,
        checked: Checked,
        already_forwarded: bool,
    ) -> Result<Admission, DatabaseError> {
        #[cfg(test)]
        let bound = checked.causal_bound();
        let fenced = self.admitter.fence(checked, already_forwarded);
        #[cfg(test)]
        let fenced = telling_when_it_waits(self.statement_waiting.as_ref(), bound, fenced);
        fenced.await
    }

    /// Check and fence in one step.
    pub(crate) async fn admit(
        &self,
        statement: impl Into<Submitted<'_>>,
        requested: &Requested,
        already_forwarded: bool,
    ) -> Result<Admission, DatabaseError> {
        self.admitter
            .admit(statement, requested, already_forwarded)
            .await
    }

    /// Admit here a read whose forward was proven not sent, waiting what is
    /// left of its budget; never routed on.
    pub(crate) async fn admit_unsent(
        &self,
        statement: impl Into<Submitted<'_>>,
        requested: &Requested,
        forward: &ReadForward,
    ) -> Result<Box<Admitted>, DatabaseError> {
        self.admitter
            .admit_unsent(statement, requested, forward)
            .await
    }

    /// Run an admitted statement to completion, or hand back its parameters
    /// when it must be admitted again. Blocking: a write commits through
    /// consensus here.
    pub(crate) fn execute(
        &self,
        query: &str,
        params: Option<HashMap<String, Value>>,
        source: Option<&SourceContext>,
        admitted: &Admitted,
    ) -> Result<StatementRun, DatabaseError> {
        self.execute_with(query, params, source, &self.acting_options(admitted)?)
    }

    /// The options `admitted` runs under, acting as this executor's context.
    ///
    /// # Errors
    ///
    /// An executor no request bound to a principal under principal access:
    /// a service ran a statement before binding it, and nothing runs.
    fn acting_options(
        &self,
        admitted: &Admitted,
    ) -> Result<coordinode_embed::db::StatementOptions, DatabaseError> {
        let mut options = admitted.options();
        options.actor = Some(self.actor.clone().ok_or_else(|| {
            DatabaseError::Other("a statement reached no verified principal".into())
        })?);
        Ok(options)
    }

    /// Whether `admitted` starts in place on the calling worker rather than
    /// on the blocking pool: a read shaped as an exact index read, served
    /// here, on a runtime whose other tasks another thread can take over.
    /// Every other plan is heavy before it starts and goes to the pool. A
    /// write commits through consensus and waits for it, so it never does.
    pub(crate) fn runs_in_place(&self, admitted: &Admitted) -> bool {
        !admitted.writes && admitted.index_point_shape && super::in_place::available()
    }

    /// The first step of [`Self::execute`], in place on the calling worker:
    /// where the read would block, the worker's other tasks move to another
    /// thread first, and work the step does not bound is not started but
    /// handed back as the rest. A read cancelled before it starts does not
    /// start.
    pub(crate) fn execute_in_place(
        &self,
        query: &str,
        params: Option<HashMap<String, Value>>,
        source: Option<&SourceContext>,
        admitted: &Admitted,
    ) -> Result<coordinode_embed::db::FirstStep, DatabaseError> {
        if admitted.cancel.as_ref().is_some_and(|c| c.is_cancelled()) {
            return Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled,
            ));
        }
        super::in_place::run(|| self.first_step(query, params, source, admitted))
    }

    /// The first step of [`Self::execute`] on the calling thread: work the
    /// step does not bound is not started but handed back as the rest.
    pub(crate) fn first_step(
        &self,
        query: &str,
        params: Option<HashMap<String, Value>>,
        source: Option<&SourceContext>,
        admitted: &Admitted,
    ) -> Result<coordinode_embed::db::FirstStep, DatabaseError> {
        let options = self.acting_options(admitted)?;
        #[cfg(test)]
        if let Some(stop) = &self.stop {
            stop.wait(&options)?;
        }
        // A step that stopped is observed when its rest has run.
        self.observed(
            query,
            || {
                self.writer
                    .execute_first_step(query, params, source, &options)
            },
            |stepped| match stepped {
                coordinode_embed::db::FirstStep::Done(result) => Some(result),
                coordinode_embed::db::FirstStep::Rest(_) => None,
            },
        )
    }

    /// Run the rest of a statement whose first step stopped, where long work
    /// runs: on the blocking pool.
    pub(crate) fn run_rest(
        &self,
        query: &str,
        rest: coordinode_embed::db::StatementRest,
        admitted: &Admitted,
    ) -> Result<CypherResult, DatabaseError> {
        // Cancelled while it waited for a thread: it does not start.
        if admitted.cancel.as_ref().is_some_and(|c| c.is_cancelled()) {
            return Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled,
            ));
        }
        #[cfg(test)]
        rests_support::RESTS_RUN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        #[cfg(test)]
        if let Some(stop) = &self.rest_stop {
            stop.wait(&admitted.options())?;
        }
        self.observed(
            query,
            || self.writer.run_rest(rest, admitted.deadline),
            answered,
        )
    }

    /// [`Self::execute`] for a statement another member routed here, acting
    /// for the caller it names: its commits are applied only where that
    /// principal holds the rights, as on the member it came through.
    pub(crate) fn execute_routed(
        &self,
        actor: &coordinode_core::txn::command::ActingContext,
        query: &str,
        params: Option<HashMap<String, Value>>,
        source: Option<&SourceContext>,
        admitted: &Admitted,
    ) -> Result<StatementRun, DatabaseError> {
        let options = coordinode_embed::db::StatementOptions {
            actor: Some(actor.clone()),
            ..admitted.options()
        };
        self.execute_with(query, params, source, &options)
    }

    fn execute_with(
        &self,
        query: &str,
        params: Option<HashMap<String, Value>>,
        source: Option<&SourceContext>,
        options: &coordinode_embed::db::StatementOptions,
    ) -> Result<StatementRun, DatabaseError> {
        #[cfg(test)]
        if let Some(stop) = &self.stop {
            stop.wait(options)?;
        }
        // One handed back is observed when it has run.
        self.observed(
            query,
            || self.writer.execute(query, params, source, options),
            |ran| match ran {
                AdmittedRun::Done(result) => Some(result),
                AdmittedRun::AdmitAgain(_) => None,
            },
        )
    }
}

/// What a whole run of an admitted statement came to: its answer, or its
/// parameters when it must be admitted again.
pub(crate) type StatementRun = AdmittedRun<CypherResult, Option<HashMap<String, Value>>>;

/// A statement's answer, which a whole run always has.
fn answered(result: &CypherResult) -> Option<&CypherResult> {
    Some(result)
}

impl StatementExecutor {
    /// Run `run` as one statement's work, counted among the active ones and,
    /// once `answer` finds its answer in the outcome, observed by its kind
    /// and time and logged when slow. An outcome with no answer yet (a first
    /// step that stopped) is observed by the run that answers.
    fn observed<T>(
        &self,
        query: &str,
        run: impl FnOnce() -> Result<T, DatabaseError>,
        answer: fn(&T) -> Option<&CypherResult>,
    ) -> Result<T, DatabaseError> {
        let started = Instant::now();
        let active = self.metrics.active();
        active.increment(1.0);
        let result = run();
        active.decrement(1.0);
        // A statement that committed writes reports where they landed; one
        // that did not is a read.
        let (kind, rows) = match &result {
            Ok(outcome) => match answer(outcome) {
                Some(r) if r.commit_ts().is_some() => (QueryKind::Write, Some(r.rows.len())),
                Some(r) => (QueryKind::Read, Some(r.rows.len())),
                None => return result,
            },
            Err(_) => (QueryKind::Failed, None),
        };
        self.observe_query(kind, started);
        log_if_slow(self.slow_query, query, kind, started.elapsed(), rows);
        result
    }

    /// Run `statement` at `member` and return its answer.
    ///
    /// A client keeps working through whichever member it reached: a
    /// statement this member cannot run, and every command of a
    /// transaction, goes to the leader, and the answer comes back as this
    /// member's own. The responses of a member that does not lead name
    /// the leader, so a client that cares moves there.
    pub(crate) async fn route(
        &self,
        member: u64,
        statement: RoutedStatement,
    ) -> Result<RoutedAnswer, DatabaseError> {
        self.router(member)?.execute(statement).await
    }

    /// Run `statement` at `member` and return its rows as they arrive, held
    /// back by the member's bounded queue until the caller takes them.
    pub(crate) async fn route_rows(
        &self,
        member: u64,
        statement: RoutedStatement,
    ) -> Result<RoutedRows, DatabaseError> {
        self.router(member)?.execute_rows(statement).await
    }

    /// A router to `member` over this node's authenticated connection to it.
    pub(crate) fn router(&self, member: u64) -> Result<CommandRouter, DatabaseError> {
        self.admitter.router(member)
    }

    /// The member every command of a transaction runs at, the leader: `None`
    /// when it is this one, standalone or leading.
    ///
    /// # Errors
    ///
    /// The refusal a write gets during an election, when no member leads.
    pub(crate) fn transaction_leader(&self) -> Result<Option<u64>, DatabaseError> {
        self.admitter.transaction_leader()
    }
}

/// How many nodes handled this request: 0 local, 1 forwarded, 2+ scattered.
pub(crate) const HOPS_HEADER: &str = "x-coordinode-hops";

/// What a finished statement was, as the query metrics count it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QueryKind {
    /// It read and committed nothing.
    Read,
    /// It committed writes of its own.
    Write,
    /// It failed.
    Failed,
}

impl QueryKind {
    fn label(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::Failed => "failed",
        }
    }

    /// Its slot in [`QueryMetrics::kinds`].
    fn index(self) -> usize {
        match self {
            Self::Read => 0,
            Self::Write => 1,
            Self::Failed => 2,
        }
    }
}

/// The duration and count handles of one [`QueryKind`].
struct KindHandles {
    duration: metrics::Histogram,
    total: metrics::Counter,
}

/// The query metrics' handles, each resolved on its first use through the
/// recorder in effect then, so a statement records into them without
/// looking its series up by name and labels again.
#[derive(Default)]
struct QueryMetrics {
    active: std::sync::OnceLock<metrics::Gauge>,
    kinds: [std::sync::OnceLock<KindHandles>; 3],
    errors: std::sync::OnceLock<metrics::Counter>,
}

impl QueryMetrics {
    fn active(&self) -> &metrics::Gauge {
        self.active
            .get_or_init(|| metrics::gauge!("coordinode_query_active"))
    }

    fn kind(&self, kind: QueryKind) -> &KindHandles {
        self.kinds[kind.index()].get_or_init(|| {
            let label = kind.label();
            KindHandles {
                duration: metrics::histogram!("coordinode_query_duration_seconds", "type" => label),
                total: metrics::counter!("coordinode_query_total", "type" => label),
            }
        })
    }

    fn errors(&self) -> &metrics::Counter {
        self.errors
            .get_or_init(|| metrics::counter!("coordinode_query_errors_total"))
    }
}

/// How long a statement runs before it is logged as slow, unless the
/// configuration names another bound.
pub const DEFAULT_SLOW_QUERY: Duration = Duration::from_millis(100);

/// A fresh setting holding the built-in statement timeout.
fn default_statement_timeout() -> Arc<std::sync::atomic::AtomicU64> {
    Arc::new(std::sync::atomic::AtomicU64::new(
        crate::config::statement_defaults::DEFAULT_STATEMENT_TIMEOUT.as_millis(),
    ))
}

/// The most of a statement's text a slow-statement line carries.
const SLOW_QUERY_TEXT_LIMIT: usize = 2048;

/// Log `query` when it ran for `elapsed` and that is at least `threshold`:
/// its kind, duration, rows returned and text (cut at a character boundary
/// past [`SLOW_QUERY_TEXT_LIMIT`] bytes). Parameter values are not logged.
pub(crate) fn log_if_slow(
    threshold: Option<Duration>,
    query: &str,
    kind: QueryKind,
    elapsed: Duration,
    rows: Option<usize>,
) {
    let Some(threshold) = threshold else {
        return;
    };
    if elapsed < threshold {
        return;
    }
    let mut end = query.len().min(SLOW_QUERY_TEXT_LIMIT);
    while !query.is_char_boundary(end) {
        end -= 1;
    }
    tracing::info!(
        target: "coordinode::slow_query",
        kind = kind.label(),
        duration_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
        rows,
        truncated = end < query.len(),
        query = &query[..end],
        "slow statement"
    );
}

impl StatementExecutor {
    /// Count a statement that started at `started` in the query metrics.
    pub(crate) fn observe_query(&self, kind: QueryKind, started: Instant) {
        let handles = self.metrics.kind(kind);
        handles.duration.record(started.elapsed().as_secs_f64());
        handles.total.increment(1);
        if kind == QueryKind::Failed {
            self.metrics.errors().increment(1);
        }
    }
}

/// The metadata of a read-only member's refusal: both versions, what its
/// reads are as of, and the leader to retry at when known.
pub(crate) fn mismatch_metadata(
    m: &coordinode_core::version::Mismatch,
) -> Vec<(&'static str, String)> {
    let mut metadata = vec![
        ("member_engine_format", m.own.engine.to_string()),
        ("member_host_epoch", m.own.host_epoch.to_string()),
        ("group_engine_format", m.group.engine.to_string()),
        ("group_host_epoch", m.group.host_epoch.to_string()),
        ("behind", m.behind.to_string()),
        ("as_of_ts", m.as_of.to_string()),
    ];
    if let Some((id, addr)) = &m.leader {
        metadata.push(("leader_id", id.to_string()));
        metadata.push(("leader_addr", addr.clone()));
    }
    metadata
}

/// What tests observe of the rests of reads that stopped in place.
#[cfg(test)]
pub(crate) mod rests_support {
    use std::sync::atomic::AtomicUsize;

    /// Rests that started on the blocking pool.
    pub(crate) static RESTS_RUN: AtomicUsize = AtomicUsize::new(0);
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
pub(crate) mod tests;
