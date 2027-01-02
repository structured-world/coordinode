//! Embedded database: open CoordiNode storage, execute queries in-process.
//!
//! `Database::open` uses the local, non-replicated operating mode. The optional
//! `replication` module lets an embedding host run a member of a replicated
//! group and transition an existing local store into that mode.

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use coordinode_core::graph::intern::{FieldInterner, FieldRegistrar};
use coordinode_core::graph::node::{NodeId, NodeIdAllocator};
use coordinode_core::graph::types::VectorConsistencyMode;
use coordinode_core::txn::proposal::{ProposalIdGenerator, fresh_proposal_id_base};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_query::advisor::nplus1::NPlus1Detector;
use coordinode_query::advisor::{AdvisorContext, DismissedSet, QueryRegistry, SourceContext};
use coordinode_query::executor::row::Row;
use coordinode_query::executor::runner::{
    AdaptiveConfig, ExecutionContext, ExecutionError, ExtensionHandler, ExtensionRegistry,
    FeedbackCache, NamedTime, ScanPaging, WriteStats, execute, execute_no_commit,
};
use coordinode_query::frontend::{CypherFrontend, QueryFrontend};
use coordinode_query::planner;
use coordinode_query::procedure::{Procedure, ProcedureError, ProcedureRegistry};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::local_pipeline::OwnedLocalProposalPipeline;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::TransactionState;

/// Outcome of a Cypher execution: result rows plus mutation statistics. Used
/// by [`Database::execute_cypher_full`] so callers (notably the gRPC server)
/// can surface real mutation counts in their response stats.
#[derive(Debug, Clone)]
pub struct CypherResult {
    pub rows: Vec<Row>,
    pub write_stats: WriteStats,
}

impl CypherResult {
    /// The timestamp this statement's writes landed at, when it committed on
    /// its own. `None` for a read and for a statement inside an interactive
    /// transaction, whose timestamp belongs to the commit that ends it.
    ///
    /// This is the record's new version. A caller that writes and then means
    /// to write again conditionally already has what to state, without
    /// reading the record back and racing in between.
    pub fn commit_ts(&self) -> Option<u64> {
        self.write_stats.commit_ts
    }
}

/// The snapshot a statement read, kept readable while this is held: a read
/// there ([`Database::node_version_held`]) is not refused for retention until
/// it is dropped. Returned by [`Database::execute_cypher_shared_held`]; holding it
/// holds back history collection, so a caller drops it as soon as it has
/// read what it needs.
#[must_use = "dropping it at once releases the statement's snapshot"]
#[derive(Default)]
pub struct ReadHold {
    pin: Option<coordinode_storage::engine::coordinator::SnapshotPin>,
    vector_index_health: Option<coordinode_vector::health::IndexHealthState>,
}

impl ReadHold {
    /// The storage snapshot the statement read (exclusive: it holds the
    /// effects of seqnos strictly below it); `None` when it read none.
    pub fn snapshot(&self) -> Option<u64> {
        self.pin.as_ref().map(|pin| pin.seqno())
    }

    /// The state of the vector index that ranked the statement's answer, as
    /// it was when its graph was searched: every write at or below its
    /// watermark was in that graph. Of several rankings in one statement, the
    /// last an index answered. `None` when none did (the nodes were ranked
    /// one by one, though an index may stand on the property), or once taken.
    pub fn take_vector_index_health(
        &mut self,
    ) -> Option<coordinode_vector::health::IndexHealthState> {
        self.vector_index_health.take()
    }
}

/// Wait, within `budget` and by `until` when one is given, until an entry of
/// the leader's `term` reached the apply here: a view chosen then holds what
/// the leaders before it committed.
fn await_term_applied(
    engine: &StorageEngine,
    term: u64,
    budget: &coordinode_core::budget::QueryBudget,
    until: Option<Instant>,
) -> Result<(), DatabaseError> {
    wait_in_budget_until(engine.pending_commits().term_applied(term), budget, until)
}

/// Wait on this thread until `ready` resolves, for as long as `budget`
/// allows.
///
/// # Errors
///
/// [`DatabaseError::Budget`] when the budget's deadline or its cancel ends
/// the wait; [`DatabaseError::SettingsRefused`] when its end cannot be
/// represented.
fn wait_in_budget(
    ready: impl Future<Output = ()>,
    budget: &coordinode_core::budget::QueryBudget,
) -> Result<(), DatabaseError> {
    wait_in_budget_until(ready, budget, None)
}

/// [`wait_in_budget`], and by `until` when one is given.
fn wait_in_budget_until(
    ready: impl Future<Output = ()>,
    budget: &coordinode_core::budget::QueryBudget,
    until: Option<Instant>,
) -> Result<(), DatabaseError> {
    use coordinode_core::budget::BudgetStop;
    let left = budget.time_left_nanos().map(Duration::from_nanos);
    let budget_end = wait_end(left.unwrap_or(UNLIMITED_WAIT), left)?;
    let until = until.map_or(budget_end, |until| until.min(budget_end));
    match wait_on_events(ready, Some(budget), until) {
        WaitEnd::Ready => Ok(()),
        WaitEnd::Cancelled => Err(DatabaseError::Budget(BudgetStop::Cancelled)),
        WaitEnd::TimedOut => Err(DatabaseError::Budget(BudgetStop::Deadline)),
    }
}

/// What admitting a statement needs to know before it runs
/// ([`Database::statement_traits`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatementTraits {
    /// It writes: a member that does not lead sends it to the leader rather
    /// than run it to have consensus refuse it.
    pub writes: bool,
    /// It reports the live operations of the member it runs on (`SHOW
    /// SESSIONS`, `SHOW TRANSACTIONS`, `SHOW CHANGE STREAMS`), and answers
    /// wherever it is sent.
    pub inspects_this_member: bool,
    /// It is shaped as a read of one B-tree index by an exact value: a
    /// [first step](Database::execute_cypher_shared_first_step) may answer it
    /// whole. Not a bound on its work: the step finds that as it reads.
    pub index_point_shape: bool,
    /// The time its `AS OF TIMESTAMP` names, with the parameters it is given.
    pub named_time: Option<NamedTime>,
}

/// One page of a keyset-resumable server-side cursor.
///
/// A cursor pins `read_ts` once and feeds it back into every subsequent
/// [`Database::execute_cypher_paged`] call, so all pages observe the same
/// MVCC snapshot even under concurrent writes. `last_key` is the opaque
/// resume token for the next page (the last storage key the scan emitted);
/// `exhausted` is `true` once the underlying scan has no more rows.
#[derive(Debug, Clone)]
pub struct PagedCypherResult {
    /// Rows produced by this page (already filtered/projected by the plan).
    pub rows: Vec<Row>,
    /// Resume token for the next page: pass back as `resume`. `None` when the
    /// page produced no scan key (empty result or a non-keyset plan).
    pub last_key: Option<Vec<u8>>,
    /// `true` once the scan is fully drained: no further pages remain.
    pub exhausted: bool,
    /// The pinned MVCC snapshot timestamp this cursor reads against. Echo it
    /// into the next page's `read_ts` to keep the snapshot stable.
    pub read_ts: u64,
    /// Mutation counters for this page. Zero for a read-only cursor; populated
    /// only if the paged statement also wrote (uncommon for a cursor).
    pub write_stats: WriteStats,
    /// On the first page, when the database records statements for the
    /// advisor: what the cursor is recorded as once read to its end, with
    /// [`Database::record_cursor`].
    pub advice: Option<CursorAdvice>,
}

/// A cursor's identity and the plan its first page ran with, for the one
/// advisor record of the whole cursor. Later pages are planned again as they
/// run; this is the first page's plan, not a statement about theirs.
#[derive(Debug, Clone)]
pub struct CursorAdvice {
    fingerprint: u64,
    canonical: Arc<str>,
    plan: StatementPlan,
}

/// The plan a statement runs. `K` holds the one kept for its text: lent while
/// the statement runs, shared once it goes on later.
#[derive(Debug, Clone)]
struct StatementPlan<K = Arc<planner::logical::LogicalPlan>> {
    /// Its own, with the access paths chosen and the parameters bound for
    /// this run. Without one it runs the plan kept, as it was lowered
    /// ([`LogicalOp::runs_as_lowered`](planner::LogicalOp::runs_as_lowered)),
    /// and holds no copy of it, however long it waits.
    own: Option<planner::logical::LogicalPlan>,
    kept: K,
}

impl StatementPlan<&Arc<planner::logical::LogicalPlan>> {
    /// The same, to outlive the run.
    fn shared(self) -> StatementPlan {
        StatementPlan {
            own: self.own,
            kept: Arc::clone(self.kept),
        }
    }

    /// Replace the `$name` references with the values of `params`, once their
    /// vectors are checked; `bound` pays for what is bound into the plan. For
    /// the advisor `advised` gets the plan before that, the one the statement
    /// runs with whatever values it is given: only then is there a copy.
    fn bind(
        &mut self,
        params: &std::collections::HashMap<String, coordinode_core::graph::types::Value>,
        advised: Option<&mut Option<planner::logical::LogicalPlan>>,
        bound: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> Result<(), DatabaseError> {
        coordinode_query::executor::runner::check_parameters(params)?;
        // A kept plan names no parameter.
        let Some(plan) = &mut self.own else {
            return Ok(());
        };
        if let Some(advised) = advised {
            *advised = Some(plan.clone());
        }
        plan.substitute_params(params, bound)?;
        Ok(())
    }
}

impl<K: AsRef<planner::logical::LogicalPlan>> core::ops::Deref for StatementPlan<K> {
    type Target = planner::logical::LogicalPlan;

    fn deref(&self) -> &Self::Target {
        match &self.own {
            Some(own) => own,
            None => self.kept.as_ref(),
        }
    }
}

/// `StorageStats` adapter that augments graph-level statistics (label
/// counts, fan-out averages) with per-vector-index statistics drawn from
/// the live `VectorIndexRegistry`. The graph-predicate push-down rule needs both
/// dimensions in one place — `optimize_push_down` reads everything through
/// a single `&dyn StorageStats` reference.
///
/// The graph half delegates to the cached `StorageStatsComputer`; the
/// vector half is computed on demand (cheap — registry lookups are
/// in-memory). Crossover thresholds are derived per-index from HNSW M and
/// quantization settings (cached at build time on the index definition;
/// the heuristic here stands until measured constants replace it).
struct CombinedStats<'a> {
    graph: &'a coordinode_storage::engine::stats::StorageStatsComputer,
    vector: &'a coordinode_query::index::VectorIndexRegistry,
}

impl<'a> coordinode_core::graph::stats::StorageStats for CombinedStats<'a> {
    fn total_node_count(&self) -> u64 {
        self.graph.total_node_count()
    }

    fn node_count_for_label(&self, label: &str) -> Option<u64> {
        self.graph.node_count_for_label(label)
    }

    fn avg_fan_out_for_type(&self, edge_type: &str) -> Option<f64> {
        self.graph.avg_fan_out_for_type(edge_type)
    }

    fn avg_fan_out(&self) -> f64 {
        self.graph.avg_fan_out()
    }

    fn label_count(&self) -> u64 {
        self.graph.label_count()
    }

    fn vector_index_size(&self, label: &str, property: &str) -> Option<u64> {
        let handle = self.vector.get(label, property)?;
        let guard = handle.read().ok()?;
        Some(guard.len() as u64)
    }

    fn vector_index_dim(&self, label: &str, property: &str) -> Option<u32> {
        let def = self.vector.get_definition(label, property)?;
        Some(def.vector_config.as_ref()?.dimensions)
    }

    fn vector_index_crossover(&self, label: &str, property: &str) -> Option<usize> {
        // The crossover is per-index metadata derived from M and quantisation.
        // Until measured constants replace it, the heuristic below tracks the
        // expected defaults:
        //   - Node-typed HNSW (M=16, f32): ~500
        //   - Edge-typed or quantised: ~200
        // The formula multiplies M by 32 (≈ HNSW frontier expansion at typical
        // recall targets), then halves for quantised indexes where each f32 op
        // is cheaper.
        let def = self.vector.get_definition(label, property)?;
        let cfg = def.vector_config.as_ref()?;
        let base = cfg.m.max(8).saturating_mul(32);
        let crossover = if cfg.quantization.is_active() {
            base / 2
        } else {
            base
        };
        Some(crossover.clamp(64, 1024))
    }
}

/// Default TTL for cached storage statistics (seconds).
///
/// EXPLAIN / EXPLAIN SUGGEST recompute statistics from storage on every call.
/// For small databases this is <10ms, but at >100K nodes the `node:` scan
/// becomes a bottleneck.  Caching with a short TTL avoids re-scanning on
/// repeated EXPLAIN calls while keeping estimates reasonably fresh.
const STATS_CACHE_TTL_SECS: u64 = 60;

/// How long a read waits for the state its timestamp names to be complete.
///
/// It bounds the wait, never the obligation: when it passes, the read is
/// refused with what it was waiting for rather than answered from a state
/// missing a write its own timestamp covers.
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(2000);
/// How long a query waits for a vector index still being built, under the
/// `block` policy, when neither the query nor the session names a bound.
pub const DEFAULT_VECTOR_BUILD_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// What [`Database::resume_interrupted_index_builds`] did with the builds
/// left without an outcome.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResumedIndexBuilds {
    /// Builds finished with their index published.
    pub published: usize,
    /// Builds this member could not take, because it takes no writes now;
    /// they stay as recorded for the member that does.
    pub untaken: usize,
}

/// Canonical f32-vector coercion (handles `Value::Vector` and numeric
/// `Value::Array`). Re-exported so `crate::db::try_extract_vector` callers
/// keep resolving; the single definition lives in `coordinode-core`.
pub(crate) use coordinode_core::graph::types::try_extract_vector;

/// How a set of vector indexes is populated once registered.
#[derive(Debug, Clone, Copy)]
enum PopulateMode {
    /// Until whole, before the database serves anything: the open path.
    Blocking,
    /// One background build per index, owned by the registry: a replica
    /// bringing up an index another member defined, from the async runtime.
    Background,
}

/// One-line human description of a vector index's serving health, for EXPLAIN
/// output.
fn describe_index_health(state: &coordinode_vector::health::IndexHealthState) -> String {
    use coordinode_vector::health::IndexHealthState as H;
    match state {
        H::Ready { indexed_hlc } => format!("ready (indexed_hlc={indexed_hlc})"),
        H::Rebuilding {
            progress,
            eta_ms,
            indexed_hlc,
        } => format!(
            "rebuilding {:.0}% (indexed_hlc={indexed_hlc}, eta={eta_ms}ms)",
            progress * 100.0
        ),
        H::Offline { reason } => format!("offline: {reason}"),
    }
}

/// Loads f32 vectors from the node: partition for HNSW reranking.
///
/// When HNSW indexes have `offload_vectors` enabled, this loader provides
/// f32 vectors from LSM storage. Batch-reads NodeRecords and extracts
/// the requested vector property for exact reranking of SQ8 candidates.
///
/// Property-agnostic: a single instance serves all HNSW indexes — the
/// property name is provided per-call by the HNSW search method.
pub struct StorageVectorLoader {
    engine: Arc<StorageEngine>,
    // Snapshot of the interner at query start. Vector loaders look up
    // property names that were registered when the HNSW index was
    // built — names that always pre-date the query. Holding a snapshot
    // here, rather than a shared `Arc<RwLock<…>>`, prevents a re-entrant
    // read-after-write deadlock with the Database's execute path that
    // holds the interner write-lock for the duration of execute.
    interner: FieldInterner,
    shard_id: u16,
}

impl StorageVectorLoader {
    /// Create a new loader backed by the given storage engine.
    pub fn new(engine: Arc<StorageEngine>, interner: FieldInterner, shard_id: u16) -> Self {
        Self {
            engine,
            interner,
            shard_id,
        }
    }
}

impl coordinode_vector::VectorLoader for StorageVectorLoader {
    fn load_vectors(
        &self,
        ids: &[u64],
        property: &str,
    ) -> std::collections::HashMap<u64, Vec<f32>> {
        let mut result = std::collections::HashMap::with_capacity(ids.len());
        let field_id = match self.interner.lookup(property) {
            Some(id) => id,
            None => return result,
        };

        use coordinode_core::txn::timestamp::Timestamp;
        use coordinode_modality::{LocalNodeStore, NodeStore as _};
        use coordinode_storage::engine::transaction::Transaction;
        // Vector loading is a bulk read — cheap direct-mode transaction (no
        // snapshot/OCC); reads the latest committed node records.
        let txn = Transaction::new(&self.engine, None, Timestamp::ZERO, None);
        let node_store = LocalNodeStore;
        for &node_id in ids {
            let record = match node_store.get(&txn, self.shard_id, NodeId::from_raw(node_id)) {
                Ok(Some(r)) => r,
                _ => continue,
            };
            if let Some(val) = record.props.get(&field_id)
                && let Some(vec_data) = try_extract_vector(val)
            {
                result.insert(node_id, vec_data);
            }
        }

        result
    }
}

/// How `execute_cypher_impl` should treat the statement's transaction
/// boundary.
enum TxnMode {
    /// Single-statement auto-commit: allocate a fresh `read_ts`, build a new
    /// transaction, and commit (flush) at the end. The default for every
    /// bare statement.
    AutoCommit,
    /// One statement of an interactive multi-statement transaction: resume the
    /// parked transaction state (reusing its pinned `read_ts` / snapshot for
    /// repeatable reads), run WITHOUT committing, and hand the updated state
    /// back to the caller to re-park. Boxed so the enum stays small (the
    /// state is large; auto-commit is the common variant).
    Interactive(Box<TransactionState>),
    /// The rest of a statement that stopped: it goes on with the transaction,
    /// snapshot and pin it had, and commits only when that transaction is its
    /// own.
    Rest(Box<RestState>),
}

impl TxnMode {
    /// Take where the rest of a stopped statement goes on from; `None` for a
    /// statement that begins.
    fn resumed_step(&mut self) -> Option<ResumedStep> {
        match self {
            Self::AutoCommit | Self::Interactive(_) => None,
            Self::Rest(rest) => Some(ResumedStep {
                scan: rest.scan.take(),
                valid_now: rest.valid_now,
                write_stats: std::mem::take(&mut rest.write_stats),
            }),
        }
    }

    /// Whether the statement runs in an interactive transaction, which it
    /// hands back instead of committing.
    fn interactive(&self) -> bool {
        match self {
            Self::AutoCommit => false,
            Self::Interactive(_) => true,
            Self::Rest(rest) => rest.home.is_some(),
        }
    }
}

/// The allocation an interactive transaction's state is parked in between its
/// statements, empty while one runs: the state goes back into it, so neither a
/// statement nor a stop of one allocates another.
type StateHome = Box<std::mem::MaybeUninit<TransactionState>>;

/// What a statement answers with: its rows, what it wrote and, run in an
/// interactive transaction, the state that transaction goes on with. Boxed,
/// so a statement of none returns no room for one.
type Answer = (Vec<Row>, WriteStats, Option<Box<TransactionState>>);

/// What one run of a statement's plan came to.
enum Attempt {
    /// It ran: its answer, and its time in microseconds.
    Ran(Answer, u64),
    /// It did not end here: its caller carries it on.
    Left(Left),
}

/// What a statement that did not end where it ran goes on from.
enum Left {
    /// A first step stopped; the rest goes on from this.
    Stopped(Box<RestState>),
    /// It stopped before a wait its caller takes
    /// ([`HandBack::Waits`]).
    Waits(Box<StoppedAtWait>),
    /// It proposed nothing and may run again once this member, leading in
    /// this term, has applied what the leaders before it committed. Only for
    /// a run that hands such a statement back ([`HandBack::Locked`],
    /// [`HandBack::Waits`]).
    UnappliedTerm(u64),
}

/// A statement stopped before a wait: the wait, how it goes on after it, and
/// how long it ran, in microseconds.
struct StoppedAtWait {
    wait: coordinode_query::executor::catalog_wait::CatalogWait,
    goes_on: TxnMode,
    ran_us: u64,
}

/// A statement's bound parameters by name; `None` when it has none.
type Parameters = Option<HashMap<String, coordinode_core::graph::types::Value>>;

/// What a run may hand back in place of an answer, for its caller to carry
/// on without the database locked.
enum HandBack<'h> {
    /// Nothing: the statement runs to its end here, its waits included.
    Nothing,
    /// The rest of a statement run as a
    /// [first step](coordinode_query::executor::runner::StatementStep::First),
    /// when it stops before work the step does not bound.
    FirstStep(&'h mut Option<Box<StatementRest>>),
    /// To a caller that shares the database behind a lock.
    Locked {
        /// The parameters of a statement that must wait until this member has
        /// applied what the leaders before it committed: it proposed nothing.
        unapplied: &'h mut Option<Parameters>,
        /// The wait before the answer of a statement that ran: until a view
        /// holds the definition it reports in force.
        in_view: &'h mut Option<InView>,
    },
    /// Every wait of a statement that may be long: those above, and those of
    /// a change of the catalog.
    Waits {
        /// What the statement's last wait ended with; `None` for its first
        /// run.
        ended: Option<coordinode_query::executor::catalog_wait::WaitEnded>,
        slot: &'h mut Option<HandedBack>,
    },
}

impl HandBack<'_> {
    /// Take what the statement's last wait ended with: the end it fixed for
    /// those still to come, or the change made before it.
    fn take_ended(
        &mut self,
    ) -> (
        Option<Instant>,
        Option<Box<coordinode_query::executor::catalog_wait::ProvedChange>>,
    ) {
        use coordinode_query::executor::catalog_wait::WaitEnded;
        let ended = match self {
            Self::Waits { ended, .. } => ended.take(),
            Self::Nothing | Self::FirstStep(_) | Self::Locked { .. } => None,
        };
        match ended {
            Some(WaitEnded::Folded(until)) => (Some(until), None),
            Some(WaitEnded::Proved(change)) => (None, Some(change)),
            None => (None, None),
        }
    }
}

/// What a run given [`HandBack::Waits`] left to its caller.
enum HandedBack {
    /// The parameters of a statement to be admitted again, as
    /// [`HandBack::Locked`] leaves them.
    UnappliedTerm(Parameters),
    /// The wait before the answer of a statement that ran, as
    /// [`HandBack::Locked`] leaves it.
    InView(InView),
    /// A statement that goes on after a wait.
    Parked(Box<ParkedStatement>),
}

/// A statement stopped before a wait, to go on once it has ended.
struct ParkedStatement {
    wait: StatementWait,
    rest: StatementRest,
}

/// What a parked statement waits for.
enum StatementWait {
    /// What its change of the catalog waits for.
    Catalog(coordinode_query::executor::catalog_wait::CatalogWait),
    /// This member applying what the leaders before `term` committed, for a
    /// statement whose earlier wait fixed the end of all of them.
    TermApplied {
        engine: Arc<StorageEngine>,
        term: u64,
        until: Instant,
    },
}

impl StatementWait {
    /// Wait within `budget` and the statement's own end of its waits.
    fn outwait(
        self,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> Result<coordinode_query::executor::catalog_wait::WaitEnded, DatabaseError> {
        match self {
            Self::Catalog(wait) => Ok(wait.outwait(budget)?),
            Self::TermApplied {
                engine,
                term,
                until,
            } => {
                await_term_applied(&engine, term, budget, Some(until))?;
                Ok(coordinode_query::executor::catalog_wait::WaitEnded::Folded(
                    until,
                ))
            }
        }
    }
}

/// What running a statement its caller admitted came to.
#[derive(Debug)]
pub enum AdmittedRun<T, I = ()> {
    /// It ran.
    Done(T),
    /// The lead changed between its admission and its commit, and this
    /// member leads without having applied what the leaders before it
    /// committed. Nothing of the statement was proposed. Its caller unlocks
    /// the database, admits the statement again (which waits for that apply)
    /// and runs it with the input handed back.
    AdmitAgain(I),
}

/// What every attempt of one statement runs with.
struct StatementRun<'r> {
    /// The plan as it runs, its parameters bound.
    plan: &'r planner::logical::LogicalPlan,
    session: &'r QuerySession,
    /// The time its `AS OF TIMESTAMP` names.
    as_of: Option<NamedTime>,
    /// The bound a `vector_build_wait` hint named, if any.
    build_wait: Option<Duration>,
    /// What its text searches take their indexes for together.
    text_searches: Option<&'r Arc<planner::text_searches::SharedSearches>>,
    /// The nodes it asks the record revisions of.
    asked_revisions: Option<&'r Arc<planner::record_revisions::AskedRevisions>>,
    /// The causal bound the view must hold; `None` when there is none to
    /// check.
    causal_after_ts: Option<u64>,
    /// A refusal at commit for contention runs the statement again.
    reexecutable: bool,
    /// The statement runs as a first step, which can stop.
    first_step: bool,
    /// One that must wait for this member to apply the terms before its own
    /// goes back to its caller instead of waiting here.
    waits_at_caller: bool,
    /// The waits of a change of the catalog go to its caller too.
    catalog_waits_at_caller: bool,
    /// The end an earlier one fixed for those still to come.
    waits_until: Option<Instant>,
    /// The change made before the last of them, only its answer left: taken
    /// by the one attempt such a statement makes.
    proved: std::cell::RefCell<Option<Box<coordinode_query::executor::catalog_wait::ProvedChange>>>,
}

impl StatementRun<'_> {
    /// Give `txn`, opened for this statement alone, what it commits with.
    fn begin(&self, txn: &mut coordinode_storage::engine::transaction::Transaction<'_>) {
        if let Some((op, intent)) = self.session.operation {
            txn.bind_operation(op, intent);
        }
        if let Some(actor) = &self.session.actor {
            txn.act_as(actor.clone());
        }
        // A commit in flight on its keys is waited out, in turn, within the
        // statement's time: refused by it, the statement would only run again
        // to meet it. What that commit wrote is still checked at the commit.
        if self.reexecutable {
            txn.wait_in_turn_for_overlapping_commits(UNLIMITED_WAIT);
        }
    }

    /// The part of the statement an attempt runs, given the scan a stopped
    /// one left.
    fn step(
        &self,
        scan: Option<Option<coordinode_query::executor::runner::SuspendedScan>>,
    ) -> coordinode_query::executor::runner::StatementStep {
        use coordinode_query::executor::catalog_wait::WaitEnded;
        use coordinode_query::executor::runner::StatementStep;
        match scan {
            _ if self.catalog_waits_at_caller => {
                let proved = self.proved.take().map(WaitEnded::Proved);
                StatementStep::WaitsAtCaller(proved.or(self.waits_until.map(WaitEnded::Folded)))
            }
            Some(scan) => StatementStep::Rest(scan),
            None if self.first_step => StatementStep::First,
            None => StatementStep::Whole,
        }
    }
}

/// Why an attempt that applied nothing runs again, and from what view.
enum RunAgain {
    /// From one chosen once an entry of this term, the one this member leads
    /// in, applied here.
    AppliedTerm(u64),
    /// From one that holds the commit at this node of a match the attempt
    /// looked for and did not see.
    HoldingCommit {
        node: coordinode_core::graph::node::NodeId,
        commit_ts: u64,
    },
}

/// The view one attempt of a statement reads.
struct StatementView {
    /// The timestamp identifying the attempt.
    read_ts: Timestamp,
    /// The storage snapshot read (exclusive): a transaction's, chosen when it
    /// began, which its attempt timestamp can be past.
    snapshot: u64,
    /// Keeps the view's history from being collected while it is read.
    retention_pin: Option<coordinode_storage::engine::coordinator::SnapshotPin>,
    /// The timestamp a snapshot read concern names, which the executor treats
    /// like `AS OF TIMESTAMP`.
    named_read_ts: Option<i64>,
}

/// Where the rest of a stopped statement goes on from: the scan its first
/// step left, the valid-time instant it read at, and what it wrote.
struct ResumedStep {
    scan: Option<coordinode_query::executor::runner::SuspendedScan>,
    valid_now: i64,
    write_stats: WriteStats,
}

/// What a statement starts from: the scan a step before stopped at, if any,
/// the statement's valid-time NOW and what it has written. A cursor page keeps
/// the instant of the cursor's first page, the time its snapshot was `pinned`
/// at, so pages read one timeline projection however long the client takes.
fn starts_from(
    resumed: Option<ResumedStep>,
    pinned: Option<u64>,
) -> (
    Option<Option<coordinode_query::executor::runner::SuspendedScan>>,
    i64,
    WriteStats,
) {
    if let Some(step) = resumed {
        return (Some(step.scan), step.valid_now, step.write_stats);
    }
    let now = match pinned {
        Some(pinned) => i64::try_from(pinned).unwrap_or(i64::MAX),
        None => coordinode_query::executor::runner::wall_clock_us(),
    };
    (None, now, WriteStats::default())
}

/// What the rest of a stopped statement goes on with: what it had when it
/// stopped.
struct RestState {
    /// Where the state of an interactive transaction goes back to, handed
    /// back uncommitted; `None` for a transaction of the statement's own.
    home: Option<StateHome>,
    state: TransactionState,
    named_read_ts: Option<i64>,
    valid_now: i64,
    /// Held without a break from the first step to the end of the rest.
    retention_pin: Option<coordinode_storage::engine::coordinator::SnapshotPin>,
    scan: Option<coordinode_query::executor::runner::SuspendedScan>,
    write_stats: WriteStats,
    /// How long it ran, in microseconds.
    ran_us: u64,
}

/// What an attempt that ran for `ran_us` microseconds and stopped short of
/// its end goes on from, taken out of its context and of its view: the
/// timestamp it names, the valid-time instant and the pin.
fn left_by(
    ctx: &mut ExecutionContext<'_>,
    home: Option<StateHome>,
    (named_read_ts, valid_now, pin): (
        Option<i64>,
        i64,
        &mut Option<coordinode_storage::engine::coordinator::SnapshotPin>,
    ),
    ran_us: u64,
) -> Left {
    use coordinode_query::executor::catalog_wait::CatalogWait;
    use coordinode_query::executor::runner::StatementStep;
    let (scan, wait) = match std::mem::take(&mut ctx.step) {
        StatementStep::Stopped(scan) => (scan, None),
        StatementStep::Waits(wait) => (None, Some(wait)),
        _ => (None, None),
    };
    // A change not made yet is made again from its beginning: a statement of
    // its own leaves neither its transaction nor its pin behind, one of an
    // interactive transaction that transaction alone.
    if let Some(wait @ CatalogWait::Fold(_)) = wait {
        let goes_on = match home {
            Some(home) => TxnMode::Interactive(Box::write(home, ctx.txn.take_state())),
            None => TxnMode::AutoCommit,
        };
        return Left::Waits(Box::new(StoppedAtWait {
            wait,
            goes_on,
            ran_us,
        }));
    }
    // A first step stopped before work it does not bound, or a change waits
    // for its proof: the transaction, the pin and the read it left go on in
    // the rest, nothing of it read or made again.
    let rest = Box::new(RestState {
        home,
        state: ctx.txn.take_state(),
        named_read_ts,
        valid_now,
        retention_pin: pin.take(),
        scan,
        write_stats: std::mem::take(&mut ctx.write_stats),
        ran_us,
    });
    match wait {
        Some(wait) => Left::Waits(Box::new(StoppedAtWait {
            wait,
            goes_on: TxnMode::Rest(rest),
            ran_us,
        })),
        None => Left::Stopped(rest),
    }
}

/// The rest of a statement whose [first step](Database::execute_cypher_shared_first_step)
/// stopped before work it does not bound. It runs on the same plan,
/// snapshot, budget and slot-holding caller, from where the step stopped,
/// through [`Database::run_rest`]; nothing it read is read again.
pub struct StatementRest {
    /// The plan that runs, its parameters bound.
    plan: StatementPlan,
    /// The plan before its parameters were bound, kept for the advisor.
    advised: Option<planner::logical::LogicalPlan>,
    /// How long the statement ran so far, counted into its time.
    ran_before_us: u64,
    canonical: Arc<str>,
    fingerprint: u64,
    build_wait: Option<Duration>,
    text_searches: Option<Arc<planner::text_searches::SharedSearches>>,
    asked_revisions: Option<Arc<planner::record_revisions::AskedRevisions>>,
    /// The call site the statement is recorded at; `None` when not recorded.
    recorded: Option<Option<SourceContext>>,
    session: QuerySession,
    goes_on: TxnMode,
}

impl std::fmt::Debug for StatementRest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StatementRest")
            .field("fingerprint", &self.fingerprint)
            .finish_non_exhaustive()
    }
}

/// What a statement's first step came to.
#[derive(Debug)]
pub enum FirstStep {
    /// The statement ran whole within the step.
    Done(CypherResult),
    /// It stopped before work the step does not bound; the rest runs on.
    Rest(Box<StatementRest>),
}

/// Embedded database instance.
pub struct Database {
    engine: Arc<StorageEngine>,
    /// The field dictionary: each statement takes its verified view without
    /// a lock held for the statement, and new names are registered through
    /// the write pipeline before any data uses them.
    fields: Arc<fields::FieldDictionary>,
    /// Hands out NodeIds from leases the proposal pipeline grants; one for
    /// the deployment, shared by the sessions of every namespace, since a
    /// NodeId is unique across the deployment.
    allocator: Arc<NodeIdAllocator>,
    shard_id: u16,
    /// Live session registry for operational introspection, injected by the
    /// server (`SHOW SESSIONS` / `SHOW TRANSACTIONS`). `None` in embedded use,
    /// where there is no session layer; those statements then report nothing.
    operations: Option<Arc<dyn coordinode_core::operations::OperationsView>>,
    /// Query fingerprint registry — tracks execution statistics per query pattern.
    query_registry: Arc<QueryRegistry>,
    /// N+1 pattern detector — flags repeated queries from the same source location.
    nplus1_detector: Arc<NPlus1Detector>,
    /// Dismissed suggestion fingerprints for `db.advisor.dismiss()`.
    dismissed: Arc<DismissedSet>,
    /// Whether every statement's run is recorded for the advisor; when off,
    /// only an explicit EXPLAIN SUGGEST advises.
    auto_advisory: std::sync::atomic::AtomicBool,
    /// MVCC timestamp oracle — allocates monotonic timestamps for
    /// snapshot isolation reads and commit ordering.
    oracle: Arc<TimestampOracle>,
    /// Proposal ID generator for the Raft proposal pipeline, shared with the
    /// background workers that propose through it.
    proposal_id_gen: Arc<ProposalIdGenerator>,
    /// The write pipeline every mutation must flow through. In embedded
    /// mode this is a local pipeline applying straight to the engine; in
    /// cluster mode it is the Raft proposal pipeline, and bypassing it
    /// (writing to the local engine directly) silently breaks
    /// replication: followers never see the data.
    pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline>,
    /// Session-level vector MVCC consistency mode, set by
    /// `SET vector_consistency` or [`Database::set_vector_consistency`]. It
    /// replaces what a query's `read_consistency` implies, but not a mode the
    /// query names in a hint. `None`: each query decides.
    vector_consistency: Option<VectorConsistencyMode>,
    /// How long a query waits for a vector index still being built, under
    /// the `block` policy, unless it names its own bound in a hint. Set by
    /// `SET vector_build_wait` or [`Database::set_vector_build_wait`]; the
    /// server sets it from its configuration.
    vector_build_wait: Duration,
    /// Memory limit of each statement in bytes, unless the statement names
    /// its own. Set by `SET query_memory_limit_mb` or
    /// [`Database::set_query_memory_limit`]; the server sets it from its
    /// configuration.
    query_memory_limit: u64,
    /// The budget the last statement was given, for a bench to read.
    #[cfg(feature = "bench-alloc")]
    last_budget: parking_lot::Mutex<Option<Arc<coordinode_core::budget::QueryBudget>>>,
    /// How long each statement may run from when it starts, unless it names
    /// its own timeout. No limit unless the host sets one with
    /// [`Database::set_statement_timeout`]; a server sets its own on its
    /// statement path.
    statement_timeout: coordinode_core::txn::command::StatementTimeout,
    /// Session-level read concern. Default: Local.
    read_concern: coordinode_core::txn::read_concern::ReadConcernLevel,
    /// Cached storage statistics for EXPLAIN cost estimation, with the time
    /// and the [`Self::stats_generation`] they were computed at. `None` =
    /// never computed. Refreshed when the TTL expires (see
    /// `STATS_CACHE_TTL_SECS`) or the generation moved. A failed computation
    /// is cached as `(None, ..)` for the same TTL, so a damaged counter is
    /// reported once per window rather than recomputed on every query.
    cached_stats: Mutex<
        Option<(
            Option<coordinode_storage::engine::stats::StorageStatsComputer>,
            Instant,
            u64,
        )>,
    >,
    /// Bumped by every invalidation. A write invalidates with one atomic add
    /// instead of taking the cache lock, which every concurrent writer would
    /// otherwise queue on.
    stats_generation: AtomicU64,
    /// How long cached storage statistics remain valid.
    stats_ttl: Duration,
    /// Times the statistics were recomputed from storage.
    #[cfg(test)]
    stats_computations: AtomicU64,
    /// Session-level write concern. Default: Majority.
    write_concern: coordinode_core::txn::write_concern::WriteConcern,
    /// Index registry — tracks active indexes for EXPLAIN SUGGEST false-positive prevention.
    index_registry: Arc<coordinode_query::index::IndexRegistry>,
    /// The executor of index builds: CREATE INDEX, constraints and rebuilds
    /// admit builds the engine runs, independent of the statement that asked.
    index_builds: coordinode_query::index::IndexBuildService,
    /// Vector index registry — holds live HNSW indexes for accelerated vector search.
    vector_index_registry: Arc<coordinode_query::index::VectorIndexRegistry>,
    /// Background follower of the applied commits keeping HNSW indexes
    /// current with them, removals included (see [`crate::vector_worker`]).
    /// Held for its Drop (stops the thread when the Database closes).
    _vector_worker: crate::vector_worker::VectorIndexWorker,
    /// Text index registry — holds live tantivy indexes for full-text search.
    text_index_registry: Arc<coordinode_query::index::TextIndexRegistry>,
    /// Background follower of the applied commits keeping the text indexes
    /// current with them (see [`crate::text_worker`]). Held for its Drop.
    _text_worker: crate::text_worker::TextIndexWorker,
    /// Wakes the index workers when the catalog changes a label's carriers
    /// (see [`crate::catalog_watch`]). Held for its Drop.
    _catalog_watch: crate::catalog_watch::CatalogWatch,
    /// Extension-op handler registry threaded into every ExecutionContext.
    /// Empty for a plain CE Database (no extension ops dispatchable);
    /// populated via [`Database::register_extension`] by an enterprise layer
    /// or an integration test so extension operators (e.g. a sharded
    /// CREATE VECTOR INDEX) reach their handler.
    extension_registry: ExtensionRegistry,
    /// The procedures `CALL` dispatches to: the CE built-ins plus whatever an
    /// enterprise layer or embedder adds with [`Database::register_procedure`].
    procedure_registry: ProcedureRegistry,
    /// Adaptive query plan configuration — controls parallel traversal thresholds.
    adaptive_config: AdaptiveConfig,
    /// Feedback cache for known super-node fan-out degrees.
    /// Shared across queries within the same Database session via Arc.
    feedback_cache: FeedbackCache,
    /// Handle to the COMPUTED TTL background reaper thread. Scans label
    /// schemas for TTL properties and deletes expired nodes/fields/subtrees.
    /// Dropped on Database::drop (graceful shutdown).
    _ttl_reaper_handle: Option<coordinode_query::index::ttl_reaper::TtlReaperHandle>,
    /// Removes, as flushes land, the journal segments the trees cover on a
    /// store with a hard limit. One for the deployment, shared by every
    /// namespace's session and stopped when the last of them closes.
    journal_reclaim: Option<Arc<coordinode_storage::engine::journal_reclaim::JournalReclaimer>>,
    /// `true` in cluster mode (writes applied by the Raft state machine), where
    /// the AFTER COMMIT trigger queue is drained by a leader-gated background
    /// worker. `false` in embedded single-node mode, where the queue is drained
    /// inline at the end of each committed write (deterministic, no extra
    /// thread). Mirrors the `spawn_oplog_worker` discriminator.
    cluster_mode: bool,
    /// Operator-tunable knobs for the AFTER COMMIT trigger dispatcher:
    /// cascade-depth cap + default retry policy. The server overrides them from `coordinode.conf` via
    /// [`Database::set_trigger_dispatch_config`].
    trigger_dispatch_config: after_commit::TriggerDispatchConfig,
    /// Per-query-string parse + plan cache. Repeated invocations of
    /// the same Cypher text skip parse / semantic analysis / logical
    /// plan build entirely; the per-call optimizer passes still run
    /// on a clone of the cached plan so they stay sensitive to live
    /// index registry state. See [`PlanCache`].
    plan_cache: Arc<PlanCache>,
    /// Open interactive multi-statement transactions held by this member, and
    /// the leadership tenure they belong to. Ephemeral and never replicated:
    /// durability happens only at the commit.
    interactive: Arc<interactive::Registry>,
    /// Idle timeout for interactive transactions: an open
    /// transaction with no activity for this long is auto-rolled-back (it pins
    /// an MVCC snapshot + buffers memory). Set by the server from the
    /// `--interactive-txn-idle-timeout-secs` flag (passed via
    /// `COORDINODE_EXTRA_ARGS` in `/etc/coordinode/coordinode.conf`).
    interactive_idle_timeout: Duration,
    /// Runs of an auto-commit statement refused at commit for contention
    /// before the refusal is returned ([`Self::set_autocommit_retry`]).
    autocommit_attempts: core::num::NonZeroU32,
    /// Wait before the second run, doubled for each later one.
    autocommit_backoff: Duration,
    /// Operations an incarnation enrolled from now on may hold above its
    /// retired prefix ([`Self::set_operation_admission_window`]).
    operation_admission_window: core::num::NonZeroU64,
    /// Max buffered (uncommitted) bytes per interactive transaction before it
    /// is aborted — caps leader memory a client can hold without committing.
    /// Set by the server from the `--interactive-txn-max-bytes` flag (passed
    /// via `COORDINODE_EXTRA_ARGS` in `/etc/coordinode/coordinode.conf`).
    max_interactive_txn_bytes: usize,
    /// Called after an interactive transaction opens, so an idle reaper with
    /// nothing to reap can sleep until there is something.
    interactive_begun: Option<Arc<dyn Fn() + Send + Sync>>,
    /// How many members this database's group holds now, set by the member
    /// that opened it. Blob payload is held only where it is written, so
    /// blob writes are refused and no blob is collected while the group
    /// holds others. Shared with the collector, which asks before each pass.
    group_members: Arc<parking_lot::RwLock<Option<blob::GroupMembers>>>,
    /// The orphan blob collector of this database's store.
    blob_collector: Arc<coordinode_storage::blob::gc::BlobCollector>,
    /// Its background worker, stopped on drop.
    _blob_collector_worker: coordinode_storage::blob::gc::CollectorWorker,
    /// Change-stream consumers registered with this database and the
    /// history kept for them; `None` for a store without a journal of its
    /// own. The journal is the deployment's: every namespace's session
    /// shares its registry.
    consumers: Option<Arc<consumers::Consumers>>,
    /// The name of the namespace this session works in.
    namespace_name: String,
}

/// What every namespace's session of one deployment shares: the services
/// that act for the deployment as a whole and must exist once in it.
#[derive(Clone)]
struct DeploymentServices {
    allocator: Arc<NodeIdAllocator>,
    proposal_id_gen: Arc<ProposalIdGenerator>,
    group_members: Arc<parking_lot::RwLock<Option<blob::GroupMembers>>>,
    consumers: Option<Arc<consumers::Consumers>>,
    journal_reclaim: Option<Arc<coordinode_storage::engine::journal_reclaim::JournalReclaimer>>,
}

/// A query whose parse + analyze + logical-plan-build succeeded, kept
/// around so repeated invocations of the same query string skip those
/// steps entirely. The optimizer passes (index selection, VectorTopK
/// annotation, predicate push-down) still run per call because they
/// depend on the live index registry / storage statistics and would
/// stale-bind if cached.
/// Settle a plan's vector consistency: a mode the query named in a hint wins,
/// then the session's `SET vector_consistency`, then what the query's
/// `read_consistency` implies (already in the plan).
fn apply_session_vector_consistency(
    plan: &mut planner::logical::LogicalPlan,
    hinted: bool,
    session: Option<VectorConsistencyMode>,
) {
    if let (false, Some(mode)) = (hinted, session) {
        plan.vector_consistency = mode;
    }
}

/// Whether a statement's run is recorded for the advisor.
pub(crate) enum Advice<'s> {
    /// Recorded, with the call site the client named, when the database
    /// records every statement.
    Record(Option<&'s SourceContext>),
    /// A cursor's first page: not recorded, but what the cursor is recorded
    /// as at its end is kept here, when the database records statements.
    Keep(&'s mut Option<CursorAdvice>),
    /// Not recorded: a later page of a cursor.
    Skip,
}

/// The call site a recorded statement is counted at, if its client named one;
/// `None` for a statement not recorded.
type RecordedAt<'s> = Option<Option<&'s SourceContext>>;

/// A lowered plan ready to run, with the identity the advisor records it by.
struct Statement<'q> {
    plan: StatementPlan<&'q Arc<planner::logical::LogicalPlan>>,
    /// Canonical form of the statement, literals scrubbed.
    canonical: &'q Arc<str>,
    /// Fingerprint over the canonical form.
    fingerprint: u64,
    /// The bound a `vector_build_wait` hint named, if any.
    build_wait: Option<Duration>,
    /// What its text searches take their indexes for together.
    text_searches: Option<&'q Arc<planner::text_searches::SharedSearches>>,
    /// The nodes it asks the record revisions of.
    asked_revisions: Option<&'q Arc<planner::record_revisions::AskedRevisions>>,
    /// `plan` is already the plan that runs, its access path chosen.
    optimized: bool,
    /// Where the statement's optimized form is kept when it is a point
    /// read through a B-tree index; `None` when it is not to be kept.
    point: Option<&'q PointSlot>,
    /// The plan before its parameters were bound, of a statement going on
    /// with them bound, kept for the advisor. It stays with the caller, so a
    /// statement without one moves no room for it.
    advised: &'q mut Option<planner::logical::LogicalPlan>,
    /// How long the statement ran before this run, in microseconds.
    ran_before_us: u64,
}

/// The optimized form of a cached statement that reads through one B-tree
/// index by an exact value, with the index it was chosen for. It is reused
/// only while that same definition still answers the lookup; any other
/// change of the catalog leaves the statement to the ordinary selection.
#[derive(Debug)]
struct PointTemplate {
    /// The plan as optimized, parameters unbound.
    plan: planner::logical::LogicalPlan,
    /// The index the plan reads through, and the generation of its
    /// definition the choice was made under.
    index: coordinode_query::index::IndexId,
    generation: coordinode_modality::GenerationId,
    label: String,
    property: String,
}

impl PointTemplate {
    /// Whether the definition the plan was chosen for still answers it.
    fn holds(&self, registry: &coordinode_query::index::IndexRegistry) -> bool {
        registry.look_at(self.index, |def| {
            def.is_some_and(|def| {
                def.generation == self.generation
                    && planner::answers_point_lookup(def, &self.label, &self.property)
            })
        })
    }
}

/// The kept [`PointTemplate`] of a cached statement, replaced when the
/// definition it was chosen for no longer answers it.
type PointSlot = parking_lot::RwLock<Option<Arc<PointTemplate>>>;

/// The index a point read reads through, with the label and property it
/// looks up, when `op` is exactly that shape: one `IndexScan` by a literal
/// or parameter, under projections of plain variables and properties and
/// limits. Anything else (vector, text, counter, subqueries, computed
/// columns) keeps the ordinary optimization on every run.
fn point_lookup_of(
    op: &planner::LogicalOp,
) -> Option<(coordinode_query::index::IndexId, &str, &str)> {
    use coordinode_query::plan::expr::Expr;
    match point_source(op)? {
        planner::LogicalOp::IndexScan {
            index,
            label,
            property,
            value_expr: Expr::Literal(_) | Expr::Parameter(_),
            ..
        } => Some((*index, label, property)),
        _ => None,
    }
}

/// The row source under a chain of projections of plain variables and
/// properties and of limits by a literal or parameter; `None` when the
/// chain holds anything else.
fn point_source(op: &planner::LogicalOp) -> Option<&planner::LogicalOp> {
    use coordinode_query::plan::expr::Expr;
    fn plain(expr: &Expr) -> bool {
        match expr {
            Expr::Variable(_) | Expr::Literal(_) | Expr::Parameter(_) => true,
            Expr::Property { base, .. } => plain(base),
            _ => false,
        }
    }
    match op {
        planner::LogicalOp::Project {
            input,
            items,
            distinct: false,
            ..
        } if items.iter().all(|item| plain(&item.expr)) => point_source(input),
        planner::LogicalOp::Limit {
            input,
            count: Expr::Literal(_) | Expr::Parameter(_),
        } => point_source(input),
        source => Some(source),
    }
}

/// Whether a lowered plan can optimize into a point read: the equality
/// index selection rewrites to an `IndexScan` ([`planner::point_equality`]),
/// by a literal or parameter, under the chain [`point_source`] accepts.
/// Decided once per cached statement, so writes and every other shape
/// (ranges, several inline properties) never consult a [`PointSlot`].
fn may_read_one_point(op: &planner::LogicalOp) -> bool {
    use coordinode_query::plan::expr::Expr;
    point_source(op)
        .and_then(planner::point_equality)
        .is_some_and(|eq| matches!(eq.key, Expr::Literal(_) | Expr::Parameter(_)))
}

#[derive(Debug)]
struct CachedPlan {
    /// Canonical form (literals scrubbed) — fed to the advisor.
    canonical: Arc<str>,
    /// Stable fingerprint over the canonical form.
    fingerprint: u64,
    /// Logical plan from `planner::build_logical_plan(&ast)`. Copied on
    /// a cache hit so the per-call optimizer passes mutate a fresh copy
    /// without invalidating the cache entry; shared by a statement that
    /// [runs as lowered](planner::LogicalOp::runs_as_lowered).
    plan: Arc<planner::logical::LogicalPlan>,
    /// The query named its own vector consistency in a hint.
    vector_consistency_hinted: bool,
    /// The bound the query named in a `vector_build_wait` hint, if any.
    vector_build_wait: Option<Duration>,
    /// Whether the statement writes, for routing it before it runs.
    writes: coordinode_query::frontend::StatementWrites,
    /// What its text searches take their indexes for together.
    text_searches: Option<Arc<planner::text_searches::SharedSearches>>,
    /// The nodes it asks the record revisions of.
    asked_revisions: Option<Arc<planner::record_revisions::AskedRevisions>>,
    /// The optimized form, kept when the statement is a point read through
    /// a B-tree index; `None` for a statement that cannot become one.
    point: Option<PointSlot>,
}

impl From<coordinode_query::frontend::ParsedQuery> for CachedPlan {
    fn from(parsed: coordinode_query::frontend::ParsedQuery) -> Self {
        let point = may_read_one_point(&parsed.plan.root).then(|| PointSlot::new(None));
        Self {
            canonical: parsed.canonical.into(),
            fingerprint: parsed.fingerprint,
            plan: Arc::new(parsed.plan),
            vector_consistency_hinted: parsed.vector_consistency_hinted,
            vector_build_wait: parsed.vector_build_wait,
            writes: parsed.writes,
            text_searches: parsed.text_searches,
            asked_revisions: parsed.asked_revisions,
            point,
        }
    }
}

/// A SQL statement parsed and lowered once, from [`Database::prepare_sql`],
/// to be asked about and then run on that same plan.
#[derive(Debug, Clone)]
pub struct PreparedSql {
    cached: Arc<CachedPlan>,
    writes: bool,
}

impl PreparedSql {
    /// Whether the statement writes, as its plan says before it runs. One
    /// that does not answers with rows.
    pub fn writes(&self) -> bool {
        self.writes
    }
}

/// Bounded query-string → [`CachedPlan`] cache shared across all
/// queries on this Database. Each `execute_cypher_*` entry-point hits
/// this before parsing.
///
/// Sizing: 1024 entries fits the working set of typical benchmark
/// workloads (a handful of distinct templates repeated millions of
/// times) and OLTP services (a few hundred prepared queries). On
/// overflow we evict one arbitrary entry — no LRU bookkeeping; the
/// trade-off is correct for stable workloads and acceptable when
/// the working set is small relative to the bound.
///
/// no-std: spin::RwLock + hashbrown::HashMap (drop-in).
struct PlanCache {
    inner: parking_lot::RwLock<std::collections::HashMap<String, Arc<CachedPlan>>>,
    max_entries: usize,
}

impl PlanCache {
    fn new(max_entries: usize) -> Self {
        Self {
            inner: parking_lot::RwLock::new(std::collections::HashMap::new()),
            max_entries,
        }
    }

    fn get(&self, query: &str) -> Option<Arc<CachedPlan>> {
        self.inner.read().get(query).cloned()
    }

    fn put(&self, query: String, entry: Arc<CachedPlan>) {
        let mut map = self.inner.write();
        if map.len() >= self.max_entries && !map.contains_key(&query) {
            // Bound the cache. Picking an arbitrary key is intentional:
            // proper LRU costs a write-lock on every hit (to bump
            // recency), which negates the read-concurrency win. For
            // stable workloads (same N templates forever) eviction
            // policy is irrelevant; for churning workloads, occasional
            // re-build on miss costs ≈ one parse+plan.
            if let Some(k) = map.keys().next().cloned() {
                map.remove(&k);
            }
        }
        map.insert(query, entry);
    }
}

/// A session setting a `SET` command changes. An embedded [`Database`] is one
/// session and applies it to itself; a server holds it per client session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionSetting {
    /// `SET vector_consistency = 'mode'`.
    VectorConsistency(VectorConsistencyMode),
    /// `SET vector_build_wait = '5s'`.
    VectorBuildWait(Duration),
    /// `SET query_memory_limit_mb = 512`: the memory limit of each later
    /// statement, in bytes, at most the administrative ceiling.
    QueryMemoryLimit(u64),
}

/// A session SET naming a known setting with a value it cannot take.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{setting}: {reason}")]
pub struct SessionSettingRefused {
    /// The setting named.
    pub setting: &'static str,
    /// Why the value was refused.
    pub reason: String,
}

/// What one statement runs under where its caller decides it, in place of
/// the database's own settings: a server passes its client session's here,
/// so one client's settings never reach another's statements. `None` keeps
/// the database's setting.
#[derive(Debug, Clone, Default)]
pub struct StatementOptions {
    /// Read concern of this statement.
    pub read_concern: Option<coordinode_core::txn::read_concern::ReadConcern>,
    /// Write concern of this statement.
    pub write_concern: Option<coordinode_core::txn::write_concern::WriteConcern>,
    /// Vector consistency, below a hint the query names.
    pub vector_consistency: Option<VectorConsistencyMode>,
    /// Bound on waiting for a vector index still being built, below a hint
    /// the query names.
    pub vector_build_wait: Option<Duration>,
    /// Memory limit of this statement in bytes, at most
    /// [`coordinode_core::budget::QUERY_MEMORY_CEILING`].
    pub query_memory_limit: Option<u64>,
    /// When this statement must have finished: a client's deadline. Work past
    /// it stops with a deadline error.
    pub deadline: Option<Instant>,
    /// How long this statement may run from when it starts; the database's
    /// ([`Database::set_statement_timeout`]) when `None`. The earlier of this
    /// and `deadline` ends it.
    pub statement_timeout: Option<coordinode_core::txn::command::StatementTimeout>,
    /// The switch that cancels this statement, held by whoever may cancel
    /// it: work after it is thrown stops with a cancellation error.
    pub cancel: Option<coordinode_core::budget::CancelFlag>,
    /// The client operation this statement carries out: its writes take
    /// effect at most once however often it is sent, and a retry of one that
    /// took effect runs nothing and reports
    /// [`DatabaseError::OperationSettled`]. See [`crate::operation`].
    pub operation: Option<crate::operation::OperationDescriptor>,
    /// Who this statement acts for, as an authentication adapter or a
    /// trusted host established it; `None` is the embedding host's own
    /// trusted access. A statement of an open transaction must act for the
    /// caller that began it.
    pub actor: Option<coordinode_core::txn::command::ActingContext>,
    /// Read for update: every node record this statement of an open
    /// transaction reads stays protected until the commit, which is refused
    /// with a conflict when another transaction wrote one after the view it
    /// was read from (before the read or after it). Only a statement of an
    /// open transaction reads for update; an autonomous one is refused.
    pub for_update: bool,
}

/// The settings one statement runs with: the session's own, with what the
/// caller named for this call in their place. The statement reads them here
/// and changes nothing of the [`Database`], which others share meanwhile.
#[derive(Debug, Clone)]
struct QuerySession {
    read_concern: coordinode_core::txn::read_concern::ReadConcernLevel,
    /// The snapshot timestamp the statement's read concern pins.
    snapshot_read_ts: Option<u64>,
    /// The statement's causal bounds, which its read must meet: refused as
    /// not ready otherwise, after a wait only when one is set.
    causal: CausalBound,
    write_concern: coordinode_core::txn::write_concern::WriteConcern,
    /// The session's vector consistency, when it set one.
    vector_consistency: Option<VectorConsistencyMode>,
    /// How long the statement waits for a vector index still being built,
    /// when the query names no bound of its own.
    vector_build_wait: Duration,
    /// Async AFTER COMMIT cascade generation for this statement. `0` for user
    /// statements; set to the queued event's generation when the dispatcher
    /// runs a trigger body so enqueued child events are stamped `generation + 1`.
    after_commit_generation: u32,
    /// The statement's execution budget, bound here, before it is planned.
    budget: Arc<coordinode_core::budget::QueryBudget>,
    /// The client operation an auto-commit statement carries out, and what
    /// it means.
    operation: Option<(
        crate::operation::OperationId,
        crate::operation::IntentDigest,
    )>,
    /// The principal an auto-commit statement acts for; `None` for the
    /// embedding host's own trusted access.
    actor: Option<coordinode_core::access::PrincipalId>,
}

/// A statement's causal bounds: what of a read concern its read must meet.
#[derive(Debug, Clone, Copy, Default)]
struct CausalBound {
    /// Every commit at or below this timestamp must be in the read's view.
    after_ts: Option<u64>,
    /// The log entry the read's member must have applied.
    after_position: Option<coordinode_core::txn::read_concern::HistoryPosition>,
    /// What the read does while a bound is not met yet.
    readiness: coordinode_core::txn::read_concern::Readiness,
}

impl QuerySession {
    /// Take the level, the snapshot pin and the causal bounds of `rc`.
    fn apply_read_concern(
        &mut self,
        rc: &coordinode_core::txn::read_concern::ReadConcern,
    ) -> Result<(), DatabaseError> {
        rc.validate()
            .map_err(|e| DatabaseError::Semantic(e.to_string()))?;
        self.read_concern = rc.level;
        self.snapshot_read_ts = rc.at_timestamp;
        self.causal = CausalBound {
            after_ts: rc.after_ts,
            after_position: rc.after_position,
            readiness: rc.readiness,
        };
        Ok(())
    }
}

/// When a readiness wait of `wait` ends: the wait is first cut at what is
/// left of an earlier deadline (`left`), then its end taken on the monotonic
/// clock. Zero ends now.
///
/// # Errors
///
/// [`DatabaseError::SettingsRefused`] when the clock cannot represent the
/// end, before anything waits.
pub(crate) fn wait_end(wait: Duration, left: Option<Duration>) -> Result<Instant, DatabaseError> {
    let effective = left.map_or(wait, |left| left.min(wait));
    Instant::now().checked_add(effective).ok_or_else(|| {
        DatabaseError::SettingsRefused(format!(
            "a wait of {wait:?} ends past what the clock can represent"
        ))
    })
}

/// How many times waits on this thread woke, for tests telling a wait woken
/// by its events from one that polls.
#[cfg(test)]
pub(crate) static CAUSAL_WAIT_TURNS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// How many times a wait on this thread went to sleep with every future it
/// waits on registered, for tests that act once a wait is really asleep.
#[cfg(test)]
pub(crate) static CAUSAL_WAIT_SLEEPS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// When each sleep of a wait ended, for tests timing how soon a wait reacts
/// to its event apart from the statement around it.
#[cfg(test)]
pub(crate) static CAUSAL_WAIT_WOKE: std::sync::Mutex<Vec<Instant>> =
    std::sync::Mutex::new(Vec::new());

/// How a wait on this thread ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitEnd {
    /// What it waited for came about.
    Ready,
    /// The statement was cancelled first.
    Cancelled,
    /// `until` passed first.
    TimedOut,
}

/// A view a read stands on, with what keeps its history.
struct PinnedView {
    /// Exclusive: the view holds the commits stamped below it.
    seqno: u64,
    pin: Option<coordinode_storage::engine::coordinator::SnapshotPin>,
}

/// Wakes the thread waiting in [`wait_on_events`].
struct ThreadWaker(std::thread::Thread);

impl std::task::Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Wait on this thread until `ready` resolves, `budget`'s statement is
/// cancelled or `until` passes, whichever comes first. The thread sleeps
/// until one of them: `ready` and the cancellation wake it through their
/// wakers, and `until` ends the sleep; nothing wakes it to look around. A
/// wake that lands before the thread parks is kept by the park token, and
/// each future checks its state again after registering, so none is lost.
fn wait_on_events(
    ready: impl Future<Output = ()>,
    budget: Option<&coordinode_core::budget::QueryBudget>,
    until: Instant,
) -> WaitEnd {
    let waker = std::task::Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = std::task::Context::from_waker(&waker);
    let mut ready = std::pin::pin!(ready);
    let mut cancelled = budget.map(coordinode_core::budget::QueryBudget::cancelled);
    loop {
        #[cfg(test)]
        CAUSAL_WAIT_TURNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if ready.as_mut().poll(&mut cx).is_ready() {
            return WaitEnd::Ready;
        }
        if let Some(thrown) = cancelled.as_mut()
            && std::pin::Pin::new(thrown).poll(&mut cx).is_ready()
        {
            return WaitEnd::Cancelled;
        }
        let Some(left) = until
            .checked_duration_since(Instant::now())
            .filter(|l| !l.is_zero())
        else {
            return WaitEnd::TimedOut;
        };
        #[cfg(test)]
        CAUSAL_WAIT_SLEEPS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        coordinode_core::blocking::may_block(|| std::thread::park_timeout(left));
        #[cfg(test)]
        if let Ok(mut woke) = CAUSAL_WAIT_WOKE.lock() {
            woke.push(Instant::now());
        }
    }
}

/// Wait `backoff` before a statement refused at commit for contention runs
/// again, within its `budget`.
///
/// The commits in flight on its keys were already waited out at its commit:
/// the refusal is a write that landed under its view, and the run again reads
/// past it. The pause spreads writers racing for one key; the statement's
/// cancellation and deadline end it too.
///
/// # Errors
///
/// [`DatabaseError::Budget`] when the statement is cancelled meanwhile.
fn pause_before_rerun(
    budget: &coordinode_core::budget::QueryBudget,
    backoff: Duration,
) -> Result<(), DatabaseError> {
    let left = budget.time_left_nanos().map(Duration::from_nanos);
    let until = wait_end(left.unwrap_or(UNLIMITED_WAIT), left)?;
    let paused = Instant::now()
        .checked_add(backoff)
        .map_or(until, |at| at.min(until));
    if wait_on_events(std::future::pending(), Some(budget), paused) == WaitEnd::Cancelled {
        return Err(DatabaseError::Budget(
            coordinode_core::budget::BudgetStop::Cancelled,
        ));
    }
    Ok(())
}

/// How long an ordinary read of a statement with no time limit may wait for
/// the state it needs: long enough that only the state arriving or the
/// statement's cancellation ends it, and representable by the monotonic
/// clock everywhere.
pub(crate) const UNLIMITED_WAIT: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// Nanoseconds on the process's monotonic clock: the clock statement
/// deadlines are read on.
fn monotonic_nanos() -> u64 {
    // no-std: the embedding host's monotonic clock.
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let epoch = *EPOCH.get_or_init(Instant::now);
    // u64 nanoseconds from the first statement span over 580 years.
    u64::try_from(epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// The budget of one statement: `limit` bytes of query memory, ending at
/// `deadline` when there is one, cancelled by `cancel` when it is thrown.
fn statement_budget(
    limit: u64,
    deadline: Option<Instant>,
    cancel: Option<coordinode_core::budget::CancelFlag>,
) -> Arc<coordinode_core::budget::QueryBudget> {
    let budget = coordinode_core::budget::QueryBudget::new(limit);
    let budget = match cancel {
        Some(flag) => budget.with_cancel(flag),
        None => budget,
    };
    Arc::new(match deadline {
        Some(deadline) => {
            // The deadline on the same clock `monotonic_nanos` reads; one
            // already past is the clock's present, so the first check stops.
            let now = monotonic_nanos();
            let left = deadline.saturating_duration_since(Instant::now());
            // A deadline beyond the clock's range is no deadline in practice:
            // the top of the range is never reached.
            let at = now.saturating_add(u64::try_from(left.as_nanos()).unwrap_or(u64::MAX));
            budget.with_deadline(at, monotonic_nanos)
        }
        None => budget,
    })
}

impl Drop for Database {
    fn drop(&mut self) {
        // Joined before anything closes when this is the last session of the
        // deployment: a round in flight holds the engine.
        drop(self.journal_reclaim.take());
        // Index builds are the one background task a Database can leave
        // behind: each holds an `Arc` on the engine and would go on inserting
        // into an index nobody can reach any more, against storage that is
        // closing under it, and keep the storage locked for the next
        // opening. Stop and join them here, as the oplog worker does
        // through its own Drop. A stopped key-shaped build stays recorded
        // and the next opening finishes it.
        self.vector_index_registry.cancel_all_builds();
        self.index_builds.shutdown();
        // Nothing uses an index copy any more: no statement outlives the
        // database, and the builds and checks are joined above.
        self.index_registry.close_local_guards(&self.engine);
    }
}

impl Database {
    /// Open or create a database at the given path.
    ///
    /// Uses `OwnedLocalProposalPipeline` for non-replicated operation. The
    /// optional `replication` module supplies the replicated operating mode,
    /// including transition of this store through `ReplicatedDatabase::from_database`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DatabaseError> {
        let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            path.as_ref(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        Self::open_with_config(config)
    }

    /// Open or create a database from an explicit [`StorageConfig`].
    ///
    /// Like [`Self::open`] but takes a pre-resolved storage configuration, so
    /// the caller can open a multi-endpoint topology rather than the single
    /// default endpoint `open` derives from a path. The maintenance CLI
    /// (`backup` / `restore`) uses this to open the same topology the server
    /// runs with. The primary data directory is
    /// [`StorageConfig::data_dir`]: the path of the first endpoint that is not
    /// volatile.
    ///
    /// Uses `OwnedLocalProposalPipeline` for embedded single-node mode; for
    /// cluster mode use [`Self::from_engine`] with a `RaftProposalPipeline`.
    pub fn open_with_config(config: StorageConfig) -> Result<Self, DatabaseError> {
        let path = config.data_dir().to_path_buf();
        let oracle = Arc::new(TimestampOracle::new());
        let deployment = coordinode_storage::engine::core::Deployment::open_embedded(
            &config,
            Arc::clone(&oracle),
        )?;
        // Its anchor namespace when the store holds several: the others are
        // reached by name ([`Self::session`]).
        #[cfg(feature = "tenancy")]
        let engine = deployment.anchored_store()?;
        // A build without namespaces opens a store of one, and refuses by
        // name one holding several.
        #[cfg(not(feature = "tenancy"))]
        let engine = deployment.single_store()?;
        let engine = Arc::new(engine);
        let pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline> =
            Arc::new(OwnedLocalProposalPipeline::new(&engine));
        // Embedded: the writes are local, no Raft entries to follow.
        Self::finish_open(&path, oracle, engine, pipeline, false, None, None)
    }

    /// Open an in-memory database backed by `lsm_tree::fs::MemFs`.
    ///
    /// Useful for:
    /// - Integration tests that exercise the full `EmbeddedDb`
    ///   stack (Cypher executor + storage + modality) without
    ///   needing host filesystem.
    /// - Ephemeral dev shells, in-process benchmarks, demo
    ///   environments that should not leave files behind.
    /// - CI matrix legs where `engine_for_logic()` from
    ///   `coordinode-test-fixtures` isn't a fit because the test
    ///   uses the full `Database::*` surface.
    ///
    /// **Persistence semantics:** no real disk I/O happens. Process
    /// restart loses all data. Tests that exercise WAL recovery /
    /// crash safety / reopen-after-flush MUST use [`Self::open`]
    /// with a `tempfile::TempDir` instead — MemFs doesn't simulate
    /// the persistence layer, only the FS-call surface.
    pub fn open_in_memory() -> Result<Self, DatabaseError> {
        // Virtual path under MemFs root. Doesn't have to exist on
        // the host FS — MemFs maintains its own tree under this.
        let virtual_path = std::path::PathBuf::from("/coordinode-embed-in-memory");
        let fs = Arc::new(lsm_tree::fs::MemFs::new());
        let config = StorageConfig::with_endpoints_no_persistence(vec![EndpointConfig::new(
            "default-memfs",
            &virtual_path,
            Media::Ram,
            Durability::Volatile,
            Tier::Memory,
        )])
        .with_fs(fs as Arc<dyn lsm_tree::fs::Fs>);
        let oracle = Arc::new(TimestampOracle::new());
        let engine = StorageEngine::open_with_oracle(&config, oracle.clone())?;
        let engine = Arc::new(engine);
        let pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline> =
            Arc::new(OwnedLocalProposalPipeline::new(&engine));
        // Embedded in-memory: the writes are local, no Raft entries to follow.
        Self::finish_open(&virtual_path, oracle, engine, pipeline, false, None, None)
    }

    /// Initialize a database from a pre-opened engine, oracle and pipeline,
    /// whose writes a Raft state machine applies: the TTL reaper submits its
    /// mutations through the pipeline for replication.
    ///
    /// It is given no group's log, so its consumers are served only from a
    /// journal the engine keeps of its own, and a store holding consumer
    /// registrations without one is refused. A member of a replicated group
    /// (the server, a replicated embedded database) opens through its
    /// member, which serves consumers from the group's log.
    pub fn from_engine(
        path: impl AsRef<Path>,
        engine: Arc<StorageEngine>,
        oracle: Arc<TimestampOracle>,
        pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline>,
    ) -> Result<Self, DatabaseError> {
        Self::from_engine_with(path, engine, oracle, pipeline, None)
    }

    /// [`Self::from_engine`] for a member of a replicated group, whose
    /// consumers are served from its group's log: the registrations an
    /// earlier run recorded are taken up by the one registry over that log.
    #[cfg(feature = "replication")]
    pub(crate) fn from_member_engine(
        path: impl AsRef<Path>,
        engine: Arc<StorageEngine>,
        oracle: Arc<TimestampOracle>,
        pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline>,
        group_consumers: consumers::GroupConsumers,
    ) -> Result<Self, DatabaseError> {
        Self::from_engine_with(path, engine, oracle, pipeline, Some(group_consumers))
    }

    fn from_engine_with(
        path: impl AsRef<Path>,
        engine: Arc<StorageEngine>,
        oracle: Arc<TimestampOracle>,
        pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline>,
        group_consumers: Option<consumers::GroupConsumers>,
    ) -> Result<Self, DatabaseError> {
        // The engine stamps log entries with a bound read from its clock, and
        // the database takes commit timestamps from `oracle`: two clocks would
        // let a bound pass over a commit the other one just took.
        if engine
            .oracle()
            .is_some_and(|clock| !Arc::ptr_eq(&clock, &oracle))
        {
            return Err(DatabaseError::Other(
                "the database's timestamp oracle is not the one its engine was opened with"
                    .to_string(),
            ));
        }
        // Cluster mode (RaftProposalPipeline): the state machine applies the
        // writes.
        Self::finish_open(
            path.as_ref(),
            oracle,
            engine,
            pipeline,
            true,
            None,
            group_consumers,
        )
    }

    /// A session of this database's deployment working in the namespace
    /// `namespace`: its own schema, indexes and data, with the services the
    /// deployment holds once (its log, clock, NodeId leases and change
    /// consumers) shared with this handle. The session is bound to the
    /// namespace for its whole life; the settings of this handle (memory and
    /// wait limits, trigger dispatch, transaction timeouts and retries) carry
    /// over to it.
    ///
    /// A session of a member of a group opens no transaction until its
    /// member tells it the member leads ([`Self::set_execution_tenure`]).
    ///
    /// # Errors
    ///
    /// [`DatabaseError::UnknownNamespace`] when the deployment holds no live
    /// namespace of that name; what opening its indexes refuses.
    pub fn session(&self, namespace: &str) -> Result<Self, DatabaseError> {
        let engine = match self.engine.engine_named(namespace) {
            Ok(engine) => engine,
            Err(
                coordinode_storage::error::StorageError::NoSuchNamespace { .. }
                | coordinode_storage::error::StorageError::UnknownNamespace { .. },
            ) => {
                return Err(DatabaseError::UnknownNamespace(namespace.to_owned()));
            }
            Err(e) => return Err(e.into()),
        };
        if engine.namespace() == self.engine.namespace() {
            return Err(DatabaseError::Semantic(format!(
                "this handle is already bound to namespace {namespace}"
            )));
        }
        let mut session = Self::finish_open(
            self.engine.data_dir(),
            Arc::clone(&self.oracle),
            Arc::new(engine),
            Arc::clone(&self.pipeline),
            self.cluster_mode,
            Some(DeploymentServices {
                allocator: Arc::clone(&self.allocator),
                proposal_id_gen: Arc::clone(&self.proposal_id_gen),
                group_members: Arc::clone(&self.group_members),
                consumers: self.consumers.clone(),
                journal_reclaim: self.journal_reclaim.clone(),
            }),
            None,
        )?;
        session.carry_settings_from(self);
        Ok(session)
    }

    /// The name of the namespace this handle works in.
    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace_name
    }

    /// Take over `other`'s settings: what the host or the server configured
    /// for its sessions, not what a statement changed for itself.
    fn carry_settings_from(&mut self, other: &Self) {
        self.operations = other.operations.clone();
        self.auto_advisory.store(
            other
                .auto_advisory
                .load(std::sync::atomic::Ordering::Relaxed),
            std::sync::atomic::Ordering::Relaxed,
        );
        self.vector_consistency = other.vector_consistency;
        self.vector_build_wait = other.vector_build_wait;
        self.query_memory_limit = other.query_memory_limit;
        self.statement_timeout = other.statement_timeout;
        self.read_concern = other.read_concern;
        self.write_concern = other.write_concern;
        self.stats_ttl = other.stats_ttl;
        self.extension_registry = other.extension_registry.clone();
        self.procedure_registry = other.procedure_registry.clone();
        self.adaptive_config = other.adaptive_config.clone();
        self.trigger_dispatch_config = other.trigger_dispatch_config;
        self.set_interactive_idle_timeout(other.interactive_idle_timeout);
        self.autocommit_attempts = other.autocommit_attempts;
        self.autocommit_backoff = other.autocommit_backoff;
        self.operation_admission_window = other.operation_admission_window;
        self.max_interactive_txn_bytes = other.max_interactive_txn_bytes;
        self.interactive_begun = other.interactive_begun.clone();
        self.set_interactive_timeout_outcome(other.interactive_timeout_outcome());
        self.carry_tenure_from(other);
    }

    /// Create a checkpoint (repair base + oplog copy) under
    /// `<data_dir>/checkpoints`, or where the group's member keeps its
    /// checkpoints, retaining the newest `keep`. Returns the new checkpoint
    /// path.
    ///
    /// A checkpoint is the base [`verify_and_repair`](Self::verify_and_repair)
    /// rebuilds a corrupt partition from. Take them periodically (see
    /// [`crate::repair::CheckpointScheduler`]) or before risky operations; the
    /// retained oplog journal rolls the base forward to the moment of repair.
    ///
    /// A database without a deployment identity takes one first: a repair
    /// tells this database's checkpoints from another's by it.
    ///
    /// # Errors
    ///
    /// The database holds history but has lost its identity; the checkpoint
    /// cannot be written, or an older one cannot be removed.
    pub fn checkpoint(&self, keep: usize) -> Result<std::path::PathBuf, DatabaseError> {
        Ok(self.engine.create_rebuild_base(keep)?)
    }

    /// Write a physical backup of the whole database into `target`, a
    /// directory that must not exist yet, typically on another device.
    ///
    /// The backup is this database as of the call: its data, schema,
    /// indexes and operation records, in one directory whatever endpoint
    /// layout the database has. [`Database::open`] opens it as a database of
    /// its own, the recovery of this one after its loss: a descriptor whose
    /// write the backup holds is settled there, one whose write came later is
    /// unknown there. Run it in place of this database, never beside it: both
    /// would answer the same descriptors from diverging histories. Writes go
    /// on while the backup is taken. On the same file system its files are
    /// hard links, elsewhere copies. Nothing is flushed for it: a `target`
    /// outside the database's endpoints grows nothing under them, so a
    /// database at its hard limit still writes its backup.
    ///
    /// # Errors
    ///
    /// `target` already exists or cannot be created, or a tree or the
    /// journal cannot be captured into it.
    pub fn physical_backup(
        &self,
        target: &Path,
    ) -> Result<coordinode_storage::engine::core::CheckpointSummary, DatabaseError> {
        let summary = self.engine.create_checkpoint(target)?;
        // The copy routes its levels to this database's endpoints; opening it
        // once as a checkpoint binds them to its one directory.
        drop(StorageEngine::open_checkpoint(target)?);
        Ok(summary)
    }

    /// Flush all in-memory writes to durable on-disk SSTs.
    ///
    /// Writes are already durable in the oplog journal once they return; this
    /// forces the active memtables out to SST segments so the on-disk image
    /// reflects the current state without waiting for a background flush. Useful
    /// before snapshotting the data directory or asserting on-disk layout.
    pub fn persist(&self) -> Result<(), DatabaseError> {
        Ok(self.engine.persist()?)
    }

    /// Read every partition in full and rebuild each damaged one from the
    /// latest checkpoint and the journal, or from the journal alone when it
    /// holds the whole history. Blob payloads come from wherever a whole copy
    /// is left, exact vectors from their nodes.
    ///
    /// `is_clean()` of the returned
    /// [`RepairReport`](crate::repair::RepairReport) is `false` when a rebuild
    /// was refused because no source gives what the tree held; the report says
    /// which and why, and the store must be restored from a backup. An open
    /// does not run this: it rebuilds only what the store already knows it
    /// owes.
    ///
    /// # Errors
    ///
    /// A rebuilt tree does not read back whole: its rebuild stays owed and the
    /// next open runs it again. A read or write failure of the store.
    pub fn verify_and_repair(&self) -> Result<crate::repair::RepairReport, DatabaseError> {
        let root = self.engine.checkpoint_root();
        Ok(crate::repair::verify_and_repair(&self.engine, &root)?)
    }

    /// Shared initialization logic for both `open()` and `open_with_pipeline()`.
    fn finish_open(
        path: &Path,
        oracle: Arc<TimestampOracle>,
        engine: Arc<StorageEngine>,
        pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline>,
        // Whether a Raft state machine applies the writes. The vector indexes
        // follow what is applied through a worker either way.
        follow_raft_applies: bool,
        // The deployment's services when this opens a further namespace's
        // session of a deployment already open; `None` opens the deployment.
        shared: Option<DeploymentServices>,
        // For a deployment a member of a replicated group opens: the group's
        // log its consumers are served from. Unused for a session.
        group_consumers: Option<consumers::GroupConsumers>,
    ) -> Result<Self, DatabaseError> {
        let opens_deployment = shared.is_none();
        // A capture checks the table trees it takes against the catalog.
        engine.set_catalog_inventory(Arc::new(coordinode_modality::schema::CatalogTables));
        // Repair on open, once per deployment, for an engine with its own
        // journal: what the store
        // already knows it owes (a rebuild a crash cut short, a salvage that
        // lost data) is rebuilt from the latest checkpoint and the journal,
        // or from the journal alone, BEFORE any state is read below. A tree
        // neither proves refuses the open: what it lost would read as rows
        // that never were. The open reads nothing to look for more: a
        // checkpoint on disk does not make it scrub the store, which is the
        // background scrub's or an operator's `verify_and_repair()`. Cluster
        // engines (no journal) skip this.
        if opens_deployment && engine.has_journal() {
            let root = engine.checkpoint_root();
            let report = crate::repair::repair_owed_on_open(&engine, &root)?;
            if !report.repaired.is_empty() || !report.repaired_tables.is_empty() {
                tracing::warn!(
                    repaired = ?report.repaired,
                    repaired_tables = ?report.repaired_tables,
                    clean = report.clean_after,
                    "auto-repaired corrupt trees and tables on open"
                );
            }
            if let Some(refused) = report.unrecoverable(engine.data_dir()) {
                tracing::error!(
                    refused_trees = ?report.refused_trees,
                    refused_tables = ?report.refused_tables,
                    checkpoint = ?report.checkpoint_used,
                    "trees or tables need a rebuild neither the checkpoint nor the journal \
                     can give; the store is not opened"
                );
                return Err(refused.into());
            }
            // Once nothing is owed, the journal keeps what a rebuild from the
            // newest checkpoint replays; a floor that cannot be read keeps the
            // whole journal.
            let keep_from = match crate::repair::latest_checkpoint(&root)? {
                Some(latest) => engine.checkpoint_replay_floor(&latest).unwrap_or_else(|e| {
                    tracing::warn!(error = %e, "checkpoint replay floor unreadable; keeping the journal");
                    0
                }),
                None => u64::MAX,
            };
            engine.set_journal_keep_from(keep_from);
        }

        // What a table's drop or replacement left if a crash cut it short. It
        // is never read, so a failure to remove it is not fatal.
        if let Err(e) = engine.remove_left_tables() {
            tracing::warn!(error = %e, "the tree of a dropped or replaced table is left behind");
        }

        // The index catalog, before anything in this open writes: a definition
        // this build cannot read refuses the open, rather than serving the
        // database without that index and the uniqueness it enforces.
        // Copies an earlier run left in use without closing their guards are
        // unfit until checked, from before the registry serves anything.
        let index_registry = Arc::new(coordinode_query::index::IndexRegistry::new());
        index_registry.recover_local_guards(&engine)?;
        index_registry.load_all(&engine)?;
        // A capture of the store says what this member proved of its index
        // copies, and a transfer received says what the sender proved.
        engine.set_index_copy_qualifier(Arc::new(
            coordinode_query::index::transfer::CopyQualifier::new(Arc::clone(&index_registry)),
        ))?;

        let proposal_id_gen = match &shared {
            Some(shared) => Arc::clone(&shared.proposal_id_gen),
            None => Arc::new(ProposalIdGenerator::with_base(fresh_proposal_id_base())),
        };

        // The verified field dictionary, before anything reads stored data:
        // a damaged or missing one refuses the open rather than serving
        // stored properties as absent.
        let fields = Arc::new(fields::FieldDictionary::open(
            Arc::clone(&engine),
            Arc::clone(&pipeline),
            Arc::clone(&proposal_id_gen),
            Arc::clone(&oracle),
        )?);
        let opened_view = fields.current()?;

        // Follow the applied commits (Raft entries, or the local commits of a
        // store without Raft) from before the rebuild below, so no commit
        // falls between what the rebuild reads and what the worker receives.
        // Commits arriving during the rebuild are the rebuild's to fold; the
        // worker's copy of them is a harmless upsert. The worker is also what
        // takes a committed deletion out of the graph.
        // The events stay until the worker has folded them: a vector search
        // answers the nodes they wrote from the store instead of waiting.
        // Past the configured capacity the applies do not wait: the queue
        // drops and the worker rebuilds its indexes from the store.
        let applied =
            engine.subscribe_applied_retained(Partition::Node, engine.index_feed_capacity());
        let vector_coverage = Arc::new(coordinode_query::index::IndexCoverage::new(
            applied.position(),
        ));

        // Load vector index definitions from schema: partition and rebuild
        // HNSW graphs from stored vectors (eager rebuild). The registry is
        // tier-backed: every index it registers persists f32 to LSM, which
        // stays the source of truth for reranking. The rebuild resolves the
        // ids its data was written with and registers none.
        let vector_index_registry = Arc::new(Self::load_vector_indexes(
            engine.clone(),
            &opened_view,
            1, /* shard_id */
        )?);

        // The rebuild above covered what the store held; the worker keeps the
        // indexes current with every entry applied from here on.
        vector_index_registry.set_coverage(Arc::clone(&vector_coverage));
        let vector_nudge = applied.nudger();
        let vector_worker = crate::vector_worker::VectorIndexWorker::spawn(
            Arc::clone(&engine),
            applied,
            Arc::clone(&vector_index_registry),
            Arc::clone(&fields) as Arc<dyn FieldRegistrar>,
            vector_coverage,
            1, /* shard_id */
        );

        // The text indexes follow the applied commits the same way: the
        // subscription opens before they are rebuilt from the store, so no
        // commit falls between the two, and searches answer the writes the
        // worker has not folded from the store.
        let text_applied =
            engine.subscribe_applied_retained(Partition::Node, engine.index_feed_capacity());
        let text_coverage = Arc::new(coordinode_query::index::IndexCoverage::new(
            text_applied.position(),
        ));
        // Each namespace numbers its own index generations, so two namespaces
        // indexing one label and property name the same index directory: each
        // keeps its indexes under a directory of its own.
        let text_indexes = path.join("text_indexes");
        if opens_deployment {
            // Every index is rebuilt from the store when its namespace opens,
            // and no namespace is open yet: what earlier runs left (dropped
            // generations, namespaces since dropped) only takes room.
            match std::fs::remove_dir_all(&text_indexes) {
                Ok(()) => engine.footprints().removed_tree(&text_indexes),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    engine.footprints().removed_partly(&text_indexes);
                    tracing::warn!(
                        path = %text_indexes.display(),
                        error = %e,
                        "text index files of an earlier run could not be removed"
                    );
                }
            }
        }
        let text_index_base = text_indexes.join(engine.namespace().as_raw().to_string());
        let text_index_registry = Arc::new(Self::load_text_indexes(
            &engine,
            &opened_view,
            1, /* shard_id */
            &text_index_base,
        )?);
        text_index_registry.set_coverage(Arc::clone(&text_coverage));
        // A change of what a type implies writes no node: the catalog watch
        // wakes the workers for it.
        let catalog_watch = crate::catalog_watch::CatalogWatch::spawn(
            &engine,
            vec![text_applied.nudger(), vector_nudge],
        );
        let text_worker = crate::text_worker::TextIndexWorker::spawn(
            Arc::clone(&engine),
            text_applied,
            Arc::clone(&text_index_registry),
            Arc::clone(&fields) as Arc<dyn FieldRegistrar>,
            text_coverage,
            1, /* shard_id */
        );
        let index_builds = coordinode_query::index::IndexBuildService::new(
            Arc::new(index_builds::DatabaseBuilds {
                engine: Arc::clone(&engine),
                oracle: Arc::clone(&oracle),
                pipeline: Arc::clone(&pipeline),
                proposal_id_gen: Arc::clone(&proposal_id_gen),
                fields: Arc::clone(&fields),
                registry: Arc::clone(&index_registry),
                text_registry: Arc::clone(&text_index_registry),
                vector_registry: Arc::clone(&vector_index_registry),
                shard_id: crate::repair::NODE_SHARD,
            }),
            coordinode_query::index::IndexBuildConfig::default(),
        );
        // Records the disagreements reads and writes find between an index
        // and its records, checks the generations they name, and checks
        // every index periodically.
        index_builds
            .start_maintenance()
            .map_err(DatabaseError::Other)?;

        // Every NodeId comes from a lease the log granted, taken on the first
        // CREATE and then kept one lease ahead in the background, so a crash
        // or a change of leader never reissues one (CE single-shard: hint 0).
        // One allocator for the deployment: a NodeId is unique across it.
        let allocator = match &shared {
            Some(shared) => Arc::clone(&shared.allocator),
            None => {
                let reserver = id_lease::PrefetchingReserver::start(
                    id_lease::LogLeaseReserver::new(
                        Arc::clone(&engine),
                        Arc::clone(&pipeline),
                        Arc::clone(&proposal_id_gen),
                        Arc::clone(&oracle),
                    ),
                )
                .map_err(|e| DatabaseError::Other(format!("start the NodeId lease worker: {e}")))?;
                Arc::new(NodeIdAllocator::leased(0, Arc::new(reserver)))
            }
        };

        // Start COMPUTED TTL background reaper (default: 60s interval, 1000 batch).
        let ttl_reaper_config = coordinode_query::index::ttl_reaper::TtlReaperConfig::default();
        let ttl_reaper_handle = if ttl_reaper_config.enabled {
            Some(coordinode_query::index::ttl_reaper::TtlReaperHandle::start(
                Arc::clone(&engine),
                1, // shard_id
                ttl_reaper_config,
                Arc::clone(&fields) as Arc<dyn FieldRegistrar>,
                Arc::clone(&oracle),
                Arc::clone(&pipeline),
                Arc::clone(&proposal_id_gen),
            ))
        } else {
            None
        };

        // The engine resolves a node from its id alone when it decides an
        // invariant claim, and node keys carry the shard ahead of the id. This
        // is where the two halves meet: the handle knows the shard, the engine
        // does the lookup.
        engine.set_node_shard(crate::repair::NODE_SHARD);

        // Orphan blob collection runs on its own thread, woken by releases
        // and by the work it knows falls due; a group that holds other
        // members collects nothing (see `blob::GroupMembers`).
        let group_members: Arc<parking_lot::RwLock<Option<blob::GroupMembers>>> = match &shared {
            Some(shared) => Arc::clone(&shared.group_members),
            None => Arc::new(parking_lot::RwLock::new(None)),
        };
        let blob_collector = coordinode_storage::blob::gc::BlobCollector::new(
            coordinode_storage::blob::BlobStore::through_pipeline(
                Arc::clone(&engine),
                Arc::clone(&oracle),
                Arc::clone(&pipeline),
                Arc::clone(&proposal_id_gen),
            ),
            coordinode_storage::blob::gc::GcPolicy::default(),
            blob::collection_activity(Arc::clone(&group_members), follow_raft_applies),
        );
        let blob_collector_worker = blob_collector.spawn();

        let (consumers, journal_reclaim) = match shared {
            Some(shared) => (shared.consumers, shared.journal_reclaim),
            None => {
                // Registrations recorded in an earlier run hold their history
                // again from here, before anything this open starts purges the
                // journal.
                let consumers =
                    consumers::Consumers::open(&engine, &pipeline, group_consumers)?.map(Arc::new);
                // After the registrations above hold their history again.
                let journal_reclaim = engine.deployment().start_journal_reclaim()?.map(Arc::new);
                (consumers, journal_reclaim)
            }
        };
        let namespace_name = engine
            .deployment()
            .live_namespaces()?
            .into_iter()
            .find(|(id, _)| *id == engine.namespace())
            .map(|(_, name)| name)
            // Dropped while it was being opened: the namespace is gone.
            .ok_or_else(|| {
                DatabaseError::UnknownNamespace(format!("#{}", engine.namespace().as_raw()))
            })?;

        let db = Self {
            engine,
            fields,
            allocator,
            shard_id: crate::repair::NODE_SHARD,
            operations: None,
            query_registry: Arc::new(QueryRegistry::new()),
            nplus1_detector: Arc::new(NPlus1Detector::new()),
            dismissed: Arc::new(DismissedSet::new()),
            auto_advisory: std::sync::atomic::AtomicBool::new(true),
            oracle,
            proposal_id_gen,
            pipeline,
            vector_consistency: None,
            vector_build_wait: DEFAULT_VECTOR_BUILD_WAIT,
            query_memory_limit: coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT,
            #[cfg(feature = "bench-alloc")]
            last_budget: parking_lot::Mutex::new(None),
            statement_timeout: coordinode_core::txn::command::StatementTimeout::Unlimited,
            read_concern: coordinode_core::txn::read_concern::ReadConcernLevel::default(),
            cached_stats: Mutex::new(None),
            stats_generation: AtomicU64::new(0),
            stats_ttl: Duration::from_secs(STATS_CACHE_TTL_SECS),
            #[cfg(test)]
            stats_computations: AtomicU64::new(0),
            write_concern: coordinode_core::txn::write_concern::WriteConcern::default(),
            index_registry,
            index_builds,
            vector_index_registry,
            _vector_worker: vector_worker,
            text_index_registry,
            _text_worker: text_worker,
            _catalog_watch: catalog_watch,
            extension_registry: ExtensionRegistry::new(),
            procedure_registry: ProcedureRegistry::with_builtins(),
            adaptive_config: AdaptiveConfig::default(),
            feedback_cache: FeedbackCache::default(),
            _ttl_reaper_handle: ttl_reaper_handle,
            journal_reclaim,
            cluster_mode: follow_raft_applies,
            trigger_dispatch_config: after_commit::TriggerDispatchConfig::default(),
            // 1024 entries is plenty for the workloads we benchmark
            // against — they repeat a small number of templates. The
            // bound prevents unbounded growth on adversarial inputs
            // that produce a fresh query string per call.
            plan_cache: Arc::new(PlanCache::new(1024)),
            interactive: Arc::new(interactive::Registry::new(
                Self::DEFAULT_INTERACTIVE_TXN_IDLE_TIMEOUT,
            )),
            interactive_idle_timeout: Self::DEFAULT_INTERACTIVE_TXN_IDLE_TIMEOUT,
            autocommit_attempts: Self::DEFAULT_AUTOCOMMIT_ATTEMPTS,
            autocommit_backoff: Self::DEFAULT_AUTOCOMMIT_BACKOFF,
            operation_admission_window: Self::DEFAULT_OPERATION_ADMISSION_WINDOW,
            max_interactive_txn_bytes: Self::DEFAULT_MAX_INTERACTIVE_TXN_BYTES,
            interactive_begun: None,
            group_members,
            blob_collector,
            _blob_collector_worker: blob_collector_worker,
            consumers,
            namespace_name,
        };
        // A store that owns its log takes up its unfinished index builds now;
        // a cluster member does it once it leads, since the builds are
        // written through the log.
        if !follow_raft_applies {
            db.resume_interrupted_index_builds()?;
        }
        Ok(db)
    }

    /// Load persisted vector index definitions from `schema:idx:*` and
    /// rebuild HNSW graphs by scanning stored vectors in the `node:` partition.
    ///
    /// Called during `Database::open()` for eager HNSW rebuild.
    fn load_vector_indexes(
        engine: Arc<StorageEngine>,
        fields: &FieldInterner,
        shard_id: u16,
    ) -> Result<coordinode_query::index::VectorIndexRegistry, DatabaseError> {
        use coordinode_query::index::IndexType;

        // Tier-backed registry: every registered HNSW index gets a
        // VectorTierHandle scoped to its `(label_id, property_id)`.
        let registry =
            coordinode_query::index::VectorIndexRegistry::with_vector_tier(engine.clone());

        // A definition the listing cannot read refuses the open: the
        // database is not served without one of its indexes.
        let hnsw_defs: Vec<_> = coordinode_query::index::ops::list_index_definitions(&engine)?
            .into_iter()
            .filter(|def| def.index_type == IndexType::Hnsw && def.vector_config.is_some())
            .collect();
        if hnsw_defs.is_empty() {
            return Ok(registry);
        }

        Self::register_and_populate_hnsw(
            &registry,
            fields,
            &engine,
            shard_id,
            &hnsw_defs,
            PopulateMode::Blocking,
        )?;
        Ok(registry)
    }

    /// Bring this member's vector indexes in line with the definitions the
    /// Schema partition holds: register and rebuild from stored nodes each
    /// one replicated after the database opened (a follower applying a
    /// leader's CREATE VECTOR INDEX), and drop each one whose definition is
    /// gone, stopping its build. Returns how many it registered or dropped.
    /// Cluster deployments call this alongside
    /// [`Self::refresh_btree_indexes`] whenever the applied index advances.
    ///
    /// # Errors
    ///
    /// The definitions, or the dimension an index took, could not be read.
    pub fn refresh_vector_indexes(&self) -> Result<usize, DatabaseError> {
        use coordinode_query::index::IndexType;
        // The registered ones first: an index is registered after its
        // definition is stored, so one missing from the catalog read below
        // was dropped, not created since.
        let registered = self.vector_index_registry.all_definitions();
        let stored: Vec<_> = coordinode_query::index::ops::list_index_definitions(&self.engine)?
            .into_iter()
            .filter(|d| d.index_type == IndexType::Hnsw && d.vector_config.is_some())
            .collect();

        let mut changed = 0usize;
        for def in &registered {
            if !stored.iter().any(|d| d.id == def.id) && self.vector_index_registry.let_go(def.id) {
                changed += 1;
            }
        }
        let new_defs: Vec<_> = stored
            .into_iter()
            .filter(|d| !registered.iter().any(|r| r.id == d.id))
            .collect();
        if !new_defs.is_empty() {
            Self::register_and_populate_hnsw(
                &self.vector_index_registry,
                &self.fields.current()?,
                &self.engine,
                self.shard_id,
                &new_defs,
                PopulateMode::Background,
            )?;
            changed += new_defs.len();
        }
        Ok(changed)
    }

    /// Bring this member's text indexes in line with the definitions the
    /// Schema partition holds: register and rebuild from the store each one
    /// replicated after the database opened (a follower applying a leader's
    /// CREATE TEXT INDEX), and drop each one whose definition is gone.
    /// Returns how many indexes it registered or dropped. Cluster
    /// deployments call this whenever the applied index advances, beside
    /// [`Self::refresh_vector_indexes`].
    pub fn refresh_text_indexes(&self) -> Result<usize, DatabaseError> {
        use coordinode_query::index::IndexType;
        let stored: Vec<_> = coordinode_query::index::ops::list_index_definitions(&self.engine)?
            .into_iter()
            .filter(|d| d.index_type == IndexType::Text && d.text_config.is_some())
            .collect();
        let registered = self.text_index_registry.definitions();

        let mut changed = 0usize;
        for def in &registered {
            if !stored.iter().any(|d| d.id == def.id) {
                self.text_index_registry.unregister_index(def.id);
                changed += 1;
            }
        }
        let new_defs: Vec<_> = stored
            .into_iter()
            .filter(|d| !registered.iter().any(|r| r.id == d.id))
            .collect();
        if !new_defs.is_empty() {
            Self::populate_text_indexes(
                &self.text_index_registry,
                &self.engine,
                &self.fields.current()?,
                self.shard_id,
                &new_defs,
            );
            changed += new_defs.len();
        }
        Ok(changed)
    }

    /// Register the given HNSW definitions in `registry` and build them
    /// beside whatever writes are landing (shared by the open-time loader
    /// and the cluster refresh path).
    ///
    /// On open the build blocks until the indexes are whole, one scan for
    /// all of them. A replica bringing up an index another member defined
    /// builds each one in the background, owned by the registry so a drop
    /// cancels it; the caller runs on the async runtime and must not block.
    ///
    /// # Errors
    ///
    /// The dimension an index took could not be read; none is registered.
    fn register_and_populate_hnsw(
        registry: &coordinode_query::index::VectorIndexRegistry,
        fields: &FieldInterner,
        engine: &Arc<StorageEngine>,
        shard_id: u16,
        hnsw_defs: &[coordinode_query::index::IndexDefinition],
        mode: PopulateMode,
    ) -> Result<(), coordinode_modality::StoreError> {
        // The dimension each one took is known before its graph takes a
        // vector, and with none stored any more.
        for def in hnsw_defs {
            registry.follow_dimension(def);
            coordinode_query::index::take_bound_dimension(engine, registry, def)?;
        }

        // Resolve (label, property) to the ids the definition was published
        // with, build per-index tier handles, then register each HNSW with
        // its tier bound. A rebuild only resolves: it registers nothing, so
        // it can never give a name an id its data was not written with.
        let mut resolved = Vec::with_capacity(hnsw_defs.len());
        for def in hnsw_defs {
            let (Some(label_id), Some(property_id)) =
                (fields.lookup(&def.label), fields.lookup(def.property()))
            else {
                tracing::error!(
                    index = %def,
                    label = %def.label,
                    property = %def.property(),
                    "vector index names have no field binding; the index stays offline"
                );
                continue;
            };
            let tier = registry.tier_handle(label_id, property_id);
            // Registered already, by the statement that created it on this
            // member: that statement's build fills it.
            if let Some(claim) = registry.register_for_build(def.clone(), tier) {
                resolved.push((def, property_id, claim));
            }
            coordinode_query::index::judge_by_registered(engine, &def.label);
        }
        Self::populate_hnsw(registry, engine, shard_id, resolved, mode);
        Ok(())
    }

    /// Fill the registered graphs `resolved` names, each with the field id
    /// of its property and the claim that owns it. How each build ends is
    /// told by the index's health.
    fn populate_hnsw(
        registry: &coordinode_query::index::VectorIndexRegistry,
        engine: &Arc<StorageEngine>,
        shard_id: u16,
        resolved: Vec<(
            &coordinode_query::index::IndexDefinition,
            u32,
            coordinode_query::index::BuildClaim,
        )>,
        mode: PopulateMode,
    ) {
        let mut members = Vec::with_capacity(resolved.len());
        for (def, field_id, claim) in resolved {
            let Some((hnsw, health, tier)) = registry.graph_to_fill(&def.label, def.property())
            else {
                tracing::warn!(index = %def, "registered vector index has no graph to build");
                continue;
            };
            // The index covers the nodes of every type implying its label.
            let carriers =
                match coordinode_query::index::membership::label_carriers(engine, &def.label) {
                    Ok(carriers) => carriers,
                    Err(reason) => {
                        tracing::warn!(index = %def, %reason, "HNSW rebuild on open failed");
                        health.mark_offline(reason.to_string());
                        continue;
                    }
                };
            members.push((def, field_id, (hnsw, tier), health, carriers, claim));
        }

        // Each graph is filled with the members of its label's carriers now,
        // the interpretation it answers with.
        for (def, _, _, _, carriers, _) in &members {
            registry.record_built(&def.label, def.property(), carriers.clone());
        }
        match mode {
            PopulateMode::Blocking => {
                // One build fills them all, under one claim: an index another
                // owner took over since its registration is that owner's.
                let mut claim: Option<coordinode_query::index::BuildClaim> = None;
                let mut owned = Vec::with_capacity(members.len());
                for (def, field_id, hnsw, health, carriers, own) in members {
                    let taken = match claim.as_mut() {
                        None => {
                            claim = Some(own);
                            true
                        }
                        Some(claim) => claim.absorb(own),
                    };
                    if taken {
                        owned.push((def, field_id, hnsw, health, carriers));
                    }
                }
                let members = owned;
                let Some(claim) = claim else {
                    return;
                };
                let targets: Vec<coordinode_query::index::BuildTarget<'_>> = members
                    .iter()
                    .map(|(def, field_id, (hnsw, tier), health, carriers)| {
                        coordinode_query::index::BuildTarget {
                            hnsw: hnsw.as_ref(),
                            health: health.as_ref(),
                            label: &def.label,
                            carriers: carriers.as_ref(),
                            field_id: *field_id,
                            tier: tier.as_ref(),
                        }
                    })
                    .collect();
                // On its own thread: the build may pause the Raft applies,
                // which blocks, and the caller can be on the async runtime.
                let outcome = std::thread::scope(|scope| {
                    scope
                        .spawn(|| {
                            coordinode_query::index::VectorBuild {
                                engine,
                                token: claim.token(),
                                shard_id,
                                targets: &targets,
                            }
                            .run()
                        })
                        .join()
                });
                match outcome {
                    Ok(Ok(outcome)) => tracing::info!(
                        indexes = targets.len(),
                        ?outcome,
                        "rebuilt HNSW indexes on open"
                    ),
                    Ok(Err(reason)) => {
                        for (def, _, _, health, _) in &members {
                            tracing::warn!(index = %def, %reason, "HNSW rebuild on open failed");
                            health.mark_offline(reason.clone());
                        }
                    }
                    Err(_) => {
                        for (def, _, _, health, _) in &members {
                            tracing::warn!(index = %def, "HNSW rebuild on open panicked");
                            health.mark_offline("panic in the rebuild on open".to_string());
                        }
                    }
                }
                // Let go only once the outcome is published: an owner
                // waiting to take an index over writes after it.
                drop(claim);
            }
            PopulateMode::Background => {
                for (def, field_id, hnsw, health, carriers, claim) in members {
                    Self::spawn_replica_build(
                        registry, engine, shard_id, claim, def, field_id, hnsw, health, carriers,
                    );
                }
            }
        }
    }

    /// Build `def` on a replica in the background, the way a `CREATE VECTOR
    /// INDEX` does on the member that ran it: `claim` owns the index, so
    /// dropping it or a rebuild taking it over stops the build and waits.
    #[allow(clippy::too_many_arguments)]
    fn spawn_replica_build(
        registry: &coordinode_query::index::VectorIndexRegistry,
        engine: &Arc<StorageEngine>,
        shard_id: u16,
        claim: coordinode_query::index::BuildClaim,
        def: &coordinode_query::index::IndexDefinition,
        field_id: u32,
        (hnsw, tier): (
            Arc<std::sync::RwLock<coordinode_vector::hnsw::HnswIndex>>,
            Option<coordinode_vector::storage::VectorTierHandle>,
        ),
        health: Arc<coordinode_vector::health::HealthSignal>,
        carriers: Option<coordinode_query::index::membership::LabelCarriers>,
    ) {
        let engine = Arc::clone(engine);
        let name = def.to_string();
        let label = def.label.clone();
        // The index was registered rebuilding; without a build it would stay
        // so, and a blocked reader would wait on it until its timeout.
        let unbuilt = Arc::clone(&health);
        let spawned =
            registry.spawn_build(claim, format!("vec-replica-{name}"), move |build_token| {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    coordinode_query::index::VectorBuild {
                        engine: engine.as_ref(),
                        token: &build_token,
                        shard_id,
                        targets: &[coordinode_query::index::BuildTarget {
                            hnsw: hnsw.as_ref(),
                            health: health.as_ref(),
                            label: &label,
                            carriers: carriers.as_ref(),
                            field_id,
                            tier: tier.as_ref(),
                        }],
                    }
                    .run()
                }));
                match outcome {
                    Ok(Ok(outcome)) => {
                        tracing::info!(index = %name, ?outcome, "vector index built on replica");
                    }
                    Ok(Err(reason)) => {
                        tracing::warn!(index = %name, %reason, "vector index build on replica failed");
                        health.mark_offline(reason);
                    }
                    Err(_) => {
                        tracing::warn!(index = %name, "vector index build on replica panicked");
                        health.mark_offline("panic in the replica build".to_string());
                    }
                }
            });
        match spawned {
            Ok(()) => {}
            Err(e) => {
                tracing::warn!(index = %def, error = %e, "could not spawn the replica build");
                unbuilt.mark_offline(format!("could not start the build: {e}"));
            }
        }
    }

    /// Load the persisted text index definitions and rebuild their tantivy
    /// indexes by scanning the stored nodes in the `node:` partition.
    fn load_text_indexes(
        engine: &StorageEngine,
        interner: &FieldInterner,
        shard_id: u16,
        base_dir: &Path,
    ) -> Result<coordinode_query::index::TextIndexRegistry, DatabaseError> {
        use coordinode_query::index::IndexType;

        let registry = coordinode_query::index::TextIndexRegistry::new(base_dir)
            .with_footprints(engine.footprints().clone());

        // A definition the listing cannot read refuses the open: the
        // database is not served without one of its indexes.
        let text_defs: Vec<_> = coordinode_query::index::ops::list_index_definitions(engine)?
            .into_iter()
            .filter(|def| def.index_type == IndexType::Text && def.text_config.is_some())
            .collect();

        Self::populate_text_indexes(&registry, engine, interner, shard_id, &text_defs);
        Ok(registry)
    }

    /// Register `text_defs` in `registry` and rebuild each from the nodes
    /// stored on `shard_id`. A rebuild replaces what the index held, so a
    /// document of a node deleted while the process was down does not
    /// survive it.
    fn populate_text_indexes(
        registry: &coordinode_query::index::TextIndexRegistry,
        engine: &StorageEngine,
        interner: &FieldInterner,
        shard_id: u16,
        text_defs: &[coordinode_query::index::IndexDefinition],
    ) {
        let mut total_docs = 0usize;
        for def in text_defs {
            match registry.register(def.clone()) {
                Ok(true) => {}
                // Registered by another path (the statement that created it)
                // which builds it: a second build would be work for nothing.
                Ok(false) => continue,
                Err(e) => {
                    tracing::warn!("failed to register text index {def}: {e}");
                    continue;
                }
            }
            for property in &def.properties {
                let rebuilt = registry.rebuild_index(&def.label, property, |language| {
                    coordinode_query::index::text_registry::stored_texts(
                        engine,
                        shard_id,
                        interner,
                        &def.label,
                        (property, language),
                        coordinode_query::executor::runner::wall_clock_us(),
                    )
                    .map_err(String::from)
                });
                match rebuilt {
                    Ok(docs) => total_docs += docs,
                    Err(e) => {
                        tracing::warn!("failed to rebuild text index {def} on {property}: {e}")
                    }
                }
            }
        }
        if total_docs > 0 {
            tracing::info!(
                "rebuilt {} text index(es) with {total_docs} document(s)",
                text_defs.len()
            );
        }
    }

    /// The principal a statement acting for `actor` commits as: `None` for
    /// the host's trusted access.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::NamespaceMismatch`] for a principal bound to another
    /// namespace than this database's; [`DatabaseError::SettingsRefused`]
    /// for a principal whose subject or trust scope no grant can name.
    /// The principal `actor` names, whichever namespace it is bound to: an
    /// issuer belongs to a stable subject in its trust scope, not to a
    /// namespace, and operation records are the deployment's.
    /// Refuses a principal in a build without `tenancy`, which checks none:
    /// running its call as the trusted host would grant it everything.
    #[allow(clippy::unnecessary_wraps)]
    fn principals_built() -> Result<(), DatabaseError> {
        #[cfg(not(feature = "tenancy"))]
        return Err(DatabaseError::WithoutTenancy(
            "a call acting for a principal".to_owned(),
        ));
        #[cfg(feature = "tenancy")]
        Ok(())
    }

    fn acting_principal(
        actor: &coordinode_core::txn::command::ActingContext,
    ) -> Result<Option<coordinode_core::access::PrincipalId>, DatabaseError> {
        use coordinode_core::txn::command::ActingContext;
        let ActingContext::Principal(principal) = actor else {
            return Ok(None);
        };
        Self::principals_built()?;
        coordinode_core::access::PrincipalId::new(&principal.subject, &principal.trust_scope)
            .map(Some)
            .map_err(|e| DatabaseError::SettingsRefused(e.to_string()))
    }

    fn statement_principal(
        &self,
        actor: Option<&coordinode_core::txn::command::ActingContext>,
    ) -> Result<Option<coordinode_core::access::PrincipalId>, DatabaseError> {
        use coordinode_core::txn::command::ActingContext;
        let Some(ActingContext::Principal(principal)) = actor else {
            return Ok(None);
        };
        Self::principals_built()?;
        if *principal.namespace != *self.namespace() {
            return Err(DatabaseError::NamespaceMismatch {
                principal: principal.namespace.to_string(),
                session: self.namespace().to_owned(),
            });
        }
        coordinode_core::access::PrincipalId::new(&principal.subject, &principal.trust_scope)
            .map(Some)
            .map_err(|e| DatabaseError::SettingsRefused(e.to_string()))
    }

    /// Admit a call acting for `actor` on this namespace for `purpose`, by
    /// the rights the catalog holds now: a typed call that neither runs a
    /// statement nor commits as its principal is checked here, before it
    /// reads or changes anything. The trusted host is admitted to every
    /// purpose.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::AccessRefused`] naming the right the principal
    /// lacks; [`DatabaseError::NamespaceMismatch`] for a principal bound to
    /// another namespace; [`DatabaseError::WithoutTenancy`] for a principal
    /// in a build without access control; the catalog cannot be read.
    pub fn admit_call(
        &self,
        actor: &coordinode_core::txn::command::ActingContext,
        purpose: CallPurpose,
    ) -> Result<(), DatabaseError> {
        let Some(principal) = self.statement_principal(Some(actor))? else {
            return Ok(());
        };
        #[cfg(feature = "tenancy")]
        {
            use coordinode_core::access::{AccessRefusal, MissingRight, NamespaceRole};
            use coordinode_storage::engine::access;
            let deployment = self.engine.deployment();
            let namespace = self.engine.namespace();
            let least = match purpose {
                CallPurpose::Read => {
                    return access::may_read(deployment, &principal, namespace)?
                        .map_err(DatabaseError::AccessRefused);
                }
                CallPurpose::Write => NamespaceRole::Writer,
                CallPurpose::ChangeSchema => NamespaceRole::Admin,
            };
            // Each role grants what the ones below it do.
            let enough = access::effective_role(deployment, &principal, namespace)?
                .is_some_and(|held| held >= least);
            if enough || access::deployment_rights(deployment, &principal)?.admin {
                Ok(())
            } else {
                Err(DatabaseError::AccessRefused(AccessRefusal {
                    principal,
                    missing: MissingRight::Namespace {
                        namespace,
                        role: least,
                    },
                }))
            }
        }
        // A build without access control admits no principal to anything.
        #[cfg(not(feature = "tenancy"))]
        {
            let _unchecked = (principal, purpose);
            Err(DatabaseError::WithoutTenancy(
                "a call acting for a principal".to_owned(),
            ))
        }
    }

    /// The session defaults as they stand, for one statement.
    fn capture_session(&self) -> QuerySession {
        QuerySession {
            read_concern: self.read_concern,
            snapshot_read_ts: None,
            causal: CausalBound::default(),
            write_concern: self.write_concern,
            vector_consistency: self.vector_consistency,
            vector_build_wait: self.vector_build_wait,
            after_commit_generation: 0,
            budget: self.default_budget(),
            operation: None,
            // The handle's own statements: the embedding host's trusted
            // access.
            actor: None,
        }
    }

    /// If the query is a recognized session-SET command, apply its
    /// effect to the Database's defaults and return `true` (caller
    /// should short-circuit and return an empty result set). Returns
    /// `false` for regular Cypher.
    ///
    /// Lifts SET handling out of `execute_cypher_impl` so the impl
    /// can stay on `&self`; this method needs `&mut self` because it
    /// mutates the session default field.
    fn try_apply_session_set(&mut self, query: &str) -> Result<bool, DatabaseError> {
        match Self::parse_session_set(query).transpose()? {
            Some(SessionSetting::VectorConsistency(mode)) => {
                self.vector_consistency = Some(mode);
                Ok(true)
            }
            Some(SessionSetting::VectorBuildWait(wait)) => {
                self.vector_build_wait = wait;
                Ok(true)
            }
            Some(SessionSetting::QueryMemoryLimit(bytes)) => {
                self.query_memory_limit = bytes;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Execute a Cypher query with source location context.
    ///
    /// Same as `execute_cypher()` but also records the source call site
    /// in the advisor registry for debug source tracking.
    pub fn execute_cypher_with_source(
        &mut self,
        query: &str,
        source: &SourceContext,
    ) -> Result<Vec<Row>, DatabaseError> {
        if self.try_apply_session_set(query)? {
            return Ok(Vec::new());
        }
        let session = self.capture_session();
        self.execute_cypher_impl(
            query,
            Advice::Record(Some(source)),
            None,
            &session,
            TxnMode::AutoCommit,
            &mut None,
        )
        .map(|(rows, _, _)| rows)
    }

    /// Execute a Cypher query with both source context and bound parameters.
    ///
    /// Combines source tracking (advisor N+1 detection) with parameter binding.
    /// Used by the gRPC server when the client provides both.
    pub fn execute_cypher_with_params_and_source(
        &mut self,
        query: &str,
        params: std::collections::HashMap<String, coordinode_core::graph::types::Value>,
        source: &SourceContext,
    ) -> Result<Vec<Row>, DatabaseError> {
        let params = if params.is_empty() {
            None
        } else {
            Some(params)
        };
        if self.try_apply_session_set(query)? {
            return Ok(Vec::new());
        }
        let session = self.capture_session();
        self.execute_cypher_impl(
            query,
            Advice::Record(Some(source)),
            params,
            &session,
            TxnMode::AutoCommit,
            &mut None,
        )
        .map(|(rows, _, _)| rows)
    }

    /// Register an extension-op handler under `name`. An enterprise layer (or
    /// an integration test) calls this at setup so that extension operators
    /// (a trailing clause on CREATE VECTOR INDEX, etc.) dispatch to it; a plain
    /// CE Database registers none. Idempotent on the name (last registration
    /// wins). Must be called before the queries that produce the op.
    pub fn register_extension(
        &mut self,
        name: impl Into<String>,
        handler: Arc<dyn ExtensionHandler>,
    ) {
        self.extension_registry.register(name, handler);
    }

    /// Add a procedure `CALL` can run and `dbms.procedures()` lists. Called at
    /// setup by an enterprise layer or an embedder.
    ///
    /// # Errors
    ///
    /// [`ProcedureError::DuplicateName`] when a procedure of that name is
    /// already registered, built-in or not; the existing one stays.
    pub fn register_procedure(
        &mut self,
        procedure: Arc<dyn Procedure>,
    ) -> Result<(), ProcedureError> {
        self.procedure_registry.register(procedure)
    }

    /// The procedures `CALL` dispatches to.
    pub fn procedures(&self) -> &ProcedureRegistry {
        &self.procedure_registry
    }

    /// Execute a Cypher query and return result rows.
    ///
    /// Automatically tracks query fingerprint and execution time in the
    /// query advisor registry for performance analysis.
    pub fn execute_cypher(&mut self, query: &str) -> Result<Vec<Row>, DatabaseError> {
        if self.try_apply_session_set(query)? {
            return Ok(Vec::new());
        }
        let session = self.capture_session();
        self.execute_cypher_impl(
            query,
            Advice::Record(None),
            None,
            &session,
            TxnMode::AutoCommit,
            &mut None,
        )
        .map(|(rows, _, _)| rows)
    }

    /// Execute a SQL statement (`SELECT` / `INSERT`) against the relational
    /// TABLE modality.
    ///
    /// SQL is parsed and lowered natively into the same neutral `LogicalPlan`
    /// as Cypher via the [`SqlFrontend`](coordinode_query::sql::SqlFrontend),
    /// then run through the identical dialect-agnostic execute path. A schema
    /// statement answers, and ends out of time, as
    /// [`Self::execute_cypher_shared_with`] says.
    pub fn execute_sql(&self, query: &str) -> Result<Vec<Row>, DatabaseError> {
        let deadline = self.statement_deadline(Instant::now(), None, None);
        let prepared = self.prepare_sql(query)?;
        self.run_sql(&prepared, None, deadline, HandBack::Nothing)
            .map(|result| result.rows)
    }

    /// Parse and lower `query`, or find it already lowered: what a server
    /// needs to know of a statement before it runs it with
    /// [`Self::execute_admitted_sql`].
    ///
    /// # Errors
    ///
    /// The text is not a statement the SQL frontend reads.
    pub fn prepare_sql(&self, query: &str) -> Result<PreparedSql, DatabaseError> {
        use coordinode_query::frontend::QueryFrontend;
        let cached = match self.plan_cache.get(query) {
            Some(cached) => cached,
            None => {
                let parsed = coordinode_query::sql::SqlFrontend::new().parse(query)?;
                let cached = Arc::new(CachedPlan::from(parsed));
                self.plan_cache.put(query.to_string(), Arc::clone(&cached));
                cached
            }
        };
        let writes = cached
            .writes
            .resolve(&|name| self.procedures().writes(name));
        Ok(PreparedSql { cached, writes })
    }

    /// Run `statement` for a server that admitted it: it ends at `deadline`,
    /// whatever the database's own statement timeout. It reads a view holding
    /// every commit through `after_ts`, when given, waiting for one within
    /// that time. The answer of one that changed the schema is given once the
    /// next statement can use it ([`Answered::when_in_view`]).
    ///
    /// # Errors
    ///
    /// As [`Self::execute_sql`]; [`DatabaseError::Budget`] once the deadline
    /// passes.
    pub fn execute_admitted_sql(
        &self,
        statement: &PreparedSql,
        after_ts: Option<u64>,
        deadline: Option<Instant>,
    ) -> Result<AdmittedRun<Answered<CypherResult>>, DatabaseError> {
        let (mut unapplied, mut in_view) = (None, None);
        let result = self.run_sql(
            statement,
            after_ts,
            deadline,
            HandBack::Locked {
                unapplied: &mut unapplied,
                in_view: &mut in_view,
            },
        )?;
        Ok(match unapplied {
            Some(_) => AdmittedRun::AdmitAgain(()),
            None => AdmittedRun::Done(Answered::new(result, in_view)),
        })
    }

    fn run_sql(
        &self,
        statement: &PreparedSql,
        after_ts: Option<u64>,
        deadline: Option<Instant>,
        hand_back: HandBack<'_>,
    ) -> Result<CypherResult, DatabaseError> {
        let mut session = self.capture_session();
        session.causal.after_ts = after_ts;
        session.budget = statement_budget(self.query_memory_limit, deadline, None);
        self.run_cached(
            &statement.cached,
            Advice::Record(None),
            None,
            &session,
            TxnMode::AutoCommit,
            &mut None,
            None,
            hand_back,
        )
        .map(|(rows, write_stats, _)| CypherResult { rows, write_stats })
    }

    /// Execute a Cypher query with bound parameters.
    ///
    /// Parameters replace `$name` references in the query before execution.
    /// This is the safe way to pass user input — prevents injection attacks.
    pub fn execute_cypher_with_params(
        &mut self,
        query: &str,
        params: std::collections::HashMap<String, coordinode_core::graph::types::Value>,
    ) -> Result<Vec<Row>, DatabaseError> {
        let params = if params.is_empty() {
            None
        } else {
            Some(params)
        };
        if self.try_apply_session_set(query)? {
            return Ok(Vec::new());
        }
        let session = self.capture_session();
        self.execute_cypher_impl(
            query,
            Advice::Record(None),
            params,
            &session,
            TxnMode::AutoCommit,
            &mut None,
        )
        .map(|(rows, _, _)| rows)
    }

    /// Execute a Cypher query end-to-end with full session-level overrides and
    /// observable mutation statistics. The single entry point used by the gRPC
    /// `CypherService.execute_cypher` handler — propagates the client's
    /// `read_concern` and `write_concern` to the executor (replacing the
    /// previous behaviour where they were validated but silently ignored) and
    /// returns [`CypherResult`] with [`WriteStats`] so gRPC `QueryStats` can
    /// surface real mutation counts instead of hardcoded zeros.
    ///
    /// `read_concern` and `write_concern` are one-shot overrides
    /// applied only to this call's query session; session defaults
    /// on the Database are not touched.
    pub fn execute_cypher_full(
        &mut self,
        query: &str,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        source: Option<&SourceContext>,
        read_concern: Option<coordinode_core::txn::read_concern::ReadConcern>,
        write_concern: Option<coordinode_core::txn::write_concern::WriteConcern>,
    ) -> Result<CypherResult, DatabaseError> {
        if self.try_apply_session_set(query)? {
            return Ok(CypherResult {
                rows: Vec::new(),
                write_stats: WriteStats::default(),
            });
        }
        let mut session = self.capture_session();
        if let Some(ref rc) = read_concern {
            session.apply_read_concern(rc)?;
        }
        if let Some(wc) = write_concern {
            session.write_concern = wc;
        }

        let params = params.filter(|p| !p.is_empty());
        self.execute_cypher_impl(
            query,
            Advice::Record(source),
            params,
            &session,
            TxnMode::AutoCommit,
            &mut None,
        )
        .map(|(rows, write_stats, _)| CypherResult { rows, write_stats })
    }

    /// A fresh read timestamp for a statement, pinned in the same step it is
    /// allocated. The pin goes into `hold`, which the caller keeps for the
    /// statement; pinned later, at the first read, the watermark can already
    /// have passed it and the read would be refused.
    ///
    /// A read concern that must not see a write a crash can still take back
    /// (`majority`, `snapshot`, `linearizable`) reads the durable view below
    /// it: chosen from what is in memory, with no sync and no wait.
    /// Check what of a statement's causal bounds this store judges before its
    /// read, and the timestamp bound its view must meet.
    ///
    /// A replicated member's read fence has already established both bounds
    /// against the applied log and the closed bound, waiting only when the
    /// read allowed it. A standalone store has no log, so a position cannot
    /// name its history. On either, the timestamp bound is met once no commit
    /// at or below it is in flight, which a read that allows a wait waits for
    /// here: a commit is applied through the log before its writer withdraws
    /// its registration, so a member that applied the bound's prefix can still
    /// hold one of its commits in flight for that moment.
    /// A `durable` read (`majority`, `snapshot`, `linearizable`) views only
    /// what a crash cannot take back, so its bound is met once, besides, every
    /// journal entry at or below it is synced: a volatile write under the
    /// bound is waited for until the journal syncs it, not answered as not
    /// ready from a view stepped back below it.
    /// The clock is not advanced to the bound: a bound this store's clock has
    /// not reached was not issued here, and moving the clock would not apply
    /// what was committed under another. The wait ends with the statement's
    /// `budget`, when its deadline passes or it is cancelled.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::SettingsRefused`] for a position on a standalone store,
    /// or a wait whose end the clock cannot represent;
    /// [`DatabaseError::ReadNotReady`] at once for an immediate read whose
    /// bound is not met;
    /// [`DatabaseError::Budget`] when the budget ends the wait.
    ///
    /// A caller on an async runtime waits first through
    /// [`Self::causal_bound_met`], holding no thread; this check then finds
    /// the bound met.
    fn prepare_causal_read(
        &self,
        causal: &CausalBound,
        budget: Option<&coordinode_core::budget::QueryBudget>,
        durable: bool,
    ) -> Result<Option<u64>, DatabaseError> {
        let replicated = self.engine.raft_fence().is_some();
        if causal.after_position.is_some() && !replicated {
            return Err(DatabaseError::SettingsRefused(
                "a causal position counts entries of a consensus history, and this database \
                 runs without one: bound the read by the receipt's operation time instead"
                    .to_owned(),
            ));
        }
        let Some(bound) = causal.after_ts else {
            return Ok(None);
        };
        // A bound already met, the usual case, is answered by one look at the
        // commits in flight; the wait is set up only for a real delay.
        if !self.causal_blocked(bound, durable) {
            return Ok(Some(bound));
        }
        if causal.readiness == coordinode_core::txn::read_concern::Readiness::Immediate {
            return Err(DatabaseError::ReadNotReady {
                requested: bound,
                ready_through: self.causal_ready_through(bound, durable),
            });
        }
        // Woken by its events alone: a commit under the bound finishing, the
        // statement's cancellation, or its deadline.
        let left = budget
            .and_then(coordinode_core::budget::QueryBudget::time_left_nanos)
            .map(Duration::from_nanos);
        let until = wait_end(left.unwrap_or(UNLIMITED_WAIT), left)?;
        match wait_on_events(self.causal_bound_met(bound, durable), budget, until) {
            WaitEnd::Ready => Ok(Some(bound)),
            WaitEnd::Cancelled => Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled,
            )),
            WaitEnd::TimedOut => {
                if let Some(budget) = budget {
                    budget.check()?;
                }
                Err(DatabaseError::Budget(
                    coordinode_core::budget::BudgetStop::Deadline,
                ))
            }
        }
    }

    /// Whether a read bounded below by `bound` is held back here now: by a
    /// commit at or below it in flight, or for a `durable` read by a journal
    /// entry at or below it not yet synced.
    fn causal_blocked(&self, bound: u64, durable: bool) -> bool {
        let pending = self.engine.pending_commits();
        let scope = self.engine.view_scope();
        if durable {
            pending.durable_blocked_at(bound, scope)
        } else {
            pending.in_flight_at(bound, scope).is_some()
        }
    }

    /// What a read of this database's namespace bounded below by `after_ts`
    /// waits for: no commit it can see (its namespace's or a shared one) at
    /// or below it in flight, and for a `durable` read every journal entry at
    /// or below it synced. A commit confined to another namespace changes
    /// nothing it reads and is not waited for. The wait holds no thread and
    /// no lock of the database; the caller bounds it.
    pub fn causal_bound_met(
        &self,
        after_ts: u64,
        durable: bool,
    ) -> impl Future<Output = ()> + Send + 'static {
        let scope = self.engine.view_scope();
        if durable {
            self.engine.pending_commits().durable_at(after_ts, scope)
        } else {
            self.engine.pending_commits().complete_at(after_ts, scope)
        }
    }

    /// How far a read of this database's namespace bounded below by
    /// `after_ts` is complete here now: just below the first commit it can
    /// see at or below it still in flight, or for a `durable` read below the
    /// first journal entry not yet synced; `None` when the bound is met, or
    /// when what holds it back is the first timestamp there is.
    pub fn causal_ready_through(&self, after_ts: u64, durable: bool) -> Option<u64> {
        let pending = self.engine.pending_commits();
        let scope = self.engine.view_scope();
        if durable {
            return pending.durable_ready_through(after_ts, scope);
        }
        pending
            .in_flight_at(after_ts, scope)
            .and_then(|blocking| blocking.checked_sub(1))
    }

    /// Whether a read at exactly `at` has something to wait for here: a commit
    /// of this namespace at or below it, or the sync of one, or on a member
    /// the entry that proves none is missing. Not once that time is held.
    ///
    /// # Errors
    ///
    /// The refusal of a time not held that no wait brings, decided before
    /// anything waits, a view the time does not need included:
    /// [`DatabaseError::OutsideRetention`] when its history is gone;
    /// [`DatabaseError::ReadNotReady`] for one still ahead of the clock, which is
    /// refused rather than slept up to.
    pub fn awaits_time(&self, at: NamedTime) -> Result<bool, DatabaseError> {
        let ts = at.ts;
        let member = self.engine.raft_fence().is_some();
        let pending = self.engine.pending_commits();
        if pending.holds_time(ts, self.engine.view_scope(), member) {
            return Ok(false);
        }
        if let Some(oldest_readable) = self.collected_past(at) {
            return Err(DatabaseError::OutsideRetention {
                requested: ts,
                oldest_readable,
            });
        }
        let reached = ts <= self.oracle.current().as_raw()
            || i64::try_from(ts)
                .is_ok_and(|ts| ts < coordinode_query::executor::runner::wall_clock_us());
        if !reached {
            return Err(self.time_not_ready(at));
        }
        Ok(true)
    }

    /// The oldest timestamp readable here, when the history a read at exactly
    /// `at` needs is collected here already. `None` while it is not.
    fn collected_past(&self, at: NamedTime) -> Option<u64> {
        let oldest = self.engine.oldest_readable_seqno();
        // The snapshot a read at `ts` is served from is one past it; at the
        // top of the domain there is none past it to be collected.
        if at.from_history || oldest <= at.ts.saturating_add(1) {
            return None;
        }
        // Above `ts` plus one, so at least 1.
        Some(oldest - 1)
    }

    /// Whether this member answers a read at exactly `at` now: it holds all
    /// the time covers, and has not collected its history. Another member may
    /// answer one this member does not, each collecting its own.
    pub fn answers_time_now(&self, at: NamedTime) -> bool {
        let member = self.engine.raft_fence().is_some();
        self.collected_past(at).is_none()
            && self
                .engine
                .pending_commits()
                .holds_time(at.ts, self.engine.view_scope(), member)
    }

    /// The refusal of a read at exactly `at`, not held here now.
    fn time_not_ready(&self, at: NamedTime) -> DatabaseError {
        let member = self.engine.raft_fence().is_some();
        // At the top of the domain nothing is above the time to include.
        let view = at.ts.saturating_add(1);
        DatabaseError::ReadNotReady {
            requested: at.ts,
            ready_through: self
                .engine
                .pending_commits()
                .complete_below(view, self.engine.view_scope(), member)
                .checked_sub(1),
        }
    }

    /// Refuse a read at exactly `at` that cannot be answered however long it
    /// waits, or, for an immediate one, that is not ready now. Whether it is
    /// left to wait.
    ///
    /// # Errors
    ///
    /// As [`Self::awaits_time`]; [`DatabaseError::ReadNotReady`] for an immediate
    /// read of a time not held.
    fn check_time(
        &self,
        at: NamedTime,
        readiness: coordinode_core::txn::read_concern::Readiness,
    ) -> Result<bool, DatabaseError> {
        use coordinode_core::txn::read_concern::Readiness;
        let awaits = self.awaits_time(at)?;
        if awaits && readiness == Readiness::Immediate {
            return Err(self.time_not_ready(at));
        }
        Ok(awaits)
    }

    /// Ready once a read at exactly `at` misses nothing it covers here. The
    /// wait holds no thread and no lock of the database; the caller bounds
    /// it.
    pub fn time_held(&self, at: NamedTime) -> impl Future<Output = ()> + Send + 'static {
        let member = self.engine.raft_fence().is_some();
        self.engine
            .pending_commits()
            .time_held(at.ts, self.engine.view_scope(), member)
    }

    /// Wait until a read at exactly `at` misses nothing it covers here, for
    /// as long as `budget` allows: asleep, woken by the commits, the syncs
    /// and the entries that bring it. A read that is not to wait for it is
    /// refused at once.
    ///
    /// # Errors
    ///
    /// As [`Self::check_time`];
    /// [`DatabaseError::Budget`] when the budget ends the wait;
    /// [`DatabaseError::SettingsRefused`] when its end cannot be represented.
    fn await_time(
        &self,
        at: NamedTime,
        readiness: coordinode_core::txn::read_concern::Readiness,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> Result<(), DatabaseError> {
        if !self.check_time(at, readiness)? {
            return Ok(());
        }
        wait_in_budget(self.time_held(at), budget)
    }

    /// Before a statement refused for a commit it did not see runs again:
    /// wait until a view chosen for `session` can hold every commit landed
    /// here so far, the one it met among them. Until one can, every run would
    /// read below that commit and be refused again. What holds the views back
    /// is a commit in flight stamped before it, however slow, or on a member
    /// just elected a log that has not closed past it. A commit stamped later
    /// holds nothing up. `false` for a session that waits for nothing, when
    /// no such view is there yet.
    ///
    /// # Errors
    ///
    /// As [`Self::await_view_holding`].
    fn await_applied_in_view(&self, session: &QuerySession) -> Result<bool, DatabaseError> {
        self.await_view_holding(self.engine.landed_commit_ceiling()?, session)
    }

    /// The view (exclusive) of a read that names no time, pinned: the latest
    /// one nothing can land under while it is read, so every modality
    /// resolves at one state of the store. It is below every commit in flight
    /// here this namespace can see, and on a member applying a log also at or
    /// below the one proven whole for it ([`StorageEngine::pin_whole_view`]):
    /// a commit of another namespace in flight holds it back only where
    /// nothing here tells whose it is.
    /// A `durable` view stays, besides, below every journal entry not yet
    /// synced; a `local` one holds those.
    ///
    /// The view can be older than a commit already acknowledged; a read that
    /// must hold one is bounded by it. A member whose log has settled no view
    /// yet, or none past the read's causal bound, has nothing to answer from:
    /// the read waits for the entry that settles it, asleep until that entry
    /// applies, for as long as its `budget` allows. A caller on an async
    /// runtime waits before it calls, holding no thread.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::ReadNotReady`] at once for an immediate read with no
    /// settled view; [`DatabaseError::Budget`] when the budget ends the wait.
    fn pin_whole_view(
        &self,
        durable: bool,
        causal: &CausalBound,
        budget: Option<&coordinode_core::budget::QueryBudget>,
    ) -> Result<PinnedView, DatabaseError> {
        use coordinode_core::budget::BudgetStop;
        use coordinode_core::txn::read_concern::Readiness;

        let immediate = causal.readiness == Readiness::Immediate;
        let pending = self.engine.pending_commits();
        let scope = self.engine.view_scope();
        let bound = causal.after_ts.unwrap_or(0);
        loop {
            // An immediate read takes the view there is: its bound is checked
            // against that view.
            if !immediate && self.engine.is_unsettled_at(bound, scope) {
                let left = budget
                    .and_then(coordinode_core::budget::QueryBudget::time_left_nanos)
                    .map(Duration::from_nanos);
                let until = wait_end(left.unwrap_or(UNLIMITED_WAIT), left)?;
                match wait_on_events(pending.whole_above(bound, scope), budget, until) {
                    WaitEnd::Ready => {}
                    WaitEnd::Cancelled => {
                        return Err(DatabaseError::Budget(BudgetStop::Cancelled));
                    }
                    WaitEnd::TimedOut => {
                        return Err(DatabaseError::Budget(BudgetStop::Deadline));
                    }
                }
            }
            let pinned = self
                .engine
                .pin_whole_view(scope, durable, || self.oracle.next().as_raw());
            match pinned {
                Some((seqno, pin)) => return Ok(PinnedView { seqno, pin }),
                None if immediate => {
                    return Err(DatabaseError::ReadNotReady {
                        requested: causal
                            .after_ts
                            .unwrap_or_else(|| self.oracle.current().as_raw()),
                        ready_through: None,
                    });
                }
                // Withdrawn since the wait: a snapshot is being installed.
                None => {}
            }
        }
    }

    /// A causal receipt covering every commit applied here by the moment of
    /// the call, and nothing a member applying the same log cannot be brought
    /// to. A read or transaction bounded by it sees what was in force here
    /// when it was taken, an activation of background schema work included.
    ///
    /// It is not cut at a read view: a durable view steps back below a commit
    /// still in flight, which leaves out a later commit already applied. On a
    /// replicated member it is the observed commit ceiling, which covers every
    /// applied entry and which the closed bound reaches; not the clock, which
    /// an idle group never closes a bound up to. Standalone it is the clock,
    /// which a bounded read meets once the commits under it have landed.
    ///
    /// ```
    /// let dir = tempfile::tempdir().unwrap();
    /// let db = coordinode_embed::Database::open(dir.path()).unwrap();
    /// let before = db.causal_receipt();
    /// assert!(db.causal_receipt() >= before);
    /// ```
    pub fn causal_receipt(&self) -> u64 {
        // One clock stamps every commit here, so it is at or above each one
        // applied by now.
        let now = self.oracle.current().as_raw();
        // The ceiling takes an exclusive view; at the top of the domain there
        // is nothing above `now` to include.
        let view = now.checked_add(1).unwrap_or(now);
        self.engine.observed_commit_ceiling(view).unwrap_or(now)
    }

    /// The version of a node: the timestamp of the commit that last wrote it,
    /// or `None` when there is no such node.
    ///
    /// This is the number a conditional write is stated against. It is the
    /// commit timestamp rather than a counter of the node's own, so the same
    /// value a write receipt already returns is the one a later write
    /// conditions on.
    pub fn node_version(
        &self,
        node_id: coordinode_core::graph::node::NodeId,
    ) -> Result<Option<u64>, DatabaseError> {
        let key = coordinode_core::graph::node::encode_node_key(self.shard_id, node_id);
        Ok(self
            .engine
            .record_version(coordinode_storage::engine::partition::Partition::Node, &key)?)
    }

    /// The version of a node as the statement `hold` came from saw it: read
    /// on the very snapshot the statement read, which `hold` keeps readable.
    /// A statement's receipt ([`WriteStats::read_ts`]) can name an earlier
    /// point than its snapshot on a replicated member, so it does not name
    /// where the statement read. `None` when the node was not there, or when
    /// the statement read no snapshot (an empty view, which returns no node).
    ///
    /// # Errors
    ///
    /// The node's original commit is not known
    /// ([`DatabaseError::RevisionUnavailable`]).
    pub fn node_version_held(
        &self,
        hold: &ReadHold,
        node_id: coordinode_core::graph::node::NodeId,
    ) -> Result<Option<u64>, DatabaseError> {
        let Some(snapshot) = hold.snapshot() else {
            return Ok(None);
        };
        let key = coordinode_core::graph::node::encode_node_key(self.shard_id, node_id);
        Ok(self.engine.record_version_at(
            &snapshot,
            coordinode_storage::engine::partition::Partition::Node,
            &key,
        )?)
    }

    /// Run one pass of the COMPUTED TTL reaper now, as the background reaper
    /// runs it: expired records are deleted by committed transactions, which
    /// replicate and reach every follower of the applied commits (the vector
    /// indexes among them). For a host that wants expiry applied without
    /// waiting for the reaper's next interval.
    ///
    /// # Errors
    ///
    /// The field dictionary could not be read; nothing was reaped.
    pub fn reap_expired(
        &self,
    ) -> Result<coordinode_query::index::ttl_reaper::ComputedTtlReapResult, DatabaseError> {
        coordinode_query::index::ttl_reaper::reap_pass(
            &self.engine,
            self.shard_id,
            coordinode_query::index::ttl_reaper::TtlReaperConfig::default().batch_size,
            self.fields.as_ref(),
            &self.oracle,
            self.pipeline.as_ref(),
            &self.proposal_id_gen,
        )
        .map_err(|e| DatabaseError::Other(format!("field dictionary: {e}")))
    }

    /// Default idle timeout for an open interactive transaction.
    pub const DEFAULT_INTERACTIVE_TXN_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

    /// Default runs of an auto-commit statement refused at commit for
    /// contention. Each run after the first waits for a view that holds what
    /// was committed at the refusal, then for
    /// [`Self::DEFAULT_AUTOCOMMIT_BACKOFF`] doubled per run.
    pub const DEFAULT_AUTOCOMMIT_ATTEMPTS: core::num::NonZeroU32 =
        core::num::NonZeroU32::new(6).expect("six is not zero");

    /// Default wait before the second run of a refused auto-commit statement.
    pub const DEFAULT_AUTOCOMMIT_BACKOFF: Duration = Duration::from_millis(2);
}

impl Database {
    /// Default admission window of a new incarnation: 65 536 operations above
    /// its retired prefix, about 6 MiB of records at most per incarnation.
    pub const DEFAULT_OPERATION_ADMISSION_WINDOW: core::num::NonZeroU64 =
        core::num::NonZeroU64::new(crate::operation::DEFAULT_ADMISSION_WINDOW)
            .expect("the default window is not zero");

    /// Default max buffered bytes per interactive transaction (256 MiB).
    pub const DEFAULT_MAX_INTERACTIVE_TXN_BYTES: usize = 256 * 1024 * 1024;

    /// Vector-index builds running on this node right now, with live progress.
    ///
    /// Each entry is `(index, label, property, health)`, where `health` is the
    /// same `Rebuilding { progress, eta_ms, indexed_hlc }` the search path and
    /// the metrics exporter read. An empty result means no build is in flight,
    /// which after a [`Self::cancel_index_build`] or a `DROP VECTOR INDEX` is
    /// a guarantee, not a sample: both join the build before returning.
    ///
    /// This is one node's view. An index partitioned across nodes is built per
    /// node, and the cluster-wide picture is the coordinator's aggregation of
    /// these per-node answers.
    pub fn index_builds(
        &self,
    ) -> Vec<(
        String,
        String,
        String,
        Option<coordinode_vector::health::IndexHealthState>,
    )> {
        self.vector_index_registry.build_progress()
    }

    /// Cancel the index build `operation` (the generation it fills, as a
    /// creating statement and [`Self::index_build_status`] report it).
    /// Returns whether a build was stopped; `false` when it already had an
    /// outcome or no build has the operation.
    ///
    /// A key-shaped build is cancelled through its record, in the commit
    /// that also withdraws the index it was creating with the constraint
    /// that owns it, or keeps an index it was rebuilding, failed. It cannot
    /// undo a publication that committed first. So is the build of a vector
    /// index declared without a dimension until it has found out what the
    /// stored vectors say of it; filling this member's graph goes on after
    /// that and is not cancelled with it. Any other vector build stops and
    /// is joined: the index keeps what the build inserted (an insert is an
    /// upsert, so a later build re-covers those nodes once) and the build
    /// writes nothing afterwards.
    ///
    /// # Errors
    ///
    /// The cancellation could not be committed; or a change of what a type
    /// implies is cancelled, and what it kept apart in the indexes was not
    /// folded back within the wait for older transactions: the error says so,
    /// and the fold goes on in the background.
    pub fn cancel_index_build(
        &self,
        operation: coordinode_query::index::GenerationId,
    ) -> Result<bool, DatabaseError> {
        self.index_builds
            .cancel(operation)
            .map_err(DatabaseError::Other)
    }

    /// Every index build the catalog records or an executor of this process
    /// holds: the record (index, generation, what it does on failure, its
    /// state) and, while this process runs it, whether it waits for a seat
    /// or for older transactions, or how far it has indexed.
    ///
    /// # Errors
    ///
    /// The records could not be read.
    pub fn index_build_status(
        &self,
    ) -> Result<Vec<coordinode_query::index::BuildStatus>, DatabaseError> {
        Ok(self.index_builds.builds()?)
    }

    /// How many statements sleep now until an index build of this process
    /// ends, for a test acting once one has begun to wait.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn statements_waiting_for_builds(&self) -> usize {
        self.index_builds.waiting()
    }

    /// The index build `operation`, after waiting up to `wait` for its
    /// outcome; `None` when no build has the operation. Waiting cancels
    /// nothing: a waiter that gives up leaves the build running.
    ///
    /// # Errors
    ///
    /// The record could not be read.
    pub fn index_build(
        &self,
        operation: coordinode_query::index::GenerationId,
        wait: Duration,
    ) -> Result<Option<coordinode_query::index::BuildStatus>, DatabaseError> {
        Ok(self.index_builds.status(operation, wait)?)
    }

    /// The duplicates the index build `operation` repaired (`ON DUPLICATE
    /// RENAME`), in node order: each node, property, and the value replaced
    /// by which. Every one is a committed change of the node, kept whatever
    /// the build's outcome, and one this member's reads see: a replica lists
    /// a repair once its view holds it.
    ///
    /// # Errors
    ///
    /// The records could not be read, or this member has no view to read yet
    /// and the database's statement timeout ended the wait for one.
    pub fn index_build_repairs(
        &self,
        operation: coordinode_query::index::GenerationId,
    ) -> Result<Vec<coordinode_query::index::DuplicateRepairRecord>, DatabaseError> {
        let view = self.pin_statement_view()?;
        Ok(coordinode_modality::LocalIndexStore::new(&self.engine)
            .list_repairs_at(view.seqno, operation)
            .map_err(coordinode_query::executor::runner::ExecutionError::from)?)
    }

    /// The view a statement of this database run now without settings of its
    /// own would read, pinned.
    fn pin_statement_view(&self) -> Result<PinnedView, DatabaseError> {
        self.pin_whole_view(
            self.read_concern.is_durable(),
            &CausalBound::default(),
            Some(&self.default_budget()),
        )
    }

    /// [`Self::index_build_repairs`], telling an operation this member's
    /// reads know from one they do not: `None` when no index build has
    /// `operation` in the view the repairs are read at.
    ///
    /// # Errors
    ///
    /// As [`Self::index_build_repairs`].
    pub fn find_index_build_repairs(
        &self,
        operation: coordinode_query::index::GenerationId,
    ) -> Result<Option<Vec<coordinode_query::index::DuplicateRepairRecord>>, DatabaseError> {
        let view = self.pin_statement_view()?;
        Ok(self.index_builds.repairs_at(view.seqno, operation)?)
    }

    /// How index builds run: how many fill indexes at once and how long a
    /// backfill waits for the transactions opened before its index.
    pub fn index_build_config(&self) -> coordinode_query::index::IndexBuildConfig {
        self.index_builds.config()
    }

    /// Retune index builds while the database runs (server config wiring).
    pub fn set_index_build_config(&self, config: coordinode_query::index::IndexBuildConfig) {
        self.index_builds.set_config(config);
    }

    /// Set the interactive-transaction idle timeout (server config wiring).
    pub fn set_interactive_idle_timeout(&mut self, timeout: Duration) {
        self.interactive_idle_timeout = timeout;
        self.interactive.set_idle_timeout(timeout);
    }

    /// How an auto-commit statement refused at commit for contention is run
    /// again: at most `attempts` runs in all. Before each run after the first
    /// it waits (up to five seconds) for the commits that were in flight when
    /// it was refused to land, then for `backoff`, doubled for each later run.
    /// A refused run applied nothing, so running it again is safe. One attempt
    /// returns the first refusal. Statements of an explicit transaction, ones pinned to a named
    /// timestamp and cursor pages always run once.
    pub fn set_autocommit_retry(&mut self, attempts: core::num::NonZeroU32, backoff: Duration) {
        self.autocommit_attempts = attempts;
        self.autocommit_backoff = backoff;
    }

    /// The admission window of incarnations enrolled from now on: how many
    /// operations above its retired prefix an incarnation admits before it
    /// refuses new ones until the client acknowledges or retires outcomes.
    /// It bounds the operation records a client can make the database keep.
    /// An incarnation keeps the window it was enrolled with.
    pub fn set_operation_admission_window(&mut self, window: core::num::NonZeroU64) {
        self.operation_admission_window = window;
    }

    /// The admission window [`Self::enroll_issuer`] gives a new incarnation.
    pub fn operation_admission_window(&self) -> core::num::NonZeroU64 {
        self.operation_admission_window
    }

    /// Set the per-interactive-transaction buffered-bytes ceiling (server
    /// config wiring).
    pub fn set_max_interactive_txn_bytes(&mut self, bytes: usize) {
        self.max_interactive_txn_bytes = bytes;
    }

    /// Set the MVCC time-travel retention window at runtime: how far back
    /// `AS OF TIMESTAMP` / `at_timestamp` reads stay answerable. The GC
    /// watermark moves with the next commit or compaction; narrowing the
    /// window releases history and the storage that held it, widening it
    /// cannot bring back history an earlier compaction already released.
    /// Configured at open via `StorageConfig::retention_window_secs`
    /// (default five minutes).
    pub fn set_retention_window(&self, window: Duration) {
        self.engine.set_retention_window(window);
    }

    /// Change the total owned-footprint ceiling of endpoint `endpoint_id`
    /// (its `hard_limit_bytes`) without a restart, and the recovery reserve
    /// inside it (`None`: a sixteenth of the limit, at least the room one
    /// recovery record of the store's own may need). A raised limit admits
    /// writes at once; a limit below what the endpoint holds deletes nothing
    /// and refuses client writes, reads going on, until the database fits it.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::Storage`] for an unknown endpoint, a limit of `0`, or
    /// an endpoint opened without a hard limit (that takes a restart with one
    /// configured).
    pub fn set_hard_limit(
        &self,
        endpoint_id: &str,
        limit_bytes: u64,
        reserve_bytes: Option<u64>,
    ) -> Result<(), DatabaseError> {
        Ok(self
            .engine
            .set_hard_limit(endpoint_id, limit_bytes, reserve_bytes)?)
    }

    /// The configured MVCC time-travel retention window.
    pub fn retention_window(&self) -> Duration {
        self.engine.retention_window()
    }

    /// The oldest timestamp a time-travel read can currently ask for. Moves
    /// forward with the clock; a read older than this is refused with
    /// [`DatabaseError::OutsideRetention`] (or its executor counterpart for
    /// `AS OF TIMESTAMP`).
    ///
    /// A read at timestamp `T` is served from the snapshot at `T + 1`
    /// (inclusive `AS OF`), so `T` is readable exactly when `T + 1` reaches the
    /// engine's first readable seqno — one below it. The clamp at zero is the
    /// bottom of the timestamp domain, not an overflow guard: a horizon of zero
    /// means nothing has been collected, and no timestamp sits below zero to
    /// report.
    pub fn oldest_readable_timestamp(&self) -> Timestamp {
        Timestamp::from_raw(self.engine.oldest_readable_seqno().saturating_sub(1))
    }

    /// Set session-level vector consistency mode.
    ///
    /// Equivalent to `SET vector_consistency = 'snapshot'` in Cypher. It
    /// replaces the mode a query's `read_consistency` implies; a query that
    /// names its own mode in a hint keeps it.
    pub fn set_vector_consistency(&mut self, mode: VectorConsistencyMode) {
        self.vector_consistency = Some(mode);
    }

    /// Get current session-level vector consistency mode; `current` when the
    /// session has not set one.
    pub fn vector_consistency(&self) -> VectorConsistencyMode {
        self.vector_consistency.unwrap_or_default()
    }

    /// Set how long a query waits for a vector index still being built,
    /// under the `block` policy, before it fails.
    ///
    /// Equivalent to `SET vector_build_wait = '5s'` in Cypher; a query that
    /// names its own bound in a `vector_build_wait` hint keeps it. Takes
    /// effect from the next query. Default [`DEFAULT_VECTOR_BUILD_WAIT`].
    pub fn set_vector_build_wait(&mut self, wait: Duration) {
        self.vector_build_wait = wait;
    }

    /// How long a query waits for a vector index still being built, when it
    /// names no bound of its own.
    pub fn vector_build_wait(&self) -> Duration {
        self.vector_build_wait
    }

    /// Set the retired-memory budget of every vector index: the bytes of
    /// replaced neighbour lists an index lets wait for reclamation before
    /// its inserts and removals hold off until the searches that may still
    /// read them finish. Bounds that memory under a stalled search by
    /// slowing writers, never by dropping a write. Takes effect on the next
    /// write, for the indexes created later too. Default
    /// [`coordinode_vector::hnsw::DEFAULT_RETIRED_BYTES_BUDGET`].
    pub fn set_vector_retired_bytes_budget(&self, bytes: usize) {
        self.vector_index_registry.set_retired_bytes_budget(bytes);
    }

    /// The retired-memory budget of the vector indexes.
    pub fn vector_retired_bytes_budget(&self) -> usize {
        self.vector_index_registry.retired_bytes_budget()
    }

    /// Set session-level read concern.
    pub fn set_read_concern(
        &mut self,
        level: coordinode_core::txn::read_concern::ReadConcernLevel,
    ) {
        self.read_concern = level;
    }

    /// Get current session-level read concern.
    pub fn read_concern(&self) -> coordinode_core::txn::read_concern::ReadConcernLevel {
        self.read_concern
    }

    /// Set the session-level write concern (`w`, `journal` and timeout).
    pub fn set_write_concern(&mut self, wc: coordinode_core::txn::write_concern::WriteConcern) {
        self.write_concern = wc;
    }

    /// Override the AFTER COMMIT trigger dispatcher knobs (cascade-depth cap +
    /// default retry policy). The server calls this once at startup from
    /// `coordinode.conf` / CLI flags; embedded callers may tune it directly.
    pub fn set_trigger_dispatch_config(&mut self, cfg: TriggerDispatchConfig) {
        self.trigger_dispatch_config = cfg;
    }

    /// Get the current session-level write concern.
    pub fn write_concern(&self) -> coordinode_core::txn::write_concern::WriteConcern {
        self.write_concern
    }

    /// Execute a Cypher query with a specific read concern.
    ///
    /// For `Snapshot` level with `at_timestamp`, the query reads from
    /// that exact MVCC timestamp instead of the latest applied state.
    /// Other levels behave like `Local` in embedded single-node mode
    /// (no replication lag to observe).
    /// Execute a Cypher query under shared (non-exclusive) access.
    ///
    /// Available to callers that only hold `&Database` — typically
    /// gRPC request handlers behind `Arc<RwLock<Database>>::read()`.
    /// Builds a per-call query session from the Database's session
    /// defaults plus any wire-supplied `read_concern` / `write_concern`
    /// overrides, then dispatches to the `&self` impl. Multiple
    /// shared callers run in parallel; only `set_*` session-config
    /// methods (and embedded SET commands) need `.write()`.
    ///
    /// Rejects session-SET commands because mutating
    /// `self.vector_consistency` requires exclusive access — route
    /// SET through the `&mut self` `execute_cypher_full` API.
    pub fn execute_cypher_shared(
        &self,
        query: &str,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        source: Option<&SourceContext>,
        read_concern: Option<&coordinode_core::txn::read_concern::ReadConcern>,
        write_concern: Option<&coordinode_core::txn::write_concern::WriteConcern>,
    ) -> Result<CypherResult, DatabaseError> {
        self.execute_cypher_shared_with(
            query,
            params,
            source,
            &StatementOptions {
                read_concern: read_concern.cloned(),
                write_concern: write_concern.copied(),
                ..StatementOptions::default()
            },
        )
    }

    /// [`Self::execute_cypher_shared`] with every per-statement setting in
    /// `options`: what a server runs a client session's statement with, so
    /// the session's settings apply to its own statements alone.
    ///
    /// A statement that reports a definition in force answers once the next
    /// one can use it, unless its read concern waits for nothing
    /// (`Readiness::Immediate`): then a read bounded by its commit timestamp
    /// tells whether it can.
    ///
    /// # Errors
    ///
    /// Why the statement was refused or failed. [`DatabaseError::Budget`]
    /// does not mean that a schema statement changed nothing: one whose time
    /// ends, or that is cancelled, after its definition was published leaves
    /// it published.
    pub fn execute_cypher_shared_with(
        &self,
        query: &str,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        source: Option<&SourceContext>,
        options: &StatementOptions,
    ) -> Result<CypherResult, DatabaseError> {
        self.shared_statement(query, params, source, options, None, HandBack::Nothing)
    }

    /// [`Self::execute_cypher_shared_with`] for a caller that admitted the
    /// statement and can admit it again: where the statement would wait for
    /// this member to apply what the leaders before it committed, it goes
    /// back with its parameters, so that wait keeps no database locked. A
    /// change of the catalog takes its own waits here; a database shared
    /// behind a lock is given back for them by [`StatementCalls::sharing`].
    ///
    /// # Errors
    ///
    /// As [`Self::execute_cypher_shared_with`].
    pub fn execute_admitted_cypher(
        &self,
        query: &str,
        params: Option<HashMap<String, coordinode_core::graph::types::Value>>,
        source: Option<&SourceContext>,
        options: &StatementOptions,
    ) -> Result<
        AdmittedRun<CypherResult, Option<HashMap<String, coordinode_core::graph::types::Value>>>,
        DatabaseError,
    > {
        StatementCalls::on(self).execute_admitted(query, params, source, options)
    }

    /// [`Self::execute_cypher_shared_with`] run as a first step, for a caller
    /// that must not be held by work it cannot bound: an exact index read
    /// takes at most one batch of entries here, and work no such batch
    /// bounds (more entries, a scan of the label's records, a read of
    /// history, any operator but projections and limits over the index read)
    /// is not started. [`FirstStep::Rest`] then carries the statement on;
    /// its caller runs it through [`Self::run_rest`] wherever it runs long
    /// work.
    ///
    /// # Errors
    ///
    /// As [`Self::execute_cypher_shared_with`].
    pub fn execute_cypher_shared_first_step(
        &self,
        query: &str,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        source: Option<&SourceContext>,
        options: &StatementOptions,
    ) -> Result<FirstStep, DatabaseError> {
        let mut stopped = None;
        let result = self.shared_statement(
            query,
            params,
            source,
            options,
            None,
            HandBack::FirstStep(&mut stopped),
        )?;
        Ok(match stopped {
            Some(rest) => FirstStep::Rest(rest),
            None => FirstStep::Done(result),
        })
    }

    /// Run the rest of a statement whose first step stopped, on the plan,
    /// snapshot, pin and budget the step took, from where it stopped.
    ///
    /// # Errors
    ///
    /// As [`Self::execute_cypher_shared_with`].
    pub fn run_rest(&self, rest: StatementRest) -> Result<CypherResult, DatabaseError> {
        self.go_on(rest, HandBack::Nothing)
            .map(|(rows, write_stats, _)| CypherResult { rows, write_stats })
    }

    /// Run a stopped statement on, handing its caller what `hand_back` names.
    fn go_on(&self, rest: StatementRest, hand_back: HandBack<'_>) -> Result<Answer, DatabaseError> {
        let StatementRest {
            plan,
            mut advised,
            ran_before_us,
            canonical,
            fingerprint,
            build_wait,
            text_searches,
            asked_revisions,
            recorded,
            session,
            goes_on,
        } = rest;
        let advice = match &recorded {
            Some(source) => Advice::Record(source.as_ref()),
            None => Advice::Skip,
        };
        self.run_plan(
            Statement {
                plan: StatementPlan {
                    own: plan.own,
                    kept: &plan.kept,
                },
                canonical: &canonical,
                fingerprint,
                build_wait,
                text_searches: text_searches.as_ref(),
                asked_revisions: asked_revisions.as_ref(),
                optimized: true,
                point: None,
                advised: &mut advised,
                ran_before_us,
            },
            advice,
            None,
            &session,
            goes_on,
            &mut None,
            None,
            hand_back,
        )
    }

    /// [`Self::execute_cypher_shared_with`], also returning the snapshot the
    /// statement read, kept readable while the [`ReadHold`] is held: for a
    /// caller that reads more on the statement's snapshot afterwards, such
    /// as the versions of the records it returned
    /// ([`Self::node_version_held`]).
    ///
    /// # Errors
    ///
    /// As [`Self::execute_cypher_shared_with`].
    pub fn execute_cypher_shared_held(
        &self,
        query: &str,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        source: Option<&SourceContext>,
        options: &StatementOptions,
    ) -> Result<(CypherResult, ReadHold), DatabaseError> {
        let mut hold = ReadHold::default();
        let result = self.shared_statement(
            query,
            params,
            source,
            options,
            Some(&mut hold),
            HandBack::Nothing,
        )?;
        Ok((result, hold))
    }

    fn shared_statement(
        &self,
        query: &str,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        source: Option<&SourceContext>,
        options: &StatementOptions,
        read_hold: Option<&mut ReadHold>,
        hand_back: HandBack<'_>,
    ) -> Result<CypherResult, DatabaseError> {
        // A read protected until a commit needs a transaction to commit; an
        // autonomous statement commits itself and protects nothing beyond.
        if options.for_update {
            return Err(DatabaseError::Semantic(
                "a statement reads for update only within an open transaction".to_string(),
            ));
        }
        if Self::parse_session_set(query).is_some() {
            return Err(DatabaseError::Semantic(
                "session SET commands require exclusive Database access; \
                 use execute_cypher_full"
                    .to_string(),
            ));
        }

        let mut session = QuerySession {
            read_concern: self.read_concern,
            snapshot_read_ts: None,
            causal: CausalBound::default(),
            write_concern: self.write_concern,
            vector_consistency: options.vector_consistency.or(self.vector_consistency),
            vector_build_wait: options.vector_build_wait.unwrap_or(self.vector_build_wait),
            after_commit_generation: 0,
            budget: self.options_budget(options)?,
            operation: None,
            actor: self.statement_principal(options.actor.as_ref())?,
        };
        if let Some(rc) = &options.read_concern {
            session.apply_read_concern(rc)?;
        }
        if let Some(wc) = options.write_concern {
            session.write_concern = wc;
        }

        let params = params.filter(|p| !p.is_empty());
        if let Some(descriptor) = &options.operation {
            let intent = crate::operation::statement_intent(query, params.as_ref());
            // A retry of an operation that took effect runs nothing: its
            // statement may read what it wrote, or choose differently now.
            self.admit_operation(session.actor.as_ref(), descriptor, &intent)?;
            session.operation = Some((descriptor.op, intent));
        }
        self.execute_cypher_held(
            query,
            Advice::Record(source),
            params,
            &session,
            TxnMode::AutoCommit,
            &mut None,
            read_hold,
            hand_back,
        )
        .map(|(rows, write_stats, _)| CypherResult { rows, write_stats })
    }

    /// Execute one page of a keyset-resumable server-side cursor.
    ///
    /// The cursor reads against a pinned MVCC snapshot: pass `read_ts = None`
    /// for the first page (a fresh snapshot is taken and returned in
    /// [`PagedCypherResult::read_ts`]); echo that timestamp back as
    /// `read_ts = Some(t)` for every following page so the whole result set
    /// stays stable under concurrent writes. `resume` is the previous page's
    /// [`PagedCypherResult::last_key`] (`None` for the first page); `limit`
    /// bounds the rows scanned per page, keeping cursor memory `O(limit)`
    /// rather than `O(result)`.
    ///
    /// This is the keyset primitive: it assumes a non-blocking single-scan
    /// plan whose scan honours `resume` + `limit` and reports `last_key` +
    /// `exhausted`. The caller (the server cursor layer) MUST classify the
    /// plan first and route blocking plans (sort / aggregate / distinct) to
    /// the materialise-once cursor instead: under a blocking operator the
    /// scan would emit only one page's worth of rows and the operator above
    /// would compute over a partial set. A plan with no scan at all (e.g. a
    /// bare `RETURN`) reports a single exhausted page.
    ///
    /// A page is not recorded for the advisor: the cursor is one execution,
    /// which its owner records once it has read to the end, with
    /// [`Self::record_cursor`].
    pub fn execute_cypher_paged(
        &self,
        query: &str,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        read_ts: Option<u64>,
        resume: Option<Vec<u8>>,
        limit: usize,
    ) -> Result<PagedCypherResult, DatabaseError> {
        self.execute_cypher_paged_as(None, query, params, read_ts, None, resume, limit, None)
    }

    /// [`Self::execute_cypher_paged`] acting for `actor`: every page is read
    /// only while its principal holds a right on the namespace. A first page
    /// (`read_ts = None`) bound by the causal `not_below` reads a view holding
    /// every commit at or below it, or is refused before it reads anything.
    ///
    /// `budget` is the statement's own, from [`Self::statement_budget`] for
    /// the options it was admitted with, built once and passed to every page:
    /// its memory limit, its one deadline and its cancel hold for the whole
    /// cursor. `None` runs each page under the database's defaults.
    ///
    /// # Errors
    ///
    /// As [`Self::execute_cypher_paged`];
    /// [`DatabaseError::AccessRefused`] for a principal holding no right on
    /// the namespace when a page is read; [`DatabaseError::ReadNotReady`]
    /// when the view a first page would pin is below `not_below`;
    /// [`DatabaseError::Budget`] when a page passes the statement's budget.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cypher_paged_as(
        &self,
        actor: Option<&coordinode_core::txn::command::ActingContext>,
        query: &str,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        read_ts: Option<u64>,
        not_below: Option<u64>,
        resume: Option<Vec<u8>>,
        limit: usize,
        budget: Option<Arc<coordinode_core::budget::QueryBudget>>,
    ) -> Result<PagedCypherResult, DatabaseError> {
        let actor = self.statement_principal(actor)?;
        let budget = budget.unwrap_or_else(|| self.default_budget());
        // Pin the snapshot once; later pages re-pin to the same timestamp. A
        // new cursor chooses the latest view that is complete and durable
        // rather than naming a fresh timestamp, which a commit in flight or
        // an unsynced write below it would refuse. A view at S holds what is
        // stamped below S, and a timestamp names what it covers, so the
        // cursor's timestamp is S - 1. Saturating by design: a store with
        // nothing in it has S = 0, and timestamp 0, never assigned to a
        // commit, reads nothing too.
        let (pinned, _held) = match read_ts {
            Some(pinned) => (pinned, None),
            None => {
                let view = self.pin_whole_view(true, &CausalBound::default(), Some(&budget))?;
                // Held until the page pins the view itself.
                (view.seqno.saturating_sub(1), view.pin)
            }
        };
        // The admission waited for the bound; a view still below it is
        // refused, never read as if the bound's commits were not there.
        if read_ts.is_none()
            && let Some(bound) = not_below
            && pinned < bound
        {
            return Err(DatabaseError::ReadNotReady {
                requested: bound,
                ready_through: Some(pinned),
            });
        }
        let session = QuerySession {
            read_concern: coordinode_core::txn::read_concern::ReadConcernLevel::Snapshot,
            snapshot_read_ts: Some(pinned),
            causal: CausalBound::default(),
            write_concern: self.write_concern,
            vector_consistency: self.vector_consistency,
            vector_build_wait: self.vector_build_wait,
            after_commit_generation: 0,
            budget,
            operation: None,
            actor,
        };
        let params = params.filter(|p| !p.is_empty());
        let mut paging = Some(ScanPaging {
            resume,
            limit,
            last_key: None,
            exhausted: false,
        });
        // The first page keeps what the cursor is recorded as; later pages
        // run with the same plan and are not recorded.
        let first = paging.as_ref().is_some_and(|p| p.resume.is_none());
        let mut advice = None;
        let (rows, write_stats, _) = self.execute_cypher_impl(
            query,
            if first {
                Advice::Keep(&mut advice)
            } else {
                Advice::Skip
            },
            params,
            &session,
            TxnMode::AutoCommit,
            &mut paging,
        )?;
        // The executor leaves `paging` populated for a keyset plan; a blocking
        // plan ignores it (the scan path never ran), so treat an untouched
        // page as a single exhausted page over the whole materialised result.
        let paging = paging.unwrap_or(ScanPaging {
            resume: None,
            limit,
            last_key: None,
            exhausted: true,
        });
        // A page is exhausted when the scan reported end, or when there is no
        // resume token at all (a no-scan plan, or a page that emitted no key):
        // without a `last_key` the next call has nothing to resume from.
        let exhausted = paging.exhausted || paging.last_key.is_none();
        Ok(PagedCypherResult {
            rows,
            last_key: paging.last_key,
            exhausted,
            read_ts: pinned,
            write_stats,
            advice,
        })
    }

    /// Record a cursor read through [`Self::execute_cypher_paged`] for the
    /// advisor, once it was read to the end, as its first page's `advice`
    /// names it: the plan its first page ran with, `busy` the time its pages spent in
    /// the engine without the client's pauses between them, and `source` the
    /// call site the client named. A cursor abandoned before its end is not
    /// an execution and is not recorded.
    pub fn record_cursor(
        &self,
        advice: CursorAdvice,
        busy: Duration,
        source: Option<&SourceContext>,
    ) {
        let CursorAdvice {
            fingerprint,
            canonical,
            plan,
        } = advice;
        // A cursor running for longer than u64 microseconds stays at the most.
        let duration_us = u64::try_from(busy.as_micros()).unwrap_or(u64::MAX);
        self.query_registry
            .record_run(fingerprint, &canonical, duration_us, &plan, source);
        if let Some(src) = source
            && let Some(alert) = self.nplus1_detector.record(fingerprint, &canonical, src)
        {
            tracing::warn!(
                fingerprint,
                count = alert.call_count,
                file = %alert.source_file,
                line = alert.source_line,
                "N+1 query pattern detected"
            );
        }
    }

    /// Classify whether `query` can be served by a keyset-resumable cursor via
    /// [`Database::execute_cypher_paged`].
    ///
    /// Eligible plans stream from a single `NodeScan` through only
    /// row-preserving, non-collapsing operators (`Filter`, non-`DISTINCT`
    /// `Project`), so the executor can page by storage key and the cursor stays
    /// `O(batch)`. Any blocking operator (sort, aggregate, `DISTINCT`),
    /// row-multiplying source (traverse, cartesian product, union), bounded
    /// operator (`LIMIT` / `SKIP`), index point-lookup, or write makes the plan
    /// ineligible: the cursor layer runs those materialise-once instead. A
    /// query that fails to parse or plan is reported ineligible (the cursor
    /// surfaces the real error on execution).
    pub fn keyset_pageable(&self, query: &str) -> bool {
        // Index selection, applied when the plan runs, can turn the scan into
        // an index point lookup, which reads no pages to resume by.
        self.cached_plan(query).is_ok_and(|cached| {
            if !Self::spine_is_keyset_pageable(&cached.plan.root) {
                return false;
            }
            // A kept point template that still holds is the IndexScan this
            // statement runs as, checked by its index alone; without one the
            // scan is classified as index selection will rewrite it.
            let warm = cached.point.as_ref().is_some_and(|slot| {
                slot.read()
                    .as_ref()
                    .is_some_and(|t| t.holds(&self.index_registry))
            });
            !warm
                && !planner::spine_scan_becomes_index_scan(&cached.plan.root, &self.index_registry)
        })
    }

    /// What admitting `query` needs to know before it runs, from one lookup of
    /// its plan; `None` when the query does not parse, and it fails where it
    /// runs. `value_of` answers the value a parameter is given by its name,
    /// asked only for those that name the time the statement reads at; the
    /// plan kept for the text stays unbound.
    pub fn statement_traits(
        &self,
        query: &str,
        value_of: &dyn Fn(&str) -> Option<coordinode_core::graph::types::Value>,
    ) -> Option<StatementTraits> {
        let cached = self.cached_plan(query).ok()?;
        Some(StatementTraits {
            writes: cached
                .writes
                .resolve(&|name| self.procedures().writes(name)),
            inspects_this_member: cached.plan.root.inspects_this_member(),
            index_point_shape: cached.point.is_some(),
            named_time: coordinode_query::executor::runner::named_time(
                &cached.plan,
                value_of,
                &coordinode_core::budget::QueryBudget::new(self.query_memory_limit),
            ),
        })
    }

    /// `query` parsed, validated and lowered, from the plan cache or into
    /// it. The frontend is the only dialect-aware component; everything
    /// below the returned plan is language-neutral.
    fn cached_plan(&self, query: &str) -> Result<Arc<CachedPlan>, DatabaseError> {
        if let Some(cached) = self.plan_cache.get(query) {
            return Ok(cached);
        }
        let cached = Arc::new(CachedPlan::from(CypherFrontend::new().parse(query)?));
        self.plan_cache.put(query.to_string(), Arc::clone(&cached));
        Ok(cached)
    }

    /// Walk a plan spine: keyset-pageable iff it is a single `NodeScan` under a
    /// chain of only `Filter` and order-preserving (`distinct == false`)
    /// `Project` nodes.
    fn spine_is_keyset_pageable(op: &planner::LogicalOp) -> bool {
        match op {
            planner::LogicalOp::NodeScan { .. } => true,
            planner::LogicalOp::Filter { input, .. } => Self::spine_is_keyset_pageable(input),
            planner::LogicalOp::Project {
                input,
                distinct: false,
                ..
            } => Self::spine_is_keyset_pageable(input),
            _ => false,
        }
    }

    /// Inject the live session registry so `SHOW SESSIONS` / `SHOW TRANSACTIONS`
    /// can render operational introspection. The server wires this once at
    /// startup with the same registry its session binding updates; embedded
    /// callers leave it unset and those statements return no rows.
    pub fn set_operations_view(
        &mut self,
        operations: Arc<dyn coordinode_core::operations::OperationsView>,
    ) {
        self.operations = Some(operations);
    }

    pub fn execute_cypher_with_read_concern(
        &mut self,
        query: &str,
        read_concern: coordinode_core::txn::read_concern::ReadConcern,
    ) -> Result<Vec<Row>, DatabaseError> {
        read_concern
            .validate()
            .map_err(|e| DatabaseError::Semantic(e.to_string()))?;

        if self.try_apply_session_set(query)? {
            return Ok(Vec::new());
        }

        let mut session = self.capture_session();
        session.apply_read_concern(&read_concern)?;

        self.execute_cypher_impl(
            query,
            Advice::Record(None),
            None,
            &session,
            TxnMode::AutoCommit,
            &mut None,
        )
        .map(|(r, _, _)| r)
    }

    fn execute_cypher_impl(
        &self,
        query: &str,
        advice: Advice<'_>,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        session: &QuerySession,
        txn_mode: TxnMode,
        // Keyset cursor in/out channel: on entry carries `resume` + `limit` for
        // a server-side cursor page; on return the executor has overwritten
        // `last_key` + `exhausted`. `&mut None` for a non-paged (whole-result)
        // execution: the executor then materialises the full result set.
        scan_paging: &mut Option<ScanPaging>,
    ) -> Result<Answer, DatabaseError> {
        self.execute_cypher_held(
            query,
            advice,
            params,
            session,
            txn_mode,
            scan_paging,
            None,
            HandBack::Nothing,
        )
    }

    /// [`Self::execute_cypher_impl`], handing the pin on the snapshot the
    /// statement read to `read_hold` when one is given, and to its caller
    /// what `hand_back` names.
    #[allow(clippy::too_many_arguments)]
    fn execute_cypher_held(
        &self,
        query: &str,
        advice: Advice<'_>,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        session: &QuerySession,
        txn_mode: TxnMode,
        scan_paging: &mut Option<ScanPaging>,
        read_hold: Option<&mut ReadHold>,
        hand_back: HandBack<'_>,
    ) -> Result<Answer, DatabaseError> {
        // SET-style session commands are handled by the public entry
        // points before reaching here (so this impl can stay on
        // &self). Regular Cypher only past this point.

        // Plan cache fast path: same query string → reuse parsed AST,
        // canonical form, fingerprint, and unoptimized logical plan.
        let cached = self.cached_plan(query)?;
        self.run_cached(
            &cached,
            advice,
            params,
            session,
            txn_mode,
            scan_paging,
            read_hold,
            hand_back,
        )
    }

    /// Run a statement lowered earlier. The optimizer passes run on a copy
    /// of its plan, so they observe the current index registry and
    /// statistics.
    #[allow(clippy::too_many_arguments)]
    fn run_cached(
        &self,
        cached: &CachedPlan,
        advice: Advice<'_>,
        params: Parameters,
        session: &QuerySession,
        txn_mode: TxnMode,
        scan_paging: &mut Option<ScanPaging>,
        read_hold: Option<&mut ReadHold>,
        hand_back: HandBack<'_>,
    ) -> Result<Answer, DatabaseError> {
        // A point read reuses its optimized form while the index it was
        // chosen for still answers it; the parameters are bound on a copy.
        let kept = cached.point.as_ref().and_then(|slot| slot.read().clone());
        let (own, optimized) = if cached.plan.root.runs_as_lowered() {
            (None, true)
        } else {
            let (mut plan, optimized) = match kept {
                Some(template) if template.holds(&self.index_registry) => {
                    let mut plan = template.plan.clone();
                    plan.vector_consistency = cached.plan.vector_consistency;
                    (plan, true)
                }
                _ => ((*cached.plan).clone(), false),
            };
            apply_session_vector_consistency(
                &mut plan,
                cached.vector_consistency_hinted,
                session.vector_consistency,
            );
            (Some(plan), optimized)
        };
        self.run_plan(
            Statement {
                plan: StatementPlan {
                    own,
                    kept: &cached.plan,
                },
                canonical: &cached.canonical,
                fingerprint: cached.fingerprint,
                build_wait: cached.vector_build_wait,
                text_searches: cached.text_searches.as_ref(),
                asked_revisions: cached.asked_revisions.as_ref(),
                optimized,
                point: cached.point.as_ref().filter(|_| !optimized),
                advised: &mut None,
                ran_before_us: 0,
            },
            advice,
            params,
            session,
            txn_mode,
            scan_paging,
            read_hold,
            hand_back,
        )
    }

    /// Run a lowered plan as one statement: index selection, parameter
    /// binding, snapshot, execution, commit and the advisor record. Every
    /// statement goes through here, whatever produced its plan.
    ///
    /// `read_hold`, when given, receives the pin on the snapshot the
    /// statement read, so its history stays readable after the statement
    /// returns, for as long as the caller keeps it.
    ///
    /// An auto-commit statement that leaves something in the slot `hand_back`
    /// names returns no rows: its caller carries it on.
    #[allow(clippy::too_many_arguments)]
    fn run_plan(
        &self,
        statement: Statement<'_>,
        advice: Advice<'_>,
        params: Option<std::collections::HashMap<String, coordinode_core::graph::types::Value>>,
        session: &QuerySession,
        txn_mode: TxnMode,
        scan_paging: &mut Option<ScanPaging>,
        read_hold: Option<&mut ReadHold>,
        mut hand_back: HandBack<'_>,
    ) -> Result<Answer, DatabaseError> {
        #[cfg(feature = "stage-timing")]
        let planning = std::time::Instant::now();
        let Statement {
            mut plan,
            canonical,
            fingerprint: fp,
            build_wait: hinted_build_wait,
            text_searches,
            asked_revisions,
            optimized,
            point,
            advised,
            ran_before_us,
        } = statement;
        if !optimized && let Some(lowered) = plan.own {
            plan.own = Some(self.choose_access_paths(lowered, point, &session.budget)?);
        }
        let (recorded, kept) = self.recording(advice);
        // Pays for the values bound into the plan as long as it is kept.
        let mut bound = session.budget.empty_charge();
        // A statement that goes on has its parameters bound already.
        if let Some(params) = &params {
            let advised = (recorded.is_some() || kept.is_some()).then_some(&mut *advised);
            plan.bind(params, advised, &mut bound)?;
        }
        #[cfg(feature = "stage-timing")]
        coordinode_storage::stage_timing::record("embed.plan", planning);

        // An auto-commit statement refused at commit for contention applied
        // nothing, so it runs again from a fresh snapshot, a bounded number
        // of times. Not a statement pinned to a named snapshot, which would
        // read the same state and be refused again, nor a cursor page, whose
        // resume state the attempt advances.
        let auto_commit = matches!(txn_mode, TxnMode::AutoCommit);
        let reexecutable =
            auto_commit && session.snapshot_read_ts.is_none() && scan_paging.is_none();
        let interactive = txn_mode.interactive();
        // Only an auto-commit statement whose rows go back whole runs as a
        // first step: a cursor page or a held snapshot carries on with its
        // caller.
        let first_step = auto_commit
            && matches!(hand_back, HandBack::FirstStep(_))
            && scan_paging.is_none()
            && read_hold.is_none();
        // Before any other wait: a time no wait brings is refused at once,
        // whatever else the statement would wait for.
        let as_of =
            coordinode_query::executor::runner::named_time(&plan, &|_| None, &session.budget);
        if let Some(at) = as_of {
            self.check_time(at, session.causal.readiness)?;
        }
        let causal_after_ts = self.causal_bound(&txn_mode, session)?;
        let (waits_until, proved) = hand_back.take_ended();
        let run = StatementRun {
            plan: &plan,
            session,
            as_of,
            build_wait: hinted_build_wait,
            text_searches,
            asked_revisions,
            causal_after_ts,
            reexecutable,
            first_step,
            waits_at_caller: matches!(hand_back, HandBack::Locked { .. } | HandBack::Waits { .. }),
            catalog_waits_at_caller: matches!(hand_back, HandBack::Waits { .. }),
            waits_until,
            proved: std::cell::RefCell::new(proved),
        };
        let attempted = self.run_attempts(&run, txn_mode, scan_paging, read_hold)?;
        let ((results, mut write_stats, out_state), duration_us) = match attempted {
            // The rest of a stopped statement counts its first step's time.
            Attempt::Ran(answer, ran_us) => (answer, ran_us + ran_before_us),
            Attempt::Left(left) => {
                // The statement as it goes on: the plan bound here, on the
                // same budget, recorded once, when it has run.
                let going_on = |goes_on, ran_us: u64| {
                    bound.keep_until_query_ends();
                    StatementRest {
                        plan: plan.shared(),
                        advised: advised.take(),
                        ran_before_us: ran_before_us + ran_us,
                        canonical: Arc::clone(canonical),
                        fingerprint: fp,
                        build_wait: hinted_build_wait,
                        text_searches: text_searches.cloned(),
                        asked_revisions: asked_revisions.cloned(),
                        recorded: recorded.map(|source| source.cloned()),
                        session: session.clone(),
                        goes_on,
                    }
                };
                self.hand_over(left, hand_back, going_on, waits_until, params);
                return Ok((Vec::new(), WriteStats::default(), None));
            }
        };

        if let Some(source) = recorded {
            self.record_for_advisor(
                fp,
                canonical,
                duration_us,
                advised.as_ref().unwrap_or(&plan),
                source,
            );
        }
        // The plan the cursor's first page ran with, moved out once the page
        // has run: no copy beyond the one taken before binding.
        if let Some(slot) = kept {
            if let Some(advised) = advised.take() {
                plan.own = Some(advised);
            }
            *slot = Some(CursorAdvice {
                fingerprint: fp,
                canonical: Arc::clone(canonical),
                plan: plan.shared(),
            });
        }

        if write_stats.has_mutations() {
            self.after_mutations(interactive);
        }
        self.answer_in_view(&mut write_stats, session, hand_back)?;

        Ok((results, write_stats, out_state))
    }

    /// The bound the view of a statement in `txn_mode` must hold, once it can.
    fn causal_bound(
        &self,
        txn_mode: &TxnMode,
        session: &QuerySession,
    ) -> Result<Option<u64>, DatabaseError> {
        match txn_mode {
            // Met when the first step took the view.
            TxnMode::Rest(_) => Ok(None),
            TxnMode::AutoCommit | TxnMode::Interactive(_) => self.prepare_causal_read(
                &session.causal,
                Some(&session.budget),
                session.read_concern.is_durable(),
            ),
        }
    }

    /// Where a run under `advice` is recorded, and the slot keeping a
    /// cursor's record for its end instead. Off unless the database records
    /// every statement: EXPLAIN SUGGEST advises from its own plan.
    fn recording<'s>(
        &self,
        advice: Advice<'s>,
    ) -> (RecordedAt<'s>, Option<&'s mut Option<CursorAdvice>>) {
        let advisory = self.auto_advisory.load(Ordering::Relaxed);
        match advice {
            Advice::Record(source) if advisory => (Some(source), None),
            Advice::Keep(slot) if advisory => (None, Some(slot)),
            Advice::Record(_) | Advice::Keep(_) | Advice::Skip => (None, None),
        }
    }

    /// Give the caller, through `hand_back`, what a statement `left` goes on
    /// with. `going_on` makes its rest, given how that goes on and how long
    /// this run took; `waits_until` ends the waits still to come.
    fn hand_over(
        &self,
        left: Left,
        hand_back: HandBack<'_>,
        going_on: impl FnOnce(TxnMode, u64) -> StatementRest,
        waits_until: Option<Instant>,
        params: Parameters,
    ) {
        match (left, hand_back) {
            (Left::Stopped(rest), HandBack::FirstStep(slot)) => {
                let ran_us = rest.ran_us;
                *slot = Some(Box::new(going_on(TxnMode::Rest(rest), ran_us)));
            }
            (Left::Waits(stopped), HandBack::Waits { slot, .. }) => {
                let StoppedAtWait {
                    wait,
                    goes_on,
                    ran_us,
                } = *stopped;
                *slot = Some(HandedBack::Parked(Box::new(ParkedStatement {
                    wait: StatementWait::Catalog(wait),
                    rest: going_on(goes_on, ran_us),
                })));
            }
            (Left::UnappliedTerm(_), HandBack::Locked { unapplied, .. }) => {
                *unapplied = Some(params);
            }
            (Left::UnappliedTerm(term), HandBack::Waits { slot, .. }) => {
                *slot = Some(match waits_until {
                    // Admitted again, it would start its waits over.
                    Some(until) => HandedBack::Parked(Box::new(ParkedStatement {
                        wait: StatementWait::TermApplied {
                            engine: Arc::clone(&self.engine),
                            term,
                            until,
                        },
                        rest: going_on(TxnMode::AutoCommit, 0),
                    })),
                    None => HandedBack::UnappliedTerm(params),
                });
            }
            // A statement stops only for a caller that takes it there.
            (Left::Stopped(_) | Left::Waits(_) | Left::UnappliedTerm(_), _) => {}
        }
    }

    /// What follows a statement that wrote.
    fn after_mutations(&self, interactive: bool) {
        // Invalidate cached storage statistics after any mutation so that
        // the next EXPLAIN reflects the current state of the database.
        self.invalidate_stats_cache();
        // Drain AFTER COMMIT triggers enqueued by this committed write. Embedded
        // only (cluster drains via the leader-gated worker); a no-op when no
        // events were enqueued and when already inside a trigger body. Skipped
        // for interactive statements: their writes are not yet committed.
        if !interactive {
            self.drive_after_commit_inline();
        }
    }

    /// Wait, here or at the caller `hand_back` names, until a view holds the
    /// definition a statement reports in force.
    ///
    /// An answer reporting a definition in force is given once the session's
    /// next view holds it. A session that waits for nothing is answered at
    /// once: its answer does not say the definition can be used, and its
    /// receipt does not cover a definition put in force by a commit other
    /// than its own.
    fn answer_in_view(
        &self,
        write_stats: &mut WriteStats,
        session: &QuerySession,
        hand_back: HandBack<'_>,
    ) -> Result<(), DatabaseError> {
        let Some(commit_ts) = write_stats.in_force_ts else {
            return Ok(());
        };
        if session.causal.readiness != coordinode_core::txn::read_concern::Readiness::Await {
            return Ok(());
        }
        // The answer rests on that view, so its receipt is the one a read
        // there gives: the caller's next command finds the definition at any
        // member. It names no commit the log does not hold.
        let in_force = self.engine.view_receipt(commit_ts + 1);
        write_stats.read_ts = write_stats.read_ts.max(in_force);
        let durable = session.read_concern.is_durable();
        let holding = ViewHolding::of(&self.engine, commit_ts, durable);
        if holding.is_met() {
            return Ok(());
        }
        let wait = InView::new(holding, Arc::clone(&session.budget));
        match hand_back {
            HandBack::Nothing | HandBack::FirstStep(_) => wait.outwait(None)?,
            HandBack::Locked { in_view, .. } => *in_view = Some(wait),
            HandBack::Waits { slot, .. } => *slot = Some(HandedBack::InView(wait)),
        }
        Ok(())
    }

    /// Choose how `plan` reads, and keep the chosen form in `point`, when it
    /// is given and the plan is a point read, for the statement's next run.
    /// What `budget` stops while choosing stops the statement.
    fn choose_access_paths(
        &self,
        plan: planner::logical::LogicalPlan,
        point: Option<&PointSlot>,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> Result<planner::logical::LogicalPlan, coordinode_core::budget::BudgetStop> {
        // The statistics are computed only when a push-down decision needs
        // them: every write invalidates them, so computing them for each
        // statement would put a storage read behind one shared lock on the
        // write path.
        let graph_stats = core::cell::OnceCell::new();
        let combined_stats = core::cell::OnceCell::new();
        let stats = || {
            combined_stats
                .get_or_init(|| {
                    graph_stats
                        .get_or_init(|| self.compute_stats())
                        .as_ref()
                        .map(|g| CombinedStats {
                            graph: g,
                            vector: &self.vector_index_registry,
                        })
                })
                .as_ref()
                .map(|c| c as &dyn coordinode_core::graph::stats::StorageStats)
        };
        let plan = self.plan_for_execution(plan, &stats, budget)?;
        // A point read whose choice consulted no statistics is kept, with
        // the definition it was chosen for, for the statement's next run.
        if let Some(slot) = point
            && graph_stats.get().is_none()
            && let Some((index, label, property)) = point_lookup_of(&plan.root)
            && let Some(generation) = self.index_registry.look_at(index, |def| {
                def.filter(|def| planner::answers_point_lookup(def, label, property))
                    .map(|def| def.generation)
            })
        {
            *slot.write() = Some(Arc::new(PointTemplate {
                plan: plan.clone(),
                index,
                generation,
                label: label.to_string(),
                property: property.to_string(),
            }));
        }
        Ok(plan)
    }

    /// Record one run of a statement for the advisor, and report the call
    /// site when it repeats the statement past the N+1 threshold.
    fn record_for_advisor(
        &self,
        fingerprint: u64,
        canonical: &str,
        duration_us: u64,
        plan: &planner::logical::LogicalPlan,
        source: Option<&SourceContext>,
    ) {
        self.query_registry
            .record_run(fingerprint, canonical, duration_us, plan, source);
        // N+1 detection: this (fingerprint, call site) past its threshold.
        if let Some(src) = source
            && let Some(alert) = self.nplus1_detector.record(fingerprint, canonical, src)
        {
            tracing::warn!(
                fingerprint,
                count = alert.call_count,
                file = %alert.source_file,
                line = alert.source_line,
                "N+1 query pattern detected"
            );
        }
    }

    /// Run the statement, again while it is refused at commit for contention
    /// and may run again, until it ran, stopped or failed.
    ///
    /// A statement refused only because this member, leading, has not applied
    /// what the leaders before it committed meets no contention: it waits for
    /// that and runs again, and the run counts against no limit. Each such
    /// wait is for a term later than the last, so none repeats. A caller that
    /// waits for it with the database unlocked gets the statement back.
    fn run_attempts(
        &self,
        run: &StatementRun<'_>,
        mut txn_mode: TxnMode,
        scan_paging: &mut Option<ScanPaging>,
        mut read_hold: Option<&mut ReadHold>,
    ) -> Result<Attempt, DatabaseError> {
        let mut attempt = 1;
        let mut backoff = self.autocommit_backoff;
        // The latest commit an attempt did not see and has to.
        let mut unseen = None;
        loop {
            // Only an auto-commit statement runs again.
            let mode = std::mem::replace(&mut txn_mode, TxnMode::AutoCommit);
            #[cfg(feature = "stage-timing")]
            let attempting = Instant::now();
            let outcome =
                self.attempt_statement(run, mode, unseen, scan_paging, read_hold.as_deref_mut());
            #[cfg(feature = "stage-timing")]
            coordinode_storage::stage_timing::record("embed.attempt", attempting);
            match outcome {
                Err(DatabaseError::TransactionConflict {
                    transaction: None,
                    message: reason,
                }) if run.reexecutable && attempt < self.autocommit_attempts.get() => {
                    #[cfg(feature = "stage-timing")]
                    let retrying = Instant::now();
                    tracing::debug!(attempt, %reason, "auto-commit statement refused at commit");
                    if !self.await_applied_in_view(run.session)? {
                        return Err(DatabaseError::TransactionConflict {
                            transaction: None,
                            message: reason,
                        });
                    }
                    pause_before_rerun(&run.session.budget, backoff)?;
                    #[cfg(feature = "stage-timing")]
                    coordinode_storage::stage_timing::record("embed.retry", retrying);
                    backoff *= 2;
                    attempt += 1;
                }
                // The write is contended, so the run counts; the commit it
                // met is known, so it waits for that one and not for a time.
                Ok(ControlFlow::Continue(RunAgain::HoldingCommit { node, commit_ts })) => {
                    if attempt >= self.autocommit_attempts.get()
                        || !self.await_view_holding(commit_ts, run.session)?
                    {
                        return Err(ExecutionError::SoughtMatchCommitted { node, commit_ts }.into());
                    }
                    tracing::debug!(
                        attempt,
                        commit_ts,
                        "auto-commit statement runs again to find a match committed past its view"
                    );
                    // Later than the one before: the view held that one.
                    unseen = Some((node, commit_ts));
                    attempt += 1;
                }
                Ok(ControlFlow::Continue(RunAgain::AppliedTerm(term))) if run.waits_at_caller => {
                    return Ok(Attempt::Left(Left::UnappliedTerm(term)));
                }
                Ok(ControlFlow::Continue(RunAgain::AppliedTerm(term))) => {
                    tracing::debug!(
                        term,
                        "auto-commit statement runs again once the leader's term applies here"
                    );
                    await_term_applied(&self.engine, term, &run.session.budget, None)?;
                }
                Ok(ControlFlow::Break(attempt)) => return Ok(attempt),
                Err(e) => return Err(e),
            }
        }
    }

    /// Wait until a view chosen here for `session` holds the commit at
    /// `commit_ts`: until no commit its namespace can see at or below it is
    /// in flight, for a durable read none unsynced either, and on a
    /// replicated member until its log brings nothing more there. A later
    /// commit in flight, or one confined to another namespace, holds nothing
    /// up. `false` for a session that waits for nothing, when no such view
    /// is there yet.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::Budget`] when the statement's deadline or
    /// cancellation ends the wait.
    fn await_view_holding(
        &self,
        commit_ts: u64,
        session: &QuerySession,
    ) -> Result<bool, DatabaseError> {
        use coordinode_core::txn::read_concern::Readiness;

        let durable = session.read_concern.is_durable();
        let holding = ViewHolding::of(&self.engine, commit_ts, durable);
        if session.causal.readiness == Readiness::Immediate {
            return Ok(holding.is_met());
        }
        holding.outwait(&session.budget, None)?;
        Ok(true)
    }

    /// The view an attempt in `txn_mode` reads; one that `reads_no_data` (it
    /// reports what runs on this member) takes any, waiting for none.
    ///
    /// All reads use snapshot isolation at the view, and all writes are
    /// buffered and flushed atomically through the proposal pipeline at the
    /// commit timestamp. The read concern selects the snapshot:
    /// - Local: the latest state below every commit in flight here and, on a
    ///   replicated member, below its closed bound; volatile writes included.
    /// - Majority/Linearizable/Snapshot: the latest state a crash cannot take
    ///   back, below the oldest unsynced journal entry.
    /// - Snapshot with a timestamp: that timestamp, once every write it covers
    ///   has landed durably here.
    fn statement_view(
        &self,
        txn_mode: &mut TxnMode,
        session: &QuerySession,
        reads_no_data: bool,
    ) -> Result<StatementView, DatabaseError> {
        use coordinode_core::txn::read_concern::ReadConcernLevel;
        match txn_mode {
            // Interactive transaction: every statement reuses the pinned
            // start_ts so all reads resolve against the same snapshot
            // (repeatable read across the transaction).
            TxnMode::Interactive(state) => {
                let read_ts = state.read_ts();
                Ok(StatementView {
                    read_ts,
                    snapshot: state.snapshot().unwrap_or(read_ts.as_raw()),
                    retention_pin: None,
                    named_read_ts: None,
                })
            }
            // The rest of a stopped statement takes the pin and the named
            // timestamp of its first step, held without a break.
            TxnMode::Rest(rest) => {
                let read_ts = rest.state.read_ts();
                Ok(StatementView {
                    read_ts,
                    snapshot: rest.state.snapshot().unwrap_or(read_ts.as_raw()),
                    retention_pin: rest.retention_pin.take(),
                    named_read_ts: rest.named_read_ts,
                })
            }
            TxnMode::AutoCommit => {
                // A read its concern pins to a snapshot.
                if session.read_concern == ReadConcernLevel::Snapshot
                    && let Some(ts) = session.snapshot_read_ts
                {
                    let at = NamedTime {
                        ts,
                        from_history: false,
                    };
                    self.await_time(at, session.causal.readiness, &session.budget)?;
                    return self.view_at_named_timestamp(ts);
                }
                let PinnedView { seqno, pin } = if reads_no_data {
                    let (seqno, pin) = self.engine.pin_latest_view();
                    PinnedView { seqno, pin }
                } else {
                    let durable = session.read_concern.is_durable();
                    self.pin_whole_view(durable, &session.causal, Some(&session.budget))?
                };
                Ok(StatementView {
                    read_ts: Timestamp::from_raw(seqno),
                    snapshot: seqno,
                    retention_pin: pin,
                    named_read_ts: None,
                })
            }
        }
    }

    /// The view of a read at the timestamp `ts` its read concern names, as it
    /// stands: a read that may wait did so before ([`Self::await_time`]).
    ///
    /// # Errors
    ///
    /// [`DatabaseError::ReadNotReady`] while a commit `ts` covers has not
    /// landed durably here; [`DatabaseError::OutsideRetention`] when the
    /// history at `ts` may be collected already.
    fn view_at_named_timestamp(&self, ts: u64) -> Result<StatementView, DatabaseError> {
        // `at_timestamp = T` is inclusive, like `AS OF TIMESTAMP T`: it sees
        // every commit with commit_ts <= T, so a commit receipt's commit_ts
        // pins its own write. A storage snapshot at S sees seqnos strictly
        // below S, hence T + 1. Saturating by design: at u64::MAX there is
        // nothing above to include, so the top snapshot is the right bound,
        // not an overflow.
        let seqno = ts.saturating_add(1);
        // A named timestamp is preserved, not lowered: the read is answered
        // when every commit it covers has landed and is durable, and refused
        // as not ready otherwise. Answering earlier would
        // read a state missing a write the timestamp covers, or one a crash
        // can still take back; answering at another timestamp would give a
        // different read than asked for.
        // Every commit this namespace's view can see: one in flight confined
        // to another namespace changes nothing the read covers, as for the
        // view a cursor pins.
        // On a replicated member, besides, under what its log brings nothing
        // more to.
        let member = self.engine.raft_fence().is_some();
        let ready_below =
            self.engine
                .pending_commits()
                .complete_below(seqno, self.engine.view_scope(), member);
        let gone = || DatabaseError::OutsideRetention {
            requested: ts,
            // One below the first readable seqno, since a read at T is
            // served from snapshot T + 1. Clamped at the bottom of the
            // timestamp domain, not against overflow: horizon zero means
            // nothing collected.
            oldest_readable: self.engine.oldest_readable_seqno().saturating_sub(1),
        };
        if ready_below < seqno {
            // Gone history is refused as that: it never becomes ready.
            if self.engine.oldest_readable_seqno() > seqno {
                return Err(gone());
            }
            return Err(DatabaseError::ReadNotReady {
                requested: ts,
                ready_through: ready_below.checked_sub(1),
            });
        }
        // Refused when the seqno is already below the GC watermark: that
        // history may be collected, and a read there would answer from
        // whatever survived.
        let Some(pin) = self.engine.pin_snapshot_at(seqno) else {
            return Err(gone());
        };
        Ok(StatementView {
            read_ts: Timestamp::from_raw(seqno),
            snapshot: seqno,
            retention_pin: Some(pin),
            // A timestamp past i64::MAX is later than every commit, and so is
            // i64::MAX itself: both name the read of everything committed, so
            // the executor gets the largest value it holds.
            named_read_ts: Some(i64::try_from(ts).unwrap_or(i64::MAX)),
        })
    }

    /// Refuse a read whose view at `snapshot` does not hold every commit at
    /// or below its causal `bound`, rather than answer from before the bound.
    fn check_view_holds_bound(
        &self,
        bound: u64,
        snapshot: u64,
        durable: bool,
    ) -> Result<(), DatabaseError> {
        // Below every commit still in flight: the bound needs each commit at
        // or below it in the view, and one in flight under the view is not. A
        // durable read's view also stops below every journal entry not yet
        // synced; a `local` read's holds those, so they do not hold its bound
        // back. Only the commits this namespace's view can see count, as
        // where the view was chosen.
        let pending = self.engine.pending_commits();
        let scope = self.engine.view_scope();
        let complete = if durable {
            pending.durable_floor_in(scope, snapshot)
        } else {
            pending.snapshot_floor_in(scope, || snapshot)
        };
        let ready_through = complete.checked_sub(1);
        if ready_through.is_none_or(|through| through < bound) {
            return Err(DatabaseError::ReadNotReady {
                requested: bound,
                ready_through,
            });
        }
        Ok(())
    }

    /// The transaction an attempt in `txn_mode` runs in: the one it goes on
    /// in, or a fresh one at `read_ts`, chosen in the group's `term`, for
    /// auto-commit. `home` gets where the state of an interactive one goes
    /// back to.
    fn open_transaction(
        &self,
        txn_mode: TxnMode,
        home: &mut Option<StateHome>,
        read_ts: Timestamp,
        term: u64,
    ) -> coordinode_storage::engine::transaction::Transaction<'_> {
        use coordinode_storage::engine::transaction::Transaction;
        match txn_mode {
            TxnMode::AutoCommit => {
                Transaction::new_in_term(&self.engine, Some(&self.oracle), read_ts, None, term)
            }
            TxnMode::Interactive(parked) => {
                let (state, emptied) = Box::take(parked);
                *home = Some(emptied);
                Transaction::resume(&self.engine, Some(&self.oracle), state)
            }
            TxnMode::Rest(mut rest) => {
                *home = rest.home.take();
                Transaction::resume(&self.engine, Some(&self.oracle), rest.state)
            }
        }
    }

    /// Admit a statement of `actor` to its namespace.
    ///
    /// Every statement of a principal reads its namespace: admitted only while
    /// it holds a right there, read from the catalog now, so a revocation
    /// stops the next statement of a session already open. Its writes are
    /// checked again where the log applies them. A statement on the
    /// deployment's catalog reads no data of the namespace: its own right
    /// decides it, so a principal holding only the right to create namespaces,
    /// or only a place in a role's eligible set, reaches what that right
    /// allows.
    #[cfg(feature = "tenancy")]
    fn admit_statement(
        &self,
        root: &planner::LogicalOp,
        actor: Option<&coordinode_core::access::PrincipalId>,
    ) -> Result<(), DatabaseError> {
        if let Some(principal) = actor.filter(|_| !root.is_deployment_catalog_statement()) {
            coordinode_storage::engine::access::may_read(
                self.engine.deployment(),
                principal,
                self.engine.namespace(),
            )?
            .map_err(DatabaseError::AccessRefused)?;
        }
        Ok(())
    }

    /// Admit a statement: a store of one namespace has no catalog of
    /// namespaces or grants to change or list.
    #[cfg(not(feature = "tenancy"))]
    fn admit_statement(
        &self,
        root: &planner::LogicalOp,
        _actor: Option<&coordinode_core::access::PrincipalId>,
    ) -> Result<(), DatabaseError> {
        if root.is_deployment_catalog_statement() {
            return Err(DatabaseError::WithoutTenancy(
                "a statement on the catalog of namespaces or grants".to_owned(),
            ));
        }
        Ok(())
    }

    /// Run the statement's plan once: choose its view, execute, and commit
    /// unless it belongs to an interactive transaction. `unseen` is a node
    /// an earlier attempt did not see, with the commit its view has to hold.
    /// `Continue` is for a statement that proposed nothing and may run
    /// again, with what it runs again for.
    fn attempt_statement(
        &self,
        run: &StatementRun<'_>,
        mut txn_mode: TxnMode,
        unseen: Option<(coordinode_core::graph::node::NodeId, u64)>,
        scan_paging: &mut Option<ScanPaging>,
        mut read_hold: Option<&mut ReadHold>,
    ) -> Result<ControlFlow<Attempt, RunAgain>, DatabaseError> {
        let &StatementRun { plan, session, .. } = run;
        // A first step stops before a read of history: its rest waits.
        if !run.first_step
            && let Some(at) = run.as_of
        {
            self.await_time(at, session.causal.readiness, &session.budget)?;
        }
        // Before the view: a fresh one can lie past a write another leader
        // stamped lower and this member has not applied yet.
        let term = self.engine.pending_commits().applied_term();
        let StatementView {
            read_ts,
            snapshot,
            retention_pin,
            named_read_ts,
        } = self.statement_view(&mut txn_mode, session, plan.root.inspects_this_member())?;
        if let Some(bound) = run.causal_after_ts {
            self.check_view_holds_bound(bound, snapshot, session.read_concern.is_durable())?;
        }
        // The view is exclusive. One this side of the commit, withdrawn below
        // it since the wait, would only miss the node again.
        if let Some((node, commit_ts)) = unseen
            && snapshot <= commit_ts
        {
            return Ok(ControlFlow::Continue(RunAgain::HoldingCommit {
                node,
                commit_ts,
            }));
        }
        // Held to the end of the statement, or by the caller that asked
        // for it, which keeps it at least that long.
        let mut retention_hold = match read_hold.as_deref_mut() {
            Some(hold) => {
                hold.pin = retention_pin;
                None
            }
            None => retention_pin,
        };
        let resumed = txn_mode.resumed_step();
        let fresh = matches!(txn_mode, TxnMode::AutoCommit);
        let mut home = None;
        // Before the view of the dictionary below: a definition changed
        // since the transaction opened refuses its commit.
        let mut txn = self.open_transaction(txn_mode, &mut home, read_ts, term);
        if fresh {
            // Where it stands: built inside a function returning it, the
            // transaction would be moved once more.
            run.begin(&mut txn);
        }
        // Every commit of the statement acts for the transaction's
        // principal, its catalog changes and DDL entries included.
        let actor = txn.actor().cloned();
        // A change made before its wait has only its answer left.
        if run.proved.borrow().is_none() {
            self.admit_statement(&plan.root, actor.as_ref())?;
        }
        // The statement's view of the field dictionary: every binding
        // applied before it started, refreshed here when one has landed
        // since (a registration, a replica apply, a replay, a snapshot).
        // Names the statement introduces are registered through the
        // pipeline and join this view only; no lock is held while it runs.
        let mut fields_view = self.fields.current()?;
        let vector_loader =
            StorageVectorLoader::new(Arc::clone(&self.engine), fields_view.clone(), self.shard_id);
        let pinned = session.snapshot_read_ts.filter(|_| scan_paging.is_some());
        let (scan, valid_now, write_stats) = starts_from(resumed, pinned);
        let step = run.step(scan);
        // The names and labels the statement's writes need first are
        // registered acting for its principal: a registration lives apart
        // from the commit, so only this keeps a refused principal's names
        // out of the dictionary.
        let registrar = fields::ActingFields {
            fields: self.fields.as_ref(),
            principal: actor.as_ref(),
        };
        let mut ctx = ExecutionContext {
            engine: &self.engine,
            interner: &mut fields_view,
            field_registrar: Some(&registrar),
            name_registrar: Some(&registrar),
            id_allocator: &self.allocator,
            shard_id: self.shard_id,
            scan_paging: scan_paging.clone(),
            scan_row_cap: None,
            bound_scans: Vec::new(),
            operations: self.operations.as_deref(),
            transactions: Some(self.interactive.as_ref()),
            adaptive: self.adaptive_config.clone(),
            dedup_varlen_targets: None,
            snapshot_ts: named_read_ts,
            valid_now,
            temporal_instants: Vec::new(),
            snapshot_pin: None,
            history_at: None,
            warnings: Vec::new(),
            write_stats,
            key_claims: Default::default(),
            text_index: None,
            text_index_registry: Some(&self.text_index_registry),
            vector_indexes: Some(coordinode_query::executor::runner::VectorIndexes {
                registry: &self.vector_index_registry,
                engine: &self.engine,
                // The query's own bound wins over the session's.
                build_wait: run.build_wait.unwrap_or(session.vector_build_wait),
            }),
            btree_index_registry: Some(self.index_registry.as_ref()),
            index_builds: Some(&self.index_builds),
            // The deployment's catalog, through the embedded API's path;
            // a build of one namespace has none.
            #[cfg(feature = "tenancy")]
            namespace_catalog: Some(self),
            #[cfg(not(feature = "tenancy"))]
            namespace_catalog: None,
            // Extension-op handlers for this Database (empty by default). An
            // enterprise layer / integration test populates it via
            // Database::register_extension so SHARDED-BY-style extension ops
            // dispatch; an empty registry means none are dispatchable.
            extensions: Some(&self.extension_registry),
            vector_loader: Some(&vector_loader),
            mvcc_oracle: Some(&self.oracle),
            mvcc_read_ts: read_ts,
            procedures: Some(&self.procedure_registry),
            advisor: Some(AdvisorContext {
                registry: Arc::clone(&self.query_registry),
                nplus1: Arc::clone(&self.nplus1_detector),
                dismissed: Arc::clone(&self.dismissed),
            }),
            budget: Arc::clone(&session.budget),
            // Set from the plan when it starts.
            unaccounted_operator: None,
            step,
            txn,
            vector_consistency: plan.vector_consistency,
            vector_overfetch_factor: 1.2,
            vector_mvcc_stats: None,
            vector_index_health: None,
            // The injected pipeline (Raft in cluster mode), NOT a local
            // engine-applying one. Writing past it breaks replication.
            proposal_pipeline: Some(self.pipeline.as_ref()),
            // The one owner is the local above, for the whole statement.
            actor: actor.as_ref(),
            proposal_id_gen: Some(&self.proposal_id_gen),
            read_concern: session.read_concern,
            write_concern: session.write_concern,
            mvcc_snapshot: None,
            // Cascade tracking: cluster defaults for trigger cycle protection.
            cascade_depth: 0,
            cascade_depth_limit: 10,
            cascade_fire_counts: std::collections::HashMap::new(),
            cascade_fanout_limit: 100,
            cascade_chain: Vec::new(),
            after_commit_generation: session.after_commit_generation,
            correlated_row: None,
            foreach_scope: None,
            feedback_cache: Some(self.feedback_cache.clone()),
            schema_label_cache: std::collections::HashMap::new(),
            label_schema_cache: Default::default(),
            member_cache: Default::default(),
            text_searches: coordinode_query::executor::text_searches::TextSearches::over(
                run.text_searches.cloned(),
            ),
            asked_revisions: run.asked_revisions.cloned(),
            final_projection: 0,
            index_scopes: Default::default(),
            labels: Default::default(),
            index_deferred: Default::default(),
            node_columns: None,
            read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(
            ),
            read_timeout: READ_TIMEOUT,
            params: std::collections::HashMap::new(),
        };

        let start = Instant::now();
        // Auto-commit flushes the statement's writes; an interactive statement
        // leaves them buffered on the transaction for COMMIT to flush later.
        let ran = if home.is_some() {
            execute_no_commit(plan, &mut ctx)
        } else {
            execute(plan, &mut ctx)
        };
        let results = match ran {
            Ok(results) => results,
            Err(ExecutionError::Suspended) => {
                let ran_us = start.elapsed().as_micros() as u64;
                let view = (named_read_ts, valid_now, &mut retention_hold);
                let left = left_by(&mut ctx, home, view, ran_us);
                return Ok(ControlFlow::Break(Attempt::Left(left)));
            }
            Err(e) => return self.not_run(run, e),
        };
        // Park the (uncommitted) transaction state so the caller can re-hold it
        // for the next statement of an interactive transaction.
        let out_state = home.map(|home| Box::write(home, ctx.txn.take_state()));
        let duration_us = start.elapsed().as_micros() as u64;

        let mut write_stats = std::mem::take(&mut ctx.write_stats);
        // The receipt: no commit the view holds is later than this, and
        // nothing later than a member applying the same log can be
        // brought to, so it can meet it as a later read's bound. Taken
        // once the statement ran, from the same view, so commits under it
        // that were landing meanwhile count.
        write_stats.read_ts = self.engine.view_receipt(snapshot);
        // Hand the executor-updated keyset state (last_key + exhausted) back to
        // the caller through the in/out channel. `None` stays `None` for a
        // non-paged execution; the cursor path reads this to build the next
        // page's resume token.
        *scan_paging = ctx.scan_paging.take();
        // Of this attempt, whose answer is the statement's.
        if let Some(hold) = read_hold {
            hold.vector_index_health = ctx.vector_index_health.take();
        }
        // The pin is held to here, past the context: the statement's whole
        // read.
        Ok(ControlFlow::Break(Attempt::Ran(
            (results, write_stats, out_state),
            duration_us,
        )))
    }

    /// What an attempt that ended with `failed` comes to: it runs again when
    /// it proposed nothing and may, and fails otherwise.
    fn not_run(
        &self,
        run: &StatementRun<'_>,
        failed: ExecutionError,
    ) -> Result<ControlFlow<Attempt, RunAgain>, DatabaseError> {
        match failed {
            // Only while the term is still to apply: an attempt it overtook
            // is refused as any contention, and runs again under that limit.
            ExecutionError::LeadershipChanged { term }
                if run.reexecutable && self.engine.pending_commits().applied_term() < term =>
            {
                Ok(ControlFlow::Continue(RunAgain::AppliedTerm(term)))
            }
            ExecutionError::SoughtMatchCommitted { node, commit_ts } if run.reexecutable => {
                Ok(ControlFlow::Continue(RunAgain::HoldingCommit {
                    node,
                    commit_ts,
                }))
            }
            failed => Err(failed.into()),
        }
    }

    /// Publish exactly the bindings `bytes` carries (a dictionary written by
    /// [`FieldInterner::to_bytes`]), for data restored already encoded with
    /// them. Must run before that data is installed.
    ///
    /// # Errors
    ///
    /// The bytes are not a dictionary, or a binding contradicts one this
    /// database already holds; nothing of the batch is published then.
    pub fn adopt_field_bindings(&self, bytes: &[u8]) -> Result<(), DatabaseError> {
        let bindings = FieldInterner::from_bytes(bytes).map_err(ExecutionError::from)?;
        self.fields
            .adopt(&bindings)
            .map_err(|e| ExecutionError::from(e).into())
    }

    /// Turn a lowered plan into the one that runs: B-tree index selection,
    /// vector index annotation, the HNSW access path and graph-predicate
    /// push-down. Execution and every EXPLAIN go through here, so EXPLAIN
    /// shows the plan that runs. What of the catalog is read for it counts
    /// as work of `budget`, whose stop ends the planning.
    fn plan_for_execution<'s>(
        &self,
        mut plan: planner::logical::LogicalPlan,
        stats: &dyn Fn() -> Option<&'s dyn coordinode_core::graph::stats::StorageStats>,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> Result<planner::logical::LogicalPlan, coordinode_core::budget::BudgetStop> {
        let stopped = core::cell::Cell::new(None);
        // A catalog that cannot be read keeps the scan. A stop is not an
        // answer: it ends the planning, and nothing more is read after it.
        let counter_answers = |label: &str| {
            use coordinode_query::executor::runner::node_counter_answers_scan;
            if stopped.get().is_some() {
                return false;
            }
            match node_counter_answers_scan(&self.engine, label, budget) {
                Ok(answers) => answers,
                Err(ExecutionError::Budget(stop)) => {
                    stopped.set(Some(stop));
                    false
                }
                Err(_) => false,
            }
        };
        plan.root = self.optimize_op(plan.root, plan.vector_consistency, stats, &counter_answers);
        match stopped.get() {
            Some(stop) => Err(stop),
            None => Ok(plan),
        }
    }

    /// The access paths and push-down of [`Self::plan_for_execution`] for
    /// one operator tree, and for every subquery plan its expressions hold:
    /// a subquery's lookup by an outer key goes through the index as the
    /// same lookup outside it does, instead of a label scan per outer row.
    /// `counter_answers` says whether a label's node counter may stand for
    /// its scan.
    fn optimize_op<'s>(
        &self,
        root: planner::logical::LogicalOp,
        consistency: coordinode_core::graph::types::VectorConsistencyMode,
        stats: &dyn Fn() -> Option<&'s dyn coordinode_core::graph::stats::StorageStats>,
        counter_answers: &dyn Fn(&str) -> bool,
    ) -> planner::logical::LogicalOp {
        // Filter(NodeScan) becomes IndexScan when a matching B-tree index is
        // registered.
        let root = planner::optimize_index_selection(root, &self.index_registry);
        // VectorTopK carries the resolved HNSW index name into execution.
        let root = planner::annotate_vector_top_k(root, &self.vector_index_registry, consistency);
        // Pure vector top-K reads through the index as its row source and
        // fetches only the k result nodes; filtered queries keep VectorTopK.
        let root =
            planner::apply_hnsw_scan_access_path(root, &self.vector_index_registry, consistency);
        // text_match over one label reads its matches from the text index
        // instead of scanning the label to keep them.
        let root = planner::apply_text_index_scan_access_path(root, &self.text_index_registry);
        // count over one bare label reads the label's node counter instead
        // of scanning the label, where the catalog lets the counter stand
        // for the scan.
        let root = planner::apply_node_count_from_counter(root, counter_answers);
        // Every VectorFilter after a Traverse gets its strategy (graph_first /
        // acorn_filtered / vector_first) from the push-down cost model.
        let root = planner::optimize_push_down_lazy(root, stats);
        root.map_subplans(&mut |sub| self.optimize_op(sub, consistency, stats, counter_answers))
    }

    /// The plan a Cypher query runs as, with the session's vector
    /// consistency applied, for EXPLAIN. `stats` are this database's
    /// statistics from [`Self::compute_stats`], computed once by the caller.
    ///
    /// # Errors
    ///
    /// The query does not parse or plan.
    pub fn explain_plan(
        &self,
        query: &str,
        stats: Option<&coordinode_storage::engine::stats::StorageStatsComputer>,
    ) -> Result<planner::logical::LogicalPlan, DatabaseError> {
        // The statement's cached parse, the one its execution uses.
        let cached = self.cached_plan(query)?;
        let mut plan = (*cached.plan).clone();
        apply_session_vector_consistency(
            &mut plan,
            cached.vector_consistency_hinted,
            self.vector_consistency,
        );
        let combined = stats.map(|g| CombinedStats {
            graph: g,
            vector: &self.vector_index_registry,
        });
        let stats = || {
            combined
                .as_ref()
                .map(|c| c as &dyn coordinode_core::graph::stats::StorageStats)
        };
        let budget = statement_budget(self.query_memory_limit, None, None);
        Ok(self.plan_for_execution(plan, &stats, &budget)?)
    }

    /// Return EXPLAIN plan text for a Cypher query.
    ///
    /// Uses real storage statistics (node counts, fan-out) for
    /// more accurate cost estimates than hardcoded defaults.
    pub fn explain_cypher(&self, query: &str) -> Result<String, DatabaseError> {
        let stats = self.compute_stats();
        let plan = self.explain_plan(query, stats.as_ref())?;
        let stats_ref = stats
            .as_ref()
            .map(|s| s as &dyn coordinode_core::graph::stats::StorageStats);
        let mut explain = plan.explain_with_stats(stats_ref);

        // Annotate the live serving health of any vector index the
        // plan actually uses. `apply_hnsw_scan_access_path` above promotes a
        // matching query to `HnswScan(<index_name>, …)`, so the index name is
        // present in the text exactly when the plan reads through that index —
        // a brute-force fallback names no index and gets no annotation.
        let mut health_lines = Vec::new();
        for def in self.vector_index_registry.all_definitions() {
            let shown = def.to_string();
            if !explain.contains(&shown) {
                continue;
            }
            if let Some(state) = self
                .vector_index_registry
                .health_snapshot(&def.label, def.property())
            {
                health_lines.push(format!("  {shown}: {}", describe_index_health(&state)));
            }
        }
        if !health_lines.is_empty() {
            explain.push_str("\n\nVector index health:\n");
            explain.push_str(&health_lines.join("\n"));
        }
        // A scan of a label reads the built-in label lookup when it is ready,
        // and every node of the shard until then.
        let scans = plan.labeled_node_scans();
        if !scans.is_empty() {
            explain.push_str("\n\nLabel scans: ");
            explain.push_str(&match self.index_registry.label_lookup() {
                Some((def, _)) if def.state == coordinode_query::index::IndexState::Ready => {
                    format!(
                        "read the label's members from the built-in label lookup (generation {})",
                        def.generation.as_raw()
                    )
                }
                Some((def, _)) => format!(
                    "read every node of the shard: the built-in label lookup (generation {}) \
                     is {}",
                    def.generation.as_raw(),
                    match def.state {
                        coordinode_query::index::IndexState::Failed { .. } => "failed",
                        _ => "being built",
                    }
                ),
                None => "read every node of the shard: the store has no label lookup yet".into(),
            });
            // Each scan's driving label: the one with the fewest nodes by its
            // counter, the candidates the scan reads.
            for labels in &scans {
                let counted: Vec<(&String, Option<u64>)> = labels
                    .iter()
                    .map(|l| (l, stats_ref.and_then(|s| s.node_count_for_label(l))))
                    .collect();
                let driving = counted
                    .iter()
                    .min_by_key(|(_, n)| n.unwrap_or(u64::MAX))
                    .map(|(l, n)| (l.as_str(), *n));
                let shown = labels.iter().map(|l| format!(":{l}")).collect::<String>();
                if let Some((label, count)) = driving {
                    explain.push_str(&format!(
                        "\n  {shown}: driving :{label}, {} candidates",
                        count.map_or_else(|| "unknown".to_string(), |n| format!("~{n}"))
                    ));
                }
            }
        }
        Ok(explain)
    }

    /// Return EXPLAIN SUGGEST: plan + optimization suggestions.
    ///
    /// Uses real storage statistics for cost estimation and checks existing
    /// indexes to prevent false positive MissingIndex suggestions.
    pub fn explain_suggest(
        &self,
        query: &str,
    ) -> Result<coordinode_query::advisor::ExplainSuggestResult, DatabaseError> {
        let stats = self.compute_stats();
        let plan = self.explain_plan(query, stats.as_ref())?;
        Ok(self.suggest_for(&plan, stats.as_ref()))
    }

    /// EXPLAIN SUGGEST for a plan from [`Self::explain_plan`]: its text and
    /// the suggestions for it, against `stats` and this database's indexes.
    pub fn suggest_for(
        &self,
        plan: &planner::logical::LogicalPlan,
        stats: Option<&coordinode_storage::engine::stats::StorageStatsComputer>,
    ) -> coordinode_query::advisor::ExplainSuggestResult {
        let stats_ref = stats.map(|s| s as &dyn coordinode_core::graph::stats::StorageStats);
        plan.explain_suggest_with_stats(stats_ref, Some(&self.index_registry))
    }

    /// The stored nodes per label, every label that has any, as of the
    /// latest commit. Read from counters the write path keeps on the same
    /// transaction as the nodes, so it costs a few reads however many nodes
    /// there are; `MATCH (n:L) RETURN count(n)` scans them. A temporal node
    /// counts once per stored version.
    ///
    /// # Errors
    ///
    /// A counter that does not decode, or a failed read.
    pub fn label_counts(&self) -> Result<std::collections::HashMap<String, u64>, DatabaseError> {
        Ok(coordinode_storage::engine::stats::label_counts(
            &self.engine,
        )?)
    }

    /// Compute storage statistics for the cost estimator (with TTL cache).
    ///
    /// Returns a cached snapshot if it is younger than `stats_ttl`.
    /// Otherwise recomputes from MVCC storage and caches the result.
    ///
    /// Returns `None` when the statistics cannot be read, and the planner then
    /// uses its defaults: they steer the choice of plan, never its result. The
    /// failure itself is logged as an error, because the usual cause is a
    /// damaged counter or adjacency list, which is worth an operator's look.
    pub fn compute_stats(&self) -> Option<coordinode_storage::engine::stats::StorageStatsComputer> {
        // Read before computing: a write that lands during the computation
        // moves the generation past this one, so its result is not reused.
        let generation = self.stats_generation.load(Ordering::Acquire);
        let mut guard = self.cached_stats.lock().ok()?;
        if let Some((ref stats, computed_at, computed_for)) = *guard
            && computed_for == generation
            && computed_at.elapsed() < self.stats_ttl
        {
            return stats.clone();
        }
        // Cache miss or expired — recompute.
        #[cfg(test)]
        self.stats_computations.fetch_add(1, Ordering::Relaxed);
        let fresh =
            match coordinode_storage::engine::stats::StorageStatsComputer::compute(&self.engine) {
                Ok(fresh) => Some(fresh),
                Err(e) => {
                    tracing::error!(
                        error = %e,
                        "planner statistics unavailable, planning with defaults"
                    );
                    None
                }
            };
        *guard = Some((fresh.clone(), Instant::now(), generation));
        fresh
    }

    /// Invalidate the cached storage statistics.
    ///
    /// The next `explain_cypher()` or `explain_suggest()` call will
    /// trigger a fresh scan.  Useful after bulk imports or schema changes.
    pub fn invalidate_stats_cache(&self) {
        self.stats_generation.fetch_add(1, Ordering::Release);
    }

    /// Override the storage statistics cache TTL.
    ///
    /// Use `Duration::ZERO` to disable caching (every EXPLAIN recomputes).
    /// Use `Duration::MAX` to cache forever (only invalidated by writes
    /// or explicit `invalidate_stats_cache()`).
    pub fn set_stats_ttl(&mut self, ttl: Duration) {
        self.stats_ttl = ttl;
    }

    /// Set the adaptive parallel threshold for traversal.
    ///
    /// When a node's fan-out exceeds this threshold, the executor switches
    /// to rayon parallel processing instead of sequential iteration.
    pub fn set_adaptive_parallel_threshold(&mut self, threshold: usize) {
        self.adaptive_config.parallel_threshold = threshold;
    }

    /// Get the underlying storage engine.
    pub fn engine(&self) -> &StorageEngine {
        &self.engine
    }

    /// The storage engine as a shared handle, for work that outlives a
    /// borrow of the database (a member's index copy source, a follower).
    pub fn engine_handle(&self) -> Arc<StorageEngine> {
        Arc::clone(&self.engine)
    }

    /// The B-tree index definitions this process maintains, for a test that
    /// sets them apart from the stored catalog.
    #[cfg(all(test, feature = "replication"))]
    pub(crate) fn index_registry(&self) -> &coordinode_query::index::IndexRegistry {
        &self.index_registry
    }

    /// Write the label lookup's record again, giving it a new version as
    /// another member's publication of it would, without this process's
    /// registry seeing it: for a test of what brings the registry in line.
    #[cfg(all(test, feature = "replication"))]
    pub(crate) fn rewrite_label_lookup_unseen(&self) -> Result<(), DatabaseError> {
        use coordinode_storage::engine::partition::Partition::Schema;
        let (def, _) = self
            .index_registry
            .label_lookup()
            .ok_or_else(|| DatabaseError::Other("no label lookup".into()))?;
        let key = def.schema_key();
        self.commit_catalog(|txn| {
            let Some(stored) = txn.get(Schema, &key)? else {
                return Ok(());
            };
            txn.put(Schema, &key, &stored)?;
            Ok::<(), coordinode_storage::error::StorageError>(())
        })
    }

    /// Commit what `stage` stages to the catalog, as entries another member
    /// proposed would leave it: nothing of this process is told but by their
    /// application.
    #[cfg(all(test, feature = "replication"))]
    pub(crate) fn commit_catalog_unseen(
        &self,
        stage: impl FnOnce(
            &mut coordinode_storage::engine::transaction::Transaction<'_>,
        ) -> Result<(), coordinode_modality::StoreError>,
    ) -> Result<(), DatabaseError> {
        self.commit_catalog(stage)
    }

    /// Get a shared reference to the storage engine.
    ///
    /// Used by services (e.g. BlobService) that need to share the same
    /// storage instance as the Database without opening a separate one.
    pub fn engine_shared(&self) -> Arc<StorageEngine> {
        Arc::clone(&self.engine)
    }

    /// The clock this database stamps its commits with, for a test that
    /// registers a commit of its own.
    #[cfg(all(test, feature = "replication"))]
    pub(crate) fn oracle(&self) -> &Arc<TimestampOracle> {
        &self.oracle
    }

    /// Commit the catalog change `stage` makes in a transaction of its own,
    /// through the write pipeline, so the conditions it states (record
    /// versions, names that must be free) are decided at its commit.
    fn commit_catalog<E>(
        &self,
        stage: impl FnOnce(
            &mut coordinode_storage::engine::transaction::Transaction<'_>,
        ) -> Result<(), E>,
    ) -> Result<(), DatabaseError>
    where
        DatabaseError: From<E>,
    {
        let mut txn = self.begin_catalog_txn();
        if let Err(refused) = stage(&mut txn) {
            let refused = DatabaseError::from(refused);
            // An answer that the object exists is read as "created" by a
            // caller retrying after a lost reply: it waits for the records
            // it rests on, which a weaker creating call may not have synced.
            if matches!(refused, DatabaseError::CatalogObjectExists { .. })
                && self.write_concern.journal
                    == coordinode_core::txn::write_concern::Journal::Journal
            {
                self.engine.sync_applied()?;
            }
            return Err(refused);
        }
        self.commit_catalog_txn(txn).map(|_| ())
    }

    /// A transaction for one catalog change, held to the memory limit a
    /// statement making the change would be: what it stages and the index
    /// work it does are charged to that budget.
    fn begin_catalog_txn(&self) -> coordinode_storage::engine::transaction::Transaction<'_> {
        let mut txn = coordinode_storage::engine::transaction::Transaction::begin(
            &self.engine,
            Some(&self.oracle),
            self.oracle.next(),
        );
        txn.charge_writes_to(Some(statement_budget(self.query_memory_limit, None, None)));
        txn
    }

    /// Commit catalog change `txn` through the write pipeline. Returns when
    /// it committed.
    fn commit_catalog_txn(
        &self,
        mut txn: coordinode_storage::engine::transaction::Transaction<'_>,
    ) -> Result<Option<Timestamp>, DatabaseError> {
        let wc = self.write_concern;
        let commit_ctx = coordinode_storage::engine::transaction::CommitContext {
            write_concern: &wc,
            pipeline: Some(self.pipeline.as_ref()),
            id_gen: Some(&self.proposal_id_gen),
        };
        txn.note_schema_change();
        // Writers admitted on the records this change rewrites are waited
        // for rather than refused into, and later ones queue behind it.
        txn.wait_for_overlapping_commits(
            coordinode_query::executor::runner::CATALOG_ADMISSION_WAIT,
        );
        let outcome = txn
            .commit(&commit_ctx)
            .map_err(coordinode_query::executor::runner::catalog_commit_error)?;
        Ok(outcome.commit_ts)
    }

    /// Create a vector (HNSW) index on a label's vector property.
    ///
    /// After creation, queries using `vector_similarity(n.prop, $q)` will
    /// use the HNSW index instead of brute-force distance computation.
    /// The nodes already stored are indexed before this returns.
    ///
    /// A `config` with `dimensions: 0` declares none: the index takes the
    /// dimension of the vectors already stored, or of the first one written
    /// after it, and keeps it.
    ///
    /// # Errors
    ///
    /// The label or property name could not be registered, the definition
    /// could not be published, or no dimension was declared and the stored
    /// vectors have several; the index is not created then. A graph this
    /// member could not fill for another reason (a zero vector under cosine)
    /// is no error: the index stands and its health says why it is offline.
    pub fn create_vector_index(
        &mut self,
        name: impl Into<String>,
        label: impl Into<String>,
        property: impl Into<String>,
        config: coordinode_query::index::VectorIndexConfig,
    ) -> Result<(), DatabaseError> {
        let descriptor =
            coordinode_query::index::IndexDescriptor::hnsw(name, label, property, config);

        // The names the index is keyed by are bound before its definition is
        // published, so every member that sees the definition resolves them.
        let ids = self
            .fields
            .register(&[&descriptor.label, descriptor.property()], None)
            .map_err(ExecutionError::from)?;
        // Published in a catalog commit of its own, which gives the index
        // its identities and binds its name.
        let mut published = None;
        self.commit_catalog(|txn| {
            published = Some(coordinode_query::index::publish_with_survey_txn(
                &self.engine,
                txn,
                descriptor,
            )?);
            Ok::<(), coordinode_modality::StoreError>(())
        })?;
        let def = published.ok_or_else(|| {
            DatabaseError::Other("the vector index publication staged no definition".into())
        })?;

        // Register in both registries: VectorIndexRegistry holds the live HNSW
        // graph for query acceleration; IndexRegistry mirrors the definition so
        // advisors and planners can see all indexes (scalar + vector) through
        // a single source of truth.
        self.index_registry.register_in_memory(def.clone());
        let registry = self.vector_index_registry.as_ref();
        registry.follow_dimension(&def);
        let claim = registry.register_for_build(def.clone(), registry.tier_handle(ids[0], ids[1]));
        coordinode_query::index::judge_by_registered(&self.engine, &def.label);
        // Declared without a dimension, the index has a recorded build, which
        // fills the graph as it finds out what the stored vectors say of it.
        let surveyed = coordinode_modality::takes_first_dimension(&def);
        let claim = if surveyed {
            self.index_builds
                .submit_vector(&def, claim)
                .map_err(DatabaseError::Other)?
        } else {
            claim
        };
        if let Some(claim) = claim {
            Self::populate_hnsw(
                registry,
                &self.engine,
                self.shard_id,
                vec![(&def, ids[1], claim)],
                PopulateMode::Blocking,
            );
        }
        if surveyed {
            self.build_outcome(&def)?;
        }
        Ok(())
    }

    /// Rebuild the B-tree index `def` from the nodes already stored, into a
    /// new generation of the same index, on the engine's build executor.
    ///
    /// The definition is published as building in the new generation, with
    /// the entries of the generation it served from removed and the build
    /// admitted, in one catalog commit conditioned on the record it
    /// replaces; writers maintain the new generation from then on. A build
    /// the stored data refuses keeps the index, marked failed, so its
    /// constraint still holds for new writes while lookups stop using it.
    /// Returns the number of nodes indexed.
    fn build_btree_index(
        &self,
        def: coordinode_query::index::IndexDefinition,
    ) -> Result<u64, DatabaseError> {
        let def = self
            .index_builds
            .rebuild(def)
            .map_err(DatabaseError::Other)?;
        self.build_outcome(&def)
    }

    /// Wait for the build of `def` and turn its outcome into what the caller
    /// is told: the nodes indexed, or why the index was not published.
    fn build_outcome(
        &self,
        def: &coordinode_query::index::IndexDefinition,
    ) -> Result<u64, DatabaseError> {
        use coordinode_query::index::{BuildError, IndexBuildOutcome};
        match self.index_builds.wait(def.generation, None)? {
            Some(IndexBuildOutcome::Published { indexed }) => {
                // The build committed unsynced; the caller is told the index
                // is published only once that is durable, in one sync.
                self.engine.sync_applied()?;
                Ok(indexed.unwrap_or(0))
            }
            Some(IndexBuildOutcome::Failed(BuildError::Duplicate(v))) => {
                Err(ExecutionError::from(v).into())
            }
            Some(IndexBuildOutcome::Failed(BuildError::Other(reason))) => {
                Err(DatabaseError::Other(reason))
            }
            Some(IndexBuildOutcome::Failed(BuildError::IndexEntry(entry))) => {
                Err(DatabaseError::IndexEntry(entry))
            }
            Some(IndexBuildOutcome::Failed(BuildError::Budget(stop))) => {
                Err(DatabaseError::Budget(stop))
            }
            Some(IndexBuildOutcome::Cancelled) => Err(DatabaseError::Other(format!(
                "the build of index '{def}' was cancelled"
            ))),
            None => Err(DatabaseError::Other(format!(
                "the build of index '{def}' has no outcome yet"
            ))),
        }
    }

    /// Give the namespace its label lookup now, if its catalog has none:
    /// the catalog work a namespace's first open does, done before the
    /// namespace serves its first command, so it is never a concurrent change
    /// that refuses one. The lookup's build runs on as
    /// [`Self::resume_interrupted_index_builds`] would run it.
    ///
    /// # Errors
    ///
    /// The catalog could not be read or written, this member takes no writes,
    /// or the build could not start.
    pub fn ensure_label_lookup(&self) -> Result<(), DatabaseError> {
        self.index_builds
            .provision_label_lookup()
            .map(|_| ())
            .map_err(DatabaseError::Other)
    }

    /// Whether the namespace's catalog holds its label lookup, built or
    /// still filling.
    #[must_use]
    pub fn has_label_lookup(&self) -> bool {
        self.index_registry.label_lookup().is_some()
    }

    /// Take up every index build an earlier process left without an
    /// outcome, on this process's executor, and wait for them: a build of a
    /// new index whose statement never returned is filled and published, its
    /// owning constraint active with it, or, refused by the stored data,
    /// withdrawn with that constraint, which the interrupted statement never
    /// acknowledged; a rebuild refused by the data keeps its index failed.
    /// A build this member could not take, because it takes no writes now,
    /// is left as recorded and counted as untaken.
    ///
    /// # Errors
    ///
    /// The build records could not be read, or an executor could not start.
    pub fn resume_interrupted_index_builds(&self) -> Result<ResumedIndexBuilds, DatabaseError> {
        use coordinode_query::index::IndexBuildOutcome;
        // The definitions the builds bind to first: one whose commit is not
        // known is written again here, where the builds are taken up.
        self.reinstall_unknown_index_definitions()?;
        // The namespace's label lookup is filled in the background: label
        // scans read the records until it is ready, so nobody waits for it.
        let provisioned = self
            .index_builds
            .provision_label_lookup()
            .map_err(DatabaseError::Other)?;
        let label_lookup = provisioned.or_else(|| {
            self.index_registry
                .label_lookup()
                .map(|(def, _)| def.generation)
        });
        let resumed = self.index_builds.resume().map_err(DatabaseError::Other)?;
        let mut out = ResumedIndexBuilds::default();
        for generation in resumed {
            if Some(generation) == label_lookup {
                continue;
            }
            match self.index_builds.wait_here(generation) {
                Some(IndexBuildOutcome::Published { .. }) => {
                    out.published += 1;
                    tracing::info!(
                        generation = generation.as_raw(),
                        "finished an interrupted index build"
                    );
                }
                // Another executor ended it, or none took it: the record says
                // which, without waiting.
                None if self
                    .index_builds
                    .wait(generation, Some(Duration::ZERO))?
                    .is_none() =>
                {
                    out.untaken += 1;
                }
                None => {}
                outcome => tracing::error!(
                    generation = generation.as_raw(),
                    ?outcome,
                    "an interrupted index build ended without its index"
                ),
            }
        }
        self.refresh_btree_indexes()?;
        // Checks run in the background; a restart takes up the ones left
        // without an outcome, from where they stopped.
        self.index_builds
            .resume_checks()
            .map_err(DatabaseError::Other)?;
        Ok(out)
    }

    /// Give every index definition whose commit is not known (a store
    /// brought from a release that kept none) a version, by writing it again
    /// as it stands in one ordinary catalog commit each: admitted only while
    /// its commit is still not known where it is decided, so a change of the
    /// definition since (a DDL, a drop, a rewrite by an earlier pass whose
    /// reply was lost) refuses it, and applied by every member as committed,
    /// at one version. Run by a store's only writer before it admits writes,
    /// and by a group's leader before it takes up the builds that depend on
    /// the definitions. Returns how many were written.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read, or a definition is still of unknown
    /// commit after its write was refused (this member takes no writes now,
    /// or the outcome was lost); the next pass takes up only those.
    pub fn reinstall_unknown_index_definitions(&self) -> Result<usize, DatabaseError> {
        use coordinode_storage::engine::partition::Partition::Schema;
        use coordinode_storage::error::StorageError;
        // The registry already knows which: no pass over the catalog.
        let unknown = self.index_registry.of_unknown_revision();
        if unknown.is_empty() {
            return Ok(0);
        }
        let mut written = 0;
        let mut refused = None;
        for def in unknown {
            let key = def.schema_key();
            let outcome = self.commit_catalog(|txn| {
                let Some(stored) = txn.get(Schema, &key)? else {
                    return Ok(());
                };
                txn.expect_condition(
                    Schema,
                    &key,
                    Some(coordinode_storage::engine::UNKNOWN_REVISION),
                )?;
                txn.put(Schema, &key, &stored)?;
                Ok::<(), StorageError>(())
            });
            match outcome {
                Ok(()) => written += 1,
                // Refused because it was changed meanwhile, or not taken: the
                // catalog read below says which.
                Err(e) => refused = Some(e),
            }
        }
        self.refresh_btree_indexes()?;
        match refused {
            Some(e) if self.index_registry.has_unknown_revision() => Err(e),
            _ => Ok(written),
        }
    }

    /// Whether an index definition this member registered has a commit not
    /// known here: a member that does not lead then takes the group's copy
    /// of the catalog, which carries the commit where the leader knows it.
    /// Kept by the registry as definitions are registered, so asking it after
    /// every applied entry walks nothing.
    pub fn has_index_definitions_of_unknown_revision(&self) -> bool {
        self.index_registry.has_unknown_revision()
    }

    /// Reload the index definitions from the schema partition, so a member
    /// that applied another member's CREATE or DROP INDEX maintains and uses
    /// the same indexes. Cluster deployments call this whenever the applied
    /// index advances.
    pub fn refresh_btree_indexes(&self) -> Result<(), DatabaseError> {
        self.index_registry
            .load_all(&self.engine)
            .map_err(DatabaseError::from)
    }

    /// Get a reference to the vector index registry.
    pub fn vector_index_registry(&self) -> &coordinode_query::index::VectorIndexRegistry {
        &self.vector_index_registry
    }

    /// [`Self::vector_index_registry`] for a background thread that must not
    /// keep it alive.
    #[cfg(feature = "replication")]
    pub(crate) fn vector_index_registry_weak(
        &self,
    ) -> std::sync::Weak<coordinode_query::index::VectorIndexRegistry> {
        Arc::downgrade(&self.vector_index_registry)
    }

    /// Create a full-text search index on a label's text property.
    ///
    /// After creation, queries using `text_match(n.prop, "query")` will
    /// use the tantivy index. Existing nodes are backfilled automatically.
    pub fn create_text_index(
        &mut self,
        name: impl Into<String>,
        label: impl Into<String>,
        property: impl Into<String>,
        config: coordinode_query::index::TextIndexConfig,
    ) -> Result<(), DatabaseError> {
        use coordinode_modality::{IndexStore as _, LocalIndexStore};
        let label = label.into();
        let property = property.into();
        let descriptor = coordinode_query::index::IndexDescriptor::text(
            name,
            &label,
            vec![property.clone()],
            config,
        );

        // Publish the index definition before the local index exists, in a
        // catalog commit that gives it its identities and binds its name.
        let store = LocalIndexStore::new(&self.engine);
        let mut published = None;
        self.commit_catalog(|txn| {
            published = Some(store.publish_definition_txn(txn, descriptor)?);
            Ok::<(), coordinode_modality::StoreError>(())
        })?;
        let def = published.ok_or_else(|| {
            DatabaseError::Other("the text index publication staged no definition".into())
        })?;

        // Register in the text index registry (creates empty tantivy index).
        let generation = def.generation;
        self.text_index_registry
            .register(def.clone())
            .map_err(DatabaseError::Other)?;

        // The backfill is this member's build of the index, run by the
        // engine's executor; waiting for it cancels nothing.
        self.index_builds
            .run_local(
                generation,
                coordinode_query::index::lifecycle::text_build(label, vec![property]),
            )
            .map_err(DatabaseError::Other)?;
        let count = self.build_outcome(&def)?;
        if count > 0 {
            tracing::info!("backfilled text index with {count} document(s)");
        }
        Ok(())
    }

    /// Get a reference to the text index registry.
    pub fn text_index_registry(&self) -> &coordinode_query::index::TextIndexRegistry {
        &self.text_index_registry
    }

    /// Search the text index of `(label, property)`: the index together with
    /// the committed writes it has not folded yet, read from the store, and
    /// temporal nodes at their state valid now. `Ok(None)` when there is no
    /// such index.
    ///
    /// # Errors
    ///
    /// As [`Self::text_search_properties`].
    pub fn text_search(
        &self,
        label: &str,
        property: &str,
        request: coordinode_search::tantivy::multi_lang::TextRequest<'_>,
        matches: coordinode_search::tantivy::pending::Matches,
    ) -> Result<Option<Vec<coordinode_search::tantivy::HighlightedResult>>, DatabaseError> {
        let found = self.text_search_properties(label, &[property], request, matches)?;
        Ok(found.into_iter().next().flatten())
    }

    /// [`Self::text_search`] in the index of each of `properties`, in their
    /// order: every one as an ordinary read sees the store now, at one valid
    /// time and under one budget, a node answered from one record of it in
    /// all of them, so the answers can be put together into one. How many
    /// properties are named changes nothing else: on a replicated member a
    /// search never waits for, nor is cut at, its closed bound.
    ///
    /// # Errors
    ///
    /// The field dictionary, the catalog or the written nodes could not be
    /// read, or the query not run; [`DatabaseError::TextIndexNotReady`] when
    /// one of the indexes cannot answer yet; [`DatabaseError::Budget`] when
    /// this database's statement limits stopped it.
    #[allow(clippy::type_complexity)]
    pub fn text_search_properties<P: AsRef<str>>(
        &self,
        label: &str,
        properties: &[P],
        request: coordinode_search::tantivy::multi_lang::TextRequest<'_>,
        matches: coordinode_search::tantivy::pending::Matches,
    ) -> Result<Vec<Option<Vec<coordinode_search::tantivy::HighlightedResult>>>, DatabaseError>
    {
        use coordinode_query::index::IndexDelta;
        use coordinode_query::index::membership::{CatalogMembership, label_carriers_in};
        use coordinode_query::index::text_registry::{FindError, TextTarget};

        let unread = |e: coordinode_modality::StoreError| DatabaseError::Other(e.to_string());
        let failed = |e: FindError| match e {
            FindError::Budget(stop) => DatabaseError::Budget(stop),
            FindError::Failed(reason) => DatabaseError::Other(reason),
            FindError::NotReady {
                label,
                property,
                reason,
            } => DatabaseError::TextIndexNotReady {
                label,
                property,
                reason,
            },
        };
        // A search request is a query: it runs under this database's
        // statement memory limit and timeout like any other.
        let budget = self.default_budget();
        // Held until the transaction pins the view itself.
        let PinnedView { seqno, pin: _held } =
            self.pin_whole_view(false, &CausalBound::default(), Some(&budget))?;
        let view = Timestamp::from_raw(seqno);
        let read = coordinode_storage::engine::transaction::Transaction::new(
            &self.engine,
            Some(&self.oracle),
            view,
            Some(view.as_raw()),
        );
        let mut catalog = CatalogMembership::at(&self.engine, view.as_raw());
        let carriers = label_carriers_in(&self.engine, label, &mut catalog).map_err(unread)?;
        let at = coordinode_query::executor::runner::wall_clock_us();
        let targets: Vec<TextTarget<'_>> = properties
            .iter()
            .map(|property| TextTarget {
                label,
                property: property.as_ref(),
                carriers: carriers.as_ref(),
            })
            .collect();
        let mut search = coordinode_core::budget::BatchedWork::new(&budget);
        // Pays for the nodes last handed over until the view has read them.
        let mut handed = budget.empty_charge();
        let mut taken = self
            .text_index_registry
            .view_of(
                &targets,
                (&read, self.shard_id, &[at]),
                || {
                    self.fields
                        .current()
                        .map_err(|e| FindError::Failed(format!("read the field dictionary: {e}")))
                },
                || {
                    let since = view.as_raw();
                    let (nodes, paid) =
                        IndexDelta::written_since(&self.engine, self.shard_id, since, &budget)
                            .map_err(|e| match e {
                                coordinode_modality::StoreError::Budget(stop) => {
                                    FindError::Budget(stop)
                                }
                                e => FindError::Failed(e.to_string()),
                            })?;
                    handed = paid;
                    Ok(nodes)
                },
                &budget,
                &mut search,
            )
            .map_err(failed)?;
        drop(handed);
        let found = properties
            .iter()
            .map(|property| {
                taken
                    .find(
                        (label, property.as_ref(), at),
                        request,
                        matches,
                        &mut search,
                    )
                    .map_err(failed)
            })
            .collect::<Result<Vec<_>, _>>()?;
        search.finish().map_err(DatabaseError::Budget)?;
        Ok(found)
    }

    /// The verified field dictionary as it stands: every binding applied so
    /// far. The view is immutable and cheap to clone; holding it blocks
    /// nothing.
    ///
    /// # Errors
    ///
    /// The stored dictionary is inconsistent.
    pub fn interner(&self) -> Result<FieldInterner, DatabaseError> {
        Ok(self.fields.current()?)
    }

    /// The authority new property names are registered with, for a writer
    /// outside the query path (a restore, an import) that encodes data
    /// itself.
    pub fn field_registrar(&self) -> Arc<dyn FieldRegistrar> {
        Arc::clone(&self.fields) as Arc<dyn FieldRegistrar>
    }

    /// Restore a logical backup or import into this database, keeping every
    /// node identifier of the input.
    ///
    /// The whole input is checked before anything is written: an identifier
    /// this database already issued refuses it, since writing it would
    /// replace a live node or hand the identifier out twice. The identifier
    /// lease is then raised above the input's identifiers through the log, so
    /// no node created later takes one. A crash midway leaves a record of the
    /// load, and restoring the same input again finishes it.
    ///
    /// # Errors
    ///
    /// [`RestoreError::IdentifiersIssued`](crate::backup::restore::RestoreError::IdentifiersIssued)
    /// when an identifier is already issued here;
    /// [`RestoreError::UnfinishedLoad`](crate::backup::restore::RestoreError::UnfinishedLoad)
    /// when an interrupted restore of a different input holds part of this
    /// database; [`RestoreError::Unsupported`](crate::backup::restore::RestoreError::Unsupported)
    /// for a snapshot;
    /// [`RestoreError::Budget`](crate::backup::restore::RestoreError::Budget)
    /// when the catalog of a binary dump needs more than the query memory
    /// limit: to check it, before anything is written, or to take the types
    /// implying one label over to the dump's identity of it, which leaves
    /// the load recorded for a rerun; otherwise a malformed or
    /// incompatible input, or a storage or lease failure.
    pub fn restore(
        &self,
        format: crate::backup::BackupFormat,
        source: &dyn crate::backup::restore::RestoreSource,
        options: &crate::backup::restore::RestoreOptions<'_>,
    ) -> Result<crate::backup::restore::RestoreStats, crate::backup::restore::RestoreError> {
        let leases = id_lease::LogLeaseReserver::new(
            Arc::clone(&self.engine),
            Arc::clone(&self.pipeline),
            Arc::clone(&self.proposal_id_gen),
            Arc::clone(&self.oracle),
        );
        let raise = |base: u64, target: u64, token| {
            leases
                .raise_from(base, target, token)
                .map_err(|e| e.to_string())
        };
        let build_indexes = || self.build_indexes_over_stored_nodes();
        let check_constraints = || self.check_constraints_over_stored_nodes();
        let commit = |txn| self.commit_restored(txn);
        let budget = Arc::new(coordinode_core::budget::QueryBudget::new(
            self.query_memory_limit,
        ));
        let target = crate::backup::restore::RestoreTarget {
            engine: &self.engine,
            budget: &budget,
            oracle: &self.oracle,
            commit: &commit,
            fields: self.fields.as_ref(),
            names: self.fields.as_ref(),
            raise_lease: &raise,
            build_indexes: &build_indexes,
            check_constraints: &check_constraints,
        };
        crate::backup::restore::run(&target, format, source, options)
    }

    /// Commit a batch a restore staged through the write pipeline. Every
    /// batch waits for a majority of the group: a restore reports done only
    /// for what survives the loss of its leader.
    fn commit_restored(
        &self,
        mut txn: coordinode_storage::engine::transaction::Transaction<'_>,
    ) -> Result<(), crate::backup::restore::RestoreError> {
        use coordinode_storage::engine::transaction::CommitError;

        use crate::backup::restore::RestoreError;

        let wc = coordinode_core::txn::write_concern::WriteConcern::majority();
        let commit_ctx = coordinode_storage::engine::transaction::CommitContext {
            write_concern: &wc,
            pipeline: Some(self.pipeline.as_ref()),
            id_gen: Some(&self.proposal_id_gen),
        };
        match txn.commit(&commit_ctx) {
            Ok(_) => Ok(()),
            Err(CommitError::NotLeader { leader_id }) => Err(RestoreError::NotLeader { leader_id }),
            Err(CommitError::DefinitionChanged { edge_type }) => {
                Err(RestoreError::definition_changed(&edge_type))
            }
            Err(CommitError::ImplicationContradicted { label, reason }) => {
                Err(RestoreError::implication_contradicted(&label, &reason))
            }
            Err(CommitError::Budget(stop)) => Err(RestoreError::Budget(stop)),
            Err(e) => Err(RestoreError::Storage(e.to_string())),
        }
    }

    /// Build every declared index again from the nodes in the store: the
    /// records a restore writes reach no index on their way in. Index
    /// definitions the load itself brought are taken up first.
    fn build_indexes_over_stored_nodes(&self) -> Result<(), String> {
        use coordinode_query::index::IndexType;

        let defs = coordinode_query::index::ops::list_index_definitions(&self.engine)
            .map_err(|e| format!("read the index definitions: {e}"))?;
        self.refresh_btree_indexes().map_err(|e| e.to_string())?;
        // The label lookup too: the loaded nodes reached none of its postings.
        for def in defs
            .iter()
            .filter(|d| matches!(d.index_type, IndexType::BTree | IndexType::Labels))
        {
            self.build_btree_index(def.clone())
                .map_err(|e| format!("build index '{def}': {e}"))?;
        }

        let fields = self.fields.current().map_err(|e| e.to_string())?;
        let hnsw: Vec<_> = defs
            .iter()
            .filter(|d| d.index_type == IndexType::Hnsw && d.vector_config.is_some())
            .cloned()
            .collect();
        if !hnsw.is_empty() {
            for def in &hnsw {
                self.vector_index_registry
                    .unregister(&def.label, def.property());
            }
            // The dimension the loaded vectors give those that took none,
            // before a graph is filled with them.
            self.index_builds.survey_restored_vectors()?;
            Self::register_and_populate_hnsw(
                &self.vector_index_registry,
                &fields,
                &self.engine,
                self.shard_id,
                &hnsw,
                PopulateMode::Blocking,
            )
            .map_err(|e| format!("read the dimensions of the vector indexes: {e}"))?;
        }

        let text: Vec<_> = defs
            .iter()
            .filter(|d| d.index_type == IndexType::Text && d.text_config.is_some())
            .cloned()
            .collect();
        for def in &text {
            self.text_index_registry
                .unregister(&def.label, def.property());
        }
        Self::populate_text_indexes(
            &self.text_index_registry,
            &self.engine,
            &fields,
            self.shard_id,
            &text,
        );
        Ok(())
    }

    /// Check every stored node against the presence and type constraints of
    /// its label, and record the name of every constraint a schema holds:
    /// the records and schemas a restore writes reach no check on their way
    /// in. Uniqueness is checked by the index build that runs first.
    fn check_constraints_over_stored_nodes(&self) -> Result<(), String> {
        use coordinode_core::schema::definition::{NodeConstraint, encode_constraint_name_key};
        use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
        use coordinode_storage::engine::partition::Partition;

        let labels = LocalSchemaStore::new(&self.engine)
            .list_labels()
            .map_err(|e| format!("read the label schemas: {e}"))?;
        // The names are recorded in one commit through the write pipeline,
        // with the rest of the restore.
        let mut names = self.begin_catalog_txn();
        for schema in &labels {
            for constraint in schema.constraints() {
                let key = encode_constraint_name_key(&constraint.name);
                // Read through the staged names: two labels of the load
                // that name a constraint alike collide here too.
                match names
                    .get(Partition::Schema, &key)
                    .map_err(|e| e.to_string())?
                {
                    Some(holder) if holder.as_slice() == schema.name.as_bytes() => {}
                    Some(holder) => {
                        return Err(format!(
                            "constraint '{}' of :{} is also held by :{}",
                            constraint.name,
                            schema.name,
                            String::from_utf8_lossy(&holder)
                        ));
                    }
                    None => names
                        .put(Partition::Schema, &key, schema.name.as_bytes())
                        .map_err(|e| e.to_string())?,
                }
            }
            if !schema
                .constraints()
                .iter()
                .any(NodeConstraint::checks_each_node)
            {
                continue;
            }
            let staged = coordinode_storage::engine::transaction::WriteBuffer::new();
            if let Some(violation) =
                coordinode_storage::engine::claims::evaluate::first_label_schema_violation(
                    &self.engine,
                    schema,
                    &staged,
                    None,
                )
                .map_err(|e| e.to_string())?
            {
                return Err(format!(
                    "node {} of :{} ({})",
                    violation.node.to_element_id(),
                    schema.name,
                    violation.reason
                ));
            }
        }
        self.commit_restored(names).map_err(|e| e.to_string())
    }

    /// Get the query advisor registry for performance analysis.
    pub fn query_registry(&self) -> &QueryRegistry {
        &self.query_registry
    }

    /// Record every statement's run for the advisor (`true`, the default),
    /// or none (`false`): then statements run without advisor work and only
    /// an explicit EXPLAIN SUGGEST advises. Takes effect for statements
    /// started after the call; statistics already recorded are kept.
    pub fn set_auto_advisory(&self, enabled: bool) {
        self.auto_advisory.store(enabled, Ordering::Relaxed);
    }

    /// Whether every statement's run is recorded for the advisor.
    #[must_use]
    pub fn auto_advisory(&self) -> bool {
        self.auto_advisory.load(Ordering::Relaxed)
    }

    /// Get the N+1 pattern detector.
    pub fn nplus1_detector(&self) -> &NPlus1Detector {
        &self.nplus1_detector
    }

    /// Allocate a read timestamp for MVCC snapshot reads.
    ///
    /// Used by export/backup to take a consistent snapshot of all data.
    /// The returned timestamp reflects the current high-water mark —
    /// all committed writes before this point are visible.
    pub fn read_ts(&self) -> coordinode_core::txn::timestamp::Timestamp {
        self.oracle.next()
    }

    /// The session setting `query` changes, when it is a session SET command.
    ///
    /// Supports `SET vector_consistency = 'mode'`,
    /// `SET vector_build_wait = '5s'` and `SET query_memory_limit_mb = 512`.
    /// `None` for anything else, including a vector setting's value it cannot
    /// take: the text then goes to the Cypher parser, which refuses it. A
    /// memory limit past the administrative ceiling is refused here, naming
    /// the ceiling. Run on every statement, so a statement that is not a SET
    /// costs a prefix comparison and no allocation.
    pub fn parse_session_set(query: &str) -> Option<Result<SessionSetting, SessionSettingRefused>> {
        let trimmed = query.trim();
        if !trimmed
            .get(..4)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("set "))
        {
            return None;
        }

        let rest = trimmed[4..].trim();
        let (name, after_eq) = rest.split_once('=')?;
        let value = after_eq.trim();

        // Strip quotes (single or double)
        let unquoted = if value.len() >= 2
            && ((value.starts_with('\'') && value.ends_with('\''))
                || (value.starts_with('"') && value.ends_with('"')))
        {
            &value[1..value.len() - 1]
        } else {
            value
        };

        let name = name.trim();
        if name.eq_ignore_ascii_case("vector_consistency") {
            VectorConsistencyMode::from_str_opt(unquoted)
                .map(|mode| Ok(SessionSetting::VectorConsistency(mode)))
        } else if name.eq_ignore_ascii_case("vector_build_wait") {
            coordinode_query::cypher::parse_wait(unquoted)
                .map(|wait| Ok(SessionSetting::VectorBuildWait(wait)))
        } else if name.eq_ignore_ascii_case("query_memory_limit_mb") {
            Some(query_memory_limit_from_mib(unquoted).map(SessionSetting::QueryMemoryLimit))
        } else {
            None
        }
    }

    /// Set the memory limit of each later statement, in bytes, as
    /// `SET query_memory_limit_mb` does. A statement that names its own
    /// limit keeps it.
    ///
    /// # Errors
    ///
    /// [`SessionSettingRefused`] for zero or a limit past
    /// [`coordinode_core::budget::QUERY_MEMORY_CEILING`]; the limit is left
    /// as it was.
    pub fn set_query_memory_limit(&mut self, bytes: u64) -> Result<(), SessionSettingRefused> {
        self.query_memory_limit = checked_query_memory_limit(bytes)?;
        Ok(())
    }

    /// The memory limit of each statement that names none, in bytes.
    pub fn query_memory_limit(&self) -> u64 {
        self.query_memory_limit
    }

    /// Let each later statement that names no timeout run at most as long
    /// as `timeout` says, counted from when it starts: its wait for the
    /// state its read needs, execution and acknowledgement together. A
    /// statement past it ends with [`DatabaseError::Budget`] for its
    /// deadline. Statements already running keep theirs.
    pub fn set_statement_timeout(
        &mut self,
        timeout: coordinode_core::txn::command::StatementTimeout,
    ) {
        self.statement_timeout = timeout;
    }

    /// How long a statement that names no timeout may run.
    pub fn statement_timeout(&self) -> coordinode_core::txn::command::StatementTimeout {
        self.statement_timeout
    }

    /// When a statement starting at `started` must end: its own timeout, or
    /// the database's when it names none, or an earlier `deadline` its
    /// caller set. `None` when neither limits it.
    pub fn statement_deadline(
        &self,
        started: Instant,
        named: Option<coordinode_core::txn::command::StatementTimeout>,
        deadline: Option<Instant>,
    ) -> Option<Instant> {
        let own = named
            .unwrap_or(self.statement_timeout)
            .limit()
            // A limit past what the clock can name limits nothing.
            .and_then(|limit| started.checked_add(limit));
        match (own, deadline) {
            (Some(own), Some(deadline)) => Some(own.min(deadline)),
            (own, deadline) => own.or(deadline),
        }
    }

    /// The budget of a statement run under `options`, for a caller that runs
    /// one statement in several calls (a cursor's pages): its own memory
    /// limit or the database's, the earlier of its deadline and its timeout
    /// counted from now, and its cancel.
    ///
    /// # Errors
    ///
    /// [`DatabaseError`] for a memory limit the database refuses.
    pub fn statement_budget(
        &self,
        options: &StatementOptions,
    ) -> Result<Arc<coordinode_core::budget::QueryBudget>, DatabaseError> {
        self.options_budget(options)
    }

    /// The budget of a statement run under `options`: its own memory limit
    /// or the database's, and the earlier of its deadline and its timeout.
    fn options_budget(
        &self,
        options: &StatementOptions,
    ) -> Result<Arc<coordinode_core::budget::QueryBudget>, DatabaseError> {
        let limit = match options.query_memory_limit {
            Some(bytes) => checked_query_memory_limit(bytes)?,
            None => self.query_memory_limit,
        };
        Ok(statement_budget(
            limit,
            self.statement_deadline(Instant::now(), options.statement_timeout, options.deadline),
            options.cancel.clone(),
        ))
    }

    /// The budget of a statement that names nothing: the database's memory
    /// limit and timeout.
    fn default_budget(&self) -> Arc<coordinode_core::budget::QueryBudget> {
        let budget = statement_budget(
            self.query_memory_limit,
            self.statement_deadline(Instant::now(), None, None),
            None,
        );
        #[cfg(feature = "bench-alloc")]
        self.last_budget.lock().replace(Arc::clone(&budget));
        budget
    }

    /// The budget of the last statement that brought none of its own, once.
    #[cfg(feature = "bench-alloc")]
    pub fn take_last_budget(&self) -> Option<Arc<coordinode_core::budget::QueryBudget>> {
        self.last_budget.lock().take()
    }
}

/// `bytes` as a statement memory limit: positive and at most the
/// administrative ceiling.
///
/// # Errors
///
/// [`SessionSettingRefused`] naming the bound it breaks.
pub fn checked_query_memory_limit(bytes: u64) -> Result<u64, SessionSettingRefused> {
    use coordinode_core::budget::QUERY_MEMORY_CEILING;
    if bytes == 0 {
        return Err(SessionSettingRefused {
            setting: "query_memory_limit",
            reason: "a statement needs a positive memory limit".into(),
        });
    }
    if bytes > QUERY_MEMORY_CEILING {
        return Err(SessionSettingRefused {
            setting: "query_memory_limit",
            reason: format!(
                "{bytes} bytes is past the administrative ceiling of {QUERY_MEMORY_CEILING} bytes"
            ),
        });
    }
    Ok(bytes)
}

/// A `query_memory_limit_mb` value, in MiB, as a memory limit in bytes.
fn query_memory_limit_from_mib(text: &str) -> Result<u64, SessionSettingRefused> {
    let mib: u64 = text.trim().parse().map_err(|_| SessionSettingRefused {
        setting: "query_memory_limit_mb",
        reason: format!("'{text}' is not a whole number of MiB"),
    })?;
    let bytes = mib
        .checked_mul(1 << 20)
        .ok_or_else(|| SessionSettingRefused {
            setting: "query_memory_limit_mb",
            reason: format!("{mib} MiB does not fit in bytes"),
        })?;
    checked_query_memory_limit(bytes)
}

#[cfg(feature = "tenancy")]
mod access;
mod after_commit;
mod blob;
mod catalog;
mod changes;
mod client_ops;
mod consumers;
mod error;
mod fields;
#[cfg(test)]
#[allow(clippy::expect_used)]
mod find_or_create_tests;
pub(crate) mod id_lease;
mod index_builds;
mod index_maintenance;
mod interactive;
mod namespaces;
mod node_cut;
mod package;
mod projection;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod readiness_wait_tests;
mod schema_calls;
#[cfg(test)]
#[allow(clippy::expect_used)]
mod schema_use_tests;
mod state_cut;
mod statement_calls;
mod view_holding;
#[cfg(feature = "tenancy")]
pub use access::{CatalogScope, DeploymentAdmin, GrantView, RoleView};
pub use after_commit::{AfterCommitDispatchReport, TriggerDispatchConfig};
#[cfg(any(test, feature = "test-hooks"))]
pub use blob::{AFTER_UPLOAD_ADMISSION, UploadAdmittedHook};
pub use blob::{BlobId, GroupMembers, UploadOptions, UploadedBlob};
pub use catalog::{CatalogOptions, ConstraintDeclaration, LabelConstraint};
pub use changes::{ChangeFollower, ChangeInterest, ChangePage};
#[cfg(feature = "replication")]
pub(crate) use consumers::GroupConsumers;
pub use coordinode_core::access::{AccessRefusal, MissingRight, NamespaceRole, PrincipalId};
pub use coordinode_core::txn::command::{
    ActingContext, ExpectedVersion, Principal, TimeoutOutcome, TransactionId,
};
pub use coordinode_core::txn::proposal::{AccessChange, GranteeName};
pub use coordinode_storage::blob::gc::{
    CleanedUpReport, CompactionReport, GcPass, GcPolicy, GcStatus, Reconciliation,
};
pub use error::{DatabaseError, PeerFailure, ReadFenceFailure, StorageFailure};
pub use fields::FieldDictionary;
#[cfg(any(test, feature = "test-hooks"))]
pub use index_builds::REFUSE_CATALOG_MOVES;
pub use interactive::{
    CommitOptions, RollbackOptions, TransactionEnd, TransactionOptions, draw_transaction_id,
};
pub use namespaces::NamespaceInfo;
pub use node_cut::{NodeCut, NodeCutBatch, NodeCutPage};

/// What a typed call needs of the principal it acts for
/// ([`Database::admit_call`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallPurpose {
    /// Reading the namespace's data or catalog: any right on it.
    Read,
    /// Writing the namespace's data: writer or admin on it, or the
    /// deployment admin.
    Write,
    /// Changing the namespace's schema, indexes or their maintenance: admin
    /// on it, or the deployment admin.
    ChangeSchema,
}
pub use package::{
    Disposition, EdgeTypeDeclaration, Intent, LabelDeclaration, MAX_SCHEMA_PACKAGE_DECLARATIONS,
    PackageConstraint, PublishOptions, PublishedObject, Readiness, SchemaPackage,
    SchemaPublication, SchemaReadiness,
};
pub use projection::{ProjectionProgress, ProjectionTransaction};
pub use schema_calls::{LentFor, SchemaCalls};
pub use state_cut::{CutBatch, CutHistory, CutPage, CutResume, CutRows, CutScope, StateCut};
pub use statement_calls::StatementCalls;
pub use view_holding::Answered;
use view_holding::{InView, ViewHolding};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
