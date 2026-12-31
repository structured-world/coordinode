//! `CALL db.indexCheck` with a wait longer than its statement has: it ends
//! with the statement, whether the check runs here or only its record tells
//! of it, and the check itself goes on.

use std::time::{Duration, Instant};

use coordinode_core::budget::{BudgetStop, CancelFlag, DEFAULT_QUERY_MEMORY_LIMIT, QueryBudget};
use coordinode_modality::{IndexCheck, IndexIntegrityRecord, IndexStore as _, LocalIndexStore};

use super::*;
use crate::index::lifecycle::ON_OPERATION_WAIT;
use crate::index::lifecycle::test_env::{TestEnv, commit};
use crate::index::{CheckOutcome, GenerationId, IndexBuildService, IndexId};

/// The waitMs of the calls.
const WAIT: Duration = Duration::from_secs(10);

/// The time a statement out of time had.
const STATEMENT: Duration = Duration::from_millis(200);

/// Far more than a call needs to end with its statement, and well inside
/// [`WAIT`].
const AT_ONCE: Duration = Duration::from_secs(5);

/// How long the test waits for what must come.
const PATIENCE: Duration = Duration::from_secs(30);

fn nanos() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let epoch = *EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_nanos()).expect("fits")
}

fn budget() -> QueryBudget {
    QueryBudget::new(DEFAULT_QUERY_MEMORY_LIMIT)
}

/// A budget whose time ends [`STATEMENT`] from now.
fn short() -> QueryBudget {
    let time = u64::try_from(STATEMENT.as_nanos()).expect("fits");
    budget().with_deadline(nanos() + time, nanos)
}

/// A member with a ready index on `User.name`.
struct Member {
    env: Arc<TestEnv>,
    builds: IndexBuildService,
    interner: FieldInterner,
    index: IndexId,
    generation: GenerationId,
    _dir: tempfile::TempDir,
}

impl Member {
    fn new() -> Self {
        let (dir, engine, mut interner) = setup_test_graph();
        let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
        let (env, builds) = btree_member(engine, &interner);
        execute_op(
            &LogicalOp::CreateIndex {
                name: "user_name".to_string(),
                label: "User".to_string(),
                property: "name".to_string(),
                unique: false,
                sparse: false,
                filter: None,
                maintenance: None,
                on_duplicate_rename: None,
            },
            &mut make_ctx_with_btree(&env, &mut interner, &allocator, &builds),
        )
        .expect("create the index");
        let def = env.registry.get("user_name").expect("registered");
        Self {
            index: def.id,
            generation: def.generation,
            env,
            builds,
            interner,
            _dir: dir,
        }
    }

    /// Call `db.indexCheck` for the check with [`WAIT`] in a statement of
    /// `budget`: what stopped it, and how long it took.
    fn inspect(&mut self, budget: QueryBudget) -> (Option<BudgetStop>, Duration) {
        let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
        let mut ctx = make_ctx_with_btree(&self.env, &mut self.interner, &allocator, &self.builds);
        ctx.budget = Arc::new(budget);
        let catalog = crate::procedure::ProcedureRegistry::with_builtins();
        let inspection = catalog.get("db.indexCheck").expect("built in");
        let millis = i64::try_from(WAIT.as_millis()).expect("fits");
        let operation = operation_value(self.generation);
        let began = Instant::now();
        let answer = inspection.call(&mut ctx, vec![Value::Int(operation), Value::Int(millis)]);
        let took = began.elapsed();
        let stop = match answer {
            Ok(_) => None,
            Err(ExecutionError::Budget(stop)) => Some(stop),
            Err(other) => panic!("neither answered nor stopped: {other}"),
        };
        (stop, took)
    }

    /// The check has an outcome of its own: nobody who gave up cancelled it.
    fn assert_verified(&self) {
        let outcome = self
            .builds
            .wait_check(self.generation, Some(PATIENCE))
            .expect("inspect");
        assert!(
            matches!(outcome, Some(CheckOutcome::Verified { .. })),
            "{outcome:?}"
        );
    }
}

/// A check an executor of this process has, held before its pass by a build
/// in the only seat. Bug prevented: the call sat out its waitMs.
#[test]
fn a_call_for_a_running_check_ends_with_its_statement() {
    let mut member = Member::new();
    let (release, held) = std::sync::mpsc::channel::<()>();
    let seated = GenerationId::from_raw(10_000);
    let (sits, sat) = std::sync::mpsc::channel();
    member
        .builds
        .run_local(
            seated,
            Box::new(move |_| {
                sits.send(()).expect("told");
                held.recv().expect("released");
                Ok(0)
            }),
        )
        .expect("take the seat");
    sat.recv_timeout(PATIENCE).expect("the seat is taken");
    let operation = member.builds.request_check(member.index).expect("check");
    assert_eq!(operation, member.generation);

    let (stop, took) = member.inspect(short());
    assert_eq!(stop, Some(BudgetStop::Deadline));
    assert!(took < AT_ONCE, "late by {took:?}");

    let (parked, waits) = std::sync::mpsc::channel();
    *ON_OPERATION_WAIT.lock() = Some(Box::new(move || parked.send(()).unwrap_or_default()));
    let cancel = CancelFlag::new();
    let cancelling = std::thread::spawn({
        let cancel = cancel.clone();
        move || {
            waits.recv_timeout(PATIENCE).expect("the call waits");
            cancel.cancel();
        }
    });
    let (stop, took) = member.inspect(budget().with_cancel(cancel));
    cancelling.join().expect("cancelled");
    assert_eq!(stop, Some(BudgetStop::Cancelled));
    assert!(took < AT_ONCE, "deaf for {took:?}");

    release.send(()).expect("release the seat");
    member.assert_verified();
}

/// A check no executor of this process has: its record alone would tell of
/// an outcome.
#[test]
fn a_call_for_a_check_run_elsewhere_ends_with_its_statement() {
    let mut member = Member::new();
    let mut record = IndexIntegrityRecord::new(member.index, member.generation);
    record.check = Some(IndexCheck::accepted(record.evidence_revision));
    let mut txn = member.env.begin();
    let version = LocalIndexStore::new(&member.env.engine)
        .load_integrity(member.generation)
        .expect("read")
        .map(|(_, version)| version);
    LocalIndexStore::new(&member.env.engine)
        .put_integrity_txn(&mut txn, &record, version)
        .expect("accept the check");
    commit(&mut txn).expect("accepted");
    drop(txn);

    let (stop, took) = member.inspect(short());
    assert_eq!(stop, Some(BudgetStop::Deadline));
    assert!(took < AT_ONCE, "late by {took:?}");

    let cancel = CancelFlag::new();
    cancel.cancel();
    let (stop, took) = member.inspect(budget().with_cancel(cancel));
    assert_eq!(stop, Some(BudgetStop::Cancelled));
    assert!(took < AT_ONCE, "deaf for {took:?}");

    let resumed = member.builds.resume_checks().expect("run it here");
    assert_eq!(resumed, vec![member.generation]);
    member.assert_verified();
}
