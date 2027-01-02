//! What evaluating expressions and aggregates really allocates, against what
//! the query is charged at that very moment. Every allocation and free of a
//! statement is recorded with the charge read beside it, so memory taken
//! first and charged after shows even when the charge catches up, and so does
//! memory freed before any charge would have counted it.
//!
//! Large operands are parameters. They stand in the plan before the recording
//! starts, as a bound statement's do, so every byte recorded is one the
//! execution took: a statement that reads an operand in place records none of
//! it. Rows come from a short `range` and carry a number, so no row and no
//! operator before the one under test holds a payload.
//!
//! Each test runs alone in its process, as nextest runs it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::sync::Arc;

#[path = "support/live_operations.rs"]
mod live_operations;

use coordinode_core::budget::{BudgetStop, QueryBudget, TransferRefused};
use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{NodeId, NodeIdAllocator, ValidSpan, VersionBounds};
use coordinode_core::graph::types::Value;
use coordinode_core::index::encoding::encode_tuple;
use coordinode_core::operations::{OperationsView, TransactionsView};
use coordinode_core::txn::command::TransactionId;
use coordinode_core::txn::proposal::{
    ProposalError, ProposalIdGenerator, ProposalOutcome, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::{Journal, WriteAck, WriteConcern};
use coordinode_query::advisor::nplus1::NPlus1Detector;
use coordinode_query::advisor::{AdvisorContext, DismissedSet, QueryRegistry};
use coordinode_query::cypher::parse;
use coordinode_query::executor::{
    AdaptiveConfig, ExecutionContext, ExecutionError, Row, WriteStats, execute, execute_no_commit,
};
use coordinode_query::index::{
    GenerationId, IndexDefinition, IndexDescriptor, IndexId, IndexRegistry, Mismatch,
};
use coordinode_query::plan::expr::{Expr, ExprChild};
use coordinode_query::planner::{LogicalPlan, build_logical_plan, optimize_index_selection};
use coordinode_query::procedure::{
    FieldSignature, Procedure, ProcedureMode, ProcedureRegistry, ProcedureSignature, ValueType,
    rows_bytes,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::local_pipeline::LocalProposalPipeline;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;
use coordinode_test_fixtures::alloc_peak::{Held, held_against};

use live_operations::Live;

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// Names, plan bookkeeping and rows of a few columns, the same for any
/// payload.
const HANDLES: u64 = 16 << 10;
/// Elements of a large list and the bytes of each: a mebibyte of text.
/// Long and few: what the list and its rows take beside the text stays small
/// against it.
const ELEMENTS: usize = 256;
const ELEMENT: usize = 4096;
/// The text of a large list.
const PAYLOAD: u64 = (ELEMENTS * ELEMENT) as u64;
/// Room for one large list with its slots, and not for two.
const ONE_NOT_TWO: u64 = PAYLOAD + PAYLOAD / 2;
/// Room for any statement here.
const AMPLE: u64 = 1 << 30;

type Params = HashMap<String, Value>;

fn params<const N: usize>(named: [(&str, Value); N]) -> Params {
    named
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect()
}

/// `n` distinct strings of [`ELEMENT`] bytes.
fn texts(n: usize) -> Vec<Value> {
    (0..n)
        .map(|i| Value::String(format!("{i:0width$}", width = ELEMENT)))
        .collect()
}

/// `$pad`, which makes a value of [`ELEMENT`] bytes out of a row's number.
fn pad() -> Params {
    params([("pad", Value::String("p".repeat(ELEMENT)))])
}

/// `toString(i) + $pad`.
fn padded(i: usize) -> Value {
    Value::String(format!("{i}{}", "p".repeat(ELEMENT)))
}

/// `test.texts(count, bytes)`: `count` rows of a text of `bytes` bytes and the
/// row's number, paid for by the procedure.
struct Texts(ProcedureSignature);

impl Texts {
    fn new() -> Self {
        Self(
            ProcedureSignature::new("test.texts", ProcedureMode::Read, "Numbered texts.")
                .input(FieldSignature::new("count", ValueType::Integer))
                .input(FieldSignature::new("bytes", ValueType::Integer))
                .output("text", ValueType::String)
                .output("nr", ValueType::Integer),
        )
    }
}

impl Procedure for Texts {
    fn signature(&self) -> &ProcedureSignature {
        &self.0
    }

    fn call(
        &self,
        ctx: &mut ExecutionContext<'_>,
        args: Vec<Value>,
    ) -> Result<Vec<Vec<Value>>, ExecutionError> {
        let [Value::Int(count), Value::Int(bytes)] = args[..] else {
            panic!("two integers, got {args:?}");
        };
        // Freed while the texts are not there yet to be held unpaid.
        drop(args);
        let (count, bytes) = (count as usize, bytes as usize);
        ctx.hold(rows_bytes(count, 2, bytes as u64).expect("a size"))?;
        let mut rows = Vec::with_capacity(count);
        for nr in 0..count {
            rows.push(vec![
                Value::String("t".repeat(bytes)),
                Value::Int(nr as i64),
            ]);
        }
        Ok(rows)
    }
}

/// `test.unpaid()`: a row the procedure paid nothing for.
struct Unpaid(ProcedureSignature);

impl Unpaid {
    fn new() -> Self {
        Self(
            ProcedureSignature::new("test.unpaid", ProcedureMode::Read, "A row not paid for.")
                .output("text", ValueType::String),
        )
    }
}

impl Procedure for Unpaid {
    fn signature(&self) -> &ProcedureSignature {
        &self.0
    }

    fn call(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _args: Vec<Value>,
    ) -> Result<Vec<Vec<Value>>, ExecutionError> {
        Ok(vec![vec![Value::String("unpaid".into())]])
    }
}

/// The query shapes an advisor recorded: a hundred run twice, and one of a
/// [`PAYLOAD`] run once, which no answer of a hundred includes.
fn recorded_shapes() -> AdvisorContext {
    let registry = QueryRegistry::new();
    registry.record(0, &"q".repeat(PAYLOAD as usize), 10);
    for fingerprint in 1..=100 {
        for _ in 0..2 {
            registry.record(fingerprint, "RETURN 1", 1_000);
        }
    }
    AdvisorContext {
        registry: Arc::new(registry),
        nplus1: Arc::new(NPlus1Detector::new()),
        dismissed: Arc::new(DismissedSet::new()),
    }
}

/// What a statement did: its outcome judged by the caller while its rows
/// still lived, and what it held against its charge.
struct Ran<T> {
    outcome: Result<T, ExecutionError>,
    held: Held,
    peak_charged: u64,
    /// Charged when it was over, its rows gone and its context still there.
    left_charged: u64,
    work_done: u64,
    nodes_created: u64,
}

/// The context of one statement on `engine`, in a transaction of its own
/// begun at a time of `oracle`, charged to `budget`.
fn context<'a>(
    engine: &'a StorageEngine,
    oracle: &'a TimestampOracle,
    interner: &'a mut FieldInterner,
    allocator: &'a NodeIdAllocator,
    procedures: &'a ProcedureRegistry,
    advisor: AdvisorContext,
    budget: &Arc<QueryBudget>,
) -> ExecutionContext<'a> {
    let read_ts = oracle.next();
    ExecutionContext {
        engine,
        interner,
        field_registrar: None,
        name_registrar: None,
        id_allocator: allocator,
        shard_id: 1,
        scan_paging: None,
        scan_row_cap: None,
        bound_scans: Vec::new(),
        operations: None,
        transactions: None,
        adaptive: AdaptiveConfig::default(),
        dedup_varlen_targets: None,
        snapshot_ts: None,
        valid_now: coordinode_query::executor::runner::wall_clock_us(),
        temporal_instants: Vec::new(),
        snapshot_pin: None,
        history_at: None,
        warnings: Vec::new(),
        write_stats: WriteStats::default(),
        key_claims: Default::default(),
        text_index: None,
        text_index_registry: None,
        vector_indexes: None,
        btree_index_registry: None,
        index_builds: None,
        namespace_catalog: None,
        extensions: None,
        vector_loader: None,
        mvcc_oracle: Some(oracle),
        mvcc_read_ts: read_ts,
        txn: Transaction::begin(engine, Some(oracle), read_ts),
        procedures: Some(procedures),
        advisor: Some(advisor),
        budget: Arc::clone(budget),
        unaccounted_operator: None,
        step: coordinode_query::executor::runner::StatementStep::Whole,
        vector_consistency: coordinode_core::graph::types::VectorConsistencyMode::default(),
        vector_overfetch_factor: 1.2,
        vector_mvcc_stats: None,
        vector_index_health: None,
        proposal_pipeline: None,
        actor: None,
        proposal_id_gen: None,
        read_concern: coordinode_core::txn::read_concern::ReadConcernLevel::Local,
        write_concern: coordinode_core::txn::write_concern::WriteConcern::majority(),
        mvcc_snapshot: None,
        cascade_depth: 0,
        cascade_depth_limit: 10,
        cascade_fire_counts: HashMap::new(),
        cascade_fanout_limit: 100,
        cascade_chain: Vec::new(),
        after_commit_generation: 0,
        correlated_row: None,
        foreach_scope: None,
        feedback_cache: None,
        schema_label_cache: HashMap::new(),
        label_schema_cache: Default::default(),
        member_cache: Default::default(),
        text_searches: Default::default(),
        asked_revisions: None,
        final_projection: 0,
        index_scopes: Default::default(),
        labels: Default::default(),
        index_deferred: Default::default(),
        node_columns: None,
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        read_timeout: std::time::Duration::from_millis(2000),
        params: HashMap::new(),
    }
}

fn plan_of(query: &str, params: &Params) -> LogicalPlan {
    let mut plan = build_logical_plan(&parse(query).expect("parse")).expect("plan");
    // The values bound are the plan's, not the run's that is measured.
    plan.root.for_each_expr_mut(&mut |expr| bind(expr, params));
    plan
}

/// Put the values of `params` where `expr` names them.
fn bind(expr: &mut Expr, params: &Params) {
    if let Expr::Parameter(name) = expr {
        if let Some(value) = params.get(name.as_str()) {
            *expr = Expr::Literal(value.clone());
        }
        return;
    }
    expr.for_each_child_mut(&mut |child| match child {
        ExprChild::Expr(below) => bind(below, params),
        ExprChild::Plan(plan) => plan.root.for_each_expr_mut(&mut |expr| bind(expr, params)),
    });
}

/// Run `query` with `params` bound within `limit`, and `look` at its rows
/// before they are dropped, so everything it allocated counts.
fn run<T>(query: &str, params: &Params, limit: u64, look: impl FnOnce(&[Row]) -> T) -> Ran<T> {
    run_over("", query, params, QueryBudget::new(limit), look)
}

/// [`run`] on `budget`, over the graph the statement `graph` creates, which
/// has all the room it takes and commits before anything is recorded.
fn run_over<T>(
    graph: &str,
    query: &str,
    params: &Params,
    budget: QueryBudget,
    look: impl FnOnce(&[Row]) -> T,
) -> Ran<T> {
    run_plan(graph, (query, plan_of(query, params)), params, budget, look)
}

/// [`run_over`] of a `plan` made of `query` already, its values bound.
fn run_plan<T>(
    graph: &str,
    planned: (&str, LogicalPlan),
    params: &Params,
    budget: QueryBudget,
    look: impl FnOnce(&[Row]) -> T,
) -> Ran<T> {
    run_beside(Beside::default(), graph, planned, params, budget, look)
}

/// What the node a statement runs on holds beside the graph.
#[derive(Default)]
struct Beside<'a> {
    /// Its live operations.
    live: Option<&'a Live>,
    /// Puts more in its store before anything is recorded.
    fill: Option<&'a dyn Fn(&StorageEngine)>,
}

impl<'a> Beside<'a> {
    fn of(live: &'a Live) -> Self {
        Self {
            live: Some(live),
            fill: None,
        }
    }
}

/// Make the labels and relationship types `query` names known. The first use
/// of one is written to the catalog at once, into buffers of the store, which
/// no statement is charged for.
fn register_names_of(query: &str, engine: &StorageEngine) {
    let catalog = coordinode_modality::LocalSchemaStore::new(engine);
    for (at, _) in query.match_indices(':') {
        let after = &query[at + 1..];
        let end = after.find(|c: char| !c.is_ascii_alphanumeric());
        let name = &after[..end.unwrap_or(after.len())];
        if !name.starts_with(|c: char| c.is_ascii_uppercase()) {
            continue;
        }
        // `[:TYPE` or `[r:TYPE`; a label stands in parentheses.
        let variable = |c: char| c.is_ascii_alphanumeric() || c == '_';
        if query[..at].trim_end_matches(variable).ends_with('[') {
            catalog.register_edge_type(name).unwrap();
        } else {
            catalog.bind_label(name).unwrap();
        }
    }
}

/// [`run_plan`] on a node that holds `beside`. The graph is committed first;
/// what the measured statement writes stays staged, since a commit fills the
/// store's own buffers, which no statement is charged for.
fn run_beside<T>(
    beside: Beside<'_>,
    graph: &str,
    (query, plan): (&str, LogicalPlan),
    params: &Params,
    budget: QueryBudget,
    look: impl FnOnce(&[Row]) -> T,
) -> Ran<T> {
    let mut procedures = ProcedureRegistry::with_builtins();
    procedures.register(Arc::new(Texts::new())).unwrap();
    procedures.register(Arc::new(Unpaid::new())).unwrap();
    let advisor = recorded_shapes();
    let fixture = coordinode_test_fixtures::engine_for_logic();
    let engine: &StorageEngine = &fixture.engine;
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    if !graph.is_empty() {
        let budget = Arc::new(QueryBudget::new(AMPLE));
        let mut ctx = context(
            engine,
            &oracle,
            &mut interner,
            &allocator,
            &procedures,
            recorded_shapes(),
            &budget,
        );
        execute(&plan_of(graph, params), &mut ctx).expect(graph);
    }
    register_names_of(query, engine);
    if let Some(fill) = beside.fill {
        fill(engine);
    }
    let budget = Arc::new(budget);
    let mut ctx = context(
        engine,
        &oracle,
        &mut interner,
        &allocator,
        &procedures,
        advisor,
        &budget,
    );
    ctx.operations = beside.live.map(|live| live as &dyn OperationsView);
    ctx.transactions = beside.live.map(|live| live as &dyn TransactionsView);
    measured((query, &plan), &mut ctx, look)
}

/// Run `plan`, made of `query`, in `ctx` on the budget it holds, and `look` at
/// its rows before they are dropped, so everything it allocated counts.
fn measured<T>(
    (query, plan): (&str, &LogicalPlan),
    ctx: &mut ExecutionContext<'_>,
    look: impl FnOnce(&[Row]) -> T,
) -> Ran<T> {
    let budget = Arc::clone(&ctx.budget);
    let read = Arc::clone(&budget);
    let (outcome, held) = held_against(Arc::new(move || read.memory_used()), || {
        execute_no_commit(plan, ctx).map(|rows| look(&rows))
    });
    assert!(held.transient > 0, "the allocator records nothing");
    eprintln!(
        "{query}, limit {}: held {}, charged {}, furthest over (event, held, charged) {:?}",
        budget.memory_limit(),
        held.transient,
        budget.memory_peak(),
        held.over
    );
    Ran {
        outcome,
        held,
        peak_charged: budget.memory_peak(),
        left_charged: budget.memory_used(),
        work_done: budget.work_done(),
        nodes_created: ctx.write_stats.nodes_created,
    }
}

/// At no allocation did the statement hold more than it was charged.
fn assert_charged_first<T>(query: &str, ran: &Ran<T>) {
    if let Some((event, held, charged)) = ran.held.over {
        assert!(
            held as u64 <= charged + HANDLES,
            "{query}: {held} bytes held of {charged} charged at event {event}"
        );
    }
}

/// `query` answers one row with `expected` in column `out` within `limit`,
/// charged before it is held. What it held at its peak.
fn answers_within(limit: u64, query: &str, params: &Params, expected: &Value) -> u64 {
    let ran = run(query, params, limit, |rows| {
        rows.len() == 1 && rows[0].get("out") == Some(expected)
    });
    assert!(
        ran.outcome.as_ref().expect(query),
        "{query}: a wrong answer"
    );
    assert_charged_first(query, &ran);
    ran.held.transient as u64
}

fn answers(query: &str, params: &Params, expected: &Value) -> u64 {
    answers_within(AMPLE, query, params, expected)
}

/// `query` is refused for memory within `limit`, having held no more than
/// the limit and nothing it was not charged for: a refusal that comes one
/// step after unpaid memory is no better than none.
fn refused(query: &str, params: &Params, limit: u64) {
    let ran = run(query, params, limit, <[Row]>::len);
    let held = ran.held.transient as u64;
    assert!(
        matches!(
            ran.outcome,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "{query}: expected a memory refusal, got {:?}",
        ran.outcome
    );
    assert!(
        held <= limit + HANDLES,
        "{query}: {held} bytes were held of a limit of {limit}"
    );
    assert!(ran.peak_charged <= limit);
    assert_charged_first(query, &ran);
}

/// `query` answers `expected` given the room, is refused within `limit` on
/// the very same input, and pays before it holds either way. The answer is
/// judged first and by itself: a refusal then says nothing but that the room
/// is short.
fn refused_only_for_room(query: &str, params: &Params, limit: u64, expected: &Value) {
    let ample = run(query, params, AMPLE, |rows| {
        rows.len() == 1 && rows[0].get("out") == Some(expected)
    });
    assert!(
        ample.outcome.as_ref().expect(query),
        "{query}: a wrong answer"
    );
    refused(query, params, limit);
    assert_charged_first(query, &ample);
}

/// The size of a list is read where the list is, however long it is. Bug
/// prevented: the whole list was copied to be measured, and the copy freed
/// before any charge.
#[test]
fn the_size_of_a_list_copies_none_of_it() {
    for n in [ELEMENTS / 4, ELEMENTS] {
        let keys = params([("keys", Value::Array(texts(n)))]);
        let held = answers("RETURN size($keys) AS out", &keys, &Value::Int(n as i64));
        assert!(held < HANDLES, "{held} bytes held to measure {n} elements");
    }
}

/// `$doc`: a large list one level down, beside an empty one, a text, and an
/// entry that holds nothing.
fn document_of_lists() -> Params {
    let large = (0..ELEMENTS)
        .map(|i| format!("{i:0width$}", width = ELEMENT).into())
        .collect();
    let entries = vec![
        (
            "inner".into(),
            rmpv::Value::Map(vec![("tags".into(), rmpv::Value::Array(large))]),
        ),
        ("empty".into(), rmpv::Value::Array(Vec::new())),
        ("text".into(), "\u{e5}b".into()),
        ("nil".into(), rmpv::Value::Nil),
    ];
    params([("doc", Value::Document(rmpv::Value::Map(entries)))])
}

/// `size` of what stands inside a document is that of the list or the text it
/// is, and NULL for anything else. Bug prevented: a list inside a document
/// had no size at all.
#[test]
fn a_list_inside_a_document_has_a_size() {
    let doc = document_of_lists();
    for (measured, expected) in [
        ("d.inner.tags", Value::Int(ELEMENTS as i64)),
        ("d.empty", Value::Int(0)),
        ("d.text", Value::Int(2)),
        ("d.nil", Value::Null),
        ("d.missing", Value::Null),
        ("d.inner.missing", Value::Null),
        ("d.inner", Value::Null),
    ] {
        for query in [
            format!("WITH $doc AS d RETURN size({measured}) AS out"),
            format!("WITH $doc AS d WITH {measured} AS part RETURN size(part) AS out"),
        ] {
            answers(&query, &doc, &expected);
        }
    }
}

/// The size of a list inside a document that is held already is read where
/// the list is: with room for the document and not for its list once more,
/// and under a computed value with room for neither. Bug prevented: the list
/// was copied out to be measured.
#[test]
fn the_size_of_a_list_inside_a_document_copies_none_of_it() {
    let doc = document_of_lists();
    let expected = Value::Int(ELEMENTS as i64);
    let held_by_the_row = "WITH $doc AS d RETURN size(d.inner.tags) AS out";
    answers_within(ONE_NOT_TWO, held_by_the_row, &doc, &expected);

    let computed = "RETURN size(coalesce($doc, 0)) AS out";
    let plan = plan_reading_a_computed_value(computed, &doc, &["inner", "tags"]);
    let ran = run_plan(
        "",
        (computed, plan),
        &doc,
        QueryBudget::new(HANDLES),
        |rows| rows.len() == 1 && rows[0].get("out") == Some(&expected),
    );
    assert!(ran.outcome.as_ref().expect(computed), "a wrong answer");
    let held = ran.held.transient as u64;
    assert!(held < HANDLES, "{held} bytes held to measure the list");
}

/// An element and a part of a list inside a document are taken where the list
/// is, from either end; there is NULL past its ends, and a part of it is a
/// list of the same kind, empty where nothing is selected. Beside the document
/// there is room for what is selected and not for the list. Bug prevented:
/// both were NULL, whatever the list held.
#[test]
fn a_part_of_a_list_inside_a_document_is_copied_alone() {
    let doc = document_of_lists();
    let element = |i: usize| format!("{i:0width$}", width = ELEMENT);
    let list = |selected: std::ops::Range<usize>| {
        let items = selected.map(|i| element(i).into()).collect();
        Value::Document(rmpv::Value::Array(items))
    };
    let last = ELEMENTS - 1;
    for (taken, expected) in [
        ("d.inner.tags[0]".to_owned(), Value::String(element(0))),
        ("d.inner.tags[-1]".to_owned(), Value::String(element(last))),
        (
            format!("d.inner.tags[-{ELEMENTS}]"),
            Value::String(element(0)),
        ),
        (format!("d.inner.tags[{ELEMENTS}]"), Value::Null),
        (format!("d.inner.tags[-{}]", ELEMENTS + 1), Value::Null),
        ("d.inner.tags['0']".to_owned(), Value::Null),
        ("d.inner['tags'][1]".to_owned(), Value::String(element(1))),
        ("d.empty[0]".to_owned(), Value::Null),
        ("d.text[0]".to_owned(), Value::Null),
        ("d.missing[0]".to_owned(), Value::Null),
        ("d.inner.tags[0..2]".to_owned(), list(0..2)),
        ("d.inner.tags[-2..]".to_owned(), list(last - 1..ELEMENTS)),
        ("d.inner.tags[5..2]".to_owned(), list(0..0)),
        (format!("d.inner.tags[{ELEMENTS}..]"), list(0..0)),
        ("d.empty[0..1]".to_owned(), list(0..0)),
        ("d.text[0..1]".to_owned(), Value::Null),
        ("d.missing[0..1]".to_owned(), Value::Null),
    ] {
        let query = format!("WITH $doc AS d RETURN {taken} AS out");
        answers_within(ONE_NOT_TWO, &query, &doc, &expected);
    }

    let computed = "RETURN coalesce($doc, 0)[1] AS out";
    let plan = plan_reading_a_computed_value(computed, &doc, &["inner", "tags"]);
    let ran = run_plan(
        "",
        (computed, plan),
        &doc,
        QueryBudget::new(HANDLES),
        |rows| rows.len() == 1 && rows[0].get("out") == Some(&Value::String(element(1))),
    );
    assert!(ran.outcome.as_ref().expect(computed), "a wrong answer");
    assert_charged_first(computed, &ran);
    let held = ran.held.transient as u64;
    assert!(held < HANDLES, "{held} bytes held to copy one element");
}

/// Everything that takes a list takes one inside a document, and a part of
/// one, with the answer a plain list gives: read where it stands, as a column
/// of its own and as an element of another list, an empty one and none at all
/// too. Bug prevented: such a list was no list, and the answer was NULL, one
/// element, or an error.
#[test]
fn a_list_inside_a_document_is_taken_as_a_list() {
    let entries = vec![
        (
            "tags".into(),
            rmpv::Value::Array(vec!["1".into(), "2".into(), "3".into()]),
        ),
        ("empty".into(), rmpv::Value::Array(Vec::new())),
        ("nil".into(), rmpv::Value::Nil),
    ];
    let doc = params([("doc", Value::Document(rmpv::Value::Map(entries)))]);
    let text = |text: &str| Value::String(text.to_owned());
    let texts = |texts: &[&str]| Value::Array(texts.iter().map(|item| text(item)).collect());
    let ints = |ints: &[i64]| Value::Array(ints.iter().copied().map(Value::Int).collect());
    let (yes, no, null) = (Value::Bool(true), Value::Bool(false), Value::Null);
    // What is asked of a list, and the answers for ['1', '2'], [] and NULL.
    let asked = [
        ("head(LIST)", [text("1"), null.clone(), null.clone()]),
        ("last(LIST)", [text("2"), null.clone(), null.clone()]),
        ("tail(LIST)[0]", [text("2"), null.clone(), null.clone()]),
        (
            "size(tail(LIST))",
            [Value::Int(1), Value::Int(0), null.clone()],
        ),
        ("isEmpty(LIST)", [no.clone(), yes.clone(), null.clone()]),
        ("reverse(LIST)[0]", [text("2"), null.clone(), null.clone()]),
        ("'2' IN LIST", [yes.clone(), no.clone(), null.clone()]),
        ("'3' IN LIST", [no.clone(), no.clone(), null.clone()]),
        (
            "[x IN LIST WHERE x <> '1' | x + 'y']",
            [texts(&["2y"]), texts(&[]), null.clone()],
        ),
        (
            "reduce(s = '', x IN LIST | s + x)",
            [text("12"), text(""), null.clone()],
        ),
        (
            "all(x IN LIST WHERE x = '1')",
            [no.clone(), yes.clone(), null.clone()],
        ),
        (
            "any(x IN LIST WHERE x = '1')",
            [yes.clone(), no.clone(), null.clone()],
        ),
        (
            "none(x IN LIST WHERE x = '1')",
            [no.clone(), yes.clone(), null.clone()],
        ),
        (
            "single(x IN LIST WHERE x = '1')",
            [yes.clone(), no.clone(), null.clone()],
        ),
        (
            "LIST + ['z']",
            [
                texts(&["1", "2", "z"]),
                texts(&["z"]),
                Value::Array(vec![null.clone(), text("z")]),
            ],
        ),
        (
            "toIntegerList(LIST)",
            [ints(&[1, 2]), ints(&[]), null.clone()],
        ),
        (
            "toStringList(LIST)",
            [texts(&["1", "2"]), texts(&[]), null.clone()],
        ),
        (
            "valueType(LIST)",
            [
                text("LIST<ANY> NOT NULL"),
                text("LIST<ANY> NOT NULL"),
                text("NULL"),
            ],
        ),
    ];
    let lists = [
        ("d.tags[0..2]", "['1', '2']"),
        ("d.empty", "[]"),
        ("d.nil", "null"),
    ];
    for (ask, answered) in &asked {
        for ((inside, plain), expected) in lists.iter().zip(answered) {
            let of = |list: &str| ask.replace("LIST", list);
            for query in [
                format!("WITH {plain} AS l RETURN {} AS out", of("l")),
                format!("WITH $doc AS d RETURN {} AS out", of(inside)),
                format!(
                    "WITH $doc AS d WITH {inside} AS l RETURN {} AS out",
                    of("l")
                ),
                format!(
                    "WITH $doc AS d UNWIND [{inside}] AS l RETURN {} AS out",
                    of("l")
                ),
            ] {
                answers(&query, &doc, expected);
            }
        }
    }
    for (inside, typed) in [("d.tags", true), ("d.empty", true), ("d", false)] {
        let query = format!("WITH $doc AS d RETURN {inside} IS :: LIST AS out");
        answers(&query, &doc, &Value::Bool(typed));
    }
    for (inside, unwound, created) in [
        ("d.tags[0..2]", texts(&["1", "2"]), 2),
        ("d.empty", texts(&[]), 0),
        ("d.nil", texts(&[]), 0),
    ] {
        for (read, list) in [
            (String::new(), inside),
            (format!("WITH {inside} AS l"), "l"),
            (format!("UNWIND [{inside}] AS l"), "l"),
        ] {
            let read = format!("WITH $doc AS d {read}");
            let query = format!("{read} UNWIND {list} AS x RETURN collect(x) AS out");
            answers(&query, &doc, &unwound);
            let query = format!("{read} FOREACH (x IN {list} | CREATE (:Tag {{t: x}}))");
            let ran = run(&query, &doc, AMPLE, <[Row]>::len);
            ran.outcome.expect(&query);
            assert_eq!(ran.nodes_created, created, "{query}");
        }
    }
}

/// What asks for one element at a time, or for less, copies no more than that
/// of a list inside a document: there is room beside the document for a part
/// of the list and not for all of it.
#[test]
fn a_list_inside_a_document_is_read_an_element_at_a_time() {
    let doc = document_of_lists();
    let element = |i: usize| Value::String(format!("{i:0width$}", width = ELEMENT));
    let all = Value::Int(ELEMENTS as i64);
    let list = "d.inner.tags";
    for (ask, expected) in [
        (format!("head({list})"), element(0)),
        (format!("last({list})"), element(ELEMENTS - 1)),
        (format!("isEmpty({list})"), Value::Bool(false)),
        (
            format!("valueType({list})"),
            Value::String("LIST<ANY> NOT NULL".to_owned()),
        ),
        (format!("{list} IS :: LIST"), Value::Bool(true)),
        (format!("'none' IN {list}"), Value::Bool(false)),
        (
            format!("all(x IN {list} WHERE size(x) = {ELEMENT})"),
            Value::Bool(true),
        ),
        (format!("size([x IN {list} | 1])"), all.clone()),
        (format!("reduce(n = 0, x IN {list} | n + 1)"), all.clone()),
        (
            format!("toIntegerList({list})"),
            Value::Array((0..ELEMENTS as i64).map(Value::Int).collect()),
        ),
        (
            format!("toFloatList({list})"),
            Value::Array((0..ELEMENTS).map(|i| Value::Float(i as f64)).collect()),
        ),
        (
            format!("toBooleanList({list})"),
            Value::Array(vec![Value::Null; ELEMENTS]),
        ),
        (
            format!("split('a-b', {list})"),
            Value::Array(vec![Value::String("a-b".to_owned())]),
        ),
    ] {
        let query = format!("WITH $doc AS d RETURN {ask} AS out");
        answers_within(ONE_NOT_TWO, &query, &doc, &expected);
    }
    let each = "UNWIND d.inner.tags[0..2] AS x RETURN count(x) AS out";
    let query = format!("WITH $doc AS d {each}");
    answers_within(ONE_NOT_TWO, &query, &doc, &Value::Int(2));
    // Beside no column at all, the two elements are all there is to pay for.
    let query = "UNWIND $doc['inner']['tags'][0..2] AS x RETURN count(x) AS out";
    answers_within(16 * ELEMENT as u64, query, &doc, &Value::Int(2));

    let query = "WITH $doc AS d FOREACH (x IN d.inner.tags | CREATE (:Tag {n: size(x)}))";
    let ran = run(query, &doc, ONE_NOT_TWO, <[Row]>::len);
    ran.outcome.expect(query);
    assert_eq!(ran.nodes_created, ELEMENTS as u64);
    let held = ran.held.transient as u64;
    assert!(held < ONE_NOT_TWO, "{held} bytes held");
}

/// The rows of an UNWIND have every column that is read after it, whatever
/// reads it, and the element alone goes by its name. Bug prevented: a column
/// left out of the rows because nothing seemed to read it.
#[test]
fn what_is_read_after_unwind_is_in_its_rows() {
    let text = |text: &str| Value::String(text.to_owned());
    let list = rmpv::Value::Array(vec!["a".into(), "b".into()]);
    let doc = rmpv::Value::Map(vec![("tags".into(), list), ("own".into(), "o".into())]);
    let doc = params([("doc", Value::Document(doc))]);
    let graph = "CREATE (:N {i: 1, s: 'n'}), (:N {i: 2, s: 'm'})";
    for (after, expected) in [
        ("WITH x + d.own AS t", ["ao", "bo"].as_slice()),
        ("WITH *", &["a", "b"]),
        ("WITH * WITH d.own + x AS t", &["oa", "ob"]),
        ("WITH d, x WITH d.own + x + d.tags[0] AS t", &["oaa", "oba"]),
        ("WITH d AS e, x WITH e.own + x AS t", &["oa", "ob"]),
        ("WITH x, who WHERE who = 'w' AND x = 'a'", &["a"]),
        (
            "UNWIND d.tags AS y WITH x + y AS t",
            &["aa", "ab", "ba", "bb"],
        ),
        (
            "WITH d.own AS o, collect(x) AS l WITH o + l[1] AS t",
            &["ob"],
        ),
        (
            "MATCH (n:N {s: 'n'}) WITH x + d.own + n.s AS t",
            &["aon", "bon"],
        ),
        (
            "WITH x + toString(size([(n)-->() | 1])) + d.own AS t",
            &["a0o", "b0o"],
        ),
    ] {
        let last = after.rsplit("WITH ").next().unwrap_or_default();
        let given = if last.contains(" AS t") { "t" } else { "x" };
        let start = "MATCH (n:N {i: 1}) WITH $doc AS d, 'w' AS who, n";
        let query = format!("{start} UNWIND d.tags AS x {after} RETURN {given} AS out");
        let ran = run_over(
            graph,
            &query,
            &doc,
            QueryBudget::new(AMPLE),
            <[Row]>::to_vec,
        );
        let rows = ran.outcome.expect(&query);
        let mut found: Vec<_> = rows.iter().map(|row| row.get("out").cloned()).collect();
        found.sort_by_key(|value| format!("{value:?}"));
        let expected: Vec<_> = expected.iter().map(|t| Some(text(t))).collect();
        assert_eq!(found, expected, "{query}");
    }

    // The element hides the document it is of. A key the answer leaves out
    // orders it: the rows come the other way round.
    let document = "WITH $doc AS d, 'w' AS who UNWIND d.tags AS d";
    let keyed = "UNWIND [{key: 2, tags: ['a']}, {key: 1, tags: ['b']}] AS row \
                 WITH row.key AS key, row.tags AS tags UNWIND tags AS x";
    for (from, query, expected) in [
        (document, "RETURN d AS out", ["a", "b"]),
        (document, "RETURN d + who AS out", ["aw", "bw"]),
        (keyed, "RETURN x AS out", ["a", "b"]),
        (keyed, "RETURN x AS out ORDER BY key", ["b", "a"]),
    ] {
        let query = format!("{from} {query}");
        let rows = run(&query, &doc, AMPLE, <[Row]>::to_vec);
        let rows = rows.outcome.expect(&query);
        let found: Vec<_> = rows.iter().map(|row| row.get("out").cloned()).collect();
        assert_eq!(found, expected.map(|t| Some(text(t))), "{query}");
    }
}

/// A quoted name with a dot is a variable of its own: it is in the rows of an
/// UNWIND after the list it begins with the name of is gone from them.
#[test]
fn a_quoted_name_is_read_after_the_variable_it_begins_with_ends() {
    let query = "WITH [1] AS d, 2 AS `d.l` UNWIND d AS x RETURN x + `d.l` AS out";
    answers(query, &params([]), &Value::Int(3));
}

/// FOREACH over a list some way down a document or a map of its row writes
/// the elements in it, whether the body reads the document too, the element
/// goes by its name, or another loop is around. The row is whole after it.
#[test]
fn foreach_walks_a_list_inside_what_its_row_holds() {
    let text = |text: &str| Value::String(text.to_owned());
    let list = rmpv::Value::Array(vec!["a".into(), "b".into()]);
    let inner = rmpv::Value::Map(vec![("tags".into(), list)]);
    let doc = rmpv::Value::Map(vec![("inner".into(), inner), ("own".into(), "o".into())]);
    let doc = params([("doc", Value::Document(doc))]);
    let map = "{inner: {tags: ['a', 'b']}, own: 'o'}";
    for (each, written) in [
        (
            "FOREACH (x IN d.inner.tags | CREATE (:Tag {t: x}))",
            ["a", "b"].as_slice(),
        ),
        (
            "FOREACH (x IN d.inner.tags | CREATE (:Tag {t: d.own + x + d.inner.tags[1]}))",
            &["oab", "obb"],
        ),
        (
            "FOREACH (d IN d.inner.tags | CREATE (:Tag {t: d + who}))",
            &["aw", "bw"],
        ),
        (
            "FOREACH (i IN ['1', '2'] | FOREACH (x IN d.inner.tags | \
             CREATE (:Tag {t: i + x})))",
            &["1a", "1b", "2a", "2b"],
        ),
    ] {
        for held in ["$doc", map] {
            let query = format!(
                "WITH {held} AS d, 'w' AS who {each} RETURN size(d.inner.tags) AS n, \
                 d.own AS own, COLLECT {{ MATCH (n:Tag) RETURN n.t }} AS made"
            );
            let ran = run(&query, &doc, AMPLE, <[Row]>::to_vec);
            let rows = ran.outcome.expect(&query);
            assert_eq!(rows.len(), 1, "{query}");
            assert_eq!(rows[0].get("n"), Some(&Value::Int(2)), "{query}");
            assert_eq!(rows[0].get("own"), Some(&text("o")), "{query}");
            let Some(Value::Array(made)) = rows[0].get("made") else {
                panic!("{query}: no list");
            };
            let mut made: Vec<_> = made.iter().filter_map(Value::as_str).collect();
            made.sort_unstable();
            assert_eq!(made, written, "{query}");
        }
    }
}

/// `all`, `any`, `none` and `single` read a list up to the element that
/// decides them: there is no room for the one after it. Bug prevented: every
/// element was read whatever the ones before it decided.
#[test]
fn a_list_predicate_reads_no_further_than_what_decides_it() {
    let large = "x".repeat(PAYLOAD as usize);
    let items = vec![1.into(), 1.into(), large.as_str().into()];
    let doc = rmpv::Value::Map(vec![("items".into(), rmpv::Value::Array(items))]);
    let doc = params([("doc", Value::Document(doc))]);
    let asked = |kind: &str, sought: i64| {
        format!("WITH $doc AS d RETURN {kind}(x IN d.items WHERE x = {sought}) AS out")
    };
    for (kind, sought, expected) in [
        ("any", 1, true),
        ("none", 1, false),
        ("all", 2, false),
        ("single", 1, false),
    ] {
        let expected = Value::Bool(expected);
        answers_within(ONE_NOT_TWO, &asked(kind, sought), &doc, &expected);
    }
    // Nothing decides it before the last element, which there is no room for.
    refused(&asked("any", 2), &doc, ONE_NOT_TWO);
}

/// The conversions of a list take each element by itself, whatever it is, and
/// `split` the texts of its delimiters that are not empty, in a document as in
/// a plain list.
#[test]
fn a_mixed_list_converts_an_element_at_a_time() {
    let mixed = rmpv::Value::Array(vec![
        "1".into(),
        2.into(),
        3.5.into(),
        true.into(),
        "true".into(),
        rmpv::Value::Nil,
        rmpv::Value::Array(vec![1.into()]),
        "".into(),
    ]);
    let delimiters = vec![
        ",".into(),
        5.into(),
        "".into(),
        rmpv::Value::Nil,
        ";".into(),
    ];
    let doc = rmpv::Value::Map(vec![
        ("mixed".into(), mixed),
        ("marks".into(), rmpv::Value::Array(delimiters)),
    ]);
    let doc = params([("doc", Value::Document(doc))]);
    let text = |text: &str| Value::String(text.to_owned());
    let null = Value::Null;
    let plain = "['1', 2, 3.5, true, 'true', null, [1], '']";
    for (ask, inside, plain, expected) in [
        (
            "toFloatList(LIST)",
            "d.mixed",
            plain,
            [1.0, 2.0, 3.5]
                .map(Value::Float)
                .into_iter()
                .chain(vec![null.clone(); 5])
                .collect(),
        ),
        (
            "toBooleanList(LIST)",
            "d.mixed",
            plain,
            vec![
                null.clone(),
                Value::Bool(true),
                null.clone(),
                Value::Bool(true),
                Value::Bool(true),
                null.clone(),
                null.clone(),
                null.clone(),
            ],
        ),
        (
            "toStringList(LIST)",
            "d.mixed",
            plain,
            vec![
                text("1"),
                text("2"),
                text("3.5"),
                text("true"),
                text("true"),
                null.clone(),
                null,
                text(""),
            ],
        ),
        (
            "split('a,b;c', LIST)",
            "d.marks",
            "[',', 5, '', null, ';']",
            ["a", "b", "c"].map(text).to_vec(),
        ),
    ] {
        let expected = Value::Array(expected);
        for (list, before) in [(plain, ""), (inside, ""), ("l", "WITH INSIDE AS l ")] {
            let before = before.replace("INSIDE", inside);
            let asked = ask.replace("LIST", list);
            let query = format!("WITH $doc AS d {before}RETURN {asked} AS out");
            answers(&query, &doc, &expected);
        }
    }
}

/// `split` by a long list with few delimiters in it, a plain one or one of a
/// document, pays for those few until it lets them go. Bug prevented: what
/// paid for them was given back before them.
#[test]
fn the_few_delimiters_of_a_long_list_are_paid_for_while_they_are_held() {
    const GIVEN: usize = 100_000;
    // A few thousand delimiters, and a long tail with none.
    let given = |at: usize| match at {
        0 => ",",
        1..=4000 => "none",
        _ => "",
    };
    let plain = (0..GIVEN).map(|at| Value::String(given(at).to_owned()));
    let inside = (0..GIVEN).map(|at| given(at).into());
    let parts = Value::Array(
        ["a", "b"]
            .map(|part| Value::String(part.to_owned()))
            .to_vec(),
    );
    for marks in [
        Value::Array(plain.collect()),
        Value::Document(rmpv::Value::Array(inside.collect())),
    ] {
        let marks = params([("marks", marks)]);
        answers("RETURN split('a,b', $marks) AS out", &marks, &parts);
    }
}

/// A map is empty or not wherever it stands, and nothing of it is copied to
/// tell. Bug prevented: inside a document neither was answered.
#[test]
fn a_map_inside_a_document_is_empty_or_not() {
    let entries = vec![
        ("empty".into(), rmpv::Value::Map(Vec::new())),
        (
            "full".into(),
            rmpv::Value::Map(vec![("k".into(), "x".repeat(PAYLOAD as usize).into())]),
        ),
        ("number".into(), 1.into()),
        ("nil".into(), rmpv::Value::Nil),
    ];
    let doc = params([("doc", Value::Document(rmpv::Value::Map(entries)))]);
    for (inside, expected) in [
        ("d.empty", Value::Bool(true)),
        ("d.full", Value::Bool(false)),
        ("d", Value::Bool(false)),
        ("d.number", Value::Null),
        ("d.nil", Value::Null),
        ("d.missing", Value::Null),
    ] {
        let query = format!("WITH $doc AS d RETURN isEmpty({inside}) AS out");
        answers_within(ONE_NOT_TWO, &query, &doc, &expected);
        let query = format!("WITH $doc AS d WITH {inside} AS m RETURN isEmpty(m) AS out");
        answers(&query, &doc, &expected);
    }
}

/// A part of a list inside a document that there is no room for is refused
/// before any of it is copied, and is exact where there is room.
#[test]
fn a_large_part_of_a_document_is_refused_before_it_is_copied() {
    let large = "x".repeat(PAYLOAD as usize);
    let item = params([(
        "doc",
        Value::Document(rmpv::Value::Map(vec![(
            "items".into(),
            rmpv::Value::Array(vec![1.into(), large.as_str().into()]),
        )])),
    )]);
    let query = "WITH $doc AS d RETURN d.items[1] AS out";
    answers(query, &item, &Value::String(large));
    refused(query, &item, ONE_NOT_TWO);
    let small = "WITH $doc AS d RETURN d.items[0] AS out";
    answers_within(ONE_NOT_TWO, small, &item, &Value::Int(1));

    let most = ELEMENTS * 3 / 4;
    let items = (0..most)
        .map(|i| format!("{i:0width$}", width = ELEMENT).into())
        .collect();
    let query = format!("WITH $doc AS d RETURN d.inner.tags[..{most}] AS out");
    let doc = document_of_lists();
    let expected = Value::Document(rmpv::Value::Array(items));
    answers(&query, &doc, &expected);
    refused(&query, &doc, ONE_NOT_TWO);
}

/// The plan of `query` with the fields of `path` read of what each `coalesce`
/// in it gives: the grammar reads fields of a variable only, a plan of any
/// expression.
fn plan_reading_a_computed_value(query: &str, params: &Params, path: &[&str]) -> LogicalPlan {
    fn read(expr: &mut Expr, path: &[&str]) {
        if matches!(expr, Expr::Call { name, .. } if name == "coalesce") {
            for key in path {
                let base = std::mem::replace(expr, Expr::Literal(Value::Null));
                *expr = Expr::Property {
                    base: Box::new(base),
                    key: (*key).to_owned(),
                };
            }
            return;
        }
        expr.for_each_child_mut(&mut |child| match child {
            ExprChild::Expr(below) => read(below, path),
            ExprChild::Plan(_) => {}
        });
    }
    let mut plan = plan_of(query, params);
    plan.root.for_each_expr_mut(&mut |expr| read(expr, path));
    plan
}

/// A path goes through maps in maps, whether it is written whole or a part of
/// it is a column of its own. Bug prevented: only the last field was read out
/// of a map, and a longer path through one was NULL.
#[test]
fn a_path_through_nested_maps_reads_to_its_end() {
    let map = "WITH {inner: {tags: [1, 2]}} AS d";
    for query in [
        format!("{map} RETURN size(d.inner.tags) AS out"),
        format!("{map} WITH d.inner AS i RETURN size(i.tags) AS out"),
        format!("{map} RETURN d.inner.tags[1] AS out"),
        format!("{map} UNWIND [d] AS e RETURN head([x IN [e] | size(x.inner.tags)]) AS out"),
    ] {
        answers(&query, &Params::new(), &Value::Int(2));
    }
}

/// A slice copies what it selects and nothing else, wherever its bounds fall
/// and however long the list is. Bug prevented: the base was copied whole,
/// then the selection again.
#[test]
fn a_slice_copies_only_what_it_selects() {
    for n in [ELEMENTS / 4, ELEMENTS] {
        let items = texts(n);
        let keys = params([("keys", Value::Array(items.clone()))]);
        for (slice, selected) in [
            ("[0..0]".to_owned(), 0..0),
            ("[5..2]".to_owned(), 0..0),
            ("[0..2]".to_owned(), 0..2),
            ("[-2..]".to_owned(), n - 2..n),
            (format!("[..-{}]", n - 24), 0..24),
            ("[0..]".to_owned(), 0..n),
        ] {
            let expected = Value::Array(items[selected].to_vec());
            let query = format!("RETURN $keys{slice} AS out");
            let held = answers(&query, &keys, &expected);
            assert!(
                held < expected.held_bytes() + HANDLES,
                "{query}: {held} bytes held for {} of {n} elements",
                expected.held_bytes()
            );
        }
    }
}

/// A selection the allowance has no room for is refused before it is copied,
/// and a small one of the same list is answered within the same limit.
#[test]
fn a_slice_past_the_limit_is_refused_before_it_is_copied() {
    let items = texts(ELEMENTS);
    let keys = params([("keys", Value::Array(items.clone()))]);
    let limit = PAYLOAD / 2;
    answers_within(
        limit,
        "RETURN $keys[0..2] AS out",
        &keys,
        &Value::Array(items[..2].to_vec()),
    );
    answers_within(
        limit,
        "RETURN size($keys) AS out",
        &keys,
        &Value::Int(ELEMENTS as i64),
    );
    refused("RETURN $keys[0..] AS out", &keys, limit);
}

/// A variable is read where its row holds it: a comprehension over a large
/// one lives beside the one copy the row has. Bug prevented: the row was
/// copied to bind the item, and the list to walk it.
#[test]
fn a_comprehension_copies_neither_its_row_nor_its_list() {
    let keys = params([("keys", Value::Array(texts(ELEMENTS)))]);
    let held = answers_within(
        ONE_NOT_TWO,
        "WITH $keys AS keys RETURN size([x IN keys | size(x)]) AS out",
        &keys,
        &Value::Int(ELEMENTS as i64),
    );
    assert!(held < ONE_NOT_TWO, "{held} bytes held beside one list");
}

/// An operand that is computed pays for what it computes before it is made,
/// whatever reads it afterwards and however little of it is kept, and is
/// refused before it is made where it does not fit. One test for each way to
/// compute one, so a failure of the first hides none of the others.
fn computed_operand_is_paid_for(query: &str, bound: &Params, expected: &Value) {
    refused_only_for_room(query, bound, PAYLOAD / 2, expected);
}

/// `$keys`, a large list.
fn keys() -> Params {
    params([("keys", Value::Array(texts(ELEMENTS)))])
}

/// A few long parts: the recorder sorts what lives at each new furthest
/// point, so many short ones would time the recorder, not the split.
#[test]
fn a_split_is_paid_for_before_it_is_made() {
    const PARTS: usize = 128;
    let part = "a".repeat(PAYLOAD as usize / PARTS);
    let bound = params([("text", Value::String(vec![part; PARTS].join(",")))]);
    computed_operand_is_paid_for(
        "RETURN size(split($text, ',')) AS out",
        &bound,
        &Value::Int(PARTS as i64),
    );
}

#[test]
fn a_mapped_list_is_paid_for_before_it_is_made() {
    computed_operand_is_paid_for(
        "RETURN size([x IN $keys | x + 'y']) AS out",
        &keys(),
        &Value::Int(ELEMENTS as i64),
    );
}

#[test]
fn joined_lists_are_paid_for_before_they_are_made() {
    computed_operand_is_paid_for(
        "RETURN size($keys + $keys) AS out",
        &keys(),
        &Value::Int(2 * ELEMENTS as i64),
    );
}

#[test]
fn a_list_made_for_a_slice_of_it_is_paid_for_before_it_is_made() {
    computed_operand_is_paid_for(
        "RETURN ($keys + 'z')[-1..] AS out",
        &keys(),
        &Value::Array(vec![Value::String("z".into())]),
    );
}

#[test]
fn a_range_is_paid_for_before_it_is_made() {
    const NUMBERS: usize = 32_768;
    assert!((NUMBERS * size_of::<Value>()) as u64 > PAYLOAD / 2);
    computed_operand_is_paid_for(
        &format!("RETURN size(range(1, {NUMBERS})) AS out"),
        &Params::new(),
        &Value::Int(NUMBERS as i64),
    );
}

#[test]
fn a_converted_text_is_paid_for_before_it_is_made() {
    let bound = params([("text", Value::String("a".repeat(PAYLOAD as usize)))]);
    computed_operand_is_paid_for(
        "RETURN size(toUpper($text)) AS out",
        &bound,
        &Value::Int(PAYLOAD as i64),
    );
}

/// A replacement that never happens takes no room for itself: the text is
/// all there is to hold. Bug prevented: the worst case, a replacement at
/// every position, refused a statement that needs one copy.
#[test]
fn a_replacement_without_a_match_needs_room_for_the_text_alone() {
    let bound = params([
        ("text", Value::String("a".repeat(PAYLOAD as usize))),
        ("with", Value::String("b".repeat(PAYLOAD as usize))),
    ]);
    answers_within(
        ONE_NOT_TWO,
        "RETURN size(replace($text, 'q', $with)) AS out",
        &bound,
        &Value::Int(PAYLOAD as i64),
    );
}

/// A replacement that makes the text larger is measured before it is made: a
/// kilobyte in place of every character passes a limit the text itself is far
/// from. Bug prevented: the result was built whole and charged after.
#[test]
fn a_replacement_that_grows_the_text_is_refused_before_it_is_made() {
    const TIMES: usize = 4096;
    let bound = params([
        ("text", Value::String("q".repeat(TIMES))),
        ("with", Value::String("b".repeat(1024))),
    ]);
    refused_only_for_room(
        "RETURN size(replace($text, 'q', $with)) AS out",
        &bound,
        1 << 20,
        &Value::Int((TIMES * 1024) as i64),
    );
}

/// `collect` of `value` over the numbers of [`ELEMENTS`] rows holds its
/// values charged while it gathers them: one list fits where two would not.
fn collects_charged(value: &str, expected: Vec<Value>) {
    answers_within(
        ONE_NOT_TWO,
        &format!("UNWIND range(1, {ELEMENTS}) AS i RETURN collect({value}) AS out"),
        &pad(),
        &Value::Array(expected),
    );
}

#[test]
fn collected_texts_are_charged_before_they_are_held() {
    collects_charged("toString(i) + $pad", (1..=ELEMENTS).map(padded).collect());
}

#[test]
fn collected_lists_are_charged_before_they_are_held() {
    collects_charged(
        "[toString(i) + $pad, i]",
        (1..=ELEMENTS)
            .map(|i| Value::Array(vec![padded(i), Value::Int(i as i64)]))
            .collect(),
    );
}

/// The slots of the rows that gave NULL are paid for with the list.
#[test]
fn a_few_values_collected_among_nulls_are_charged_before_they_are_held() {
    collects_charged(
        "CASE WHEN i % 64 = 0 THEN toString(i) + $pad END",
        (1..=ELEMENTS).filter(|i| i % 64 == 0).map(padded).collect(),
    );
}

/// What a repeated value took is given back with it.
#[test]
fn distinct_collected_values_are_charged_before_they_are_held() {
    collects_charged(
        "DISTINCT toString(i % 4) + $pad",
        [1, 2, 3, 0].map(padded).to_vec(),
    );
}

/// The value of an aggregate lives until its row is out, and stays charged
/// beside the next aggregate of the row: within a limit where the first one
/// alone is answered in full, both are refused. Bug prevented: the first
/// value's charge was returned while the value itself lived on.
fn stays_charged_beside_the_next(rows: usize, aggregate: &str, bound: &Params, expected: &Value) {
    let one = format!("UNWIND range(1, {rows}) AS i RETURN {aggregate} AS out");
    let alone = run(&one, bound, AMPLE, |rows| {
        rows[0].get("out") == Some(expected)
    });
    assert!(alone.outcome.expect(&one), "{one}: a wrong answer");
    let limit = alone.peak_charged + PAYLOAD / 2;
    answers_within(limit, &one, bound, expected);
    let two = format!("{one}, {aggregate} AS second");
    let both = run(&two, bound, AMPLE, |rows| {
        rows.len() == 1
            && rows[0].get("out") == Some(expected)
            && rows[0].get("second") == Some(expected)
    });
    assert!(
        both.outcome.as_ref().expect(&two),
        "{two}: a wrong answer in one of the columns"
    );
    assert_charged_first(&two, &both);
    refused(&two, bound, limit);
}

#[test]
fn a_collected_list_stays_charged_while_the_next_aggregate_is_computed() {
    stays_charged_beside_the_next(
        ELEMENTS,
        "collect(toString(i) + $pad)",
        &pad(),
        &Value::Array((1..=ELEMENTS).map(padded).collect()),
    );
}

#[test]
fn a_largest_value_stays_charged_while_the_next_aggregate_is_computed() {
    let text = "t".repeat(PAYLOAD as usize);
    let largest = Value::String(format!("{text}3"));
    let bound = params([("text", Value::String(text))]);
    stays_charged_beside_the_next(3, "max($text + toString(i))", &bound, &largest);
}

/// Every group's key and list is charged: where one list of all the values
/// fits, the keys and the lists together do not.
#[test]
fn groups_are_charged_before_they_are_held() {
    let query = format!(
        "UNWIND range(1, {ELEMENTS}) AS i \
         RETURN toString(i) + $pad AS key, collect(toString(i) + $pad) AS list"
    );
    // The number a key begins with, when its group is exactly that number's:
    // read out of the text, so that judging the answer allocates nothing
    // large beside what is measured.
    let group = |row: &Row| -> Option<usize> {
        let Some(Value::String(key)) = row.get("key") else {
            return None;
        };
        let pad = key.trim_start_matches(|c: char| c.is_ascii_digit());
        let number = key[..key.len() - pad.len()].parse().ok()?;
        let whole = pad.len() == ELEMENT && pad.bytes().all(|b| b == b'p');
        let Some(Value::Array(list)) = row.get("list") else {
            return None;
        };
        (whole && matches!(&list[..], [Value::String(only)] if only == key)).then_some(number)
    };
    let ran = run(&query, &pad(), AMPLE, |rows| {
        // Each number once, whatever order the groups come in.
        let mut seen = [false; ELEMENTS + 1];
        rows.len() == ELEMENTS
            && rows.iter().all(|row| {
                group(row).is_some_and(|number| {
                    (1..=ELEMENTS).contains(&number) && !core::mem::replace(&mut seen[number], true)
                })
            })
    });
    assert!(
        ran.outcome.as_ref().expect("groups"),
        "{query}: a key without its own list, or a key repeated"
    );
    assert_charged_first(&query, &ran);
    refused(&query, &pad(), ONE_NOT_TWO);
}

/// A gathered list is charged however little of it is answered, and moves to
/// the reader of its row instead of being copied there.
#[test]
fn a_gathered_list_is_charged_however_little_of_it_is_answered() {
    let gather = format!("UNWIND range(1, {ELEMENTS}) AS i WITH collect(toString(i) + $pad) AS l");
    for (read, expected) in [("size(l)", ELEMENTS as i64), ("size(l[0..1])", 1)] {
        let query = format!("{gather} RETURN {read} AS out");
        answers_within(ONE_NOT_TWO, &query, &pad(), &Value::Int(expected));
        refused(&query, &pad(), PAYLOAD / 2);
    }
}

/// A list no later column reads is given back when its row is projected
/// away, while the statement goes on: a second one fits where both would
/// not. Bug prevented: a charge kept until the query ends counted a list
/// long freed.
#[test]
fn a_list_projected_away_gives_its_room_back() {
    let query = format!(
        "UNWIND range(1, {ELEMENTS}) AS i WITH collect(toString(i) + $pad) AS l \
         WITH size(l) AS n UNWIND range(1, {ELEMENTS}) AS i \
         WITH n, collect(toString(i) + $pad) AS l RETURN n + size(l) AS out"
    );
    answers_within(
        ONE_NOT_TWO,
        &query,
        &pad(),
        &Value::Int(2 * ELEMENTS as i64),
    );
}

/// The rows of a subquery move into the rows that called it, their charge
/// with them: one list fits, within one subquery or two nested. Bug
/// prevented: the joined row was charged for the list a second time.
fn subquerys_list_is_charged_once(call: impl FnOnce(&str) -> String) {
    let inner = format!("UNWIND range(1, {ELEMENTS}) AS i RETURN collect(toString(i) + $pad) AS l");
    let query = format!("{} RETURN size(l) AS out", call(&inner));
    let expected = Value::Int(ELEMENTS as i64);
    answers_within(ONE_NOT_TWO, &query, &pad(), &expected);
    refused_only_for_room(&query, &pad(), PAYLOAD / 2, &expected);
}

#[test]
fn a_subquerys_list_is_charged_once() {
    subquerys_list_is_charged_once(|inner| format!("CALL {{ {inner} }}"));
}

#[test]
fn a_nested_subquerys_list_is_charged_once() {
    subquerys_list_is_charged_once(|inner| format!("CALL {{ CALL {{ {inner} }} RETURN l }}"));
}

/// The row a subquery imports is held for one call at a time, and given back
/// with the call however it ends: two rows with a large import each fit
/// where the imports of both calls would not. Bug prevented: the row injected
/// into one call lived, unpaid, until the next replaced it, and the body
/// copied it once more.
#[test]
fn a_subquerys_import_is_held_for_one_call() {
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize / 8)))]);
    let query = "UNWIND range(1, 2) AS i WITH i, $text + toString(i) AS t \
                 CALL { WITH t RETURN size(t) AS n } RETURN sum(n) AS out";
    // Of a share of text: two input rows, two joined rows, and for one call
    // the row it is given and the column its body projects.
    let share = PAYLOAD / 8;
    let expected = Value::Int(2 * (share as i64 + 1));
    answers_within(6 * share + share / 2, query, &bound, &expected);
    refused_only_for_room(query, &bound, 3 * share, &expected);
}

/// A row SET changes goes on as it is: a large column beside the node is not
/// copied. Bug prevented: SET copied each row, and the rows it returned were
/// charged beside those it was given. Reading the graph allocates in the
/// engine as well, so only the limit judges here.
#[test]
fn a_row_set_changes_is_not_copied() {
    let query = "MATCH (n:Item) WITH n, $text + '!' AS t SET n.i = 2 RETURN size(t) + n.i AS out";
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize)))]);
    let within = |limit: u64| {
        let budget = QueryBudget::new(limit);
        let ran = run_over("CREATE (:Item {i: 1})", query, &bound, budget, |rows| {
            rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(PAYLOAD as i64 + 3))
        });
        ran.outcome
    };
    assert!(within(ONE_NOT_TWO).expect("room for one"), "a wrong answer");
    assert!(matches!(
        within(PAYLOAD / 2),
        Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
    ));
}

/// A clause that changes the graph hands its rows on with what they carry: a
/// text beside the nodes is held once, as [`a_row_set_changes_is_not_copied`]
/// has it for SET. Bug prevented: the clause copied every row, and paid for
/// the copies once they were all there.
#[test]
fn a_row_a_writing_clause_passes_on_is_not_copied() {
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize)))]);
    let graph = "CREATE (:Item {i: 1, j: 5})-[:LINKS]->(:Item {i: 3}), (:Item {i: 2})";
    let aside = "WITH b, size(t) AS n RETURN n";
    // Each clause with what tells that it did its work, in the same row. The
    // text is let go of before a subquery is given the row.
    for (clause, size, seen, expected) in [
        ("REMOVE a.j", "RETURN size(t)", "coalesce(a.j, 0)", 0),
        ("REMOVE a:Missing", "RETURN size(t)", "a.i", 1),
        ("DETACH DELETE a", "RETURN size(t)", "0", 0),
        (
            "REDIRECT EDGES FROM a TO b",
            aside,
            "COUNT { MATCH (b)-[:LINKS]->(x) }",
            1,
        ),
        (
            "RETYPE NODE a TO Goal",
            "RETURN size(t)",
            "size(labels(a)[0])",
            4,
        ),
        (
            "RETYPE NODE a TO Goal SET a.i = 7 REMOVE a.j",
            "RETURN size(t)",
            "a.i",
            7,
        ),
    ] {
        let query = format!(
            "MATCH (a:Item {{i: 1}}), (b:Item {{i: 2}}) WITH a, b, $text + '!' AS t \
             {clause} {size} AS out, {seen} AS seen"
        );
        let within = |limit: u64| {
            run_over(graph, &query, &bound, QueryBudget::new(limit), |rows| {
                assert_eq!(rows.len(), 1, "{query}");
                let read = |name: &str| rows[0].get(name).cloned();
                (read("out"), read("seen"))
            })
            .outcome
        };
        assert_eq!(
            within(ONE_NOT_TWO).unwrap_or_else(|e| panic!("{query}: {e}")),
            (
                Some(Value::Int(PAYLOAD as i64 + 1)),
                Some(Value::Int(expected))
            ),
            "{query}"
        );
        let refused = within(PAYLOAD / 2);
        assert!(
            matches!(
                refused,
                Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
            ),
            "{query}: {refused:?}"
        );
    }
}

/// The row of a MERGE NODES moves on with what it carries: a text beside the
/// merged nodes is held once, as [`a_row_set_changes_is_not_copied`] has it
/// for SET.
#[test]
fn a_row_merge_nodes_changes_is_not_copied() {
    let query = "MATCH (a:Item {i: 1}), (b:Item {i: 2}) WITH a, b, $text + '!' AS t \
                 MERGE NODES (a, b) INTO a RETURN size(t) + a.i AS out";
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize)))]);
    let within = |limit: u64| {
        let graph = "CREATE (:Item {i: 1}), (:Item {i: 2})";
        let ran = run_over(graph, query, &bound, QueryBudget::new(limit), |rows| {
            rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(PAYLOAD as i64 + 2))
        });
        ran.outcome
    };
    assert!(within(ONE_NOT_TWO).expect("room for one"), "a wrong answer");
    assert!(matches!(
        within(PAYLOAD / 2),
        Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
    ));
}

/// The value of a relationship MERGE creates is paid for in each place that
/// holds it: the record written and the row that shows it.
#[test]
fn a_merged_relationship_pays_for_its_values() {
    let query = "MATCH (a:Item {i: 1}), (b:Item {i: 2}) \
                 MERGE (a)-[r:LINKS {t: $text + '!'}]->(b) RETURN size(r.t) AS out";
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize)))]);
    let within = |limit: u64| {
        let graph = "CREATE (:Item {i: 1}), (:Item {i: 2})";
        let ran = run_over(graph, query, &bound, QueryBudget::new(limit), |rows| {
            rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(PAYLOAD as i64 + 1))
        });
        ran.outcome
    };
    assert!(within(AMPLE).expect("ample room"), "a wrong answer");
    // The value itself fits; the row shows a copy of it.
    assert!(matches!(
        within(ONE_NOT_TWO),
        Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
    ));
}

/// A call that fails gives back what it imported as one that ends does: the
/// second of two rows, whose body fails, is refused for the failure and not
/// for room, within a limit that holds the import of one call.
#[test]
fn a_subquery_that_fails_gives_its_import_back() {
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize / 8)))]);
    let query = "UNWIND range(1, 2) AS i WITH i, $text + toString(i) AS t \
                 CALL { WITH i, t RETURN size(t) / (2 - i) AS n } RETURN sum(n) AS out";
    // The limit the test above answers within. Two input rows and one joined
    // row are left; the row and the column of the failed call are not.
    let share = PAYLOAD / 8;
    let ran = run(query, &bound, 6 * share + share / 2, <[Row]>::len);
    assert!(
        matches!(ran.outcome, Err(ExecutionError::Arithmetic(_))),
        "expected the division to fail, got {:?}",
        ran.outcome
    );
    assert!(
        ran.left_charged < 4 * share + share / 2,
        "{} bytes stayed charged after the failed call",
        ran.left_charged
    );
    assert_charged_first(query, &ran);
}

/// The results of one call in the tests below, and the text of each: together
/// a [`PAYLOAD`], one alone below what [`HANDLES`] tolerates.
const RESULTS: usize = 128;
const SHARE: usize = PAYLOAD as usize / RESULTS;

/// `query` returns as many `rows` as told, all of them accepted by `right`,
/// within `limit` and charged before they are held.
fn returns_within(limit: u64, query: &str, params: &Params, rows: usize, right: fn(&Row) -> bool) {
    let ran = run(query, params, limit, |made| {
        (made.len(), made.iter().all(right))
    });
    assert_eq!(ran.outcome.as_ref().expect(query), &(rows, true), "{query}");
    assert_charged_first(query, &ran);
}

/// Whether column `name` holds a text of [`SHARE`] bytes.
fn has_share(row: &Row, name: &str) -> bool {
    matches!(row.get(name), Some(Value::String(text)) if text.len() == SHARE)
}

/// What a procedure returns moves into the rows of the statement with its
/// charge: there is room for one copy and not for two, in a query and in a
/// CALL standing alone. Bug prevented: the rows joined to the results were
/// kept unpaid, and handing them to a projection failed after the procedure
/// had run.
#[test]
fn a_procedures_values_move_into_the_rows_with_their_charge() {
    let call = format!("CALL test.texts({RESULTS}, {SHARE})");
    for query in [format!("{call} YIELD text AS t RETURN t AS text"), call] {
        returns_within(ONE_NOT_TWO, &query, &Params::new(), RESULTS, |row| {
            has_share(row, "text")
        });
    }
}

/// A value bound under two names is copied for one of them, and the copy is
/// paid for before it is made.
#[test]
fn a_procedures_value_bound_twice_is_paid_for_twice() {
    let query =
        format!("CALL test.texts({RESULTS}, {SHARE}) YIELD text AS a, text AS b RETURN a, b");
    returns_within(
        PAYLOAD + ONE_NOT_TWO,
        &query,
        &Params::new(),
        RESULTS,
        |row| has_share(row, "a") && has_share(row, "b"),
    );
    refused(&query, &Params::new(), ONE_NOT_TWO);
}

/// Every result of a call takes a copy of the row that made it, the last one
/// the row itself, each paid for before it is made.
#[test]
fn the_row_of_a_procedure_call_is_paid_for_with_each_result() {
    let bound = params([("text", Value::String("t".repeat(SHARE)))]);
    let query = format!("WITH $text AS t CALL test.texts({RESULTS}, 1) YIELD nr RETURN t, nr");
    returns_within(ONE_NOT_TWO, &query, &bound, RESULTS, |row| {
        has_share(row, "t") && matches!(row.get("nr"), Some(Value::Int(_)))
    });
    refused(&query, &bound, PAYLOAD / 2);
}

/// A result the YIELD's WHERE refuses is given back with its call: all the
/// results of every call would not fit, those of one do. Bug prevented: the
/// refused results stayed charged beside those of the next call.
#[test]
fn results_a_yield_filters_out_are_given_back() {
    const CALLS: usize = 8;
    let query = format!(
        "UNWIND range(1, {CALLS}) AS i CALL test.texts({RESULTS}, {SHARE}) YIELD text, nr \
         WHERE nr = 3 RETURN i, text, nr"
    );
    returns_within(ONE_NOT_TWO, &query, &Params::new(), CALLS, |row| {
        has_share(row, "text") && row.get("nr") == Some(&Value::Int(3))
    });
    // None kept: no row, and nothing left of any call.
    let query = query.replace("nr = 3", "nr < 0");
    returns_within(ONE_NOT_TWO, &query, &Params::new(), 0, |_| false);
}

/// A procedure that pays for less than it returns is refused by name of the
/// charge: its caller does not cover for it.
#[test]
fn rows_a_procedure_did_not_pay_for_are_refused() {
    let query = "CALL test.unpaid() YIELD text RETURN text";
    let ran = run(query, &Params::new(), AMPLE, <[Row]>::len);
    assert!(
        matches!(
            ran.outcome,
            Err(ExecutionError::ChargeTransfer(
                TransferRefused::MoreThanHeld { .. }
            ))
        ),
        "{:?}",
        ran.outcome
    );
}

/// The advisor copies the query shapes it answers with and no others, each
/// paid for before. Bug prevented: every recorded shape was copied, unpaid,
/// and those past the hundredth dropped before anyone charged for them.
#[test]
fn shapes_the_advisor_leaves_out_are_never_copied() {
    let query = "CALL db.advisor.queryStats() YIELD query, count RETURN query, count";
    returns_within(PAYLOAD / 2, query, &Params::new(), 100, |row| {
        row.get("query") == Some(&Value::String("RETURN 1".into()))
            && row.get("count") == Some(&Value::Int(2))
    });
}

/// Every alias of one variable but the last copies it, and telling which one
/// is last takes memory in proportion to the aliases, paid for. Bug
/// prevented: each alias listed all those after it, unpaid.
#[test]
fn many_aliases_of_a_variable_are_told_apart_within_what_is_paid() {
    const ALIASES: usize = 512;
    let aliases: Vec<String> = (0..ALIASES).map(|i| format!("n AS a{i}")).collect();
    let query = format!("UNWIND [1, 2] AS n RETURN {}", aliases.join(", "));
    returns_within(AMPLE, &query, &Params::new(), 2, |row| {
        row.len() == ALIASES && row.values().all(|value| value == &row["a0"])
    });
}

/// CREATE binds the node in the row it is given: a large variable the row
/// carries is neither copied nor paid for again. Bug prevented: each row was
/// copied whole to add the node's columns to it. What the write itself takes
/// of the engine is not the statement's row, so only the limit judges here.
#[test]
fn creating_a_node_copies_none_of_its_row() {
    let bound = params([("text", Value::String("t".repeat(SHARE)))]);
    let query = format!(
        "UNWIND range(1, {RESULTS}) AS i WITH i, $text AS t \
         CREATE (n:Item {{i: i}}) RETURN i, n.i AS made, t"
    );
    let ran = run(&query, &bound, ONE_NOT_TWO, |rows| {
        rows.len() == RESULTS
            && rows.iter().zip(1..).all(|(row, i)| {
                row.get("i") == Some(&Value::Int(i))
                    && row.get("made") == Some(&Value::Int(i))
                    && has_share(row, "t")
            })
    });
    assert!(ran.outcome.expect(&query), "{query}: a wrong answer");
}

/// Every row UNWIND makes copies what its row still holds, and is charged
/// before it does: a statement whose copies pass the limit is refused at the
/// limit, not after the copies are made.
#[test]
fn unwound_copies_of_a_living_variable_are_charged_before_they_are_made() {
    const ROWS: usize = 8;
    let share = PAYLOAD as usize / 8;
    let bound = params([("text", Value::String("t".repeat(share)))]);
    let query =
        format!("WITH $text AS t UNWIND range(1, {ROWS}) AS i RETURN sum(size(t) + i) AS out");
    let expected = Value::Int((ROWS * share + ROWS * (ROWS + 1) / 2) as i64);
    answers(&query, &bound, &expected);
    refused(&query, &bound, PAYLOAD / 2);
}

/// What a pattern compares a property with is computed on the statement's
/// budget. Bug prevented: a value a scan's inline filter made was paid for by
/// nobody, however large it was.
#[test]
fn a_value_a_scan_compares_with_is_paid_for() {
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize)))]);
    let query = "MATCH (n:Item {t: $text + '!'}) RETURN count(n) AS out";
    let within = |limit: u64| {
        let graph = "CREATE (:Item {t: 't'}), (:Item {t: 'u'})";
        let ran = run_over(graph, query, &bound, QueryBudget::new(limit), |rows| {
            rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(0))
        });
        ran.outcome
    };
    assert!(within(AMPLE).expect("ample room"), "a wrong answer");
    let refused = within(PAYLOAD / 2);
    assert!(
        matches!(
            refused,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
}

/// A traversal pays for each copy of its source's row before it makes it,
/// whether its rows are built one after another or by several workers. Bug
/// prevented: the rows of a node with many neighbours were all built at once
/// and paid for afterwards, so the limit was passed by all of them.
#[test]
fn a_traversals_rows_are_charged_before_they_are_made() {
    const TEXT: usize = 8 << 10;
    let bound = params([("text", Value::String("t".repeat(TEXT)))]);
    // Fewer targets than workers are used for, and more.
    for targets in [600, 1_200] {
        let graph = format!(
            "CREATE (h:Hub {{t: $text}}) WITH h UNWIND range(1, {targets}) AS i \
             CREATE (h)-[:HAS]->(:Item {{i: i}})"
        );
        let query = "MATCH (h:Hub)-[:HAS]->(x:Item) RETURN sum(size(h.t) + x.i) AS out";
        let expected = (targets * TEXT + targets * (targets + 1) / 2) as i64;
        let ample = run_over(&graph, query, &bound, QueryBudget::new(AMPLE), |rows| {
            rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(expected))
        });
        assert!(ample.outcome.expect(query), "{targets}: a wrong answer");
        let copies = (targets * TEXT) as u64;
        assert!(ample.peak_charged >= copies, "{targets}: unpaid copies");

        let limit = copies / 8;
        let short = run_over(&graph, query, &bound, QueryBudget::new(limit), <[Row]>::len);
        assert!(
            matches!(
                short.outcome,
                Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
            ),
            "{targets}: {:?}",
            short.outcome
        );
        // Reading the graph allocates in the engine as well: far less than
        // the copies that were refused.
        let held = short.held.transient as u64;
        assert!(
            held < copies / 2,
            "{targets}: {held} bytes held of a limit of {limit}"
        );
    }
}

/// A traversal pays for the record of each target it reads, also of one the
/// pattern does not match, whether one worker reads them or several. Bug
/// prevented: several workers decoded the records with nothing paid for them,
/// so targets of any size passed the limit unseen.
#[test]
fn a_traversal_pays_for_the_targets_it_reads() {
    const WIDE: usize = 8 << 20;
    const LIMIT: u64 = 4 << 20;
    let mut bound = params([("text", Value::String("t".repeat(WIDE)))]);
    let query = "MATCH (h:Hub) WHERE id(h) = $hub MATCH (h)-[:HAS]->(x:Item) \
                 RETURN count(x) AS out";
    // Fewer targets than workers are used for, and more.
    for targets in [600, 1_200] {
        let graph = |wide: &str| {
            format!(
                "CREATE (h:Hub), (w:Wide {{text: $text}}){wide} \
                 WITH h UNWIND range(1, {targets}) AS i \
                 CREATE (h)-[:HAS]->(:Item {{i: i}})"
            )
        };
        let mut counted = |graph: &str, limit: u64| {
            // Asked before the run under the limit, of the same graph: a scan
            // for the hub there would read the wide node too, and be what the
            // limit refuses.
            let find = "MATCH (h:Hub) RETURN id(h) AS hub";
            let found = run_over(graph, find, &bound, QueryBudget::new(AMPLE), |rows| {
                rows[0].get("hub").cloned()
            });
            let hub = found.outcome.expect(find).expect("the hub");
            bound.insert("hub".into(), hub);
            run_over(graph, query, &bound, QueryBudget::new(limit), |rows| {
                rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(targets))
            })
        };
        // The limit has room for the items themselves.
        let without = counted(&graph(""), LIMIT);
        assert!(without.outcome.expect(query), "{targets}: a wrong answer");

        let graph = graph(", (h)-[:HAS]->(w)");
        let short = counted(&graph, LIMIT);
        assert!(
            matches!(
                short.outcome,
                Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
            ),
            "{targets}: {:?}",
            short.outcome
        );
        let ample = counted(&graph, AMPLE);
        assert!(ample.outcome.expect(query), "{targets}: a wrong answer");
        assert!(ample.peak_charged >= WIDE as u64, "{targets}: read unpaid");
    }
}

/// A hub and [`RESULTS`] items of a text of [`SHARE`] bytes it leads to:
/// together a [`PAYLOAD`].
fn hub_of_items() -> (String, Params) {
    let graph = format!(
        "CREATE (h:Hub {{i: 0}}) WITH h UNWIND range(1, {RESULTS}) AS i \
         CREATE (h)-[:HAS]->(:Item {{text: $text}})"
    );
    let bound = params([("text", Value::String("t".repeat(SHARE)))]);
    (graph, bound)
}

/// What `query` answers over [`hub_of_items`] within `limit`: whether its one
/// row holds in every one of `columns` a list of [`RESULTS`] texts `bytes`
/// long. Reading the graph allocates in the engine as well, so only the limit
/// judges here.
fn gathers(query: &str, columns: &[&str], bytes: usize, limit: u64) -> Result<(), ExecutionError> {
    let (graph, bound) = hub_of_items();
    let budget = QueryBudget::new(limit);
    let ran = run_over(&graph, query, &bound, budget, |rows| {
        let whole = |list: Option<&Value>| match list {
            Some(Value::Array(items)) => {
                items.len() == RESULTS
                    && items
                        .iter()
                        .all(|item| matches!(item, Value::String(text) if text.len() == bytes))
            }
            _ => false,
        };
        rows.len() == 1 && columns.iter().all(|column| whole(rows[0].get(*column)))
    });
    ran.outcome
        .map(|right| assert!(right, "{query}: a wrong answer"))
}

/// The texts a subquery's rows hold move into the list made of them: there
/// is room for one copy and not for two. Two lists that both live, and a
/// list of new texts made while the rows they are made of still live, are
/// two copies: refused there, answered with the room for both. Bug
/// prevented: every row was joined to a copy of the outer row, and the text
/// charged again with it.
fn a_gathered_list_moves_out_of_its_rows(list: impl Fn(&str) -> String) {
    let texts = list("p.text");
    let one = format!("MATCH (h:Hub) RETURN {texts} AS a");
    gathers(&one, &["a"], SHARE, ONE_NOT_TWO).expect(&one);

    let both = format!("MATCH (h:Hub) RETURN {texts} AS a, {texts} AS b");
    let made = format!("MATCH (h:Hub) RETURN {} AS a", list("p.text + 'x'"));
    for (query, columns, bytes) in [(&both, &["a", "b"][..], SHARE), (&made, &["a"], SHARE + 1)] {
        gathers(query, columns, bytes, AMPLE).expect(query);
        let refused = gathers(query, columns, bytes, ONE_NOT_TWO);
        assert!(
            matches!(
                refused,
                Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
            ),
            "{query}: expected a memory refusal, got {refused:?}"
        );
    }
}

#[test]
fn a_collect_subquerys_list_moves_out_of_its_rows() {
    a_gathered_list_moves_out_of_its_rows(|item| {
        format!("COLLECT {{ MATCH (p:Item) RETURN {item} }}")
    });
}

#[test]
fn a_pattern_comprehensions_list_moves_out_of_its_rows() {
    // The start is scanned for inside: its label keeps the items out of that.
    a_gathered_list_moves_out_of_its_rows(|item| format!("[(h:Hub)-[:HAS]->(p:Item) | {item}]"));
}

/// An item of a subquery's list reads the columns of the outer row beside
/// those of its own row, and a row without a column reads NULL there, not
/// what the row before it held.
#[test]
fn a_subquerys_item_reads_its_own_row_and_the_outer_one() {
    let graph = "CREATE (:Item {k: 1, a: 'x'}), (:Item {k: 2}), (:Item {k: 3, a: 'z'})";
    let query = "UNWIND [10] AS o \
                 RETURN COLLECT { MATCH (p:Item) RETURN [p.k + o, p.a] } AS out";
    let budget = QueryBudget::new(AMPLE);
    let ran = run_over(graph, query, &Params::new(), budget, |rows| {
        rows[0].get("out").cloned()
    });
    let Some(Value::Array(mut pairs)) = ran.outcome.expect(query) else {
        panic!("{query}: no list");
    };
    pairs.sort_by_key(|pair| match pair {
        Value::Array(pair) => pair[0].as_int(),
        _ => None,
    });
    let pair = |k, a| Value::Array(vec![Value::Int(k), a]);
    let text = |a: &str| Value::String(a.to_owned());
    assert_eq!(
        pairs,
        [
            pair(11, text("x")),
            pair(12, Value::Null),
            pair(13, text("z"))
        ]
    );
}

/// FOREACH reads a list where its row holds it: beside the one copy the row
/// has there is no room for another, whether a variable or a property holds
/// it. Bug prevented: the list was copied to be walked, unpaid.
#[test]
fn foreach_copies_no_list_its_row_holds() {
    let items = vec![Value::String("t".repeat(SHARE)); RESULTS];
    let bound = params([("tags", Value::Array(items))]);
    let each = "CREATE (:Tag {n: size(t)})";
    for (graph, query) in [
        (
            "",
            format!("WITH $tags AS tags FOREACH (t IN tags | {each})"),
        ),
        // An ordinary name, though the engine's own columns begin so too.
        (
            "",
            format!("WITH $tags AS _tags FOREACH (t IN _tags | {each})"),
        ),
        // The body reads another column of the row.
        (
            "",
            "WITH $tags AS tags, 'o' AS owner \
             FOREACH (t IN tags | CREATE (:Tag {n: size(t), owner: owner}))"
                .to_owned(),
        ),
        // The element takes the name of the list.
        (
            "",
            "WITH $tags AS t FOREACH (t IN t | CREATE (:Tag {n: size(t)}))".to_owned(),
        ),
        // A loop inside another walks the list of the same row.
        (
            "",
            format!("WITH $tags AS tags FOREACH (i IN [1] | FOREACH (t IN tags | {each}))"),
        ),
        (
            "CREATE (:Person {tags: $tags})",
            format!("MATCH (p:Person) FOREACH (t IN p.tags | {each})"),
        ),
        (
            "CREATE (:Person {tags: $tags, name: 'o'})",
            "MATCH (p:Person) \
             FOREACH (t IN p.tags | CREATE (:Tag {n: size(t), owner: p.name}))"
                .to_owned(),
        ),
    ] {
        let budget = QueryBudget::new(ONE_NOT_TWO);
        let ran = run_over(graph, &query, &bound, budget, <[Row]>::len);
        ran.outcome.expect(&query);
        assert_eq!(ran.nodes_created, RESULTS as u64, "{query}");
        // The variable's row is made by the statement alone; the property's
        // is read from the engine, which holds the record beside it.
        if graph.is_empty() {
            let held = ran.held.transient as u64;
            assert!(held < ONE_NOT_TWO, "{query}: {held} bytes held");
        }
    }
}

/// What the body of a loop, or of one inside it, names is what the row has:
/// the inner element, the outer one, a column beside them, a property of a
/// node; and the row passed on is whole, a hidden column in its place. Bug
/// prevented: a column set aside for the loop read NULL in the body or was
/// lost from the row.
#[test]
fn a_foreach_body_reads_the_row_and_leaves_it_whole() {
    let graph = "CREATE (:Person {name: 'o', tags: ['a', 'b']})";
    let query = "MATCH (p:Person) WITH p, 7 AS x, 'k' AS _kept, [3, 4] AS unread \
                 FOREACH (x IN [1, 2] | FOREACH (t IN p.tags | \
                     CREATE (:Tag {n: x, t: t, owner: p.name, kept: _kept}))) \
                 RETURN x, _kept, unread, p.tags AS tags, \
                 COLLECT { MATCH (n:Tag) RETURN n.owner + n.kept + n.t + toString(n.n) } AS made";
    let budget = QueryBudget::new(AMPLE);
    let ran = run_over(graph, query, &Params::new(), budget, <[Row]>::to_vec);
    let rows = ran.outcome.expect(query);
    assert_eq!(rows.len(), 1);
    let text = |text: &str| Value::String(text.to_owned());
    let column = |name: &str| rows[0].get(name).cloned();
    assert_eq!(column("x"), Some(Value::Int(7)));
    assert_eq!(column("_kept"), Some(text("k")));
    assert_eq!(
        column("unread"),
        Some(Value::Array(vec![Value::Int(3), Value::Int(4)]))
    );
    assert_eq!(
        column("tags"),
        Some(Value::Array(vec![text("a"), text("b")]))
    );
    let Some(Value::Array(made)) = column("made") else {
        panic!("{query}: no list");
    };
    let mut made: Vec<_> = made.iter().filter_map(Value::as_str).collect();
    made.sort_unstable();
    assert_eq!(made, ["oka1", "oka2", "okb1", "okb2"]);
}

/// The element of FOREACH hides all the row has of its name: a property is the
/// element's, and one it lacks is NULL, not the outer node's. The list is read
/// of the outer node, and the node is whole again after the loop. Bug
/// prevented: `x.name` in the body read the outer node's name.
#[test]
fn a_foreach_element_hides_the_node_of_its_name() {
    let graph = "CREATE (:Person {name: 'outer', tags: [{name: 'tag'}, {other: 1}]})";
    let maps = |rows: &[Row]| {
        let made = match rows[0].get("made") {
            Some(Value::Array(made)) => made.clone(),
            other => panic!("no list: {other:?}"),
        };
        (rows[0].clone(), made)
    };
    let text = |text: &str| Value::String(text.to_owned());
    let after = "RETURN x.name AS original, labels(x) AS labels, size(x.tags) AS tags, \
                 COLLECT { MATCH (t:Tag) RETURN t.seen } AS made";
    let cases = [
        // The property of the element, and one it lacks.
        (
            "FOREACH (x IN [{name: 'inner'}] | CREATE (:Tag {seen: x.name}))",
            vec![text("inner")],
        ),
        (
            "FOREACH (x IN [{other: 1}] | CREATE (:Tag {seen: coalesce(x.name, 'none')}))",
            vec![text("none")],
        ),
        // The list is a property of what the element hides.
        (
            "FOREACH (x IN x.tags | CREATE (:Tag {seen: coalesce(x.name, 'none')}))",
            vec![text("none"), text("tag")],
        ),
        // A body that may read any column.
        (
            "FOREACH (x IN [{name: 'inner'}] | \
             CREATE (:Tag {seen: coalesce(x.name, COUNT { MATCH (p:Person) })}))",
            vec![text("inner")],
        ),
        // An inner loop hides the element of the outer one, for itself alone.
        (
            "FOREACH (x IN [{name: 'inner', l: [{name: 'deep'}]}] | \
             FOREACH (x IN x.l | CREATE (:Tag {seen: x.name})))",
            vec![text("deep")],
        ),
    ];
    for (each, seen) in cases {
        let query = format!("MATCH (x:Person) {each} {after}");
        let ran = run_over(graph, &query, &Params::new(), QueryBudget::new(AMPLE), maps);
        let (row, mut made) = ran.outcome.expect(&query);
        made.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
        assert_eq!(made, seen, "{query}");
        assert_eq!(row.get("original"), Some(&text("outer")), "{query}");
        assert_eq!(row.get("tags"), Some(&Value::Int(2)), "{query}");
        assert_eq!(
            row.get("labels"),
            Some(&Value::Array(vec![text("Person")])),
            "{query}"
        );
    }
}

/// What CREATE evaluates for a node is charged as it is made, one property
/// after another: there is room for one text and not for two. Bug prevented:
/// the values were made outside the budget and charged together afterwards.
#[test]
fn a_created_nodes_values_are_charged_as_they_are_made() {
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize)))]);
    let query = "CREATE (n:Item {a: toUpper($text), b: toLower($text)}) RETURN size(n.a) AS out";
    refused(query, &bound, ONE_NOT_TWO);
    let ran = run(query, &bound, AMPLE, |rows| {
        rows[0].get("out") == Some(&Value::Int(PAYLOAD as i64))
    });
    assert!(ran.outcome.as_ref().expect(query), "a wrong answer");
    // What the write takes of the engine is not the statement's: the limit
    // alone judges it above.
    assert_eq!(ran.nodes_created, 1);
}

/// The rows `query` returns over `graph`, as the values of `columns`, given
/// the room.
fn read(graph: &str, query: &str, params: &Params, columns: &[&str]) -> Vec<Vec<Value>> {
    let ran = run_over(graph, query, params, QueryBudget::new(AMPLE), |rows| {
        let value = |row: &Row, column: &&str| row.get(*column).cloned().unwrap_or(Value::Null);
        rows.iter()
            .map(|row| columns.iter().map(|column| value(row, column)).collect())
            .collect()
    });
    ran.outcome.expect(query)
}

/// UNWIND and ORDER BY answer a subquery from the graph, read with each row.
/// Bug prevented: evaluated without storage, a list of them unwound to
/// nothing and every sort key was the same.
#[test]
fn unwind_and_order_by_read_the_graph() {
    let graph = "UNWIND [1, 2, 3] AS k CREATE (:Item {k: k})";
    let ints = |items: &[i64]| -> Vec<Vec<Value>> {
        items.iter().map(|item| vec![Value::Int(*item)]).collect()
    };
    for (query, expected) in [
        (
            "UNWIND COLLECT { MATCH (p:Item) WHERE p.k > 2 RETURN p.k } AS out RETURN out",
            ints(&[3]),
        ),
        (
            "UNWIND [COUNT { MATCH (p:Item) }, 7] AS out RETURN out",
            ints(&[3, 7]),
        ),
        // The fewer items a number has above it, the greater it is; those
        // with as many stay as they came.
        (
            "UNWIND [1, 9, 3, 2, 8] AS out WITH out \
             ORDER BY COUNT { MATCH (p:Item) WHERE p.k > out } RETURN out",
            ints(&[9, 3, 8, 2, 1]),
        ),
    ] {
        assert_eq!(
            read(graph, query, &Params::new(), &["out"]),
            expected,
            "{query}"
        );
    }
}

/// What UNWIND makes is what is unwound: a scalar is one row, NULL and an
/// empty list none, an element that is NULL a row of NULL, and a name bound
/// before is replaced in the new rows alone.
#[test]
fn unwind_makes_a_row_for_each_element() {
    let int = |n| vec![Value::Int(n)];
    for (query, expected) in [
        ("UNWIND 5 AS out RETURN out", vec![int(5)]),
        ("UNWIND null AS out RETURN out", vec![]),
        ("UNWIND [] AS out RETURN out", vec![]),
        (
            "UNWIND [1, null] AS out RETURN out",
            vec![int(1), vec![Value::Null]],
        ),
        (
            "UNWIND [[1, 2], [3]] AS out UNWIND out AS out RETURN out",
            vec![int(1), int(2), int(3)],
        ),
    ] {
        assert_eq!(
            read("RETURN 1", query, &Params::new(), &["out"]),
            expected,
            "{query}"
        );
    }
}

/// A row of UNWIND is paid for before it is made. Bug prevented: the list and
/// each row with its element were copied first and charged after.
#[test]
fn unwinding_pays_for_a_row_before_making_it() {
    let one = params([(
        "one",
        Value::Array(vec![Value::String("x".repeat(PAYLOAD as usize))]),
    )]);
    refused_only_for_room(
        "UNWIND $one AS x UNWIND [1, 2, 3] AS i RETURN count(x) AS out",
        &one,
        ONE_NOT_TWO,
        &Value::Int(3),
    );
}

/// Sorting by a column copies none of it. Bug prevented: every key was a copy
/// of its column, made before it was charged.
#[test]
fn sorting_by_a_column_copies_no_key() {
    const ROWS: usize = 8;
    let texts: Vec<Value> = (0..ROWS)
        .map(|i| Value::String(format!("{i}{}", "x".repeat(PAYLOAD as usize / ROWS))))
        .collect();
    let given = params([("texts", Value::Array(texts))]);
    let held = |query: &str| {
        let ran = run(query, &given, AMPLE, <[Row]>::len);
        assert_eq!(*ran.outcome.as_ref().expect(query), ROWS, "{query}");
        assert_charged_first(query, &ran);
        ran.held.transient as u64
    };
    let unsorted = held("UNWIND $texts AS t RETURN t");
    let sorted = held("UNWIND $texts AS t RETURN t ORDER BY t DESC");
    assert!(
        sorted < unsorted + PAYLOAD / 2,
        "{sorted} bytes held sorting, {unsorted} without"
    );
}

/// A subquery in a property of CREATE is answered from the graph wherever it
/// stands in the expression, for a node and for a relationship, and what the
/// statement returns is what is stored. Bug prevented: the property was
/// evaluated without storage, a count read NULL and an EXISTS false, and one
/// inside a function call did so on every path.
#[test]
fn a_subquery_in_a_created_property_reads_the_graph() {
    const GIVEN: &str = "{total: COUNT { MATCH (p:Person) }, \
                          found: EXISTS { MATCH (p:Person) }, \
                          nested: coalesce(COUNT { MATCH (p:Person) }, -1)}";
    let columns = ["total", "found", "nested"];
    let expected = [vec![Value::Int(1), Value::Bool(true), Value::Int(1)]];
    let read_of =
        |x: &str| format!("RETURN {x}.total AS total, {x}.found AS found, {x}.nested AS nested");
    let none = Params::new();
    for (create, matched, x) in [
        (format!("CREATE (n:Stat {GIVEN})"), "MATCH (n:Stat)", "n"),
        (
            format!("CREATE (a)-[r:SEEN {GIVEN}]->(a)"),
            "MATCH (:Person)-[r:SEEN]->(:Person)",
            "r",
        ),
    ] {
        let returned = format!("MATCH (a:Person) {create} {}", read_of(x));
        assert_eq!(
            read("CREATE (:Person)", &returned, &none, &columns),
            expected,
            "{returned}"
        );
        let graph = format!("CREATE (a:Person) WITH a {create}");
        let stored = format!("{matched} {}", read_of(x));
        assert_eq!(read(&graph, &stored, &none, &columns), expected, "{graph}");
    }
}

/// A subquery in a property of CREATE sees none of what the same clause makes
/// for the rows before. Bug prevented: each row counted the ones already
/// written, so the answer followed the order of the rows.
#[test]
fn a_created_property_counts_nothing_its_clause_makes() {
    let graph = "CREATE (h:Hub) WITH h UNWIND [1, 2, 3] AS k CREATE (h)-[:HAS]->(:Item {k: k})";
    let zeros = [vec![Value::Array(vec![Value::Int(0); 3])]];
    for query in [
        "UNWIND [1, 2, 3] AS i CREATE (n:Stat {seen: COUNT { MATCH (s:Stat) }}) \
         RETURN collect(n.seen) AS out",
        "MATCH (h:Hub)-[:HAS]->(t:Item) \
         CREATE (h)-[r:SEEN {seen: COUNT { MATCH (h)-[:SEEN]->(:Item) }}]->(t) \
         RETURN collect(r.seen) AS out",
    ] {
        assert_eq!(
            read(graph, query, &Params::new(), &["out"]),
            zeros,
            "{query}"
        );
    }
}

/// A subquery inside a comprehension, a quantifier, `reduce` or another
/// subquery's item reads what is bound around it, and an element that is a
/// node gives its properties inside a function call too. Bug prevented: past
/// the outermost operators each of these was evaluated without storage.
#[test]
fn a_subquery_reads_what_is_bound_around_it() {
    let graph = "CREATE (h:Hub {k: 0})-[:HAS]->(:Item {k: 1}) \
                 WITH h CREATE (h)-[:HAS]->(:Item {k: 2})";
    let ints = |items: &[i64]| Value::Array(items.iter().copied().map(Value::Int).collect());
    for (query, expected) in [
        (
            "RETURN [x IN [1, 2, 3] | COUNT { MATCH (p:Item) WHERE p.k >= x }] AS out",
            ints(&[2, 1, 0]),
        ),
        (
            "RETURN any(x IN [7, 2] WHERE EXISTS { MATCH (p:Item) WHERE p.k = x }) AS out",
            Value::Bool(true),
        ),
        (
            "RETURN reduce(t = 0, x IN [1, 2] | t + COUNT { MATCH (p:Item) WHERE p.k >= x }) AS out",
            Value::Int(3),
        ),
        // The inner element hides the outer one, for the subquery as well.
        (
            "RETURN [x IN [1] | [x IN [2] | COUNT { MATCH (p:Item) WHERE p.k = x }]] AS out",
            Value::Array(vec![ints(&[1])]),
        ),
        (
            "MATCH (h:Hub) RETURN reduce(t = 0, c IN COLLECT { MATCH (p:Item) \
             RETURN coalesce(COUNT { MATCH (q:Item) WHERE q.k < p.k }, -9) + h.k } | t + c) AS out",
            Value::Int(1),
        ),
        (
            "MATCH way = (:Hub)-[:HAS]->(:Item {k: 2}) \
             RETURN [n IN nodes(way) | coalesce(n.k, -1)] AS out",
            ints(&[0, 2]),
        ),
        (
            "MATCH way = (:Hub)-[:HAS]->(:Item {k: 2}) \
             RETURN [n IN nodes(way) | COUNT { MATCH (p:Item) WHERE p.k > n.k }] AS out",
            ints(&[2, 0]),
        ),
    ] {
        assert_eq!(
            read(graph, query, &Params::new(), &["out"]),
            [vec![expected]],
            "{query}"
        );
    }
}

/// CREATE binds a relationship in the row it is given: a large variable the
/// row carries is neither copied nor paid for again. Bug prevented: each row
/// was copied whole to add the relationship's columns, and paid for whole a
/// second time as it was returned.
#[test]
fn creating_a_relationship_copies_none_of_its_row() {
    let bound = params([("text", Value::String("t".repeat(SHARE)))]);
    let query = format!(
        "MATCH (h:Hub) UNWIND range(1, {RESULTS}) AS i WITH h, i, $text AS t \
         CREATE (h)-[r:SEEN {{i: i}}]->(h) RETURN i, r.i AS made, type(r) AS kind, t"
    );
    let budget = QueryBudget::new(ONE_NOT_TWO);
    let ran = run_over("CREATE (:Hub)", &query, &bound, budget, |rows| {
        rows.len() == RESULTS
            && rows.iter().zip(1..).all(|(row, i)| {
                row.get("i") == Some(&Value::Int(i))
                    && row.get("made") == Some(&Value::Int(i))
                    && row.get("kind") == Some(&Value::String("SEEN".to_owned()))
                    && has_share(row, "t")
            })
    });
    assert!(ran.outcome.expect(&query), "{query}: a wrong answer");
}

/// The values of a relationship no variable names end with its row, those of
/// a named one go on in it. Bug prevented: what paid for the values of every
/// row was held to the end of the clause, long after they were gone.
#[test]
fn values_of_a_relationship_nobody_names_end_with_its_row() {
    let bound = params([("text", Value::String("t".repeat(SHARE)))]);
    let peak = |variable: &str, more: &str| {
        let query = format!(
            "MATCH (h:Hub) UNWIND range(1, {RESULTS}) AS i \
             CREATE (h)-[{variable}:SEEN {{{more}text: toUpper($text)}}]->(h) RETURN i"
        );
        let budget = QueryBudget::new(AMPLE);
        let ran = run_over("CREATE (:Hub)", &query, &bound, budget, <[Row]>::len);
        assert_eq!(ran.outcome.as_ref().expect(&query), &RESULTS, "{query}");
        (ran.peak_charged, ran.held.transient as u64)
    };
    // A value read from the graph is read for every row before the first is
    // written; the text beside it reads nothing and is made with its row. Bug
    // prevented: one small count had the texts of all rows made first.
    for more in ["", "seen: COUNT { MATCH (:Hub) }, "] {
        let (unnamed, named) = (peak("", more), peak("r", more));
        assert!(
            unnamed.0 + PAYLOAD / 2 < named.0,
            "{more}: {unnamed:?} bytes charged and held without a name, {named:?} with one"
        );
        assert!(
            unnamed.1 + PAYLOAD / 2 < named.1,
            "{more}: {unnamed:?} bytes charged and held without a name, {named:?} with one"
        );
    }
}

/// A list unwound under its own name is not copied into the rows made of it.
/// Bug prevented: every row was a copy of the whole input row, the list
/// included, before the element took its place.
#[test]
fn a_list_unwound_under_its_own_name_is_not_copied() {
    let shares = vec![Value::String("t".repeat(SHARE)); RESULTS];
    let bound = params([("shares", Value::Array(shares))]);
    let query = "WITH $shares AS out UNWIND out AS out RETURN out";
    let ran = run(query, &bound, AMPLE, |rows| {
        rows.len() == RESULTS && rows.iter().all(|row| has_share(row, "out"))
    });
    assert!(ran.outcome.as_ref().expect(query), "a wrong answer");
    assert_charged_first(query, &ran);
    // The input row's list, the rows' elements and those projected.
    let most = 4 * PAYLOAD;
    assert!(ran.peak_charged < most, "{} charged", ran.peak_charged);
    assert!(
        (ran.held.transient as u64) < most,
        "{} held",
        ran.held.transient
    );
}

/// What the row had of a name UNWIND binds again is not the element's: one
/// without the property reads NULL. Bug prevented: the outer node's name was
/// read for both elements.
#[test]
fn an_unwound_element_hides_the_properties_of_its_name() {
    assert_eq!(
        read(
            "CREATE (:Person {name: 'outer'})",
            "MATCH (x:Person) UNWIND [{name: 'inner'}, {}] AS x RETURN x.name AS seen",
            &Params::new(),
            &["seen"],
        ),
        [vec![Value::String("inner".to_owned())], vec![Value::Null]]
    );
}

/// The rows a join inside a subquery is run for, with what is around them,
/// are paid for before they are copied, and refused without room for them.
/// Bug prevented: the outer row was copied for every left row, unpaid.
#[test]
fn a_join_under_a_correlation_pays_for_the_rows_it_copies() {
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize)))]);
    let graph = "UNWIND [1, 2, 3] AS k CREATE (:Item {k: k})";
    let query = "WITH $text AS t \
                 RETURN COUNT { MATCH (a:Item), (b:Item) \
                                WHERE b.k = a.k AND size(t) > 0 } AS out";
    let ample = run_over(graph, query, &bound, QueryBudget::new(AMPLE), |rows| {
        rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(3))
    });
    assert!(ample.outcome.as_ref().expect(query), "a wrong answer");
    assert_charged_first(query, &ample);

    let limit = ONE_NOT_TWO;
    let short = run_over(graph, query, &bound, QueryBudget::new(limit), <[Row]>::len);
    assert!(
        matches!(
            short.outcome,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "expected a memory refusal, got {:?}",
        short.outcome
    );
    assert!(short.held.transient as u64 <= limit + HANDLES);
    assert_charged_first(query, &short);
}

/// A large property of one of the nodes a correlated OPTIONAL MATCH finds
/// moves into its joined row with its charge, which is all that is left of
/// it. Reading the graph takes memory of the engine as well, so only the
/// limit and what stays charged judge here. Bug prevented: the property was
/// paid for again as it moved.
#[test]
fn a_correlated_join_pays_for_a_large_column_once() {
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize)))]);
    let graph = "CREATE (:Hub {k: 0}), (:Item {k: 1}), (:Item {k: 2}), \
                 (:Item {k: 3, text: $text}), (:Item {k: 4}), (:Item {k: 5})";
    let query = "MATCH (a:Hub) OPTIONAL MATCH (b:Item) WHERE b.k > a.k \
                 RETURN b.k AS k, b.text AS text";
    let within = |limit: u64| {
        run_over(graph, query, &bound, QueryBudget::new(limit), |rows| {
            let large = rows.iter().filter(|row| match row.get("text") {
                Some(Value::String(text)) => text.len() as u64 == PAYLOAD,
                _ => false,
            });
            (rows.len(), large.count())
        })
    };
    let ran = within(ONE_NOT_TWO);
    assert_eq!(ran.outcome.expect("room for one"), (5, 1));
    assert!(
        (PAYLOAD..PAYLOAD + HANDLES).contains(&ran.left_charged),
        "{} bytes stay charged",
        ran.left_charged
    );
    let short = within(PAYLOAD / 2);
    assert!(
        matches!(
            short.outcome,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "expected a memory refusal, got {:?}",
        short.outcome
    );
}

/// What CREATE evaluates for a relationship is charged as it is made: there
/// is room for one text and not for two.
#[test]
fn a_created_relationships_values_are_charged_as_they_are_made() {
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize)))]);
    let query = "MATCH (h:Hub) \
                 CREATE (h)-[r:SEEN {a: toUpper($text), b: toLower($text)}]->(h) \
                 RETURN size(r.a) AS out";
    let graph = "CREATE (:Hub)";
    assert_eq!(
        read(graph, query, &bound, &["out"]),
        [vec![Value::Int(PAYLOAD as i64)]]
    );
    let budget = QueryBudget::new(ONE_NOT_TWO);
    let ran = run_over(graph, query, &bound, budget, <[Row]>::len);
    assert!(
        matches!(
            ran.outcome,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "expected a memory refusal, got {:?}",
        ran.outcome
    );
}

/// A map CREATE writes is made a document of where it is, and the document is
/// paid for at the size it has: beside the value there is one copy, charged
/// before it is made, whether a text is in it or numbers that grow on the way.
/// The write is refused for its `valid_from` once the document is made, so
/// nothing of the engine's is measured. Bug prevented: the map was copied
/// whole to be converted, and a vector's document charged as the vector.
#[test]
fn a_map_is_stored_from_where_it_is_and_paid_for_as_a_document() {
    let node = (
        "CREATE NODE TYPE Item TEMPORAL WITH (payload: DOCUMENT, valid_from: INT)",
        "CREATE (n:Item {payload: {body: $body}, valid_from: $none})",
    );
    let edge = (
        "CREATE EDGE TYPE HAS TEMPORAL",
        "CREATE (:A)-[:HAS {payload: {body: $body}, valid_from: $none}]->(:B)",
    );
    let document_slot = core::mem::size_of::<rmpv::Value>() as u64;
    let numbers = PAYLOAD / document_slot;
    let bodies = [
        (Value::String("t".repeat(PAYLOAD as usize)), PAYLOAD),
        (Value::Vector(vec![0.5; numbers as usize]), numbers * 4),
    ];
    for (graph, query) in [node, edge] {
        for (body, value) in &bodies {
            let bound = params([("body", body.clone()), ("none", Value::Null)]);
            let run = |limit| run_over(graph, query, &bound, QueryBudget::new(limit), |_| ());
            let ran = run(AMPLE);
            let refusal = ran.outcome.as_ref().expect_err(query).to_string();
            assert!(refusal.contains("valid_from"), "{query}: {refusal}");
            assert_charged_first(query, &ran);
            let held = ran.held.transient as u64;
            let most = value + PAYLOAD + 2 * HANDLES;
            assert!(held <= most, "{query}: {held} bytes held of {most}");
            // Room for the value and for no document beside it.
            let short = run(value + PAYLOAD / 2);
            assert!(
                matches!(
                    short.outcome,
                    Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
                ),
                "{query}: {:?}",
                short.outcome
            );
            assert_charged_first(query, &short);
        }
    }
}

/// Reading a regular expression, building it and searching with it are paid
/// for before they are held, whatever makes each large: many letters, groups,
/// classes, repetitions, letters without case, and a text that brings new
/// states all along. Bug prevented: none of it was paid for, and a pattern
/// was built anew for every row.
#[test]
fn a_regular_expression_is_paid_for_before_it_is_held() {
    let text = |text: &str| Value::String(text.into());
    // No stretch of thirteen letters settles the search into few states.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let scattered: String = core::iter::repeat_with(|| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if state >> 63 == 0 { 'a' } else { 'b' }
    })
    .take(64 << 10)
    .collect();
    let ends = scattered.as_bytes()[scattered.len() - 61] == b'a';
    let nested = format!("{}a{}", "(".repeat(200), ")".repeat(200));
    for (value, pattern, covers) in [
        ("abc", "abc", true),
        ("a foo b", ".*foo.*", true),
        (scattered.as_str(), "(a|b)*a(a|b){60}", ends),
        ("жжжж", r"\w{4}", true),
        ("жжжж", r"\w{100}", false),
        ("a", nested.as_str(), true),
        (&"K".repeat(500), &format!("(?i){}", "k".repeat(500)), true),
        ("ж", r"(?i)[\pL&&[^\p{Greek}]]", true),
        ("y", &"xy|".repeat(400), false),
        ("ж word", r".*\bword", true),
        ("a", "[", false),
    ] {
        let bound = params([("text", text(value)), ("pattern", text(pattern))]);
        let expected = Value::Bool(covers);
        // A constant kept for the statement, and one made for its row.
        answers("RETURN $text =~ $pattern AS out", &bound, &expected);
        let of_row = "UNWIND [$pattern] AS p RETURN $text =~ p AS out";
        answers(of_row, &bound, &expected);
    }
    let bound = params([("text", text("ж")), ("pattern", text(r"\w{100}"))]);
    refused("RETURN $text =~ $pattern AS out", &bound, 4 << 20);
}

/// A constant pattern is built once for the statement: over a thousand rows it
/// takes no more beside them than all that a few rows with it do.
#[test]
fn a_constant_pattern_is_held_once() {
    let held = |rows: i64, condition: &str| {
        let query = format!(
            "UNWIND range(1, $rows) AS i WITH toString(i) AS s \
             WHERE s {condition} RETURN count(*) AS out"
        );
        let bound = params([("rows", Value::Int(rows))]);
        answers(&query, &bound, &Value::Int(rows / 10))
    };
    let matching = "=~ '[0-9]*7'";
    let few = held(10, matching);
    // The same rows, kept and dropped alike, without a pattern.
    let rows = held(1000, "ENDS WITH '7'");
    let many = held(1000, matching);
    assert!(
        many <= rows + few,
        "{many} bytes held, {rows} for the rows and {few} for a few with the pattern"
    );
}

/// The map a statement writes is what it returns and what the next one reads
/// of the engine, on a node and on a relationship.
#[test]
fn a_stored_map_reads_back() {
    let bound = params([("text", Value::String("t".repeat(SHARE)))]);
    let item = "(n:Item {payload: {body: $text}})";
    let has = "(:A)-[n:HAS {payload: {body: $text}}]->(:B)";
    let size = "RETURN size(n.payload.body) AS out";
    for (create, matched) in [(item, "(n:Item)"), (has, "(:A)-[n:HAS]->(:B)")] {
        let create = format!("CREATE {create}");
        for (graph, query) in [
            ("", format!("{create} {size}")),
            (create.as_str(), format!("MATCH {matched} {size}")),
        ] {
            let ran = run_over(graph, &query, &bound, QueryBudget::new(AMPLE), |rows| {
                rows[0].get("out").cloned()
            });
            let out = ran.outcome.expect(&query);
            assert_eq!(out, Some(Value::Int(SHARE as i64)), "{query}");
        }
    }
}

/// The names of the columns a created node is bound under are charged before
/// they are made: they are the variable's name once for each property.
#[test]
fn a_created_nodes_column_names_are_charged_before_they_are_made() {
    const PROPERTIES: usize = 64;
    let variable = "v".repeat(PAYLOAD as usize / PROPERTIES);
    let properties: Vec<_> = (0..PROPERTIES).map(|i| format!("p{i}: {i}")).collect();
    let query = format!("CREATE ({variable}:Item {{{}}})", properties.join(", "));
    refused(&query, &Params::new(), PAYLOAD / 2);
    let ran = run(&query, &Params::new(), AMPLE, <[Row]>::len);
    ran.outcome.expect("there is room for every name");
    assert_eq!(ran.nodes_created, 1);
}

/// The value of one column stays charged while the next one is computed:
/// there is room for one text and not for two. Bug prevented: a row's columns
/// were charged together once all were made.
#[test]
fn a_projected_value_stays_charged_while_the_next_is_computed() {
    let bound = params([("text", Value::String("t".repeat(PAYLOAD as usize)))]);
    let query = "RETURN toUpper($text) AS a, toLower($text) AS b";
    refused(query, &bound, ONE_NOT_TWO);
    let ran = run(query, &bound, AMPLE, |rows| {
        let made = |name: &str, letter: char| {
            matches!(rows[0].get(name), Some(Value::String(text))
                if text.len() as u64 == PAYLOAD && text.chars().all(|c| c == letter))
        };
        rows.len() == 1 && made("a", 'T') && made("b", 't')
    });
    assert!(ran.outcome.as_ref().expect(query), "a wrong answer");
    assert_charged_first(query, &ran);
}

/// An item that reads the outer row of its subquery reads it where it is:
/// there is room for that row and the one copy the subquery runs beside, not
/// for a third. Bug prevented: the outer row was copied once more for the
/// item, and the subquery's copy stayed charged after it was gone.
#[test]
fn a_subquerys_item_copies_no_outer_row() {
    let graph = "CREATE (:Item {k: 1}), (:Item {k: 2})";
    let query = "WITH $big AS pad, 10 AS o \
                 RETURN COLLECT { MATCH (p:Item) RETURN p.k + o } AS out";
    let bound = params([("big", Value::String("p".repeat(PAYLOAD as usize)))]);
    let limit = 2 * PAYLOAD + PAYLOAD / 2;
    let ran = run_over(graph, query, &bound, QueryBudget::new(limit), |rows| {
        rows[0].get("out").cloned()
    });
    let Some(Value::Array(mut made)) = ran.outcome.expect(query) else {
        panic!("{query}: no list");
    };
    made.sort_by_key(Value::as_int);
    assert_eq!(made, [Value::Int(11), Value::Int(12)]);
}

/// A path of more fields than lie on the stack reads what a short one does.
#[test]
fn a_long_path_reads_to_its_end() {
    let mut nested = rmpv::Value::from(7);
    for field in ["h", "g", "f", "e", "d", "c", "b"] {
        nested = rmpv::Value::Map(vec![(field.into(), nested)]);
    }
    let bound = params([("doc", Value::Document(nested))]);
    let query = "WITH $doc AS a RETURN a.b.c.d.e.f.g.h AS out";
    answers(query, &bound, &Value::Int(7));
}

/// A list FOREACH computes is paid for before it is made.
#[test]
fn a_list_made_for_foreach_is_paid_for_before_it_is_made() {
    let query = "FOREACH (t IN [x IN $keys | x + 'y'] | CREATE (:Tag {n: size(t)}))";
    refused(query, &keys(), PAYLOAD / 2);
}

/// A long evaluation stops inside itself once the time is up, a small part
/// of its work done: nothing between two rows would stop it, for there is
/// one row.
#[test]
fn an_evaluation_stops_inside_itself_when_its_time_is_up() {
    use std::sync::atomic::{AtomicU64, Ordering};
    /// Asked for the time so often; each time it is one later.
    static ASKED: AtomicU64 = AtomicU64::new(0);
    const ITEMS: u64 = 1 << 20;
    let query = format!("RETURN size([x IN range(1, {ITEMS}) WHERE x < 0]) AS out");
    let budget =
        QueryBudget::new(AMPLE).with_deadline(16, || ASKED.fetch_add(1, Ordering::Relaxed));
    let ran = run_over("", &query, &Params::new(), budget, <[Row]>::len);
    assert!(
        matches!(
            ran.outcome,
            Err(ExecutionError::Budget(BudgetStop::Deadline))
        ),
        "{:?}",
        ran.outcome
    );
    assert!(
        ran.work_done < ITEMS / 8,
        "{} units of work done",
        ran.work_done
    );
}

/// The key of entry `at`, with no room to spare.
fn entry_key(at: usize) -> String {
    format!("{at:04}").into_boxed_str().into_string()
}

/// A map is counted for at least what the allocator gave it, however its
/// entries came, also once one is removed, and a copy is paid for at least as
/// much as it takes. A map of one leaf is counted exactly. Bug prevented: an
/// entry was counted by its own size, a tenth of what a map of one takes.
#[test]
fn a_map_is_counted_for_the_nodes_it_allocates() {
    let nothing: Arc<dyn Fn() -> u64 + Send + Sync> = Arc::new(|| 0);
    let kept = |made: &dyn Fn() -> Value| {
        let (value, held) = held_against(Arc::clone(&nothing), made);
        (value, held.kept as u64)
    };
    for len in [1, 10, 11, 12, 13, 50, 143, 144, 1_000] {
        let orders: [(&str, Vec<usize>); 3] = [
            ("ascending", (0..len).collect()),
            ("descending", (0..len).rev().collect()),
            // 1009 is prime to every length, so each entry comes once.
            ("scattered", (0..len).map(|at| at * 1_009 % len).collect()),
        ];
        for (order, entries) in orders {
            for removed in [None, Some(0), Some(len / 2), Some(len - 1)] {
                let (map, held) = kept(&|| {
                    let mut map = std::collections::BTreeMap::new();
                    for &at in &entries {
                        map.insert(entry_key(at), Value::Int(at as i64));
                    }
                    if let Some(at) = removed.filter(|_| len > 1) {
                        map.remove(&entry_key(at));
                    }
                    Value::Map(map)
                });
                let of = format!("{len} entries {order}, without {removed:?}");
                let told = map.held_bytes() - core::mem::size_of::<Value>() as u64;
                assert!(told >= held, "{of}: {held} held, {told} told");
                if len <= 10 {
                    assert_eq!(told, held, "{of}");
                }
                let (copy, held) = kept(&|| map.clone());
                let told = map.copied_bytes();
                assert!(told >= held, "{of}: copy {held} held, {told} told");
                assert_eq!(copy, map);
            }
        }
    }
}

/// Small maps selected out of a list are paid for by the nodes their copies
/// take, not by the entries alone, and a small slice of the same list is
/// answered where the large one is refused.
#[test]
fn a_slice_of_small_maps_is_paid_for_by_their_nodes() {
    let maps: Vec<Value> = (0..=ELEMENTS)
        .map(|at| Value::Map([("k".to_owned(), Value::Int(at as i64))].into()))
        .collect();
    let keys = params([("keys", Value::Array(maps.clone()))]);
    let query = format!("RETURN $keys[0..{ELEMENTS}] AS out");
    answers(&query, &keys, &Value::Array(maps[..ELEMENTS].to_vec()));
    // Each takes a node of more than half a KiB.
    let limit = (ELEMENTS / 2) as u64 * 1_024;
    refused(&query, &keys, limit);
    let few = Value::Array(maps[..2].to_vec());
    answers_within(limit, "RETURN $keys[0..2] AS out", &keys, &few);
}

/// `query` gives `rows` rows of `columns` columns within `room` and is
/// refused within `short`, paid for before they are held either way.
fn rows_are_paid_for(query: &str, (rows, columns): (usize, usize), room: u64, short: u64) {
    let none = Params::new();
    let ran = run(query, &none, room, |made| {
        made.len() == rows && made.iter().all(|row| row.len() == columns)
    });
    assert!(ran.outcome.as_ref().expect(query), "{query}: wrong rows");
    assert_charged_first(query, &ran);
    refused(query, &none, short);
}

/// Many rows of one narrow column are paid for by the node each row has. Bug
/// prevented: two thousand of them passed a limit they are twice as large as.
#[test]
fn many_narrow_rows_are_paid_for_by_their_nodes() {
    let query = "UNWIND range(1, 2000) AS i RETURN i";
    rows_are_paid_for(query, (2_000, 1), 8 << 20, 1 << 20);
}

/// A row that grows past one tree node and is narrowed again is paid for all
/// the way: at eleven columns, at twelve, and at eleven after them.
#[test]
fn rows_past_one_tree_node_and_back_are_paid_for() {
    let first = (2..=11).map(|at| format!("{at} AS c{at}"));
    let first = first.collect::<Vec<_>>().join(", ");
    let eleven = (1..=11).map(|at| format!("c{at}"));
    let eleven = eleven.collect::<Vec<_>>().join(", ");
    let query = format!(
        "UNWIND range(1, 300) AS c1 WITH c1, {first} \
         WITH {eleven}, 12 AS c12 WITH {eleven} RETURN {eleven}"
    );
    rows_are_paid_for(&query, (300, 11), 16 << 20, 1 << 19);
}

/// The properties of a relationship are paid for before they are decoded, for
/// a hop that binds it and for one that judges it on the way. Bug prevented:
/// the stored list was decoded first and only its columns were asked for.
#[test]
fn relationship_properties_are_paid_for_before_they_are_decoded() {
    let graph = "CREATE (:Item {i: 1})-[:HAS {k: 1, text: $big}]->(:Tag {n: 1})";
    let bound = params([("big", Value::String("t".repeat(PAYLOAD as usize)))]);
    let limit = PAYLOAD / 2;
    for query in [
        "MATCH (:Item)-[r:HAS]->(:Tag) RETURN size(r.text) AS out",
        "MATCH (:Item)-[r:HAS {k: 1}]->(:Tag) RETURN size(r.text) AS out",
    ] {
        let ran = run_over(graph, query, &bound, QueryBudget::new(AMPLE), |rows| {
            rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(PAYLOAD as i64))
        });
        assert!(
            ran.outcome.as_ref().expect(query),
            "{query}: a wrong answer"
        );
        assert_charged_first(query, &ran);
        let ran = run_over(graph, query, &bound, QueryBudget::new(limit), <[Row]>::len);
        assert!(
            matches!(
                ran.outcome,
                Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
            ),
            "{query}: {:?}",
            ran.outcome
        );
        let held = ran.held.transient as u64;
        assert!(held <= limit + HANDLES, "{query}: {held} held of {limit}");
        assert_charged_first(query, &ran);
    }
}

/// What a traversal keeps of a node with many neighbours is paid for before
/// it grows: the nodes a shortest path was searched over, the routes bound to
/// a path variable and the sets of a walk that wants each target once. Bug
/// prevented: the search made its queue and its map of predecessors first,
/// and paid for the nodes found and not for the tables they were in; and a
/// walk gave back the payment for its tables before it let go of them.
#[test]
fn a_wide_traversal_is_paid_for_before_it_grows() {
    use coordinode_storage::engine::partition::Partition;
    const WIDE: i64 = 4_096;
    // The store folds a list its commits added to one by one on every read,
    // and its cache takes each record read from a table, growing as it does:
    // neither is a statement's, so the lists are folded, and all of it is in
    // tables and read, before it.
    let settled = |engine: &StorageEngine| {
        engine.persist().unwrap();
        engine.major_compact(Partition::Adj).unwrap();
        for part in [Partition::Node, Partition::Adj] {
            for entry in engine.prefix_scan(part, b"").unwrap() {
                let (key, _) = entry.into_inner().unwrap();
                engine.get(part, &key).unwrap();
            }
        }
    };
    let over = |graph: &str, query: &str, limit: u64, look: &dyn Fn(&[Row]) -> bool| {
        let none = Params::new();
        let beside = Beside {
            live: None,
            fill: Some(&settled),
        };
        let planned = (query, plan_of(query, &none));
        run_beside(beside, graph, planned, &none, QueryBudget::new(limit), look)
    };
    let graph = format!(
        "CREATE (h:Hub), (g:Goal) WITH h, g UNWIND range(1, {WIDE}) AS i \
         CREATE (h)-[:LINK]->(:Spoke {{i: i}})-[:LINK]->(g)"
    );
    for (query, expected, limit) in [
        (
            "MATCH (h:Hub), (g:Goal) MATCH p = shortestPath((h)-[:LINK*..3]->(g)) \
             RETURN length(p) AS out",
            2,
            256 << 10,
        ),
        (
            "MATCH p = (h:Hub)-[:LINK]->(s) RETURN sum(length(p)) AS out",
            WIDE,
            1 << 20,
        ),
        (
            "MATCH p = (h:Hub)-[:LINK*1..2]->(s) RETURN sum(length(p)) AS out",
            3 * WIDE,
            1 << 20,
        ),
        (
            "MATCH (h:Hub)-[:LINK*1..2]->(s) RETURN count(DISTINCT s) AS out",
            WIDE + 1,
            256 << 10,
        ),
    ] {
        let ample = over(&graph, query, AMPLE, &|rows| {
            rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(expected))
        });
        assert!(
            ample.outcome.as_ref().expect(query),
            "{query}: a wrong answer"
        );
        assert_charged_first(query, &ample);

        let short = over(&graph, query, limit, &|rows| rows.is_empty());
        assert!(
            matches!(
                short.outcome,
                Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
            ),
            "{query}: {:?}",
            short.outcome
        );
        let held = short.held.transient as u64;
        assert!(held <= limit + HANDLES, "{query}: {held} held of {limit}");
        assert_charged_first(query, &short);
    }
}

/// A filter with a large bound value is lent to what looks for a table key
/// in it, and paid for where the scan under a LIMIT gets a copy. Bug
/// prevented: both had the value copied with the plan and not paid for.
#[test]
fn a_bound_value_in_a_filter_is_not_copied_unpaid() {
    let graph = "CREATE (:Doc {k: 1, t: 'a'}), (:Doc {k: 1, t: 'b'})";
    let given = params([("text", Value::String("x".repeat(PAYLOAD as usize)))]);
    for (query, expected, copies) in [
        (
            "MATCH (n:Doc) WHERE n.t = $text RETURN count(n) AS out",
            0,
            0,
        ),
        (
            "MATCH (n:Doc) WHERE n.t <> $text RETURN n.k AS out LIMIT 1",
            1,
            1,
        ),
    ] {
        let limit = copies * PAYLOAD + PAYLOAD / 2;
        let ran = run_over(graph, query, &given, QueryBudget::new(limit), |rows| {
            rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(expected))
        });
        assert!(
            ran.outcome.as_ref().expect(query),
            "{query}: a wrong answer"
        );
        assert_charged_first(query, &ran);
        if copies > 0 {
            let short = QueryBudget::new(limit - PAYLOAD);
            let short = run_over(graph, query, &given, short, <[Row]>::len);
            assert!(
                matches!(
                    short.outcome,
                    Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
                ),
                "{query}: {:?}",
                short.outcome
            );
            assert_charged_first(query, &short);
        }
    }
}

/// The node a MERGE looks for and creates takes the value bound in its
/// pattern from the plan: each copy made, for the row and for the record, is
/// paid for before it is, and too little room for one creates nothing. The
/// target of a relationship, of MERGE and of MERGE ALL, a node alone, and one
/// matched through an index of its property. Bug prevented: the pattern was
/// copied whole first, its bound value with it, past the budget.
#[test]
fn a_merged_node_takes_its_bound_value_from_the_plan() {
    use coordinode_query::index::{
        GenerationId, IndexDescriptor, IndexId, IndexRegistry, IndexState,
    };
    let given = params([("text", Value::String("x".repeat(PAYLOAD as usize)))]);
    let hub = "CREATE (:Hub {id: 1})";
    let found = "CREATE (:Hub {id: 1}), (:Doc {t: $text})";
    let registry = IndexRegistry::new();
    let mut by_text = IndexDescriptor::btree("doc_t", "Doc", "t")
        .bind(IndexId::from_raw(1), GenerationId::from_raw(1));
    by_text.state = IndexState::Ready;
    registry.register_in_memory(by_text);

    let to_doc = "MERGE (a:Hub {id: 1})-[r:LINKS]->(b:Doc {t: $text}) RETURN size(b.t) AS out";
    let all = "MERGE ALL (a:Hub {id: 1})-[r:LINKS]->(b:Doc {t: $text}) RETURN size(b.t) AS out";
    let alone = "MERGE (n:Doc {t: $text}) RETURN size(n.t) AS out";
    let from_doc = "MERGE (a:Doc {t: $text})-[r:LINKS]->(b:Hub {id: 1}) RETURN size(a.t) AS out";
    for (query, indexed) in [
        (to_doc, false),
        (all, false),
        (alone, false),
        (alone, true),
        (from_doc, true),
    ] {
        let plan = || {
            let mut plan = plan_of(query, &given);
            if indexed {
                plan.root = optimize_index_selection(plan.root, &registry);
            }
            let explain = plan.explain();
            assert_eq!(
                explain.contains("IndexScan("),
                indexed,
                "{query}: {explain}"
            );
            plan
        };
        for (graph, created) in [(hub, 1), (found, 0)] {
            let ample = QueryBudget::new(AMPLE);
            let ran = run_plan(graph, (query, plan()), &given, ample, |rows| {
                rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(PAYLOAD as i64))
            });
            assert!(
                ran.outcome.as_ref().expect(query),
                "{query}: a wrong answer"
            );
            assert_eq!(ran.nodes_created, created, "{query} over {graph}");
            assert_charged_first(query, &ran);
        }
        // Room for no copy of the value at all.
        let short = QueryBudget::new(PAYLOAD / 2);
        let short = run_plan(hub, (query, plan()), &given, short, <[Row]>::len);
        assert!(
            matches!(
                short.outcome,
                Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
            ),
            "{query}: {:?}",
            short.outcome
        );
        assert_eq!(short.nodes_created, 0, "{query}: a node of a refused MERGE");
        assert_charged_first(query, &short);
    }
}

/// The name of a count answered from the label's counter is paid for before
/// the row that holds it is made. Bug prevented: the row and its list were
/// made first and charged after.
#[test]
fn a_counted_column_is_paid_for_before_its_row_is_made() {
    use coordinode_query::planner::apply_node_count_from_counter;

    let alias = "n".repeat(PAYLOAD as usize);
    let query = format!("MATCH (n:Project) RETURN count(n) AS {alias}");
    let plan = || {
        let mut plan = plan_of(&query, &Params::new());
        plan.root = apply_node_count_from_counter(plan.root, &|_| true);
        assert!(plan.explain().contains("NodeCountFromCounter("));
        plan
    };
    let counted = |limit: u64| {
        let graph = "CREATE (:Project), (:Project), (:Other)";
        let budget = QueryBudget::new(limit);
        let planned = ("a counted label", plan());
        run_plan(graph, planned, &Params::new(), budget, |rows| {
            let [row] = rows else { return false };
            row.len() == 1 && row.get(&alias) == Some(&Value::Int(2))
        })
    };
    let ample = counted(AMPLE);
    assert!(ample.outcome.as_ref().expect("room"), "a wrong answer");
    assert_charged_first("a counted label", &ample);
    let short = counted(PAYLOAD / 2);
    assert_refused_unmade("a counted label", &short, PAYLOAD / 2);
}

/// Refused for memory, with no more held than the limit and nothing unpaid.
fn assert_refused_unmade<T: std::fmt::Debug>(query: &str, ran: &Ran<T>, limit: u64) {
    assert!(
        matches!(
            ran.outcome,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "{query}: {:?}",
        ran.outcome
    );
    let held = ran.held.transient as u64;
    assert!(held <= limit + HANDLES, "{query}: {held} bytes held");
    assert_charged_first(query, ran);
}

/// `query` over `live` and `graph` answers as `right` says given the room, is
/// refused whole within `limit`, and pays before it holds either way.
fn listed_within_the_budget(
    live: Option<&Live>,
    graph: &str,
    query: &str,
    limit: u64,
    right: impl Fn(&[Row]) -> bool,
) {
    let run = |limit: u64| {
        let plan = plan_of(query, &Params::new());
        let budget = QueryBudget::new(limit);
        let beside = Beside { live, fill: None };
        run_beside(beside, graph, (query, plan), &Params::new(), budget, &right)
    };
    let ample = run(AMPLE);
    assert!(
        ample.outcome.as_ref().expect(query),
        "{query}: a wrong answer"
    );
    assert_charged_first(query, &ample);
    assert_refused_unmade(query, &run(limit), limit);
}

fn transaction(n: u32) -> TransactionId {
    let mut bytes = [0; 16];
    bytes[..4].copy_from_slice(&n.to_le_bytes());
    TransactionId::from_raw(bytes)
}

/// A trigger's body is paid for while it is read, decoded and answered with.
/// Bug prevented: every definition was read into a list, decoded and copied
/// again with nothing charged.
#[test]
fn listed_triggers_are_paid_for_before_they_are_read() {
    let note = "x".repeat(PAYLOAD as usize);
    let graph = format!(
        "CREATE TRIGGER audit ON :User CREATE AFTER COMMIT EXECUTE CREATE (:Log {{note: '{note}'}})"
    );
    // Room for the body once, not for it as read and as decoded.
    for limit in [PAYLOAD / 2, ONE_NOT_TWO] {
        listed_within_the_budget(None, &graph, "SHOW TRIGGERS", limit, |rows| {
            let [row] = rows else { return false };
            let body = row.get("body_source");
            matches!(body, Some(Value::String(body)) if body.contains(&note))
                && row.get("name") == Some(&Value::String("audit".into()))
                && row.get("events") == Some(&Value::String("CREATE".into()))
        });
    }
}

/// A search of a text index of a label no node carries, the catalog having
/// never heard of it, reads no record the index names: it answers no row with
/// less room than the record takes. Bug prevented: the record was read, and
/// its charge went back before it was freed.
#[test]
fn a_text_search_of_an_unheard_label_reads_no_record() {
    use coordinode_query::index::selection::Held as Holds;
    use coordinode_query::index::{TextIndexConfig, TextIndexRegistry};
    use coordinode_query::planner::apply_text_index_scan_access_path;
    let query = "MATCH (n:unheard) WHERE text_match(n.body, 'needle') RETURN size(n.pad) AS out";

    let fixture = coordinode_test_fixtures::engine_for_logic();
    let engine: &StorageEngine = &fixture.engine;
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let allocator = NodeIdAllocator::new(0);
    let procedures = ProcedureRegistry::with_builtins();
    let mut interner = FieldInterner::new();
    let ample = Arc::new(QueryBudget::new(AMPLE));
    let mut ctx = context(
        engine,
        &oracle,
        &mut interner,
        &allocator,
        &procedures,
        recorded_shapes(),
        &ample,
    );
    let pad = params([("pad", Value::String("p".repeat(PAYLOAD as usize)))]);
    let graph = "CREATE (n:Doc {body: 'a needle', pad: $pad}) RETURN n AS out";
    let created = execute(&plan_of(graph, &pad), &mut ctx).expect("the document");
    let Some(Value::Int(id)) = created[0].get("out") else {
        panic!("no node in {created:?}");
    };

    let dir = tempfile::tempdir().unwrap();
    let texts = TextIndexRegistry::new(dir.path());
    let descriptor = IndexDescriptor::text(
        "doc_body",
        "unheard",
        vec!["body".to_owned()],
        TextIndexConfig::default(),
    );
    texts
        .register(descriptor.bind(IndexId::from_raw(1), GenerationId::from_raw(1)))
        .unwrap();
    let text = ("body".to_owned(), "a needle".to_owned());
    let document = (id.cast_unsigned(), HashMap::from([text]));
    let filled = texts.with_index("unheard", "body", |index, holds| {
        index.apply_changes(&[document], &[])?;
        *holds = Holds::built(None);
        Ok(())
    });
    assert_eq!(filled, Ok(Some(())));

    let mut plan = plan_of(query, &Params::new());
    plan.root = apply_text_index_scan_access_path(plan.root, &texts);
    let shown = plan.explain();
    assert!(shown.contains("TextIndexScan"), "{shown}");
    for limit in [AMPLE, PAYLOAD / 2] {
        let budget = Arc::new(QueryBudget::new(limit));
        let mut ctx = context(
            engine,
            &oracle,
            &mut interner,
            &allocator,
            &procedures,
            recorded_shapes(),
            &budget,
        );
        ctx.text_index_registry = Some(&texts);
        let read = Arc::clone(&budget);
        let (outcome, held) = held_against(Arc::new(move || read.memory_used()), || {
            execute_no_commit(&plan, &mut ctx).map(|rows| rows.len())
        });
        // The search itself reads its index in memory of its own.
        let unpaid = held.over.map_or(0, |(_, held, paid)| held as u64 - paid);
        eprintln!("limit {limit}: {outcome:?}, {unpaid} bytes unpaid at most");
        assert!(
            unpaid < PAYLOAD / 2,
            "limit {limit}: {unpaid} bytes held unpaid"
        );
        assert_eq!(outcome.expect(query), 0, "limit {limit}");
    }
}

/// One store that statements run on one after another.
struct OneStore {
    fixture: coordinode_test_fixtures::EngineFixture,
    interner: FieldInterner,
    allocator: NodeIdAllocator,
    oracle: TimestampOracle,
    procedures: ProcedureRegistry,
}

impl OneStore {
    /// One that keeps all it holds in memory, where a read finds it: a block
    /// read from a table stands in the store's cache, which has a bound of its
    /// own.
    fn new() -> Self {
        Self::over(coordinode_test_fixtures::engine_unflushed())
    }

    fn over(fixture: coordinode_test_fixtures::EngineFixture) -> Self {
        Self {
            fixture,
            interner: FieldInterner::new(),
            allocator: NodeIdAllocator::new(0),
            oracle: TimestampOracle::resume_from(Timestamp::from_raw(1)),
            procedures: ProcedureRegistry::with_builtins(),
        }
    }

    /// Run `body` in a transaction of its own, begun now, within `limit`. Its
    /// commit writes no table: a durable one would, there being no journal.
    fn within<T>(&mut self, limit: u64, body: impl FnOnce(&mut ExecutionContext<'_>) -> T) -> T {
        let mut ctx = context(
            &self.fixture.engine,
            &self.oracle,
            &mut self.interner,
            &self.allocator,
            &self.procedures,
            recorded_shapes(),
            &Arc::new(QueryBudget::new(limit)),
        );
        ctx.write_concern = WriteConcern::memory();
        body(&mut ctx)
    }

    fn commit(&mut self, query: &str, params: &Params) -> Vec<Row> {
        self.within(AMPLE, |ctx| {
            execute(&plan_of(query, params), ctx).expect(query)
        })
    }

    /// `query` answers one row with `expected` in column `out` within
    /// `limit`, charged before it is held.
    fn answers(&mut self, query: &str, params: &Params, limit: u64, expected: i64) -> Ran<bool> {
        let ran = self.counts(query, params, limit, expected);
        assert_charged_first(query, &ran);
        ran
    }

    /// `query` answers one row with `expected` in column `out` within
    /// `limit`.
    fn counts(&mut self, query: &str, params: &Params, limit: u64, expected: i64) -> Ran<bool> {
        let plan = plan_of(query, params);
        let ran = self.within(limit, |ctx| {
            measured((query, &plan), ctx, |rows| {
                rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(expected))
            })
        });
        assert!(
            ran.outcome.as_ref().expect(query),
            "{query}: a wrong answer"
        );
        ran
    }
}

/// A hub links to a `:Goal` of a [`PAYLOAD`] and to `others` without one. The
/// count of its goals reads them, and that of its targets of a label nothing
/// carries, the catalog having never heard of it, answers 0 with less room
/// than the property takes.
fn targets_of_an_unheard_label_are_not_read(others: i64) {
    let mut store = OneStore::new();
    let pad = params([("pad", Value::String("p".repeat(PAYLOAD as usize)))]);
    let graph = format!(
        "CREATE (h:Hub)-[:LINK]->(:Goal {{pad: $pad}}) WITH h UNWIND range(1, {others}) AS i \
         CREATE (h)-[:LINK]->(:Goal {{i: i}}) RETURN id(h) AS out"
    );
    let created = store.commit(&graph, &pad);
    // The hub is read by its id: a scan for it would read the goals as well,
    // and be what the limit refuses.
    let hub = params([("hub", created[0].get("out").expect("the hub").clone())]);
    let goals = "MATCH (h:Hub) WHERE id(h) = $hub MATCH (h)-[:LINK]->(g:Goal) \
                 RETURN count(g) AS out";
    // The store gathers a long list of relationships in memory of its own.
    let read = match others {
        1 => OneStore::answers,
        _ => OneStore::counts,
    };
    let ran = read(&mut store, goals, &hub, AMPLE, others + 1);
    assert!(ran.peak_charged >= PAYLOAD, "the goals were not read");
    let unheard = "MATCH (h:Hub) WHERE id(h) = $hub MATCH (h)-[:LINK]->(g:unheard) \
                   RETURN count(g) AS out";
    let ran = read(&mut store, unheard, &hub, PAYLOAD / 2, 0);
    assert!(
        (ran.held.transient as u64) < PAYLOAD / 2,
        "{} bytes held, the property takes {PAYLOAD}",
        ran.held.transient
    );
}

/// A relationship to a node whose wanted label nothing carries gives no row,
/// and the node is not read for it. Bug prevented: the node was read before
/// the label was looked up, and its charge went back before it was freed.
#[test]
fn a_target_without_the_label_is_not_read() {
    targets_of_an_unheard_label_are_not_read(1);
}

/// As [`a_target_without_the_label_is_not_read`], with targets enough for
/// several workers to read them. Bug prevented: each worker read its targets
/// before it looked up the label.
#[test]
fn several_workers_read_no_target_without_the_label() {
    let threshold = AdaptiveConfig::default().parallel_threshold as i64;
    targets_of_an_unheard_label_are_not_read(threshold);
}

/// Bytes of a value longer than any made of a [`PAYLOAD`]: a request of as many
/// tells which value was refused.
const WIDE: u64 = 4 * PAYLOAD;

/// `attempt` with room for half a [`PAYLOAD`], then for one more each time,
/// until it answers. Wherever it is refused, all it made and has not freed is
/// charged for, what it leaves in its context and the way back included. One of
/// the refusals is of `refused` bytes or more beside `held` charged already:
/// the one the caller is after.
fn pays_until_it_answers(
    query: &str,
    (refused, held): (u64, u64),
    mut attempt: impl FnMut(u64) -> Ran<bool>,
) {
    let mut met = false;
    for step in 0..64 {
        let limit = step * PAYLOAD + PAYLOAD / 2;
        let ran = attempt(limit);
        if let Some((event, whole, charged)) = ran.held.whole_over {
            assert!(
                whole as u64 <= charged + HANDLES,
                "{query}, limit {limit}: {whole} bytes held of {charged} charged at event {event}"
            );
        }
        match ran.outcome {
            Ok(right) => {
                assert!(right, "{query}: a wrong answer");
                assert!(met, "{query}: never refused {refused} bytes beside {held}");
                return;
            }
            Err(ExecutionError::Budget(BudgetStop::Memory {
                requested, used, ..
            })) => met |= requested >= refused && used >= held,
            Err(other) => panic!("{query}, limit {limit}: {other:?}"),
        }
    }
    panic!("{query}: refused every time");
}

/// The row lent to the right side of a join inside a subquery is freed before
/// what pays for it when the right side is refused the node it reads. Bug
/// prevented: the charge went back first, with the row still lent.
#[test]
fn a_row_lent_to_a_refused_join_is_freed_before_its_charge() {
    let mut store = OneStore::new();
    let bound = params([
        ("text", Value::String("t".repeat(PAYLOAD as usize))),
        ("body", Value::String("b".repeat(WIDE as usize))),
    ]);
    store.commit(
        "CREATE (:Item {k: 1}), (:Item {k: 2}), (:Page {k: 1, body: $body})",
        &bound,
    );
    // The page is read by the right side alone, once for each item: its filter
    // reads the item. The subquery's own row is lent beside the item's.
    let query = "WITH $text AS t \
                 RETURN COUNT { MATCH (a:Item), (b:Page {k: a.k}) \
                                WHERE size(b.body) > size(t) } AS out";
    let plan = plan_of(query, &bound);
    pays_until_it_answers(query, (WIDE, PAYLOAD), |limit| {
        store.within(limit, |ctx| {
            measured((query, &plan), ctx, |rows| {
                rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(1))
            })
        })
    });
}

/// As [`a_row_lent_to_a_refused_join_is_freed_before_its_charge`], for a join
/// that looks up a temporal node by a key of the row: the lookup is refused the
/// node it finds.
#[test]
fn a_row_lent_to_a_refused_lookup_is_freed_before_its_charge() {
    let names = UniqueNames::new();
    let bound = params([
        ("text", Value::String("t".repeat(PAYLOAD as usize))),
        ("body", Value::String("b".repeat(WIDE as usize))),
    ]);
    names.commit_with(
        "CREATE (:Item {name: 'nobody', body: $body, valid_from: 1}), \
                (:Seat {taker: 'nobody', body: $text})",
        &bound,
    );
    // The row comes from a scan, which pays for its text once. One made of
    // another row stays paid for as both until the statement ends, and that
    // would cover the copy lent.
    let query = "MATCH (a:Seat) MATCH (b:Item {name: a.taker}) \
                 RETURN size(a.body) + size(b.body) AS out";
    let mut plan = plan_of(query, &bound);
    plan.root = optimize_index_selection(plan.root, &names.indexes);
    assert!(
        format!("{:?}", plan.root).contains("IndexScan"),
        "the item is not looked up"
    );
    let both = Value::Int((PAYLOAD + WIDE) as i64);
    pays_until_it_answers(query, (WIDE, PAYLOAD), |limit| {
        names.begin(&Arc::new(QueryBudget::new(limit)), |ctx| {
            measured((query, &plan), ctx, |rows| {
                rows.len() == 1 && rows[0].get("out") == Some(&both)
            })
        })
    });
}

/// The node a clone is made from is freed before what pays for it when the
/// clone is refused what is set on it, the last thing done while that node is
/// held. Bug prevented: its charge went back first.
#[test]
fn a_node_a_refused_clone_read_is_freed_before_its_charge() {
    let mut store = OneStore::new();
    let bound = params([
        ("body", Value::String("b".repeat(PAYLOAD as usize))),
        ("note", Value::String("n".repeat(WIDE as usize))),
    ]);
    store.commit("CREATE (:User {body: $body})", &bound);
    let query = "MATCH (a:User) CLONE NODE a AS b SET b.note = $note \
                 RETURN size(b.body) + size(b.note) AS out";
    let plan = plan_of(query, &bound);
    let whole = Value::Int((PAYLOAD + WIDE) as i64);
    pays_until_it_answers(query, (WIDE, PAYLOAD), |limit| {
        store.within(limit, |ctx| {
            measured((query, &plan), ctx, |rows| {
                rows.len() == 1 && rows[0].get("out") == Some(&whole)
            })
        })
    });
}

/// The key a worker reads relationships by takes as much as the name of their
/// type is long, twice that when all of it is escaped, and is paid for before
/// it is made: a statement without room for it is refused just that, whether
/// its transaction has changed anything or not, and one with room answers. Bug
/// prevented: the key was made with nothing paid for it.
#[test]
fn a_relationship_key_is_paid_for_by_the_worker_that_makes_it() {
    use coordinode_core::graph::edge::edgeprop_instance_key_len;
    const TARGETS: i64 = 4;
    const STEP: u64 = 8 << 10;
    let named = ":\u{1}".repeat(10_000);
    // Room for a version after the pair, which any type may turn out to have.
    let key = edgeprop_instance_key_len(&named, 8) as u64;
    let mut store = OneStore::new();
    let none = Params::new();
    let graph = format!(
        "CREATE (h:Hub) WITH h UNWIND range(1, {TARGETS}) AS i \
         CREATE (h)-[:`{named}` {{weight: 1}}]->(:Goal {{i: i}})"
    );
    store.commit(&graph, &none);
    let read = format!("MATCH (:Hub)-[r:`{named}`]->(g:Goal) RETURN sum(r.weight) AS out");
    let read = plan_of(&read, &none);
    let change = plan_of("MATCH (g:Goal {i: 1}) SET g.seen = 7", &none);
    for change in [None, Some(&change)] {
        let changed = change.is_some();
        let mut refused_the_key = false;
        let mut attempt = |limit| {
            store.within(limit, |ctx| {
                // One worker reads all of them, beside the transaction.
                ctx.adaptive.parallel_threshold = 1;
                ctx.adaptive.parallel_chunk_size = TARGETS as usize;
                if let Some(change) = change {
                    execute_no_commit(change, ctx)?;
                }
                execute_no_commit(&read, ctx).map(|rows| rows[0].get("out").cloned())
            })
        };
        let answered = (0..256).find_map(|step| match attempt(step * STEP) {
            Ok(out) => Some(out),
            Err(ExecutionError::Budget(BudgetStop::Memory { requested, .. })) => {
                refused_the_key |= requested == key;
                None
            }
            Err(other) => panic!("changed {changed}, step {step}: {other:?}"),
        });
        assert_eq!(answered, Some(Some(Value::Int(TARGETS))), "{changed}");
        assert!(refused_the_key, "changed {changed}: {key} bytes never paid");
    }
}

/// `attempt` with 8 KiB more each time, from none, until it answers: what it
/// answers, and the bytes each attempt before was refused.
fn refusals_until_it_answers<T>(
    mut attempt: impl FnMut(u64) -> Result<T, ExecutionError>,
) -> (T, Vec<u64>) {
    const STEP: u64 = 8 << 10;
    let mut refused = Vec::new();
    for step in 0..256 {
        match attempt(step * STEP) {
            Ok(out) => return (out, refused),
            Err(ExecutionError::Budget(BudgetStop::Memory { requested, .. })) => {
                refused.push(requested);
            }
            Err(other) => panic!("step {step}: {other:?}"),
        }
    }
    panic!("refused every time: {refused:?}");
}

/// The key of an adjacency list takes as much as the name of its type is long,
/// twice that when all of it is escaped, and is paid for before it is made,
/// whichever way the relationships are followed. It is weighed as it is made: a
/// statement without room for it is refused the keys of the type's definition
/// first, which take more. No property of a relationship is read. Bug
/// prevented: the key was made with nothing paid for it, in a buffer that grew
/// past the length of an escaped name.
#[test]
fn the_key_of_an_adjacency_list_is_paid_for_before_it_is_made() {
    const TARGETS: i64 = 4;
    let named = ":\u{1}".repeat(14_000);
    // Every character of the name is escaped.
    let key = 2 * named.len() as u64;
    // The store looks a list up by a copy of its key, which is its own.
    let allowed = key + HANDLES;
    let mut store = OneStore::new();
    let none = Params::new();
    let graph = format!(
        "CREATE (h:Hub) WITH h UNWIND range(1, {TARGETS}) AS i \
         CREATE (h)-[:`{named}`]->(:Goal {{i: i}})"
    );
    store.commit(&graph, &none);
    // The walk starts from the node written first.
    for (pattern, way) in [
        ("(:Hub)-[:NAMED]->(g:Goal)", "Outgoing"),
        ("(g:Goal)<-[:NAMED]-(:Hub)", "Incoming"),
        ("(g:Goal)-[:NAMED]-(:Hub)", "Both"),
        ("(:Hub)-[:NAMED*1..2]->(g:Goal)", "Outgoing"),
    ] {
        let query = format!("MATCH {pattern} RETURN count(g) AS out");
        let plan = plan_of(&query.replace("NAMED", &format!("`{named}`")), &none);
        let shown = format!("{:?}", plan.root);
        assert!(shown.contains(&format!("direction: {way}")), "{query}");
        let ran = store.within(AMPLE, |ctx| {
            measured((&query, &plan), ctx, |rows| rows[0].get("out").cloned())
        });
        assert_eq!(
            ran.outcome.as_ref().expect(&query),
            &Some(Value::Int(TARGETS)),
            "{query}"
        );
        let over = ran.held.over;
        assert!(
            over.is_none_or(|(_, held, charged)| held as u64 <= charged + allowed),
            "{pattern}: event, held, charged {over:?}"
        );
    }
}

/// Workers take no room for the key of a type the pattern names and nothing was
/// crossed by, however long its name is beside that of the type followed. Bug
/// prevented: each paid for the longest key of all the types named.
#[test]
fn a_type_nothing_was_crossed_by_takes_no_room_for_its_key() {
    use coordinode_core::graph::edge::{edgeprop_instance_key_len, edgeprop_key_len};
    const TARGETS: i64 = 4;
    let unmet = ":\u{1}".repeat(10_000);
    // With the room for a version after the pair, and without.
    let keys = [
        edgeprop_key_len(&unmet) as u64,
        edgeprop_instance_key_len(&unmet, 8) as u64,
    ];
    let mut store = OneStore::new();
    let none = Params::new();
    let graph = format!(
        "CREATE (h:Hub) WITH h UNWIND range(1, {TARGETS}) AS i \
         CREATE (h)-[:KNOWS {{weight: 1}}]->(:Goal {{i: i}})"
    );
    store.commit(&graph, &none);
    let query = format!("MATCH (:Hub)-[r:KNOWS|`{unmet}`]->(g:Goal) RETURN sum(r.weight) AS out");
    let plan = plan_of(&query, &none);
    let (answered, refused) = refusals_until_it_answers(|limit| {
        store.within(limit, |ctx| {
            ctx.adaptive.parallel_threshold = 1;
            let rows = execute_no_commit(&plan, ctx)?;
            let in_parallel = ctx.warnings.iter().any(|told| told.contains("parallel"));
            Ok((rows[0].get("out").cloned(), in_parallel))
        })
    });
    assert_eq!(answered, (Some(Value::Int(TARGETS)), true));
    assert!(
        !refused.iter().any(|asked| keys.contains(asked)),
        "one of {keys:?} bytes asked for: {refused:?}"
    );
}

/// Workers build a row for each relationship of a type that keeps several
/// between two nodes, beside those of a type that keeps one.
#[test]
fn workers_read_every_relationship_of_a_pair() {
    const TARGETS: i64 = 4;
    let mut store = OneStore::new();
    let none = Params::new();
    for statement in [
        "CREATE EDGE TYPE TOLD WITH (k: STRING NOT NULL, weight: INT) DISCRIMINATED BY (k)"
            .to_owned(),
        format!(
            "CREATE (h:Hub) WITH h UNWIND range(1, {TARGETS}) AS i \
             CREATE (h)-[:LINK {{weight: 1}}]->(:Goal {{i: i}})"
        ),
        "MATCH (h:Hub), (g:Goal) CREATE (h)-[:TOLD {k: 'one', weight: 10}]->(g), \
         (h)-[:TOLD {k: 'two', weight: 100}]->(g)"
            .to_owned(),
    ] {
        store.commit(&statement, &none);
    }
    let query = "MATCH (:Hub)-[r:LINK|TOLD]->(g:Goal) RETURN sum(r.weight) AS out";
    let plan = plan_of(query, &none);
    store.within(AMPLE, |ctx| {
        ctx.adaptive.parallel_threshold = 1;
        let rows = execute_no_commit(&plan, ctx).expect(query);
        assert_eq!(rows[0].get("out"), Some(&Value::Int(111 * TARGETS)));
        let in_parallel = ctx.warnings.iter().any(|told| told.contains("parallel"));
        assert!(in_parallel, "no worker built the rows");
    });
}

/// What a value put at a path of a document is made of is freed before what
/// pays for it, at whichever copy the write is refused, that of the value
/// beside the value itself among them. Bug prevented: the change lived on
/// unpaid once its operand was refused.
#[test]
fn a_value_put_in_a_document_is_paid_for_until_it_is_staged() {
    let (mut store, bound) = batch_of_two_ops();
    pays_for_a_document_write(
        &mut store,
        "MATCH (n:Batch) SET n.body.note = $text RETURN 1 AS out",
        &bound,
    );
}

/// As [`a_value_put_in_a_document_is_paid_for_until_it_is_staged`], for a
/// member of a list whose own members stand in any order, removed as it is
/// stored. The other member stays. Bug prevented: the member written lived on
/// beside the one found, unpaid once the operand was made.
#[test]
fn a_member_pulled_from_a_document_is_paid_for_until_it_is_staged() {
    let (mut store, bound) = batch_of_two_ops();
    let pull = "MATCH (n:Batch) SET doc_pull(n.body.ops, $member) RETURN 1 AS out";
    pays_for_a_document_write(&mut store, pull, &bound);
    store.commit(pull, &bound);
    let left = store.commit("MATCH (n:Batch) RETURN n.body.ops = $left AS out", &bound);
    assert_eq!(left.len(), 1);
    assert_eq!(left[0].get("out"), Some(&Value::Bool(true)));
}

/// `query` changes the one batch and returns 1, paid for at every limit.
fn pays_for_a_document_write(store: &mut OneStore, query: &str, bound: &Params) {
    let plan = plan_of(query, bound);
    pays_until_it_answers(query, (PAYLOAD, PAYLOAD), |limit| {
        store.within(limit, |ctx| {
            measured((query, &plan), ctx, |rows| {
                rows.len() == 1 && rows[0].get("out") == Some(&Value::Int(1))
            })
        })
    });
}

/// A batch whose document lists two ops, the first with a text of a
/// [`PAYLOAD`], and what the document writes name: that `text`, the first op
/// as `member`, its reads the other way round, and the list `left` without it.
fn batch_of_two_ops() -> (OneStore, Params) {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    let mut store = OneStore::new();
    let mut batch = LabelSchema::new_node_id("Batch");
    batch.add_property(
        PropertyDef::new("body", PropertyType::Document).with_unordered_members(["ops", "reads"]),
    );
    LocalSchemaStore::new(&store.fixture.engine)
        .save_label(&batch)
        .expect("the type");
    let map = |fields: Vec<(&str, rmpv::Value)>| {
        let fields = fields.into_iter().map(|(name, value)| (name.into(), value));
        rmpv::Value::Map(fields.collect())
    };
    let text = "t".repeat(PAYLOAD as usize);
    let op = |id: i64, reads: [i64; 2], text: &str| {
        let reads = reads.map(rmpv::Value::from).to_vec();
        map(vec![
            ("id", id.into()),
            ("reads", rmpv::Value::Array(reads)),
            ("text", text.into()),
        ])
    };
    let list = |ops: Vec<rmpv::Value>| rmpv::Value::Array(ops);
    let ops = list(vec![op(1, [1, 2], &text), op(2, [1, 2], "short")]);
    let bound = params([
        ("body", Value::Document(map(vec![("ops", ops)]))),
        ("text", Value::String(text.clone())),
        ("member", Value::Document(op(1, [2, 1], &text))),
        ("left", Value::Document(list(vec![op(2, [1, 2], "short")]))),
    ]);
    store.commit("CREATE (:Batch {body: $body})", &bound);
    (store, bound)
}

/// A relationship to a node the row binds is looked for in the source's list
/// of neighbours: there is room for the list as it is read and not for one
/// more with a place for each of them. Every relationship to the node is
/// found, each way, and one from a node to itself once. Bug prevented: a place
/// was made for every neighbour, and all but one were thrown away.
#[test]
fn a_known_neighbour_is_found_without_a_list_of_all() {
    use coordinode_core::graph::edge::AdjDirection;
    use coordinode_modality::{AdjacencyKey, EdgeStore as _, LocalEdgeStore};
    const NEIGHBOURS: u64 = 4096;
    let mut store = OneStore::new();
    let none = Params::new();
    let graph = format!(
        "CREATE (h:Hub) CREATE (f:Far) CREATE (h)-[:LINK]->(h) \
         CREATE (h)-[:LINK]->(f) CREATE (f)-[:LINK]->(h) \
         WITH h UNWIND range(3, {NEIGHBOURS}) AS i CREATE (h)-[:LINK]->(:Near)"
    );
    store.commit(&graph, &none);
    let hub = store.commit("MATCH (h:Hub) RETURN id(h) AS out", &none);
    let Some(Value::Int(hub)) = hub[0].get("out") else {
        panic!("no hub: {hub:?}");
    };
    let hub = NodeId::from_raw(*hub as u64);
    let types = ["LINK".to_owned()];
    let (reading, read) = store.within(AMPLE, |ctx| {
        let mut held = ctx.budget.empty_charge();
        let mut key = AdjacencyKey::paid_by(&types, AdjDirection::Out, &mut held).expect("room");
        let key = key.of(&types[0], hub, AdjDirection::Out);
        let list = LocalEdgeStore.posting_for_key(&ctx.txn, key, &mut held);
        let list = list.expect("read").expect("a list");
        assert_eq!(list.len() as u64, NEIGHBOURS);
        (ctx.budget.memory_peak(), held.bytes())
    });
    let limit = reading + NEIGHBOURS * 8;
    // A place names the node, the type, the way and the edge crossed: beside
    // the list as it was read there is no room for one for each neighbour.
    let place = size_of::<(u64, usize, bool, Option<u32>)>() as u64;
    assert!(read + NEIGHBOURS * place > limit, "a place for each fits");
    let mut within = |query: &str| {
        let plan = plan_of(query, &none);
        store.within(limit, |ctx| {
            let rows = execute_no_commit(&plan, ctx).expect(query);
            assert_eq!(ctx.write_stats.edges_created, 0, "{query}");
            rows[0].get("out").cloned()
        })
    };
    let both = "MATCH (h:Hub), (f:Far)";
    for (query, expected) in [
        (format!("{both} MATCH (h)-[:LINK]->(f)"), 1),
        (format!("{both} MATCH (h)<-[:LINK]-(f)"), 1),
        (format!("{both} MATCH (h)-[:LINK]-(f)"), 2),
        ("MATCH (h:Hub) MATCH (h)-[:LINK]-(h)".to_owned(), 1),
        (format!("{both} MERGE (h)-[:LINK]->(f)"), 1),
        (format!("{both} MERGE (h)-[:LINK]-(f)"), 1),
    ] {
        let query = format!("{query} RETURN count(h) AS out");
        assert_eq!(within(&query), Some(Value::Int(expected)), "{query}");
    }
}

/// MERGE of a relationship either way round takes the one whose properties
/// are the pattern's, whichever way it goes: nothing is created, and the one
/// the other way stays as it was. Bug prevented: only the first way was
/// looked at, and the relationship was taken for missing.
#[test]
fn merge_either_way_takes_the_relationship_that_matches() {
    let none = Params::new();
    for (weight, matched) in [(1, [11, 20]), (2, [10, 21])] {
        let mut store = OneStore::new();
        store.commit(
            "CREATE (h:Hub) CREATE (f:Far) \
             CREATE (h)-[:LINK {weight: 1}]->(f) CREATE (f)-[:LINK {weight: 2}]->(h)",
            &none,
        );
        let merge = format!(
            "MATCH (h:Hub), (f:Far) MERGE (h)-[r:LINK {{weight: {weight}}}]-(f) \
             ON CREATE SET r.seen = 5 ON MATCH SET r.seen = 1 RETURN r.weight AS out"
        );
        let plan = plan_of(&merge, &none);
        let (rows, created) = store.within(AMPLE, |ctx| {
            let rows = execute(&plan, ctx).expect(&merge);
            (rows, ctx.write_stats.edges_created)
        });
        assert_eq!(created, 0, "{merge}");
        assert_eq!(rows.len(), 1, "{merge}");
        assert_eq!(rows[0].get("out"), Some(&Value::Int(weight)), "{merge}");
        let ways = ["(:Hub)-[r:LINK]->(:Far)", "(:Far)-[r:LINK]->(:Hub)"];
        for (way, expected) in ways.into_iter().zip(matched) {
            let query = format!("MATCH {way} RETURN r.weight * 10 + coalesce(r.seen, 0) AS out");
            let found = store.commit(&query, &none);
            assert_eq!(found.len(), 1, "{query} after {merge}");
            let found = found[0].get("out");
            assert_eq!(found, Some(&Value::Int(expected)), "{query} after {merge}");
        }
    }
}

/// A scan for a label reads of a node without it no more than its labels,
/// whether the statement met the node's type before or not, and finds every
/// node that carries the label by its type, by what its type implies and by
/// itself. Bug prevented: the whole record of a node of a type not met yet was
/// read, and kept until the scan was over.
#[test]
fn a_scan_reads_no_property_of_a_node_without_the_label() {
    let mut store = OneStore::new();
    let none = Params::new();
    for declared in [
        "CREATE NODE TYPE Thing WITH (i: INT)",
        "CREATE NODE TYPE Task IMPLIES (Thing) WITH (i: INT)",
        "CREATE LABEL Urgent AUXILIARY",
        "CREATE NODE TYPE Past TEMPORAL WITH (pad: STRING, valid_from: INT, valid_to: INT)",
    ] {
        store.commit(declared, &none);
    }
    let pad = params([("pad", Value::String("p".repeat(PAYLOAD as usize)))]);
    store.commit(
        "CREATE (:Goal {pad: $pad}), (:Past {pad: $pad, valid_from: 1}), \
         (:Thing {i: 1})-[:LINK]->(:Task {i: 2})-[:LINK]->(:Task:Urgent {i: 4}), \
         (:Thing:Urgent {i: 8}), (:Goal {pad: $pad}), (:Past {pad: $pad, valid_from: 1})",
        &pad,
    );
    for (query, expected) in [
        ("MATCH (n:Thing) RETURN sum(n.i) AS out", 15),
        ("MATCH (n:Task) RETURN sum(n.i) AS out", 6),
        ("MATCH (n:Urgent) RETURN sum(n.i) AS out", 12),
        ("MATCH (n:Task:Urgent) RETURN sum(n.i) AS out", 4),
        // The nodes of a statement that crosses relationships are read whole.
        (
            "MATCH (n:Thing)-[:LINK]->(m:Thing) RETURN sum(n.i * 10 + m.i) AS out",
            36,
        ),
        (
            "MATCH (n:Task)-[:LINK]->(m:Urgent) RETURN sum(n.i * 10 + m.i) AS out",
            24,
        ),
    ] {
        store.answers(query, &none, PAYLOAD / 2, expected);
    }
}

/// What a scan keeps does not grow with the nodes it passes over. Bug
/// prevented: every record of a type not met yet waited, whole, for the scan
/// to be over.
#[test]
fn a_scan_keeps_nothing_of_the_nodes_it_passes_over() {
    for (query, ran) in scans_passing_over_nodes(OneStore::new, |_| ()) {
        assert_charged_first(query, &ran);
    }
}

/// As [`a_scan_keeps_nothing_of_the_nodes_it_passes_over`], read from tables on
/// a disk: the statement is charged no more for more nodes there. The blocks it
/// has the store read are the store's to account for, and are not judged here.
#[test]
fn a_scan_of_tables_is_charged_nothing_for_the_nodes_it_passes_over() {
    scans_passing_over_nodes(
        || OneStore::over(coordinode_test_fixtures::engine_for_disk()),
        |engine| engine.persist().expect("written to tables"),
    );
}

/// The same query over a store of a few and one of many nodes of another type,
/// charged alike. `settle` is told each store once its nodes are in it.
fn scans_passing_over_nodes(
    store: impl Fn() -> OneStore,
    settle: impl Fn(&StorageEngine),
) -> [(&'static str, Ran<bool>); 2] {
    const FEW: usize = 64;
    const MANY: usize = 1024;
    let [few, many] = [FEW, MANY].map(|others| {
        let mut store = store();
        let bound = params([("pad", Value::String("p".repeat(ELEMENT)))]);
        store.commit(
            &format!("UNWIND range(1, {others}) AS i CREATE (:Goal {{pad: $pad, i: i}})"),
            &bound,
        );
        store.commit("CREATE (:Hub {i: 7})-[:LINK]->(:Hub {i: 9})", &bound);
        settle(&store.fixture.engine);
        let query = "MATCH (h:Hub)-[:LINK]->(t:Hub) RETURN h.i * 10 + t.i AS out";
        (query, store.counts(query, &bound, AMPLE, 79))
    });
    let (fewer, more) = (few.1.peak_charged, many.1.peak_charged);
    assert!(
        more <= fewer + HANDLES,
        "{fewer} bytes charged over {FEW} other nodes, {more} over {MANY}"
    );
    [few, many]
}

/// A scan holds one version of a temporal node at a time, however long its
/// history. The first version alone carries the auxiliary label, so a scan for
/// it finds nothing now and passes over the rest; a scan for the type finds the
/// last version. Bug prevented: every version waited for the last one, those
/// without the label as empty records.
#[test]
fn a_scan_keeps_nothing_of_the_versions_it_passes_over() {
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_core::graph::node_history::HistoryLayout;
    use coordinode_modality::NodeStore as _;
    use coordinode_modality::{LocalNodeStore, LocalSchemaStore, SchemaStore as _, VersionState};
    const FEW: i64 = 8;
    const MANY: i64 = 1024;
    let peaks = [FEW, MANY].map(|turns| {
        let mut store = OneStore::new();
        let none = Params::new();
        store.commit(
            "CREATE NODE TYPE Past TEMPORAL WITH (turn: INT, valid_from: INT)",
            &none,
        );
        store.commit("CREATE LABEL Urgent AUXILIARY", &none);
        let created = store.commit(
            "CREATE (n:Past:Urgent {turn: 0, valid_from: 1000}) RETURN id(n) AS out",
            &none,
        );
        let Some(&Value::Int(id)) = created[0].get("out") else {
            panic!("the node, got {created:?}");
        };
        let past = LocalSchemaStore::new(&store.fixture.engine)
            .label_id("Past")
            .expect("read")
            .expect("bound");
        store.within(AMPLE, |ctx| {
            let [turn, from] = ["turn", "valid_from"].map(|name| ctx.interner.intern(name));
            for at in 1..=turns {
                let mut record = NodeRecord::with_labels(vec![past]);
                record.set(turn, Value::Int(at));
                record.set(from, Value::Int(1000 + at));
                let bounds = VersionBounds::default();
                LocalNodeStore
                    .put_temporal(
                        &mut ctx.txn,
                        ctx.shard_id,
                        NodeId::from_raw(id as u64),
                        1000 + at,
                        VersionState::new(&record, bounds),
                        HistoryLayout::Entity,
                    )
                    .expect("a version");
            }
            ctx.mvcc_flush().expect("the history");
        });
        [
            ("MATCH (n:Urgent) RETURN count(n) AS out", 0),
            ("MATCH (n:Past) RETURN n.turn AS out", turns),
        ]
        .map(|(query, expected)| {
            let ran = store.answers(query, &none, AMPLE, expected);
            (query, ran.peak_charged)
        })
    });
    let [short, long] = peaks;
    for ((query, fewer), (_, more)) in short.into_iter().zip(long) {
        assert!(
            more <= fewer + HANDLES,
            "{query}: {fewer} bytes charged over {FEW} versions, {more} over {MANY}"
        );
    }
}

/// A target whose record does not decode ends the statement with an error that
/// names it, whether one reader reads the targets or several. Bug prevented:
/// several readers took it for a node that is not there, and the count came
/// out one short without a word.
#[test]
#[allow(clippy::disallowed_types)] // damages a record where the store keeps it
fn a_damaged_target_is_an_error_at_any_fan_out() {
    use coordinode_modality::LocalNodeStore;
    let threshold = AdaptiveConfig::default().parallel_threshold as i64;
    for others in [1, threshold] {
        let mut store = OneStore::new();
        let graph = format!(
            "CREATE (h:Hub)-[:LINK]->(g:Goal {{pad: 'whole'}}) WITH h, g \
             UNWIND range(1, {others}) AS i CREATE (h)-[:LINK]->(:Goal {{i: i}}) \
             RETURN id(h) AS hub, id(g) AS goal"
        );
        let created = store.commit(&graph, &Params::new());
        let hub = params([("hub", created[0].get("hub").expect("the hub").clone())]);
        let Some(&Value::Int(goal)) = created[0].get("goal") else {
            panic!("no goal: {:?}", created[0]);
        };
        let query = "MATCH (h:Hub) WHERE id(h) = $hub MATCH (h)-[:LINK]->(g:Goal) \
                     RETURN count(g) AS out";
        store.counts(query, &hub, AMPLE, others + 1);

        let node = NodeId::from_raw(goal as u64);
        let shard = store.within(AMPLE, |ctx| ctx.shard_id);
        let key = LocalNodeStore::record_key(shard, node);
        let engine = &store.fixture.engine;
        let whole = engine.get(Partition::Node, &key).expect("read");
        let whole = whole.expect("the goal is stored");
        engine
            .put(Partition::Node, &key, &whole[..whole.len() - 1])
            .expect("damage it");
        // The store numbered that write itself: the next view is past it.
        let written = Timestamp::from_raw(engine.current_seqno());
        store.oracle.advance_to(written);

        let plan = plan_of(query, &hub);
        let counted = store.within(AMPLE, |ctx| {
            execute_no_commit(&plan, ctx).map(|rows| rows[0].get("out").cloned())
        });
        assert!(
            matches!(&counted, Err(ExecutionError::Serialization(told))
                if told.contains(&format!("node {goal} "))),
            "{others} others: {counted:?}"
        );
    }
}

/// What a scan learns of the types it passes over is paid for: their names,
/// and what they are found to imply, which is nothing. Without room for that
/// the statement is refused, holding no more than it was allowed. Bug
/// prevented: the names of the labels met were copied into the statement's
/// view of the catalog, and into what its commit depends on, unpaid.
#[test]
fn the_types_a_scan_passes_over_are_paid_for() {
    const TYPES: usize = 512;
    const NAME: usize = 256;
    let mut store = OneStore::new();
    let none = Params::new();
    for from in (0..TYPES).step_by(32) {
        let nodes: Vec<String> = (from..from + 32)
            .map(|at| format!("(:T{at:0width$})", width = NAME - 1))
            .collect();
        store.commit(&format!("CREATE {}", nodes.join(", ")), &none);
    }
    store.commit("CREATE (:Hub)-[:LINK]->(:Hub)", &none);
    let query = "MATCH (h:Hub)-[:LINK]->(t:Hub) RETURN count(t) AS out";
    let ran = store.answers(query, &none, AMPLE, 1);
    let names = (TYPES * NAME) as u64;
    assert!(
        ran.left_charged >= 2 * names,
        "{} bytes charged at the end for {names} of names",
        ran.left_charged
    );

    let limit = ran.left_charged / 2;
    let plan = plan_of(query, &none);
    let refused = store.within(limit, |ctx| measured((query, &plan), ctx, <[Row]>::len));
    assert!(
        matches!(
            refused.outcome,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "{:?}",
        refused.outcome
    );
    assert!(refused.peak_charged <= limit);
    assert_charged_first(query, &refused);
}

/// A store whose labels `User` and `Item`, the second temporal, each hold
/// `name` unique, and a `Slot` any two statements can contend for.
struct UniqueNames {
    fixture: coordinode_test_fixtures::EngineFixture,
    interner: FieldInterner,
    allocator: NodeIdAllocator,
    oracle: TimestampOracle,
    procedures: ProcedureRegistry,
    indexes: IndexRegistry,
}

impl UniqueNames {
    /// Kept in memory, where a read finds it, as [`OneStore::new`].
    fn new() -> Self {
        let mut interner = FieldInterner::new();
        // Every statement takes a copy, so all of them agree on the fields.
        for name in ["name", "body", "turn", "taker", "valid_from", "valid_to"] {
            interner.intern(name);
        }
        // What the engine itself writes in a version, by the names it does: a
        // field first bound by one statement is unknown to the next one.
        for name in coordinode_core::schema::definition::TEMPORAL_ENGINE_FIELDS {
            interner.intern(name);
        }
        let indexes = IndexRegistry::new();
        for (id, label) in [(1, "User"), (2, "Item")] {
            indexes.register_in_memory(
                IndexDescriptor::btree(format!("{label}_name"), label, "name")
                    .unique()
                    .bind(IndexId::from_raw(id), GenerationId::from_raw(id)),
            );
        }
        let names = Self {
            fixture: coordinode_test_fixtures::engine_unflushed(),
            interner,
            allocator: NodeIdAllocator::new(0),
            oracle: TimestampOracle::resume_from(Timestamp::from_raw(1)),
            procedures: ProcedureRegistry::with_builtins(),
            indexes,
        };
        names.commit(
            "CREATE NODE TYPE Item TEMPORAL WITH \
             (name: STRING, body: STRING, turn: INT, valid_from: INT, valid_to: INT)",
        );
        names.commit("CREATE (:Slot {taker: 'nobody'})");
        names
    }

    /// Run `body` in a transaction of its own, begun now. Its commit writes no
    /// table: a durable one would, there being no journal.
    fn begin<T>(
        &self,
        budget: &Arc<QueryBudget>,
        body: impl FnOnce(&mut ExecutionContext<'_>) -> T,
    ) -> T {
        self.begin_through(None, budget, body)
    }

    /// [`Self::begin`], its commit proposed through `pipeline` when given.
    fn begin_through<T>(
        &self,
        pipeline: Option<(&dyn ProposalPipeline, &ProposalIdGenerator)>,
        budget: &Arc<QueryBudget>,
        body: impl FnOnce(&mut ExecutionContext<'_>) -> T,
    ) -> T {
        let mut interner = self.interner.clone();
        let mut ctx = context(
            &self.fixture.engine,
            &self.oracle,
            &mut interner,
            &self.allocator,
            &self.procedures,
            recorded_shapes(),
            budget,
        );
        ctx.btree_index_registry = Some(&self.indexes);
        ctx.write_concern = WriteConcern::memory();
        ctx.proposal_pipeline = pipeline.map(|(pipeline, _)| pipeline);
        ctx.proposal_id_gen = pipeline.map(|(_, ids)| ids);
        body(&mut ctx)
    }

    fn commit_with(&self, query: &str, params: &Params) -> Vec<Row> {
        self.begin(&Arc::new(QueryBudget::new(AMPLE)), |ctx| {
            execute(&plan_of(query, params), ctx).expect(query)
        })
    }

    fn commit(&self, query: &str) -> Vec<Row> {
        self.commit_with(query, &Params::new())
    }

    /// Column `out` of the rows `query` answers with.
    fn column(&self, query: &str) -> Vec<Value> {
        let rows = self.commit(query);
        rows.iter()
            .map(|row| row.get("out").expect(query).clone())
            .collect()
    }

    /// The one node of `kind` there is now.
    fn only(&self, kind: &str) -> i64 {
        let nodes = self.column(&format!("MATCH (n:{kind}) RETURN n AS out"));
        let [Value::Int(id)] = nodes[..] else {
            panic!("one {kind}, got {nodes:?}");
        };
        id
    }

    /// The name of the one `Item` whose valid time covers `instant`.
    fn name_at(&self, instant: i64) -> Vec<Value> {
        self.column(&format!(
            "MATCH (n:Item) WHERE temporal_active_at(n, {instant}) RETURN n.name AS out"
        ))
    }

    /// The one `Item` whose valid time covers `instant`, `None` when there is
    /// none: a plain MATCH shows only what holds now.
    fn item_at(&self, instant: i64) -> Option<i64> {
        let active = self.column(&format!(
            "MATCH (n:Item) WHERE temporal_active_at(n, {instant}) RETURN n AS out"
        ));
        match active[..] {
            [] => None,
            [Value::Int(id)] => Some(id),
            _ => panic!("one node at {instant} at most, got {active:?}"),
        }
    }

    /// Commit the node of `kind` that holds the name 'ada' and a `body` of
    /// [`PAYLOAD`] bytes no index covers. An `Item` carries both in each of
    /// the three versions of its history, of which only the last holds at
    /// `taken_from`.
    fn hold(&self, kind: &str, taken_from: i64) {
        let body = params([("body", Value::String("b".repeat(PAYLOAD as usize)))]);
        if kind == "User" {
            self.commit_with("CREATE (:User {name: 'ada', body: $body})", &body);
            return;
        }
        let from = taken_from - 2 * DAY_US;
        self.commit_with(
            &format!("CREATE (:Item {{name: 'ada', body: $body, valid_from: {from}}})"),
            &body,
        );
        for turn in 1..=2 {
            self.commit(&format!("MATCH (n:Item) SET n.turn = {turn}"));
        }
        let spans = self.history_of_ada();
        let [first, second, last] = spans[..] else {
            panic!("three versions, got {spans:?}");
        };
        assert_eq!(first.from, Some(from), "{spans:?}");
        assert_eq!(first.to, second.from, "{spans:?}");
        assert_eq!(second.to, last.from, "{spans:?}");
        assert!(last.from < Some(taken_from), "{spans:?}");
        assert_eq!(last.to, None, "{spans:?}");
    }

    /// The valid time of each version of the one `Item`, in order, each
    /// holding the name and the whole body.
    fn history_of_ada(&self) -> Vec<ValidSpan> {
        use coordinode_modality::{LocalNodeStore, NodeStore as _};
        let id = self.only("Item");
        let field = |name: &str| self.interner.lookup(name).expect("a field");
        self.begin(&Arc::new(QueryBudget::new(AMPLE)), |ctx| {
            LocalNodeStore
                .versions(&ctx.txn, ctx.shard_id, NodeId::from_raw(id as u64))
                .expect("the history")
                .into_iter()
                .map(|(valid_from, record)| {
                    assert_eq!(
                        record.get(field("name")),
                        Some(&Value::String("ada".into()))
                    );
                    assert!(matches!(record.get(field("body")),
                            Some(Value::String(body)) if body.len() as u64 == PAYLOAD));
                    let bounds = VersionBounds::of(
                        &record,
                        Some(field("valid_to")),
                        Some(field("__deleted__")),
                    );
                    ValidSpan::of_version(valid_from, bounds).expect("a version that holds")
                })
                .collect()
        })
    }

    /// Commit `lose` with no other commit in flight, after `meanwhile`
    /// committed what the view of `lose` does not have: the commit itself
    /// decides whether the value is free. As [`Self::lose_the_slot`].
    fn commit_after(
        &self,
        lose: &str,
        budget: &Arc<QueryBudget>,
        meanwhile: impl FnOnce(),
    ) -> (Result<(), ExecutionError>, Held, u64) {
        let lose = plan_of(lose, &Params::new());
        self.begin(budget, |loser| {
            execute_no_commit(&lose, loser).expect("staged");
            meanwhile();
            let before = budget.memory_used();
            let spent = Arc::clone(budget);
            let (refused, held) =
                held_against(Arc::new(move || spent.memory_used()), || loser.mvcc_flush());
            (refused.map(|_| ()), held, before)
        })
    }

    /// Commit `lose`, which writes the `Slot` too, against a commit of the
    /// `Slot` in flight, after `meanwhile` committed what the view of `lose`
    /// does not have. What it was refused with, what the commit held, and the
    /// bytes charged before it.
    fn lose_the_slot(
        &self,
        lose: &str,
        budget: &Arc<QueryBudget>,
        meanwhile: impl FnOnce(),
    ) -> (Result<(), ExecutionError>, Held, u64) {
        let lose = plan_of(lose, &Params::new());
        self.begin(budget, |loser| {
            execute_no_commit(&lose, loser).expect("staged");
            meanwhile();
            let (in_flight, started) = std::sync::mpsc::channel();
            let engine = &self.fixture.engine;
            let pipeline = LandsAfterRefusal { engine, in_flight };
            let ids = ProposalIdGenerator::new();
            std::thread::scope(|scope| {
                let (pipeline, ids) = (&pipeline, &ids);
                scope.spawn(move || {
                    let ample = Arc::new(QueryBudget::new(AMPLE));
                    self.begin_through(Some((pipeline, ids)), &ample, |other| {
                        let take = plan_of("MATCH (s:Slot) SET s.taker = 'other'", &Params::new());
                        execute(&take, other).expect("the slot is the other's");
                    });
                });
                started.recv().expect("in flight");
                loser
                    .txn
                    .wait_for_overlapping_commits(std::time::Duration::from_millis(250));
                loser.read_timeout = std::time::Duration::from_secs(20);
                let before = budget.memory_used();
                let spent = Arc::clone(budget);
                let (refused, held) =
                    held_against(Arc::new(move || spent.memory_used()), || loser.mvcc_flush());
                (refused.map(|_| ()), held, before)
            })
        })
    }
}

/// Telling whether an index entry of a temporal node is one it had no reason
/// to hold pays for each version it decodes, beside the stored row the scan
/// pays for. Bug prevented: only the stored row was paid for, so the check
/// held twice what the limit had room for.
#[test]
fn an_index_entry_is_judged_within_the_limit() {
    use coordinode_modality::{LocalNodeStore, NodeStore as _};
    // Room for a stored version, and not for it and its decoded body.
    const LIMIT: u64 = PAYLOAD + PAYLOAD / 2;
    let names = UniqueNames::new();
    names.hold("Item", tomorrow());
    let node = NodeId::from_raw(names.only("Item") as u64);
    let index = names.index_of("Item").id;
    let ada = Value::String("ada".into());

    // The stored rows alone fit the limit, so the scan is not what refuses.
    let budget = Arc::new(QueryBudget::new(LIMIT));
    let scanned = names.begin(&budget, |ctx| {
        let prefix = LocalNodeStore.version_prefix(ctx.shard_id, node);
        let mut versions = 0;
        LocalNodeStore
            .prefix_for_each(&ctx.txn, &prefix, &budget, |_, _| {
                versions += 1;
                Ok::<(), ExecutionError>(())
            })
            .map(|()| versions)
    });
    assert_eq!(scanned.expect("the stored rows fit"), 3);
    assert!(budget.memory_peak() >= PAYLOAD, "a row was read unpaid");

    let judged = |limit: u64| {
        let budget = Arc::new(QueryBudget::new(limit));
        let disagrees = names.begin(&budget, |ctx| {
            ctx.index_entry_disagrees(index, &ada, node, None)
        });
        assert_eq!(budget.memory_used(), 0, "limit {limit}: left charged");
        (disagrees, budget.memory_peak())
    };
    let (refused, _) = judged(LIMIT);
    let (disagrees, peak) = judged(AMPLE);
    assert!(
        matches!(
            refused,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert!(!disagrees.expect("judged"), "a version held the name");
    assert!(
        peak >= 2 * PAYLOAD,
        "the row and the record it holds: {peak}"
    );
}

/// Where the unique values of [`UniqueNames`] have to be decided without the
/// index: it has lost what tells who holds them.
impl UniqueNames {
    /// The index of the names of `kind`.
    fn index_of(&self, kind: &str) -> IndexDefinition {
        self.indexes
            .get(&format!("{kind}_name"))
            .expect("registered")
    }

    /// Take the entries of the one node of `kind`, which holds 'ada', out of
    /// its index, leaving the node as it is. The versions of an `Item` start
    /// at `starts`.
    fn lose_entries(&self, kind: &str, starts: &[i64]) {
        use coordinode_core::index::encoding::{encode_entry_key, encode_version_entry_key};
        use coordinode_modality::{IndexStore as _, LocalIndexStore};
        let (index, node) = (self.index_of(kind), self.only(kind) as u64);
        let tuple = encode_tuple(&[Value::String("ada".into())]).expect("a key");
        let keys: Vec<Vec<u8>> = match starts {
            [] => vec![encode_entry_key(index.generation, &tuple, node)],
            _ => starts
                .iter()
                .map(|&from| encode_version_entry_key(index.generation, &tuple, node, from))
                .collect(),
        };
        let stored = || {
            self.begin(&Arc::new(QueryBudget::new(AMPLE)), |ctx| {
                LocalIndexStore::new(&self.fixture.engine)
                    .scan_entry_ids(&mut ctx.txn, &index)
                    .expect("the entries")
                    .len()
            })
        };
        assert_eq!(stored(), keys.len(), "{kind}: an entry for each");
        self.begin(&Arc::new(QueryBudget::new(AMPLE)), |ctx| {
            for key in &keys {
                ctx.mvcc_delete(Partition::Idx, key).expect("removed");
            }
            ctx.mvcc_flush().expect("removed");
        });
        assert_eq!(stored(), 0, "{kind}: none is left");
    }

    /// Where the versions of the `Item` that [`Self::hold`] made start; none
    /// of another `kind`.
    fn starts(&self, kind: &str) -> Vec<i64> {
        match kind {
            "User" => Vec::new(),
            _ => {
                let spans = self.history_of_ada();
                spans.iter().filter_map(|span| span.from).collect()
            }
        }
    }

    /// Report the index of `kind` for lacking the entry of its one node, of
    /// an `Item` that of the first version of `starts`: from now
    /// on a value is proved free from the stored nodes.
    fn distrust(&self, kind: &str, starts: &[i64]) {
        let index = self.index_of(kind);
        let found = Mismatch::Missing {
            node: self.only(kind) as u64,
            valid_from: starts.first().copied(),
            tuple: encode_tuple(&[Value::String("ada".into())]).expect("a key"),
        };
        self.indexes
            .report_mismatch(&self.fixture.engine, &index, found);
        assert!(self.indexes.is_suspect(index.generation));
    }

    /// The nodes of `kind` named `name`, an `Item` at `instant`, read without
    /// asking the index.
    fn holders(&self, kind: &str, name: &str, instant: i64) -> Vec<i64> {
        let at = match kind {
            "Item" => format!("WHERE temporal_active_at(n, {instant})"),
            _ => String::new(),
        };
        let rows = self.commit(&format!(
            "MATCH (n:{kind}) {at} RETURN n AS id, n.name AS name"
        ));
        rows.iter()
            .filter(|row| row.get("name") == Some(&Value::String(name.into())))
            .map(|row| match row.get("id") {
                Some(Value::Int(id)) => *id,
                other => panic!("a node, got {other:?}"),
            })
            .collect()
    }
}

/// The statement giving `name` to a new node of `kind`, an `Item` from
/// `from` on.
fn take(kind: &str, name: &str, from: i64) -> String {
    match kind {
        "User" => format!("CREATE (:User {{name: '{name}'}})"),
        _ => format!("CREATE (:Item {{name: '{name}', valid_from: {from}}})"),
    }
}

/// A day of valid time.
const DAY_US: i64 = 24 * 3600 * 1_000_000;

/// The statement giving the name 'ada' to a new node of `kind`, an `Item`
/// from `from` on.
fn take_name(kind: &str, from: i64) -> String {
    match kind {
        "User" => "CREATE (:User {name: 'ada'})".into(),
        _ => format!("CREATE (:Item {{name: 'ada', valid_from: {from}}})"),
    }
}

/// A day from now: later than any version a test commits.
fn tomorrow() -> i64 {
    coordinode_query::executor::runner::wall_clock_us() + DAY_US
}

/// A commit held in flight until the one that waits for it on its keys has
/// given up: it says when it is in flight, and applies once the only waiter
/// is gone.
struct LandsAfterRefusal<'a> {
    engine: &'a StorageEngine,
    in_flight: std::sync::mpsc::Sender<()>,
}

impl ProposalPipeline for LandsAfterRefusal<'_> {
    fn propose_and_wait(&self, proposal: &RaftProposal) -> Result<ProposalOutcome, ProposalError> {
        self.in_flight.send(()).expect("somebody waits for it");
        let pending = self.engine.pending_commits();
        let since = std::time::Instant::now();
        for waiting in [1, 0] {
            while pending.waiting() != waiting {
                assert!(
                    since.elapsed() < std::time::Duration::from_secs(20),
                    "no commit came to wait, or it never gave up"
                );
                std::thread::yield_now();
            }
        }
        LocalProposalPipeline::new(self.engine).propose_and_wait(proposal)
    }
}

/// A statement that finds the unique value it takes already held reads the
/// holder's record to be sure, and pays for all it reads: an ordinary node's
/// record, and a temporal node's history. Within little room it either finds
/// the same or is refused for memory.
/// Bug prevented: the holder was decoded whole, properties the index does not
/// cover among them, and its history into one list, with nothing charged.
#[test]
fn the_holder_of_a_unique_value_is_paid_for_before_it_is_read() {
    let mut wrong = Vec::new();
    for kind in ["User", "Item"] {
        let names = UniqueNames::new();
        let from = tomorrow();
        names.hold(kind, from);
        let plan = plan_of(&take_name(kind, from), &Params::new());
        for limit in [AMPLE, PAYLOAD / 2] {
            let budget = Arc::new(QueryBudget::new(limit));
            let (outcome, held) = names.begin(&budget, |ctx| {
                let spent = Arc::clone(&budget);
                held_against(Arc::new(move || spent.memory_used()), || {
                    execute_no_commit(&plan, ctx).map(|rows| rows.len())
                })
            });
            let case = format!("{kind}, budget {limit}");
            let right = match (&outcome, kind) {
                (Err(ExecutionError::Budget(BudgetStop::Memory { .. })), _) => limit < PAYLOAD,
                (Err(ExecutionError::UniqueViolation { .. }), "User") => true,
                // Decided at the commit, over the valid time of each owner.
                (Ok(_), "Item") => true,
                _ => false,
            };
            if !right {
                wrong.push(format!("{case}: {outcome:?}"));
            }
            wrong.extend(held_unpaid(&case, &held));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// What `held` says stood unpaid at some allocation, if anything did.
fn held_unpaid(case: &str, held: &Held) -> Option<String> {
    let over = held.over.map(|(_, held, paid)| (held, paid));
    eprintln!(
        "{case}: held {}, furthest over (held, paid) {over:?}",
        held.transient
    );
    over.filter(|&(held, paid)| held as u64 > paid + HANDLES)
        .map(|(held, paid)| format!("{case}: {held} bytes held, {paid} paid"))
}

/// A change of what a type implies pays for the parts the label lookup keeps
/// of other changes, however many: while it proposes its own beside them, and
/// again at a commit that meets the lookup built and half of them folded
/// back. Refused at either for want of room it writes nothing; with room the
/// lookup keeps what stood there, in order, and the two parts of the change.
/// Bug prevented: the definition was encoded into a buffer nobody paid for
/// before the transaction asked for room for its copy, and the commit built
/// another beside the one staged.
#[test]
fn a_change_pays_for_the_parts_the_lookup_keeps_of_others() {
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_modality::{
        IndexState, IndexStore as _, LocalIndexStore, LocalSchemaStore, PartState, StoreError,
    };
    use coordinode_query::index::reconcile::propose_parts_txn;
    use coordinode_storage::engine::transaction::{CommitContext, CommitError};

    const OTHERS: u32 = 4_000;
    // A durable commit writes a table, there being no journal.
    let concern = WriteConcern::memory();
    let commit = |txn: &mut Transaction<'_>| {
        txn.commit(&CommitContext {
            write_concern: &concern,
            pipeline: None,
            id_gen: None,
        })
        .map(drop)
    };
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Met {
        /// The commit has room and nothing against it.
        Room,
        /// The commit has room, and is refused right after its rewrite.
        RoomThenRefused,
        /// Nothing is left for the commit to compare with.
        NoRoom,
    }
    for met in [Met::Room, Met::RoomThenRefused, Met::NoRoom] {
        // The lookup is read from the memtable: the block of a flushed table
        // is the store's, and would be counted against the change.
        let fx = coordinode_test_fixtures::engine_unflushed();
        let oracle = TimestampOracle::new();
        let begin = || Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
        let indexes = LocalIndexStore::new(&fx.engine);
        let thing = LocalSchemaStore::new(&fx.engine)
            .bind_label("Thing")
            .unwrap();
        let mut txn = begin();
        let mut building = indexes
            .publish_label_lookup_txn(&mut txn, IndexDescriptor::label_lookup())
            .unwrap()
            .expect("a lookup");
        assert!(matches!(building.state, IndexState::Building { .. }));
        let others = GenerationId::from_raw(1_000);
        for n in 0..OTHERS {
            building.propose_parts(
                LabelId::new(thing.get() + 1 + n).unwrap(),
                others,
                GenerationId::from_raw(10_000 + 2 * u64::from(n)),
                GenerationId::from_raw(10_001 + 2 * u64::from(n)),
            );
        }
        building.conclude_parts(others, PartState::InForce);
        indexes.put_definition_txn(&mut txn, &building).unwrap();
        commit(&mut txn).unwrap();
        // Built, and every other label's parts folded back.
        let mut standing = building.clone();
        standing.state = IndexState::Ready;
        standing.selection.retain(|part| part.label.get() % 2 == 0);
        assert_eq!(standing.selection.len(), OTHERS as usize);

        let change = GenerationId::from_raw(2_000);
        let affected = [(thing, "Thing".to_owned())];
        let scope = coordinode_query::index::overlap::ChangeScope::default();
        let encoded = rmp_serde::to_vec(&building).unwrap().len() as u64;
        assert!(encoded > 4 * HANDLES, "{encoded} bytes show nothing");

        // Refused as it proposes: nothing is staged, and little was held.
        let tight = Arc::new(QueryBudget::new(encoded));
        let mut refused = begin();
        refused.charge_writes_to(Some(Arc::clone(&tight)));
        let (outcome, held) = held_against(Arc::new(|| 0), || {
            propose_parts_txn(&fx.engine, &mut refused, change, &affected, &scope)
        });
        assert!(
            matches!(outcome, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
            "{outcome:?}"
        );
        assert!(
            held.whole as u64 <= encoded + HANDLES,
            "{} bytes held within {encoded}: {:?}, {:?}",
            held.whole,
            held.whole_over,
            held.over_live
        );
        drop(refused);
        assert_eq!(
            indexes.load_definition(building.id).unwrap().as_ref(),
            Some(&building)
        );

        let budget = Arc::new(QueryBudget::new(AMPLE));
        let mut txn = begin();
        txn.charge_writes_to(Some(Arc::clone(&budget)));
        let paid = Arc::clone(&budget);
        let (proposed, held) = held_against(Arc::new(move || paid.memory_used()), || {
            propose_parts_txn(&fx.engine, &mut txn, change, &affected, &scope)
        });
        proposed.unwrap();
        // What it staged is paid for as well as what it only passed through.
        if let Some((_, held, paid)) = held.whole_over {
            assert!(
                held as u64 <= paid + HANDLES,
                "{met:?}: proposing held {held} bytes, {paid} paid"
            );
        }
        if met == Met::RoomThenRefused {
            // Judged after the lookup's own condition; the commit ends
            // before the store copies anything to apply.
            txn.expect_condition(Partition::Schema, b"schema:never", Some(1))
                .unwrap();
        }

        let mut upkeep = begin();
        indexes.put_definition_txn(&mut upkeep, &standing).unwrap();
        commit(&mut upkeep).unwrap();

        let rest = (met == Met::NoRoom).then(|| budget.reserve(budget.memory_left()).unwrap());
        let (spent, staged) = (Arc::clone(&budget), budget.memory_used());
        // What is staged pays for nothing the commit takes beside it.
        let since = move || spent.memory_used().max(staged) - staged;
        let (outcome, held) = held_against(Arc::new(since), || commit(&mut txn));
        drop(rest);
        let mut expected = standing.clone();
        match met {
            Met::Room => {
                outcome.unwrap();
                let stored = indexes.load_definition(building.id).unwrap().unwrap();
                // The generations of the change are the allocator's.
                let added = &stored.selection[standing.selection.len()..];
                let [gained, retired] = added else {
                    panic!("{} parts were added", added.len());
                };
                expected.propose_parts(thing, change, gained.part, retired.part);
                assert_ne!(gained.part, retired.part);
            }
            Met::RoomThenRefused => {
                assert!(
                    matches!(
                        outcome,
                        Err(CommitError::RevisionMismatch {
                            expected: Some(1),
                            current: None
                        })
                    ),
                    "the lookup's condition did not stand: {outcome:?}"
                );
                let over = held.whole_over.map(|(_, held, paid)| (held, paid));
                assert!(
                    over.is_none_or(|(held, paid)| held as u64 <= paid + HANDLES),
                    "the rewrite held and paid {over:?}"
                );
            }
            Met::NoRoom => {
                assert!(
                    matches!(outcome, Err(CommitError::Budget(BudgetStop::Memory { .. }))),
                    "{outcome:?}"
                );
                assert!(
                    held.whole as u64 <= HANDLES,
                    "{} bytes held for a refusal",
                    held.whole
                );
            }
        }
        drop(txn);
        assert_eq!(
            indexes.load_definition(building.id).unwrap(),
            Some(expected),
            "{met:?}"
        );
    }
}

/// A commit refused over another key, after somebody took the unique value it
/// takes too, names the holder while the holder's records still hold the
/// value. What it reads to find out is the statement's to pay. Where there is
/// no room for it the commit's own refusal stands: the diagnosis neither
/// replaces it nor calls the value taken unread. The loser writes nothing.
/// Bug prevented: the winner's record and its whole history were decoded with
/// nothing charged, after the statement's own work was over.
#[test]
fn a_lost_unique_value_is_explained_within_the_budget() {
    let mut wrong = Vec::new();
    for (kind, released, limit) in [
        ("User", false, AMPLE),
        ("User", false, PAYLOAD / 2),
        ("User", true, AMPLE),
        ("Item", false, AMPLE),
        ("Item", false, PAYLOAD / 2),
    ] {
        let case = format!("{kind}, released {released}, budget {limit}");
        let names = UniqueNames::new();
        let from = tomorrow();
        let lose = format!(
            "MATCH (s:Slot) {} SET s.taker = 'loser'",
            take_name(kind, from)
        );
        let budget = Arc::new(QueryBudget::new(limit));
        let mut won = None;
        let (refused, held, before) = names.lose_the_slot(&lose, &budget, || {
            names.hold(kind, from);
            won = Some(names.only(kind));
            if released {
                names.commit("MATCH (n:User) SET n.name = 'grace'");
            }
        });
        let holder = won.expect("the winner committed");
        assert_eq!(names.only(kind), holder, "{case}: the loser wrote");
        if kind == "Item" {
            // The loser's would hold only then, unseen by a plain MATCH.
            assert_eq!(names.item_at(from), Some(holder), "{case}: the loser wrote");
        }
        let holder = NodeId::from_raw(holder as u64).to_element_id();
        let right = match &refused {
            Err(ExecutionError::UniqueViolation { element_id, .. }) => {
                !released && *element_id == holder
            }
            Err(ExecutionError::Conflict(_)) => released || limit < PAYLOAD,
            _ => false,
        };
        if !right {
            wrong.push(format!("{case}: {refused:?}"));
        }
        assert_eq!(
            names.column("MATCH (s:Slot) RETURN s.taker AS out"),
            [Value::String("other".into())],
            "{case}: the loser wrote"
        );
        wrong.extend(held_unpaid(&case, &held));
        if budget.memory_used() > before {
            wrong.push(format!(
                "{case}: {} bytes stay charged of {before}",
                budget.memory_used()
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A commit that finds the unique value it takes held by somebody its view
/// does not have, with no other key contended for, is refused naming that
/// holder. Of an ordinary node the index alone tells it; of a temporal one the
/// valid time is read out of the versions, and what is read is the
/// statement's to pay, whole or only the bounds. Where there is no room for it
/// the commit is refused for memory. The loser writes nothing.
/// Bug prevented: the deciding commit decoded every version of the holder,
/// with a body no index covers, with nothing charged.
#[test]
fn a_unique_value_is_decided_at_the_commit_within_the_budget() {
    let mut wrong = Vec::new();
    for (kind, limit) in [
        ("User", AMPLE),
        ("User", PAYLOAD / 2),
        ("Item", AMPLE),
        ("Item", PAYLOAD / 2),
    ] {
        let case = format!("commit of {kind}, budget {limit}");
        let names = UniqueNames::new();
        let from = tomorrow();
        let budget = Arc::new(QueryBudget::new(limit));
        let mut won = None;
        let (refused, held, before) = names.commit_after(&take_name(kind, from), &budget, || {
            names.hold(kind, from);
            won = Some(names.only(kind));
        });
        let holder = won.expect("the winner committed");
        assert_eq!(names.only(kind), holder, "{case}: the loser wrote");
        if kind == "Item" {
            assert_eq!(names.item_at(from), Some(holder), "{case}: the loser wrote");
        }
        let holder = NodeId::from_raw(holder as u64).to_element_id();
        let right = match &refused {
            Err(ExecutionError::UniqueViolation { element_id, .. }) => *element_id == holder,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. })) => {
                kind == "Item" && limit < PAYLOAD
            }
            _ => false,
        };
        if !right {
            wrong.push(format!("{case}: {refused:?}"));
        }
        wrong.extend(held_unpaid(&case, &held));
        if budget.memory_used() > before {
            wrong.push(format!(
                "{case}: {} bytes stay charged of {before}",
                budget.memory_used()
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A unique value whose index is known to disagree with its records is decided
/// by the stored nodes, of which only what the index covers and what bounds
/// the valid time is read: the commit that takes a held one is refused naming
/// the holder, and one that takes a free one lands, within room far smaller
/// than the holder's record.
/// Bug prevented: every stored node was decoded whole to be judged, with
/// nothing charged.
#[test]
fn a_value_the_index_cannot_prove_is_decided_by_the_stored_nodes_within_the_budget() {
    let mut wrong = Vec::new();
    for kind in ["User", "Item"] {
        for (name, limit) in [
            ("ada", AMPLE),
            ("ada", PAYLOAD / 2),
            ("grace", AMPLE),
            ("grace", PAYLOAD / 2),
        ] {
            let case = format!("{kind} taking {name}, budget {limit}");
            let names = UniqueNames::new();
            let from = tomorrow();
            names.hold(kind, from);
            let holder = names.only(kind);
            let starts = names.starts(kind);
            // No entry tells of the holder, and its record has the value: only
            // the read of the nodes finds it.
            names.lose_entries(kind, &starts);
            assert_eq!(names.holders(kind, "ada", from), [holder], "{case}");
            names.distrust(kind, &starts);
            let budget = Arc::new(QueryBudget::new(limit));
            let (outcome, held, before) =
                names.commit_after(&take(kind, name, from), &budget, || {});
            assert!(before < HANDLES, "{case}: {before} bytes staged");
            let right = match &outcome {
                Err(ExecutionError::UniqueViolation { element_id, .. }) => {
                    name == "ada" && *element_id == NodeId::from_raw(holder as u64).to_element_id()
                }
                Ok(()) => name == "grace",
                Err(_) => false,
            };
            if !right {
                wrong.push(format!("{case}: {outcome:?}"));
            }
            let taken = usize::from(outcome.is_ok() && name == "grace");
            if names.holders(kind, "ada", from) != [holder]
                || names.holders(kind, "grace", from).len() != taken
            {
                wrong.push(format!("{case}: other holders in the end"));
            }
            wrong.extend(held_unpaid(&case, &held));
            if budget.memory_used() > before {
                wrong.push(format!(
                    "{case}: {} bytes stay charged of {before}",
                    budget.memory_used()
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A holder the statement itself changes is judged as the statement leaves
/// it, whether its record is rewritten whole or changed by a delta: one that
/// gives the value up frees it, one that changes something else keeps it.
/// Bug prevented: a node changed by a delta was passed over, so that a value
/// it kept, with its entry lost, was given to a second node; and a rewritten
/// one was decoded whole with nothing charged.
#[test]
fn a_holder_the_statement_changes_is_judged_as_it_leaves_it() {
    // No commit is acknowledged under it, which one that decided everything
    // finds out before it copies what it writes for the store. A value found
    // held is told first: that shows the decision was made.
    let unkept = WriteConcern {
        w: WriteAck::Majority,
        journal: Journal::Memory,
        ..WriteConcern::default()
    };
    let mut wrong = Vec::new();
    for kind in ["User", "Item"] {
        for large in [false, true] {
            for (change, frees, lands) in [
                ("n.name = 'grace'", true, true),
                ("n.name = 'grace'", true, false),
                ("n.turn = 9", false, true),
                ("n.turn = 9", false, false),
            ] {
                let case = format!("{kind}, large {large}, SET {change}, lands {lands}");
                let names = UniqueNames::new();
                let from = tomorrow();
                let bytes = if large { PAYLOAD as usize } else { 8 };
                let body = params([("body", Value::String("b".repeat(bytes)))]);
                let start = match kind {
                    "User" => String::new(),
                    _ => format!(", valid_from: {}", from - 2 * DAY_US),
                };
                names.commit_with(
                    &format!("CREATE (:{kind} {{name: 'ada', body: $body{start}}})"),
                    &body,
                );
                let holder = names.only(kind);
                let index = names.index_of(kind);
                let starts: &[i64] = match kind {
                    "User" => &[],
                    _ => &[from - 2 * DAY_US],
                };
                names.lose_entries(kind, starts);
                assert_eq!(names.holders(kind, "ada", from), [holder], "{case}");
                names.distrust(kind, starts);

                let statement =
                    format!("MATCH (n:{kind}) SET {change} {}", take(kind, "ada", from));
                let statement = plan_of(&statement, &Params::new());
                let budget = Arc::new(QueryBudget::new(AMPLE));
                let (outcome, held) = names.begin(&budget, |ctx| {
                    execute_no_commit(&statement, ctx)
                        .unwrap_or_else(|refused| panic!("{case}: not staged: {refused}"));
                    if kind == "User" {
                        let by_delta = !ctx.txn.node_deltas().is_empty();
                        assert_eq!(by_delta, large, "{case}: how it is staged");
                    }
                    if !lands {
                        ctx.write_concern = unkept;
                    }
                    // What the staged writes are charged pays for nothing the
                    // commit takes beside them, and it may give that back.
                    let (spent, staged) = (Arc::clone(&budget), budget.memory_used());
                    let since = move || spent.memory_used().max(staged) - staged;
                    held_against(Arc::new(since), || ctx.mvcc_flush().map(|_| ()))
                });
                let refused = matches!(&outcome,
                    Err(ExecutionError::UniqueViolation { element_id, .. })
                        if *element_id == NodeId::from_raw(holder as u64).to_element_id());
                let expected = match (frees, lands) {
                    (true, true) => outcome.is_ok(),
                    (true, false) => matches!(&outcome, Err(e)
                        if e.to_string().contains(&unkept.validate(None).unwrap_err().to_string())),
                    (false, _) => refused,
                };
                if !expected {
                    wrong.push(format!("{case}: the commit gave {outcome:?}"));
                }
                let ada = names.holders(kind, "ada", from);
                let grace = names.holders(kind, "grace", from);
                let right = match (frees && lands, ada.as_slice()) {
                    (true, [taker]) => *taker != holder && grace == [holder],
                    (false, ada) => ada == [holder] && grace.is_empty(),
                    _ => false,
                };
                if !right {
                    wrong.push(format!("{case}: ada {ada:?}, grace {grace:?} of {holder}"));
                }
                assert!(names.indexes.is_suspect(index.generation));
                // An `Item` writes both versions whole: a commit of them that
                // lands also holds the copies it makes to apply them.
                if kind == "User" || !frees || !lands {
                    wrong.extend(held_unpaid(&case, &held));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A node that takes a unique value and loses the label the index covers in
/// one statement is not in the index: the value stays its holder's alone.
/// Keeping the label it is refused.
/// Bug prevented: where the stored nodes decide, the value taken counted
/// whatever the node was left as, a duplicate of nobody.
#[test]
fn a_node_that_leaves_the_index_takes_no_value_of_it() {
    for (leaves, change) in [
        (true, "SET n.name = 'ada' REMOVE n:Badge"),
        (false, "SET n.name = 'ada'"),
    ] {
        let names = UniqueNames::new();
        names.indexes.register_in_memory(
            IndexDescriptor::btree("Badge_name".to_owned(), "Badge", "name")
                .unique()
                .bind(IndexId::from_raw(3), GenerationId::from_raw(3)),
        );
        names.commit("CREATE LABEL Badge AUXILIARY");
        names.commit("CREATE (:Person:Badge {name: 'ada'})");
        let holder = names.only("Badge");
        names.lose_entries("Badge", &[]);
        names.distrust("Badge", &[]);
        names.commit("CREATE (:Person:Badge {name: 'bob'})");

        let statement = plan_of(
            &format!("MATCH (n:Badge {{name: 'bob'}}) {change}"),
            &Params::new(),
        );
        let outcome = names.begin(&Arc::new(QueryBudget::new(AMPLE)), |ctx| {
            execute_no_commit(&statement, ctx).expect("staged");
            ctx.mvcc_flush().map(|_| ())
        });
        assert_eq!(names.holders("Badge", "ada", 0), [holder], "{change}");
        let named = names.holders("Person", "ada", 0).len();
        if leaves {
            assert!(outcome.is_ok(), "{change}: {outcome:?}");
            assert_eq!(named, 2, "{change}");
        } else {
            let element = NodeId::from_raw(holder as u64).to_element_id();
            assert!(
                matches!(&outcome, Err(ExecutionError::UniqueViolation { element_id, .. })
                    if *element_id == element),
                "{change}: {outcome:?}"
            );
            assert_eq!(named, 1, "{change}");
        }
    }
}

/// Two nodes may hold one unique value over times that only meet. A commit
/// refused over another key is not told the value is taken by a node that
/// holds it over another time, and run again it lands.
/// Bug prevented: the diagnosis asked whether the winner ever held the value.
#[test]
fn a_value_held_over_another_time_is_no_duplicate() {
    let names = UniqueNames::new();
    let from = tomorrow();
    let take = format!(
        "MATCH (s:Slot) {} SET s.taker = 'loser'",
        take_name("Item", from)
    );
    let budget = Arc::new(QueryBudget::new(AMPLE));
    let (refused, _, _) = names.lose_the_slot(&take, &budget, || {
        names.commit(&format!(
            "CREATE (:Item {{name: 'ada', valid_from: {}, valid_to: {from}}})",
            from - DAY_US
        ));
    });
    assert!(
        matches!(refused, Err(ExecutionError::Conflict(_))),
        "{refused:?}"
    );
    let first = names.item_at(from - 1).expect("the winner's");
    assert_eq!(names.item_at(from), None, "the loser wrote");

    names.commit(&take);
    assert_eq!(
        names.column("MATCH (s:Slot) RETURN s.taker AS out"),
        [Value::String("loser".into())]
    );
    assert_eq!(names.item_at(from - 1), Some(first));
    let second = names.item_at(from).expect("the one run again");
    assert_ne!(second, first, "two nodes, each over its own time");
    for instant in [from - 1, from] {
        assert_eq!(names.name_at(instant), [Value::String("ada".into())]);
    }
}

/// What a lost commit is told is judged by the valid time its own node ends
/// up holding the value over, not by the one it first took it for: ended in
/// the same transaction before the winner's begins, it shares no instant.
/// Bug prevented: a diagnosis against the first claim calls that a duplicate.
#[test]
fn a_lost_value_is_judged_by_the_time_it_is_held_over_in_the_end() {
    for (days, duplicate) in [(0, false), (1, true)] {
        let names = UniqueNames::new();
        let budget = Arc::new(QueryBudget::new(AMPLE));
        let from = tomorrow();
        let (start, until) = (from - 2 * DAY_US, from + days * DAY_US);
        let take = format!(
            "MATCH (s:Slot) CREATE (n:Item {{name: 'ada', valid_from: {start}}}) \
             SET n.valid_to = {until}, s.taker = 'loser'"
        );
        let (refused, _, _) = names.lose_the_slot(&take, &budget, || {
            names.commit(&format!(
                "CREATE (:Item {{name: 'ada', valid_from: {from}}})"
            ));
        });
        let told = matches!(&refused, Err(ExecutionError::UniqueViolation { .. }));
        let kept = matches!(&refused, Err(ExecutionError::Conflict(_)));
        assert!(
            if duplicate { told } else { kept },
            "held until {until}, the winner from {from}: {refused:?}"
        );
        assert_eq!(names.item_at(from - 1), None, "the loser wrote");
        assert!(names.item_at(from).is_some(), "the winner's");
    }
}

/// Sessions with long peer names are paid for as they are read and answered
/// with, and count only the transactions open here.
#[test]
fn listed_sessions_are_paid_for_before_they_are_copied() {
    let peer = "p".repeat(PAYLOAD as usize);
    let live = Live {
        sessions: vec![(7, peer.clone(), vec![transaction(1), transaction(2)])],
        transactions: vec![transaction(2), transaction(3)],
        ..Live::default()
    };
    listed_within_the_budget(Some(&live), "", "SHOW SESSIONS", PAYLOAD / 2, |rows| {
        let [row] = rows else { return false };
        row.get("session") == Some(&Value::String("s-7".into()))
            && matches!(row.get("peer"), Some(Value::String(shown)) if *shown == peer)
            && row.get("open_transactions") == Some(&Value::Int(1))
    });
}

/// Each transaction's row pays for its own copy of the peer it is attached
/// through; one attached to no session names none.
#[test]
fn listed_transactions_are_paid_for_before_they_are_copied() {
    let peer = "p".repeat(PAYLOAD as usize);
    let live = Live {
        sessions: vec![
            (1, peer.clone(), vec![transaction(1), transaction(2)]),
            (2, "later".into(), vec![transaction(2)]),
        ],
        transactions: vec![transaction(1), transaction(2), transaction(3)],
        ..Live::default()
    };
    // Room for the peer as the session has it, not for its copies.
    for limit in [PAYLOAD / 2, ONE_NOT_TWO] {
        listed_within_the_budget(Some(&live), "", "SHOW TRANSACTIONS", limit, |rows| {
            let of = |n: u32| {
                let id = Value::String(transaction(n).to_string());
                rows.iter().find(|row| row.get("txid") == Some(&id))
            };
            let (Some(first), Some(second), Some(third)) = (of(1), of(2), of(3)) else {
                return false;
            };
            rows.len() == 3
                && [first, second].into_iter().all(|row| {
                    row.get("session") == Some(&Value::String("s-1".into()))
                        && matches!(row.get("peer"), Some(Value::String(p)) if *p == peer)
                })
                && third.get("session") == Some(&Value::Null)
                && third.get("peer") == Some(&Value::Null)
        });
    }
}

/// Change streams with long interests are paid for as they are read.
#[test]
fn listed_change_streams_are_paid_for_before_they_are_copied() {
    let live = Live {
        streams: vec![("default".into(), "i".repeat(PAYLOAD as usize))],
        ..Live::default()
    };
    listed_within_the_budget(
        Some(&live),
        "",
        "SHOW CHANGE STREAMS",
        PAYLOAD / 2,
        |rows| {
            let [row] = rows else { return false };
            row.get("namespace") == Some(&Value::String("default".into()))
                && matches!(row.get("interest"), Some(Value::String(i)) if i.len() == PAYLOAD as usize)
                && row.get("lag") == Some(&Value::Int(3))
        },
    );
}

/// `query`, listing [`MANY`] entries, is cancelled at one of the first times it
/// looks whether it was: it ends inside the walk with no row.
fn stops_inside_the_listing(beside: Beside<'_>, query: &str) {
    use coordinode_core::budget::CancelFlag;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    /// Thrown at the fifth look at the time, which follows each look at it.
    static FLAG: OnceLock<CancelFlag> = OnceLock::new();
    static LOOKS: AtomicU64 = AtomicU64::new(0);

    fn look_at_the_time() -> u64 {
        if LOOKS.fetch_add(1, Ordering::Relaxed) == 4
            && let Some(flag) = FLAG.get()
        {
            flag.cancel();
        }
        0
    }

    let flag = FLAG.get_or_init(CancelFlag::new).clone();
    let budget = QueryBudget::new(AMPLE)
        .with_cancel(flag)
        .with_deadline(1, look_at_the_time);
    let plan = plan_of(query, &Params::new());
    let nothing = Params::new();
    let ran = run_beside(beside, "", (query, plan), &nothing, budget, <[Row]>::len);
    assert!(
        matches!(
            ran.outcome,
            Err(ExecutionError::Budget(BudgetStop::Cancelled))
        ),
        "{query}: {:?}",
        ran.outcome
    );
    assert!(
        (1..MANY as u64).contains(&ran.work_done),
        "{query}: {} units of work done",
        ran.work_done
    );
}

/// Entries of a listing its cancellation ends long before the last.
const MANY: usize = 16 << 10;

#[test]
fn a_cancelled_listing_of_triggers_stops_inside_the_walk() {
    use coordinode_core::schema::triggers::{
        TriggerEventsSchema, TriggerSchema, TriggerTargetSchema, TriggerTimingSchema,
    };
    use coordinode_core::txn::timestamp::Timestamp;
    use coordinode_modality::{LocalTriggerStore, TriggerStore as _};
    use coordinode_storage::engine::transaction::Transaction;

    let fill = |engine: &StorageEngine| {
        let mut txn = Transaction::new(engine, None, Timestamp::ZERO, None);
        for n in 0..MANY {
            let trigger = TriggerSchema {
                name: format!("t{n:05}"),
                target: TriggerTargetSchema::label("User"),
                events: TriggerEventsSchema {
                    on_create: true,
                    ..Default::default()
                },
                timing: TriggerTimingSchema::AfterCommit,
                body_source: "CREATE (:Log)".into(),
                cascade_limit: None,
                cascade_fanout: None,
                on_error: None,
                enabled: true,
                created_at_hlc_us: 0,
            };
            let bytes = rmp_serde::to_vec(&trigger).expect("encode");
            LocalTriggerStore
                .put_definition(&mut txn, &trigger.name, &bytes)
                .expect("a definition");
        }
    };
    let beside = Beside {
        live: None,
        fill: Some(&fill),
    };
    stops_inside_the_listing(beside, "SHOW TRIGGERS");
}

#[test]
fn a_cancelled_listing_of_sessions_stops_inside_the_walk() {
    let live = Live {
        sessions: (0..MANY as u64)
            .map(|n| (n, "p".into(), Vec::new()))
            .collect(),
        ..Live::default()
    };
    stops_inside_the_listing(Beside::of(&live), "SHOW SESSIONS");
}

#[test]
fn a_cancelled_listing_of_transactions_stops_inside_the_walk() {
    let live = Live {
        transactions: (0..MANY as u32).map(transaction).collect(),
        ..Live::default()
    };
    stops_inside_the_listing(Beside::of(&live), "SHOW TRANSACTIONS");
}

#[test]
fn a_cancelled_listing_of_change_streams_stops_inside_the_walk() {
    let live = Live {
        streams: (0..MANY).map(|_| ("default".into(), "*".into())).collect(),
        ..Live::default()
    };
    stops_inside_the_listing(Beside::of(&live), "SHOW CHANGE STREAMS");
}
