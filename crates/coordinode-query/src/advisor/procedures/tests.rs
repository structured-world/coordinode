use super::*;
use crate::advisor::nplus1::NPlus1Config;
use crate::advisor::source::SourceContext;

fn make_ctx() -> AdvisorContext {
    AdvisorContext {
        registry: Arc::new(QueryRegistry::new()),
        nplus1: Arc::new(NPlus1Detector::new()),
        dismissed: Arc::new(DismissedSet::new()),
    }
}

/// The rows of `call`, which leaves exactly what they hold paid for.
#[track_caller]
fn paid(
    call: impl FnOnce(&QueryBudget) -> Result<Vec<ProcedureRow>, ExecutionError>,
) -> Vec<ProcedureRow> {
    let budget = QueryBudget::new(1 << 30);
    let rows = call(&budget).unwrap();
    let held = (rows.capacity() * size_of::<ProcedureRow>()) as u64
        + rows.iter().map(crate::procedure::row_bytes).sum::<u64>();
    assert_eq!(budget.memory_used(), held, "paid for what is returned");
    rows
}

fn suggestions(ctx: &AdvisorContext) -> Vec<ProcedureRow> {
    paid(|budget| super::suggestions(ctx, budget))
}

fn query_stats(ctx: &AdvisorContext) -> Vec<ProcedureRow> {
    paid(|budget| super::query_stats(ctx, budget))
}

fn slow_queries(ctx: &AdvisorContext, args: &[Value]) -> Vec<ProcedureRow> {
    paid(|budget| super::slow_queries(ctx, args, budget))
}

/// The value of `column` in `row`, located through the procedure's signature.
fn column(kind: Kind, row: &ProcedureRow, column: &str) -> Value {
    let procedure = AdvisorProcedure::new(kind);
    let index = procedure
        .signature()
        .output_index(column)
        .unwrap_or_else(|| panic!("no output {column}"));
    row[index].clone()
}

/// Every returned row has exactly one value per declared output.
fn assert_shape(kind: Kind, rows: &[ProcedureRow]) {
    let width = AdvisorProcedure::new(kind).signature().outputs.len();
    assert!(rows.iter().all(|r| r.len() == width));
}

/// suggestions() returns empty when no queries recorded.
#[test]
fn suggestions_empty() {
    let ctx = make_ctx();
    assert!(suggestions(&ctx).is_empty());
}

/// suggestions() returns rows after recording queries.
#[test]
fn suggestions_with_data() {
    let ctx = make_ctx();
    ctx.registry
        .record(0xABC, "MATCH (n:User) RETURN n", 50_000);
    ctx.registry
        .record(0xABC, "MATCH (n:User) RETURN n", 60_000);

    let rows = suggestions(&ctx);
    assert!(!rows.is_empty(), "should have suggestions after recording");
    assert_shape(Kind::Suggestions, &rows);
    assert_eq!(
        column(Kind::Suggestions, &rows[0], "id"),
        Value::String("0000000000000abc".into())
    );
    assert_eq!(
        column(Kind::Suggestions, &rows[0], "query"),
        Value::String("MATCH (n:User) RETURN n".into())
    );
}

/// queryStats() returns stats for recorded queries.
#[test]
fn query_stats_with_data() {
    let ctx = make_ctx();
    ctx.registry.record(0x111, "MATCH (a) RETURN a", 100);
    ctx.registry.record(0x222, "CREATE (b:X)", 200);
    ctx.registry.record(0x111, "MATCH (a) RETURN a", 150);

    let rows = query_stats(&ctx);
    assert_eq!(rows.len(), 2, "two distinct fingerprints");
    assert_shape(Kind::QueryStats, &rows);

    // First row should be the most frequently executed
    assert_eq!(column(Kind::QueryStats, &rows[0], "count"), Value::Int(2));
    // CE always returns shardsUsed=1
    assert_eq!(
        column(Kind::QueryStats, &rows[0], "shardsUsed"),
        Value::Int(1)
    );
}

/// queryStats() returns the EXPLAIN text of the plan a statement last ran
/// with, and the text follows a changed plan.
#[test]
fn query_stats_includes_plan() {
    use crate::frontend::QueryFrontend as _;
    let plan_of = |query: &str| {
        crate::frontend::CypherFrontend::new()
            .parse(query)
            .expect("parse")
            .plan
    };
    let ctx = make_ctx();
    let first = plan_of("MATCH (n:User) RETURN n");
    ctx.registry
        .record_run(0x111, "MATCH (n:User) RETURN n", 100, &first, None);

    let rows = query_stats(&ctx);
    assert_eq!(rows.len(), 1);
    assert_eq!(
        column(Kind::QueryStats, &rows[0], "plan"),
        Value::String(first.explain()),
        "plan should be stored and returned"
    );

    let changed = plan_of("MATCH (n:User) WHERE n.age > 1 RETURN n");
    ctx.registry
        .record_run(0x111, "MATCH (n:User) RETURN n", 100, &changed, None);
    assert_eq!(
        column(Kind::QueryStats, &query_stats(&ctx)[0], "plan"),
        Value::String(changed.explain()),
        "a changed plan replaces the text"
    );
}

/// slowQueries() filters by p99 threshold.
#[test]
fn slow_queries_filter() {
    let ctx = make_ctx();
    ctx.registry.record(0x111, "fast query", 10);
    ctx.registry.record(0x222, "slow query", 500_000);

    let rows = slow_queries(&ctx, &[Value::Int(10), Value::Int(1_000)]);
    assert_eq!(rows.len(), 1, "only the slow query above threshold");
    assert_shape(Kind::SlowQueries, &rows);
    assert_eq!(
        column(Kind::SlowQueries, &rows[0], "query"),
        Value::String("slow query".into())
    );
}

/// slowQueries() with the defaults the signature fills in.
#[test]
fn slow_queries_defaults() {
    let ctx = make_ctx();
    ctx.registry.record(0x111, "query", 10);

    // The p99 of the bucket holding 10μs is 25μs, under the 100μs default.
    let rows = slow_queries(&ctx, &[Value::Int(20), Value::Int(100)]);
    assert!(rows.is_empty());
}

/// A negative limit returns nothing instead of wrapping to a huge one.
#[test]
fn slow_queries_negative_limit_returns_nothing() {
    let ctx = make_ctx();
    ctx.registry.record(0x222, "slow query", 500_000);
    assert!(slow_queries(&ctx, &[Value::Int(-1), Value::Int(0)]).is_empty());
}

/// dismiss() marks a fingerprint as dismissed.
#[test]
fn dismiss_and_check() {
    let ctx = make_ctx();
    ctx.registry.record(0xABC, "MATCH (n) RETURN n", 50_000);

    assert!(!suggestions(&ctx).is_empty());

    let id = [Value::String("0000000000000abc".to_string())];
    let result = paid(|budget| dismiss(&ctx, &id, budget));
    assert_eq!(result.len(), 1);
    assert_shape(Kind::Dismiss, &result);
    assert_eq!(
        column(Kind::Dismiss, &result[0], "dismissed"),
        Value::Bool(true)
    );

    assert!(
        suggestions(&ctx).is_empty(),
        "dismissed fingerprint should be excluded"
    );
}

/// reset() clears everything.
#[test]
fn reset_clears_all() {
    let ctx = make_ctx();
    ctx.registry.record(0xABC, "query", 100);
    ctx.dismissed.dismiss(0xABC);

    let rows = paid(|budget| reset(&ctx, budget));
    assert_shape(Kind::Reset, &rows);

    assert_eq!(ctx.registry.fingerprint_count(), 0);
    assert!(!ctx.dismissed.is_dismissed(0xABC));
}

/// Whether `answer` is a refusal for memory.
fn refused(answer: Result<Vec<ProcedureRow>, ExecutionError>) -> bool {
    matches!(
        answer,
        Err(ExecutionError::Budget(
            coordinode_core::budget::BudgetStop::Memory { .. }
        ))
    )
}

/// A procedure that changes the advisor's state and cannot pay for its answer
/// is refused before it changes anything.
#[test]
fn a_refused_answer_changes_nothing() {
    let ctx = make_ctx();
    ctx.registry.record(0xABC, "query", 100);
    ctx.dismissed.dismiss(0xDEF);
    let room = QueryBudget::new(8);

    assert!(refused(reset(&ctx, &room)));
    assert_eq!(ctx.registry.fingerprint_count(), 1);
    assert!(ctx.dismissed.is_dismissed(0xDEF));

    let id = [Value::String("abc".to_string())];
    assert!(refused(dismiss(&ctx, &id, &room)));
    assert!(!ctx.dismissed.is_dismissed(0xABC));
}

/// The query shapes left out of an answer cost it no memory: a large one that
/// is not among those returned fits no copy of it in the room given. Bug
/// prevented: every shape was copied, then all but the first ones dropped.
#[test]
fn shapes_left_out_of_an_answer_are_not_copied() {
    const LARGE: usize = 1 << 20;
    let ctx = make_ctx();
    ctx.registry.record(0, &"q".repeat(LARGE), 10);
    for fingerprint in 1..=100 {
        for _ in 0..2 {
            ctx.registry.record(fingerprint, "RETURN 1", 1_000);
        }
    }
    let room = || QueryBudget::new(LARGE as u64 / 2);

    assert_eq!(super::query_stats(&ctx, &room()).unwrap().len(), 100);
    assert_eq!(super::suggestions(&ctx, &room()).unwrap().len(), 10);
    let slow = [Value::Int(20), Value::Int(100)];
    assert_eq!(super::slow_queries(&ctx, &slow, &room()).unwrap().len(), 20);
    // Asked for, it is paid for before it is copied.
    let all = [Value::Int(200), Value::Int(0)];
    let short = room();
    assert!(refused(super::slow_queries(&ctx, &all, &short)));
    assert_eq!(short.memory_used(), 0, "a refused call keeps nothing");
}

/// Dismissed shapes give their places to those after them, however many they
/// are.
#[test]
fn dismissed_shapes_leave_their_places_to_the_next() {
    let ctx = make_ctx();
    for fingerprint in 1..=200 {
        ctx.registry.record(fingerprint, "dismissed", 1_000_000);
        ctx.dismissed.dismiss(fingerprint);
    }
    ctx.registry.record(0xABC, "kept", 10);

    let rows = suggestions(&ctx);
    assert_eq!(rows.len(), 1);
    assert_eq!(
        column(Kind::Suggestions, &rows[0], "query"),
        Value::String("kept".into())
    );
}

/// The N+1 alerts of a query shape come before its own suggestion, and all of
/// them count towards the ten returned.
#[test]
fn alerts_come_first_and_count_towards_the_ten() {
    let ctx = AdvisorContext {
        nplus1: Arc::new(NPlus1Detector::with_config(NPlus1Config {
            threshold: 1,
            ..NPlus1Config::default()
        })),
        ..make_ctx()
    };
    let kinds = |rows: &[ProcedureRow]| -> Vec<Value> {
        rows.iter()
            .map(|row| column(Kind::Suggestions, row, "kind"))
            .collect()
    };
    let kind = |kind: SuggestionKind| Value::String(kind.to_string());

    ctx.registry.record(1, "MATCH (n) RETURN n", 1_000_000);
    ctx.registry.record(2, "RETURN 1", 10);
    let calls_from = |line| {
        let source = SourceContext::new("src/a.rs", line, "load");
        ctx.nplus1.record(1, "MATCH (n) RETURN n", &source);
    };
    calls_from(7);
    let rows = suggestions(&ctx);
    assert_eq!(
        kinds(&rows),
        [
            kind(SuggestionKind::BatchRewrite),
            kind(SuggestionKind::CreateIndex),
            kind(SuggestionKind::CreateIndex),
        ]
    );
    assert_eq!(
        column(Kind::Suggestions, &rows[0], "explanation"),
        Value::String(ctx.nplus1.active_alerts()[0].suggestion.explanation.clone())
    );

    (8..40).for_each(calls_from);
    assert_eq!(
        kinds(&suggestions(&ctx)),
        vec![kind(SuggestionKind::BatchRewrite); 10]
    );
}

/// dismiss() with invalid hex is refused, naming the argument.
#[test]
fn dismiss_invalid_hex() {
    let ctx = make_ctx();
    assert!(names_the_id(&ctx, Value::String("not-hex".to_string())));
}

/// Whether `dismiss` refuses `id` as an invalid argument, naming it.
fn names_the_id(ctx: &AdvisorContext, id: Value) -> bool {
    matches!(
        dismiss(ctx, &[id], &QueryBudget::new(1 << 20)),
        Err(ExecutionError::Procedure(
            ProcedureError::InvalidArgument { argument, .. }
        )) if argument == "id"
    )
}

/// dismiss(null) is refused rather than dismissing nothing silently.
#[test]
fn dismiss_null_is_refused() {
    let ctx = make_ctx();
    assert!(names_the_id(&ctx, Value::Null));
}

/// Each advisor procedure lists the mode that matches what it touches:
/// reading the registry is READ, changing this node's advisor state is DBMS.
#[test]
fn advisor_modes() {
    for (kind, mode) in [
        (Kind::Suggestions, ProcedureMode::Read),
        (Kind::QueryStats, ProcedureMode::Read),
        (Kind::SlowQueries, ProcedureMode::Read),
        (Kind::Dismiss, ProcedureMode::Dbms),
        (Kind::Reset, ProcedureMode::Dbms),
    ] {
        assert_eq!(AdvisorProcedure::new(kind).signature().mode, mode);
    }
}
