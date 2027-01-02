//! Built-in advisor procedures: `db.advisor.*`.
//!
//! These procedures expose query performance data through the Cypher CALL syntax:
//! - `db.advisor.suggestions()` — top 10 suggestions ranked by impact
//! - `db.advisor.queryStats()` — top 100 query fingerprints by count
//! - `db.advisor.slowQueries(limit, minTime)` — queries above P99 threshold
//! - `db.advisor.dismiss(id)` — suppress a suggestion by fingerprint
//! - `db.advisor.reset()` — clear all advisor state

use core::fmt::Display;
use std::collections::HashSet;
use std::sync::{Arc, Mutex, PoisonError};

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::types::Value;

use super::nplus1::NPlus1Detector;
use super::registry::{QueryRegistry, QueryStats, Ranking};
use super::suggest::{Severity, SuggestionKind};
use crate::executor::runner::{ExecutionContext, ExecutionError};
use crate::procedure::{
    FieldSignature, Procedure, ProcedureError, ProcedureMode, ProcedureSignature, ValueType,
    listed_rows_bytes, shown_value, text_value,
};

/// Manages dismissed suggestion fingerprints.
///
/// When a suggestion is dismissed via `db.advisor.dismiss(fingerprint)`,
/// it won't appear in `db.advisor.suggestions()` until `db.advisor.reset()`.
///
/// Multi-instance note: dismissed set is per-node in-memory state.
/// In a 3-node CE cluster, dismissals are node-local.
pub struct DismissedSet {
    fingerprints: Mutex<HashSet<u64>>,
}

impl DismissedSet {
    pub fn new() -> Self {
        Self {
            fingerprints: Mutex::new(HashSet::new()),
        }
    }

    /// Dismiss a fingerprint. Returns true if newly dismissed.
    pub fn dismiss(&self, fingerprint: u64) -> bool {
        let mut set = self
            .fingerprints
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        set.insert(fingerprint)
    }

    /// Check if a fingerprint is dismissed.
    pub fn is_dismissed(&self, fingerprint: u64) -> bool {
        let set = self
            .fingerprints
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        set.contains(&fingerprint)
    }

    /// The dismissed fingerprints, for one selection that asks about many.
    fn current(&self) -> std::sync::MutexGuard<'_, HashSet<u64>> {
        self.fingerprints
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Clear all dismissals.
    pub fn reset(&self) {
        let mut set = self
            .fingerprints
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        set.clear();
    }
}

impl Default for DismissedSet {
    fn default() -> Self {
        Self::new()
    }
}

/// The advisor state the `db.advisor.*` procedures read and reset.
pub struct AdvisorContext {
    pub registry: Arc<QueryRegistry>,
    pub nplus1: Arc<NPlus1Detector>,
    pub dismissed: Arc<DismissedSet>,
}

/// One returned row: one value per output column, in signature order.
pub type ProcedureRow = Vec<Value>;

/// The `db.advisor.*` procedures, for the built-in catalog.
pub(crate) fn procedures() -> Vec<Arc<dyn Procedure>> {
    vec![
        Arc::new(AdvisorProcedure::new(Kind::Suggestions)),
        Arc::new(AdvisorProcedure::new(Kind::QueryStats)),
        Arc::new(AdvisorProcedure::new(Kind::SlowQueries)),
        Arc::new(AdvisorProcedure::new(Kind::Dismiss)),
        Arc::new(AdvisorProcedure::new(Kind::Reset)),
    ]
}

/// Which advisor procedure.
#[derive(Clone, Copy)]
enum Kind {
    Suggestions,
    QueryStats,
    SlowQueries,
    Dismiss,
    Reset,
}

struct AdvisorProcedure {
    kind: Kind,
    signature: ProcedureSignature,
}

impl AdvisorProcedure {
    fn new(kind: Kind) -> Self {
        let sources = || ValueType::List(Box::new(ValueType::String));
        let signature = match kind {
            Kind::Suggestions => ProcedureSignature::new(
                "db.advisor.suggestions",
                ProcedureMode::Read,
                "The ten highest-impact suggestions for recorded queries.",
            )
            .output("id", ValueType::String)
            .output("severity", ValueType::String)
            .output("kind", ValueType::String)
            .output("query", ValueType::String)
            .output("explanation", ValueType::String)
            .output("ddl", ValueType::String)
            .output("impact", ValueType::Float)
            .output("sources", sources()),
            Kind::QueryStats => ProcedureSignature::new(
                "db.advisor.queryStats",
                ProcedureMode::Read,
                "The hundred most executed query shapes with their timings.",
            )
            .output("fingerprint", ValueType::String)
            .output("query", ValueType::String)
            .output("count", ValueType::Integer)
            .output("avgTime", ValueType::Integer)
            .output("p99Time", ValueType::Integer)
            .output("plan", ValueType::String)
            .output("shardsUsed", ValueType::Integer)
            .output("sources", sources()),
            Kind::SlowQueries => ProcedureSignature::new(
                "db.advisor.slowQueries",
                ProcedureMode::Read,
                "Query shapes whose p99 latency in microseconds is at least minTime.",
            )
            .input(FieldSignature::new("limit", ValueType::Integer).with_default(Value::Int(20)))
            .input(FieldSignature::new("minTime", ValueType::Integer).with_default(Value::Int(100)))
            .output("query", ValueType::String)
            .output("p99Time", ValueType::Integer)
            .output("count", ValueType::Integer)
            .output("plan", ValueType::String)
            .output("sources", sources()),
            Kind::Dismiss => ProcedureSignature::new(
                "db.advisor.dismiss",
                ProcedureMode::Dbms,
                "Hide a query shape's suggestions on this node until db.advisor.reset().",
            )
            .input(FieldSignature::new("id", ValueType::String))
            .output("id", ValueType::String)
            .output("dismissed", ValueType::Boolean),
            Kind::Reset => ProcedureSignature::new(
                "db.advisor.reset",
                ProcedureMode::Dbms,
                "Clear this node's recorded queries, N+1 alerts and dismissals.",
            )
            .output("status", ValueType::String),
        };
        Self { kind, signature }
    }
}

impl Procedure for AdvisorProcedure {
    fn signature(&self) -> &ProcedureSignature {
        &self.signature
    }

    fn call(
        &self,
        ctx: &mut ExecutionContext<'_>,
        args: Vec<Value>,
    ) -> Result<Vec<ProcedureRow>, ExecutionError> {
        let advisor = ctx.advisor.as_ref().ok_or_else(|| {
            ExecutionError::Unsupported("the query advisor is not available here".into())
        })?;
        let budget = &ctx.budget;
        match self.kind {
            Kind::Suggestions => suggestions(advisor, budget),
            Kind::QueryStats => query_stats(advisor, budget),
            Kind::SlowQueries => slow_queries(advisor, &args, budget),
            Kind::Dismiss => dismiss(advisor, &args, budget),
            Kind::Reset => reset(advisor, budget),
        }
    }
}

/// `source:line:function (N×)` for each recorded call site, charged to `paid`
/// before it is made.
fn sources_value(
    sources: &[super::SourceLocationSnapshot],
    paid: &mut MemoryCharge<'_>,
) -> Result<Value, ExecutionError> {
    paid.grow((sources.len() * size_of::<Value>()) as u64)?;
    let mut shown = Vec::with_capacity(sources.len());
    for s in sources {
        shown.push(shown_value(
            format_args!("{}:{}:{} ({}×)", s.file, s.line, s.function, s.call_count),
            paid,
        )?);
    }
    Ok(Value::Array(shown))
}

/// Suggestions `db.advisor.suggestions()` returns at most.
const SUGGESTIONS: usize = 10;

/// `db.advisor.suggestions()`: the ten suggestions with the highest impact
/// (count × p99), dismissed query shapes left out.
///
/// Missing-index suggestions come from a plan, by EXPLAIN SUGGEST; the
/// registry alone tells the N+1 alerts of a query shape and its impact.
pub(crate) fn suggestions(
    ctx: &AdvisorContext,
    budget: &QueryBudget,
) -> Result<Vec<ProcedureRow>, ExecutionError> {
    // Every shape recorded has run, so it has an impact and gives at least
    // its own suggestion: no shape past the tenth can be among the ten.
    // Kept with what pays for them, which goes after them.
    let top = {
        let dismissed = ctx.dismissed.current();
        ctx.registry.top(
            SUGGESTIONS,
            Ranking::Impact,
            |fingerprint| !dismissed.contains(&fingerprint),
            |bytes| budget.reserve(bytes),
        )?
    };
    let mut paid = budget.reserve(listed_rows_bytes(SUGGESTIONS, 0))?;
    let mut rows = Vec::with_capacity(SUGGESTIONS);
    // Highest impact first, as the shapes are.
    for stats in &top.0 {
        let mut suggest = |severity: Severity, kind: SuggestionKind, why: &dyn Display| {
            if rows.len() == SUGGESTIONS {
                return Ok(());
            }
            paid.grow((8 * size_of::<Value>()) as u64)?;
            rows.push(vec![
                shown_value(format_args!("{:016x}", stats.fingerprint), &mut paid)?,
                shown_value(severity, &mut paid)?,
                shown_value(kind, &mut paid)?,
                text_value(&stats.canonical_query, &mut paid)?,
                shown_value(why, &mut paid)?,
                Value::Null,
                Value::Float(stats.count as f64 * stats.p99_time_us as f64),
                sources_value(&stats.sources, &mut paid)?,
            ]);
            Ok::<_, ExecutionError>(())
        };
        ctx.nplus1
            .explain_alerts(stats.fingerprint, SUGGESTIONS, |why| {
                suggest(Severity::Warning, SuggestionKind::BatchRewrite, why)
            })?;
        let severity = if stats.p99_time_us > 100_000 {
            Severity::Critical
        } else if stats.p99_time_us > 10_000 {
            Severity::Warning
        } else {
            Severity::Info
        };
        suggest(
            severity,
            SuggestionKind::CreateIndex,
            &format_args!(
                "Query executed {}× with p99 {}μs: run EXPLAIN SUGGEST to see specific recommendations",
                stats.count, stats.p99_time_us,
            ),
        )?;
    }
    paid.keep_until_query_ends();
    Ok(rows)
}

/// `db.advisor.queryStats()`: the hundred query shapes executed most.
pub(crate) fn query_stats(
    ctx: &AdvisorContext,
    budget: &QueryBudget,
) -> Result<Vec<ProcedureRow>, ExecutionError> {
    let top = ctx
        .registry
        .top(100, Ranking::Count, |_| true, |bytes| budget.reserve(bytes))?;
    stats_rows(top, 8, budget, |stats, texts, paid| {
        let avg_time = stats.total_time_us.checked_div(stats.count).unwrap_or(0);
        Ok(vec![
            shown_value(format_args!("{:016x}", stats.fingerprint), paid)?,
            texts.query,
            Value::Int(stats.count as i64),
            Value::Int(avg_time as i64),
            Value::Int(stats.p99_time_us as i64),
            texts.plan,
            // One shard answered.
            Value::Int(1),
            texts.sources,
        ])
    })
}

/// The texts of one query shape as its columns hold them, paid for.
struct ShapeTexts {
    query: Value,
    plan: Value,
    sources: Value,
}

/// A row of `width` columns by `row` for each of `top`, whose query and plan
/// move into it with what pays for them.
fn stats_rows<'b>(
    top: (Vec<QueryStats>, MemoryCharge<'b>),
    width: usize,
    budget: &'b QueryBudget,
    row: impl Fn(&QueryStats, ShapeTexts, &mut MemoryCharge<'b>) -> Result<ProcedureRow, ExecutionError>,
) -> Result<Vec<ProcedureRow>, ExecutionError> {
    // A refusal here frees the shapes before what pays for them.
    let mut paid = budget.reserve(listed_rows_bytes(top.0.len(), width))?;
    let mut rows = Vec::with_capacity(top.0.len());
    let (top, mut top_paid) = top;
    for mut stats in top {
        let mut moved = |text: String| {
            top_paid.transfer(text.capacity() as u64, &mut paid)?;
            Ok::<_, ExecutionError>(Value::String(text))
        };
        let query = moved(core::mem::take(&mut stats.canonical_query))?;
        let plan = stats.last_plan.take().map_or(Ok(Value::Null), moved)?;
        let texts = ShapeTexts {
            query,
            plan,
            sources: sources_value(&stats.sources, &mut paid)?,
        };
        rows.push(row(&stats, texts, &mut paid)?);
    }
    paid.keep_until_query_ends();
    Ok(rows)
}

/// `db.advisor.slowQueries(limit, minTime)`: queries with p99 above the
/// threshold. A negative limit or threshold counts as zero.
pub(crate) fn slow_queries(
    ctx: &AdvisorContext,
    args: &[Value],
    budget: &QueryBudget,
) -> Result<Vec<ProcedureRow>, ExecutionError> {
    let non_negative = |v: Option<&Value>, default: u64| match v {
        Some(Value::Int(n)) => u64::try_from(*n).unwrap_or(0),
        _ => default,
    };
    let limit = usize::try_from(non_negative(args.first(), 20)).unwrap_or(usize::MAX);
    let min_time = non_negative(args.get(1), 100);

    let ranking = Ranking::Latency {
        min_p99_us: min_time,
    };
    let top = ctx
        .registry
        .top(limit, ranking, |_| true, |bytes| budget.reserve(bytes))?;
    stats_rows(top, 5, budget, |stats, texts, _| {
        Ok(vec![
            texts.query,
            Value::Int(stats.p99_time_us as i64),
            Value::Int(stats.count as i64),
            texts.plan,
            texts.sources,
        ])
    })
}

/// `db.advisor.dismiss(id)` — dismiss a suggestion by fingerprint hex ID.
///
/// The dismissed suggestion won't appear in `db.advisor.suggestions()`
/// until `db.advisor.reset()` is called.
pub(crate) fn dismiss(
    ctx: &AdvisorContext,
    args: &[Value],
    budget: &QueryBudget,
) -> Result<Vec<ProcedureRow>, ExecutionError> {
    let invalid = |reason: String| ProcedureError::InvalidArgument {
        procedure: "db.advisor.dismiss".into(),
        argument: "id".into(),
        reason,
    };
    let Some(Value::String(id)) = args.first() else {
        return Err(invalid("a fingerprint id is required, got null".into()).into());
    };
    let fingerprint = u64::from_str_radix(id.trim_start_matches("0x"), 16)
        .map_err(|e| invalid(format!("`{id}` is not a hexadecimal fingerprint: {e}")))?;

    // The answer is made first: refused, it leaves nothing dismissed.
    let mut paid = budget.reserve(listed_rows_bytes(1, 2))?;
    let id = text_value(id, &mut paid)?;
    paid.keep_until_query_ends();
    let was_new = ctx.dismissed.dismiss(fingerprint);
    Ok(vec![vec![id, Value::Bool(was_new)]])
}

/// `db.advisor.reset()`: clear the fingerprint registry, the N+1 detector and
/// the dismissed set.
pub(crate) fn reset(
    ctx: &AdvisorContext,
    budget: &QueryBudget,
) -> Result<Vec<ProcedureRow>, ExecutionError> {
    // The answer is made first: refused, it leaves everything recorded.
    let mut paid = budget.reserve(listed_rows_bytes(1, 1))?;
    let answer = vec![vec![text_value("OK", &mut paid)?]];
    paid.keep_until_query_ends();
    ctx.registry.reset();
    ctx.nplus1.reset();
    ctx.dismissed.reset();
    Ok(answer)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
