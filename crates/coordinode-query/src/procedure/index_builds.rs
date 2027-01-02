//! Index build operations through `CALL`: `db.indexBuilds()` lists them,
//! `db.indexBuild(operation, waitMs)` inspects one after an optional bounded
//! wait, `db.cancelIndexBuild(operation)` cancels one.
//!
//! An operation is the generation a build fills, as `CREATE INDEX` and
//! `CREATE CONSTRAINT` return it in their `operation` column. Waiting cancels
//! nothing, and a build never belongs to the statement that admitted it.

use core::time::Duration;
use std::sync::Arc;

use coordinode_core::budget::{BatchedWork, BudgetStop, MemoryCharge};
use coordinode_core::graph::types::Value;

use super::{
    FieldSignature, Procedure, ProcedureError, ProcedureMode, ProcedureSignature, ValueType,
    listed_rows_bytes, slots_bytes, text_value,
};
use crate::executor::row::push_charged;
use crate::executor::runner::{ExecutionContext, ExecutionError, operation_value};
use crate::index::{BuildPhase, BuildState, BuildStatus, GenerationId, IndexBuildService};

/// The index build procedures, for the built-in catalog.
pub(super) fn procedures() -> Vec<Arc<dyn Procedure>> {
    vec![
        Arc::new(IndexBuildProcedure::new(Kind::List)),
        Arc::new(IndexBuildProcedure::new(Kind::Inspect)),
        Arc::new(IndexBuildProcedure::new(Kind::Cancel)),
        Arc::new(IndexBuildProcedure::new(Kind::Repairs)),
    ]
}

/// Which index build procedure.
#[derive(Clone, Copy)]
enum Kind {
    List,
    Inspect,
    Cancel,
    Repairs,
}

struct IndexBuildProcedure {
    kind: Kind,
    signature: ProcedureSignature,
}

/// The columns describing one build, in the order [`status_row`] fills them.
fn with_status_columns(signature: ProcedureSignature) -> ProcedureSignature {
    signature
        .output("operation", ValueType::Integer)
        .output("index", ValueType::String)
        .output("label", ValueType::String)
        .output("state", ValueType::String)
        .output("phase", ValueType::String)
        .output("indexed", ValueType::Integer)
        .output("failure", ValueType::String)
        .output("renameProperty", ValueType::String)
        .output("repaired", ValueType::Integer)
}

impl IndexBuildProcedure {
    fn new(kind: Kind) -> Self {
        let signature = match kind {
            Kind::List => with_status_columns(ProcedureSignature::new(
                "db.indexBuilds",
                ProcedureMode::Read,
                "Every index build with its operation, state and progress.",
            )),
            Kind::Inspect => with_status_columns(
                ProcedureSignature::new(
                    "db.indexBuild",
                    ProcedureMode::Read,
                    "One index build, after waiting up to waitMs for its outcome; waiting \
                     cancels nothing.",
                )
                .input(FieldSignature::new("operation", ValueType::Integer))
                .input(
                    FieldSignature::new("waitMs", ValueType::Integer).with_default(Value::Int(0)),
                ),
            ),
            Kind::Cancel => ProcedureSignature::new(
                "db.cancelIndexBuild",
                ProcedureMode::Schema,
                "Cancel an index build: a new index is withdrawn with the constraint owning \
                 it, a rebuilt one kept failed. A build that already has an outcome keeps it.",
            )
            .input(FieldSignature::new("operation", ValueType::Integer))
            .output("operation", ValueType::Integer)
            .output("cancelled", ValueType::Boolean)
            .output("state", ValueType::String),
            Kind::Repairs => ProcedureSignature::new(
                "db.indexBuildRepairs",
                ProcedureMode::Read,
                "The duplicates an index build repaired with ON DUPLICATE RENAME: each node, \
                 and the value replaced by which.",
            )
            .input(FieldSignature::new("operation", ValueType::Integer))
            .output("node", ValueType::Integer)
            .output("property", ValueType::String)
            .output("oldValue", ValueType::String)
            .output("newValue", ValueType::String),
        };
        Self { kind, signature }
    }
}

impl Procedure for IndexBuildProcedure {
    fn signature(&self) -> &ProcedureSignature {
        &self.signature
    }

    fn call(
        &self,
        ctx: &mut ExecutionContext<'_>,
        args: Vec<Value>,
    ) -> Result<Vec<Vec<Value>>, ExecutionError> {
        let builds = ctx.index_builds.ok_or_else(|| {
            ExecutionError::Unsupported("index builds are not available here".into())
        })?;
        let width = self.signature.outputs.len();
        match self.kind {
            Kind::List => {
                let mut work = BatchedWork::new(&ctx.budget);
                let mut paid = ctx.budget.empty_charge();
                let mut rows = Vec::new();
                builds.visit_builds(&ctx.budget.empty_charge(), |status| {
                    work.add(1)?;
                    paid.grow(slots_bytes(width))?;
                    let row = status_row(&status, &mut paid)?;
                    push_charged(&mut rows, row, &mut paid)?;
                    Ok::<_, ExecutionError>(())
                })?;
                work.finish()?;
                paid.keep_until_query_ends();
                Ok(rows)
            }
            Kind::Inspect => {
                let operation = operation_arg(&self.signature.name, &args)?;
                let wait = wait_arg(&self.signature.name, args.get(1))?;
                ctx.await_called_build(builds, operation, wait)?;
                let mut read = ctx.budget.empty_charge();
                let status = builds
                    .status_within(operation, Duration::ZERO, &mut read)?
                    .ok_or_else(|| unknown(&self.signature.name, operation))?;
                let mut paid = ctx.budget.reserve(listed_rows_bytes(1, width))?;
                let row = status_row(&status, &mut paid)?;
                paid.keep_until_query_ends();
                Ok(vec![row])
            }
            Kind::Cancel => {
                let operation = operation_arg(&self.signature.name, &args)?;
                // Before the build is cancelled, which a refusal of the
                // answer could not take back.
                ctx.hold(listed_rows_bytes(1, width) + LONGEST_STATE)?;
                cancel(ctx, builds, &self.signature.name, operation)
            }
            Kind::Repairs => {
                let operation = operation_arg(&self.signature.name, &args)?;
                // The statement's own view, as its nodes are read: a repair
                // listed here is part of what the statement reads of the
                // node, and an operation past the view is not there yet.
                let view = ctx
                    .mvcc_snapshot
                    .or(ctx.txn.adj_snapshot())
                    .unwrap_or_else(|| ctx.engine.view_snapshot());
                // As many as the nodes the build repaired: each is counted
                // and paid for as it is read.
                let mut work = BatchedWork::new(&ctx.budget);
                let mut paid = ctx.budget.empty_charge();
                let mut rows = Vec::new();
                let known =
                    builds.visit_repairs_at(view, operation, &mut paid, |repair, paid| {
                        work.add(1)?;
                        // The row's slots; its place in the list is charged
                        // as the list grows.
                        paid.grow(slots_bytes(width))?;
                        let row = vec![
                            // The id as `id(n)` returns it.
                            Value::Int(repair.node as i64),
                            Value::String(repair.property),
                            Value::String(repair.old),
                            Value::String(repair.new),
                        ];
                        push_charged(&mut rows, row, paid)?;
                        Ok::<_, ExecutionError>(())
                    })?;
                work.finish()?;
                if !known {
                    return Err(unknown(&self.signature.name, operation));
                }
                paid.keep_until_query_ends();
                Ok(rows)
            }
        }
    }
}

/// What the longest text of a `state` column takes.
pub(super) const LONGEST_STATE: u64 = "CANCELLED".len() as u64;

/// Cancel build `operation`: a recorded build through its record, the build
/// of a vector index declared with its dimension by stopping it here. The
/// caller paid for the row.
fn cancel(
    ctx: &ExecutionContext<'_>,
    builds: &IndexBuildService,
    procedure: &str,
    operation: GenerationId,
) -> Result<Vec<Vec<Value>>, ExecutionError> {
    let cancelled = builds
        .cancel(operation)
        .map_err(ExecutionError::Unsupported)?;
    // The state a cancellation leaves is not read back: that read could be
    // refused, and the build is cancelled already.
    let state = if cancelled {
        "CANCELLED"
    } else {
        let mut read = ctx.budget.empty_charge();
        let status = builds
            .status_within(operation, Duration::ZERO, &mut read)?
            .ok_or_else(|| unknown(procedure, operation))?;
        state(&status)
    };
    Ok(vec![vec![
        Value::Int(operation_value(operation)),
        Value::Bool(cancelled),
        Value::String(state.into()),
    ]])
}

/// One build as the status columns show it, its texts charged to `paid`,
/// which has paid for the row.
fn status_row(status: &BuildStatus, paid: &mut MemoryCharge<'_>) -> Result<Vec<Value>, BudgetStop> {
    let index = status.index.as_ref();
    let record = status.record.as_ref();
    let phase = status.phase.map(|phase| match phase {
        BuildPhase::AwaitingSeat => "AWAITING_SEAT",
        BuildPhase::AwaitingOlderTransactions => "AWAITING_OLDER_TRANSACTIONS",
        BuildPhase::Indexing { .. } => "INDEXING",
    });
    let renamed = record.and_then(|r| r.on_duplicate.as_ref());
    let mut text = |text: Option<&str>| text.map_or(Ok(Value::Null), |text| text_value(text, paid));
    Ok(vec![
        Value::Int(operation_value(status.generation)),
        text(index.and_then(|i| i.name.as_deref()))?,
        text(index.map(|i| i.label.as_str()))?,
        text(Some(state(status)))?,
        text(phase)?,
        status
            .indexed()
            .map_or(Value::Null, |n| Value::Int(count(n))),
        text(status.failure())?,
        text(renamed.map(|r| r.property.as_str()))?,
        record.map_or(Value::Null, |r| Value::Int(count(r.repaired))),
    ])
}

/// The `state` column: the record's state, or `RUNNING` for a build this
/// member runs for itself, which keeps no record.
fn state(status: &BuildStatus) -> &'static str {
    match status.record.as_ref().map(|r| &r.state) {
        Some(BuildState::Accepted) => "ACCEPTED",
        Some(BuildState::Running { .. }) | None => "RUNNING",
        Some(BuildState::Published) => "PUBLISHED",
        Some(BuildState::Failed { .. }) => "FAILED",
        Some(BuildState::Cancelled) => "CANCELLED",
    }
}

/// A count as a query value.
fn count(n: u64) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The `operation` argument as the generation it names.
fn operation_arg(procedure: &str, args: &[Value]) -> Result<GenerationId, ProcedureError> {
    match args.first() {
        Some(Value::Int(n)) => u64::try_from(*n)
            .ok()
            .map(GenerationId::from_raw)
            .ok_or_else(|| ProcedureError::InvalidArgument {
                procedure: procedure.into(),
                argument: "operation".into(),
                reason: format!("{n} is not an index build operation"),
            }),
        _ => Err(ProcedureError::InvalidArgument {
            procedure: procedure.into(),
            argument: "operation".into(),
            reason: "an operation is required, got null".into(),
        }),
    }
}

/// The `waitMs` argument as a duration; null waits not at all.
fn wait_arg(procedure: &str, arg: Option<&Value>) -> Result<Duration, ProcedureError> {
    match arg {
        Some(Value::Int(ms)) => u64::try_from(*ms).map(Duration::from_millis).map_err(|_| {
            ProcedureError::InvalidArgument {
                procedure: procedure.into(),
                argument: "waitMs".into(),
                reason: format!("{ms} is negative"),
            }
        }),
        _ => Ok(Duration::ZERO),
    }
}

/// No build has `operation`.
fn unknown(procedure: &str, operation: GenerationId) -> ExecutionError {
    ProcedureError::InvalidArgument {
        procedure: procedure.into(),
        argument: "operation".into(),
        reason: format!("no index build has operation {}", operation.as_raw()),
    }
    .into()
}
