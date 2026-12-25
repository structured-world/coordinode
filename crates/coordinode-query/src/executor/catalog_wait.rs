//! What a statement changing the catalog waits for: the fold of an earlier
//! change it overlaps, then the operation carrying out its own: a proof over
//! the stored nodes or the build of an index. The wait is a value of its own,
//! so it is taken where the statement runs or, for a caller sharing the
//! database behind a lock, once that caller has given the database back.

use std::time::Instant;

use coordinode_core::budget::QueryBudget;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::NodeConstraint;
use coordinode_modality::StoreError;

use super::row::Row;
use super::runner::ExecutionError;
use crate::index::{
    BuildError, GenerationId, IndexBuildOutcome, IndexBuildService, IndexDefinition,
};

/// A wait a statement stopped before, left in
/// [`StatementStep::Waits`](super::runner::StatementStep::Waits).
pub enum CatalogWait {
    /// Before the change: nothing of it was made.
    Fold(FoldWait),
    /// After it: the change is committed and is being carried out.
    Proof(ProofWait),
}

impl CatalogWait {
    /// Wait, within `budget` and the statement's own end of its waits.
    ///
    /// # Errors
    ///
    /// [`ExecutionError::Budget`] for a statement cancelled or out of time;
    /// the refusal it would have waited out, when the fold did not go through
    /// in time; the index catalog could not be read. A change already
    /// committed stands whatever ends the wait for its proof.
    pub fn outwait(self, budget: &QueryBudget) -> Result<WaitEnded, ExecutionError> {
        match self {
            Self::Fold(wait) => wait.outwait(budget).map(WaitEnded::Folded),
            Self::Proof(wait) => wait.outwait(budget).map(WaitEnded::Proved),
        }
    }
}

/// What a statement goes on from once its wait has ended.
#[derive(Debug, Clone)]
pub enum WaitEnded {
    /// The change is made again from its beginning; every later wait of the
    /// statement ends by this instant too.
    Folded(Instant),
    /// The change was made before the wait: only its answer is left.
    Proved(ProvedChange),
}

/// The wait for the fold of an earlier change this one overlaps.
pub struct FoldWait {
    builds: IndexBuildService,
    /// The refusal the overlap met.
    refused: ExecutionError,
    /// The end of all the statement's waits.
    until: Instant,
}

impl FoldWait {
    /// The wait that ends `refused`, or `refused` itself when no fold ends
    /// it.
    pub(super) fn ending(
        refused: ExecutionError,
        builds: &IndexBuildService,
        until: Instant,
    ) -> Result<Self, ExecutionError> {
        if !matches!(
            refused,
            ExecutionError::Modality(StoreError::PartsNotFolded { .. })
        ) {
            return Err(refused);
        }
        Ok(Self {
            builds: builds.clone(),
            refused,
            until,
        })
    }

    /// Wait for the fold; the end of the statement's waits, for the next.
    pub(super) fn outwait(self, budget: &QueryBudget) -> Result<Instant, ExecutionError> {
        let waited = self
            .builds
            .outwait_fold(self.refused, self.until, Some(budget.cancelled()));
        if let Err(refused) = waited {
            // The statement's own end, when that ended the wait.
            budget.check()?;
            return Err(refused);
        }
        Ok(self.until)
    }
}

/// The wait for the operation carrying out a committed change.
pub struct ProofWait {
    pub(super) builds: IndexBuildService,
    pub(super) until: Instant,
    pub(super) change: CommittedChange,
}

impl ProofWait {
    /// Wait for the operation, up to the end of the statement's waits. It
    /// goes on whatever ends the wait. A statement with time left goes on
    /// without the outcome; one out of time is refused.
    pub(super) fn outwait(self, budget: &QueryBudget) -> Result<ProvedChange, ExecutionError> {
        let outcome = self.builds.wait_until(
            self.change.operation(),
            Some(self.until),
            Some(budget.cancelled()),
        )?;
        if outcome.is_none() {
            // The statement's own end, when that ended the wait: it is
            // refused as late, its change standing.
            budget.check()?;
        }
        Ok(ProvedChange {
            change: self.change,
            outcome,
        })
    }
}

/// A committed change of the catalog an operation of the engine's executor
/// carries out, with what its statement answers from.
#[derive(Debug, Clone)]
pub(super) enum CommittedChange {
    Implication(ImplicationChange),
    /// `CREATE INDEX`: an index of no constraint.
    IndexCreated(Box<IndexDefinition>),
    /// `REINDEX`: the new generation.
    IndexRebuilt(Box<IndexDefinition>),
    Constraint(Box<ConstraintChange>),
}

impl CommittedChange {
    /// The operation carrying it out.
    pub(super) fn operation(&self) -> GenerationId {
        match self {
            Self::Implication(change) => change.operation,
            Self::IndexCreated(def) | Self::IndexRebuilt(def) => def.generation,
            Self::Constraint(change) => match &change.carried_out_by {
                ConstraintOperation::Build(def) => def.generation,
                ConstraintOperation::Certification(operation) => *operation,
            },
        }
    }

    /// The label it is of.
    pub(super) fn label(&self) -> &str {
        match self {
            Self::Implication(change) => &change.label,
            Self::IndexCreated(def) | Self::IndexRebuilt(def) => &def.label,
            Self::Constraint(change) => &change.label,
        }
    }
}

/// A committed constraint, enforced on every write and not active yet.
#[derive(Debug, Clone)]
pub(super) struct ConstraintChange {
    pub(super) label: String,
    pub(super) constraint: NodeConstraint,
    pub(super) carried_out_by: ConstraintOperation,
}

/// What makes a constraint active.
#[derive(Debug, Clone)]
pub(super) enum ConstraintOperation {
    /// The build of the index it owns.
    Build(Box<IndexDefinition>),
    /// The proof of its label's stored nodes.
    Certification(GenerationId),
}

/// A committed change of what a type implies.
#[derive(Debug, Clone)]
pub(super) struct ImplicationChange {
    pub(super) label: String,
    /// What it is to imply once proved.
    pub(super) wanted: Vec<String>,
    /// What it implies until then.
    pub(super) before: Vec<String>,
    /// The operation proving it.
    pub(super) operation: GenerationId,
}

/// A committed change with what its operation came to; `None` while it goes
/// on.
#[derive(Debug, Clone)]
pub struct ProvedChange {
    pub(super) change: CommittedChange,
    pub(super) outcome: Option<IndexBuildOutcome>,
}

impl ImplicationChange {
    /// The statement's row after its proof came to `outcome`: the label, the
    /// implication in force and, while the proof goes on, its operation.
    ///
    /// # Errors
    ///
    /// What the proof found against the change, or that it was cancelled.
    pub(super) fn row(self, outcome: Option<IndexBuildOutcome>) -> Result<Row, ExecutionError> {
        let Self {
            label,
            wanted,
            before,
            operation,
        } = self;
        let (implies, operation) = match outcome {
            Some(IndexBuildOutcome::Published { .. }) => (wanted, Value::Null),
            Some(IndexBuildOutcome::Failed(BuildError::Other(reason))) => {
                return Err(ExecutionError::SchemaViolation(format!(
                    "cannot change what :{label} implies: {reason}"
                )));
            }
            Some(IndexBuildOutcome::Failed(BuildError::IndexEntry(entry))) => {
                return Err(StoreError::IndexEntry(entry).into());
            }
            Some(IndexBuildOutcome::Failed(BuildError::Budget(stop))) => {
                return Err(ExecutionError::Budget(stop));
            }
            Some(IndexBuildOutcome::Failed(BuildError::Duplicate(v))) => return Err(v.into()),
            Some(IndexBuildOutcome::Cancelled) => {
                return Err(ExecutionError::CatalogRefused(format!(
                    "the change of what :{label} implies was cancelled"
                )));
            }
            // Still being proved: the implication in force is the one before.
            None => (
                before,
                Value::Int(super::runner::operation_value(operation)),
            ),
        };
        Ok(implication_row(label, implies, true, operation))
    }
}

/// One row of `ALTER NODE TYPE ... SET IMPLIES`.
pub(super) fn implication_row(
    label: String,
    implies: Vec<String>,
    changed: bool,
    operation: Value,
) -> Row {
    let mut row = Row::new();
    row.insert("label".to_string(), Value::String(label));
    row.insert(
        "implies".to_string(),
        Value::Array(implies.into_iter().map(Value::String).collect()),
    );
    row.insert("changed".to_string(), Value::Bool(changed));
    row.insert("operation".to_string(), operation);
    row
}
