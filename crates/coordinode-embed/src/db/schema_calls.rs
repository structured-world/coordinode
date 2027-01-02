//! Schema calls that may wait: a publication for the fold of an earlier
//! change it overlaps, a definition for its proof, an awaited package for its
//! builds, and an answer that a definition is in force until a view holds it.
//! The database is taken for each step and given back for each wait,
//! so one shared behind a lock serves everyone else, a caller that needs it
//! exclusively included, for as long as the wait takes.

use core::ops::Deref;
use core::time::Duration;
use std::time::Instant;

use coordinode_core::budget::{BudgetStop, CancelFlag, Thrown};
use coordinode_core::schema::definition::{EdgeTypeSchema, LabelSchema};
use coordinode_core::txn::command::ActingContext;
use coordinode_modality::StoreError;
use coordinode_query::executor::runner::ExecutionError;
use coordinode_query::index::{BuildError, GenerationId, IndexBuildOutcome};

use super::catalog::{CatalogOptions, check_label_declaration};
use super::package::{Attempt, Declarations, Existing, Published};
use super::{
    Database, DatabaseError, PublishOptions, Readiness, SchemaPackage, SchemaPublication,
    SchemaReadiness, ViewHolding,
};

/// What a schema call takes the database for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LentFor {
    /// An attempt that may change the catalog. Refused when the call may no
    /// longer make one: nothing of it ran.
    Attempt,
    /// The answer of a call that has changed the catalog, or changes nothing.
    /// Refused only when the database could not be lent within the call's
    /// time: what the call did stands.
    Answer,
}

/// Schema calls over a database taken through `lend`, once for each step and
/// never through a wait. Every step of one call must be lent the same
/// database.
pub struct SchemaCalls<L> {
    lend: L,
    deadline: Option<Instant>,
    cancel: Option<CancelFlag>,
}

impl<'d> SchemaCalls<()> {
    /// The calls of a caller that holds `database` itself.
    pub(super) fn on(
        database: &'d Database,
    ) -> SchemaCalls<impl Fn(LentFor) -> Result<&'d Database, DatabaseError>> {
        SchemaCalls::lent(move |_| Ok(database))
    }
}

impl<L, G> SchemaCalls<L>
where
    L: Fn(LentFor) -> Result<G, DatabaseError>,
    G: Deref<Target = Database>,
{
    /// Calls over the database `lend` gives, bounded only by their own waits.
    pub fn lent(lend: L) -> Self {
        Self {
            lend,
            deadline: None,
            cancel: None,
        }
    }

    /// The same calls ending by `deadline`, or once `cancel` is thrown,
    /// every wait of theirs included. A publication not yet handed to its
    /// commit by then publishes nothing. One handed over is not taken back:
    /// it commits or is refused as if the call had no end, the proofs and
    /// builds it started go on, and only the call stops waiting for them.
    /// How long the database itself is waited for is `lend`'s to bound: a
    /// cancellation thrown meanwhile is heard once the database is lent,
    /// before anything is published.
    #[must_use]
    pub fn ending(mut self, deadline: Option<Instant>, cancel: Option<CancelFlag>) -> Self {
        self.deadline = deadline;
        self.cancel = cancel;
        self
    }

    /// [`Database::publish_schema_with`]. Answers once the publication
    /// committed: whether its objects can be used is
    /// [`Self::await_schema`]'s to say.
    ///
    /// # Errors
    ///
    /// As there; [`DatabaseError::Budget`] for a call cancelled or out of
    /// time before its publication was handed to its commit: nothing is
    /// published.
    pub fn publish_schema(
        &self,
        package: SchemaPackage,
        options: &PublishOptions,
    ) -> Result<SchemaPublication, DatabaseError> {
        // Checking the package and digesting it takes time of its own.
        self.check()?;
        self.publish(&Declarations::of_package(package, options)?, None)
            .map(|published| published.report)
    }

    /// [`Database::define_label_with`], answering with the definition this
    /// call put in force, or, while it is still being proved, published as a
    /// candidate: never one a later change made of it.
    ///
    /// # Errors
    ///
    /// As there and as [`Self::publish_schema`]. [`DatabaseError::Budget`]
    /// also for a call that ended after its definition was published, while
    /// it was being proved or before the next operation could use it: the
    /// definition stands, the proof goes on, and nothing is to be repeated.
    pub fn define_label(
        &self,
        schema: LabelSchema,
        options: &CatalogOptions,
    ) -> Result<LabelSchema, DatabaseError> {
        self.publish_label_definition(options.actor.clone(), schema, Existing::Refuse)
    }

    /// [`Database::define_edge_type_with`], answering with the definition this
    /// call's commit published, once the next operation can use it: never one
    /// a later change made of it.
    ///
    /// # Errors
    ///
    /// As there and as [`Self::publish_schema`]. [`DatabaseError::Budget`]
    /// also for a call that ended after its definition was published, before
    /// the next operation could use it: the definition stands.
    pub fn define_edge_type(
        &self,
        schema: EdgeTypeSchema,
        options: &CatalogOptions,
    ) -> Result<EdgeTypeSchema, DatabaseError> {
        let name = schema.name.clone();
        let published = self.publish(
            &Declarations {
                actor: options.actor.clone(),
                edge_types: vec![(schema, Existing::Refuse)],
                ..Declarations::default()
            },
            None,
        )?;
        self.await_in_view(&published.in_view)?;
        published
            .edge_types
            .into_iter()
            .next()
            .ok_or_else(|| left_no_definition("edge type", &name))
    }

    /// [`Database::await_schema`], for no longer than the call lasts.
    ///
    /// # Errors
    ///
    /// As [`Self::await_operations`].
    pub fn await_schema(
        &self,
        publication: &SchemaPublication,
        wait: Duration,
    ) -> Result<SchemaReadiness, DatabaseError> {
        let waited: Vec<_> = publication
            .objects
            .iter()
            .filter_map(super::PublishedObject::awaited_operation)
            .collect();
        // One end for all of it.
        let end = self.end_of(wait)?;
        let outcomes = self.operations_by(&waited, end)?;
        let holding = (self.lend)(LentFor::Answer)?.publication_in_view(publication);
        let in_view = match holding {
            Some(holding) => holding.met_by(&self.budget(), end)?,
            None => true,
        };
        (self.lend)(LentFor::Answer)?.readiness_after(publication, outcomes, in_view)
    }

    /// [`Database::await_operations`], for no longer than the call lasts.
    ///
    /// # Errors
    ///
    /// As there; [`DatabaseError::Budget`] for a call cancelled, or out of
    /// time before its answer: the operations go on.
    pub fn await_operations(
        &self,
        operations: &[GenerationId],
        wait: Duration,
    ) -> Result<Vec<(GenerationId, Readiness)>, DatabaseError> {
        self.operations_by(operations, self.end_of(wait)?)
    }

    /// The end of a wait of up to `wait`, no later than the call's own.
    fn end_of(&self, wait: Duration) -> Result<Instant, DatabaseError> {
        let left = self
            .deadline
            .map(|end| end.saturating_duration_since(Instant::now()));
        super::wait_end(wait, left)
    }

    /// [`Self::await_operations`] up to `end`, for all of them together.
    fn operations_by(
        &self,
        operations: &[GenerationId],
        end: Instant,
    ) -> Result<Vec<(GenerationId, Readiness)>, DatabaseError> {
        let builds = (self.lend)(LentFor::Answer)?.index_builds.clone();
        let mut out = Vec::with_capacity(operations.len());
        let mut any_published = false;
        let switch = self.switch();
        for &operation in operations {
            let readiness = match builds.wait_until(operation, Some(end), Some(&switch))? {
                Some(IndexBuildOutcome::Published { .. }) => {
                    any_published = true;
                    Readiness::Ready
                }
                Some(IndexBuildOutcome::Failed(BuildError::Duplicate(v))) => {
                    Readiness::Failed(ExecutionError::from(v).to_string())
                }
                Some(IndexBuildOutcome::Failed(BuildError::Other(reason))) => {
                    Readiness::Failed(reason)
                }
                Some(IndexBuildOutcome::Failed(BuildError::IndexEntry(entry))) => {
                    Readiness::Failed(entry.to_string())
                }
                Some(IndexBuildOutcome::Failed(error @ BuildError::Budget(_))) => {
                    Readiness::Failed(error.to_string())
                }
                Some(IndexBuildOutcome::Cancelled) => Readiness::Failed(format!(
                    "operation {} was cancelled, or is not known here",
                    operation.as_raw()
                )),
                None => Readiness::Pending,
            };
            out.push((operation, readiness));
        }
        if out.iter().all(|(_, state)| *state == Readiness::Pending) {
            return Ok(out);
        }
        let mut in_force = Vec::new();
        {
            let database = (self.lend)(LentFor::Answer)?;
            // One that failed too: a certification that refused some of its
            // labels put the others in force.
            for (operation, state) in &mut out {
                if *state != Readiness::Pending
                    && let Some(holding) = database.put_in_force_by(*operation)?
                {
                    in_force.push((state, holding));
                }
            }
            // Background work commits unsynced; an answer naming it in force
            // waits for one sync covering every such commit.
            if any_published || !in_force.is_empty() {
                database.sync_concluded()?;
            }
        }
        let budget = self.budget();
        for (state, holding) in in_force {
            if !holding.met_by(&budget, end)? && *state == Readiness::Ready {
                *state = Readiness::Pending;
            }
        }
        Ok(out)
    }

    /// Publish `declared`, its package already checked on its own.
    ///
    /// Declarations moving carriers an earlier change still keeps apart wait
    /// for those to be folded back, until `until` or, when it is `None`, for
    /// a statement's wait from the first such refusal, and no later than the
    /// call's own end. Neither the database nor anything staged is held
    /// meanwhile; the next attempt is admitted anew and reads the catalog
    /// anew. Only an attempt that staged nothing is made again, never one
    /// that reached its commit.
    pub(super) fn publish(
        &self,
        declared: &Declarations,
        mut until: Option<Instant>,
    ) -> Result<Published, DatabaseError> {
        loop {
            let (overlap, builds) = {
                let database = (self.lend)(LentFor::Attempt)?;
                // The wait for the database may have outlasted the call.
                self.check()?;
                // Its commit may wait and read stored data: both end with the
                // call.
                let budget = super::statement_budget(
                    database.query_memory_limit,
                    self.deadline,
                    self.cancel.clone(),
                );
                match database.attempt_publication(declared, budget, || self.check())? {
                    Attempt::Published(published) => return Ok(published),
                    Attempt::Overlaps(overlap) => (overlap, database.index_builds.clone()),
                }
            };
            let end = match until {
                Some(end) => end,
                None => *until.insert(self.no_later(builds.statement_deadline()?)),
            };
            if let Err(refused) = builds.outwait_fold(overlap.into(), end, self.cancelled()) {
                // The call's own end, when that ended the wait.
                self.check()?;
                return Err(refused.into());
            }
        }
    }

    /// Publish one label definition through the package core, in one catalog
    /// transaction that reads the label's current definition, so a constraint
    /// created or dropped concurrently is neither lost nor brought back: that
    /// transaction's commit refuses this one instead. A definition equal to
    /// the current one changes nothing: no revision, no commit, no pass over
    /// the label's nodes. Returns the definition this publication put in
    /// force, once the next operation can use it, or the candidate it
    /// published when that is still being proved.
    pub(super) fn publish_label_definition(
        &self,
        actor: Option<ActingContext>,
        schema: LabelSchema,
        existing: Existing,
    ) -> Result<LabelSchema, DatabaseError> {
        check_label_declaration(&schema)?;
        let name = schema.name.clone();
        let builds = (self.lend)(LentFor::Attempt)?.index_builds.clone();
        // One end for all the call waits for: the fold of an earlier change
        // it overlaps, then its own proof.
        let until = self.no_later(builds.statement_deadline()?);
        let Published {
            report,
            labels,
            in_view,
            ..
        } = self.publish(
            &Declarations {
                actor,
                labels: vec![(schema, existing)],
                ..Declarations::default()
            },
            Some(until),
        )?;
        // Facts that could refuse a stored node are put in force by their
        // proof; the call waits for it as a statement waits for a build.
        if let Some(operation) = report.objects.first().and_then(|o| o.operation) {
            let outcome = builds.wait_until(operation, Some(until), Some(&self.switch()))?;
            let concluded =
                (self.lend)(LentFor::Answer)?.concluded_definition(&name, operation, outcome)?;
            if let Some((in_force, holding)) = concluded {
                self.await_in_view(&Some(holding))?;
                return Ok(in_force);
            }
        } else {
            self.await_in_view(&in_view)?;
        }
        labels
            .into_iter()
            .next()
            .ok_or_else(|| left_no_definition("label", &name))
    }

    /// Wait until the next view holds the commit an answer reports a
    /// definition in force from, as long as the call lasts. The database is
    /// not held meanwhile.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::Budget`] when the call ends first.
    pub(super) fn await_in_view(&self, holding: &Option<ViewHolding>) -> Result<(), DatabaseError> {
        match holding {
            Some(holding) => holding.outwait(&self.budget(), None),
            None => Ok(()),
        }
    }

    /// The call's own end, as a wait takes it; no memory limit of its own.
    fn budget(&self) -> std::sync::Arc<coordinode_core::budget::QueryBudget> {
        super::statement_budget(u64::MAX, self.deadline, self.cancel.clone())
    }

    /// The call's cancellation alone, for a wait given its deadline as its
    /// own end: reaching that one is an answer without an outcome.
    fn switch(&self) -> std::sync::Arc<coordinode_core::budget::QueryBudget> {
        super::statement_budget(u64::MAX, None, self.cancel.clone())
    }

    /// Resolves once the call is cancelled, when it can be.
    fn cancelled(&self) -> Option<Thrown<'_>> {
        self.cancel.as_ref().map(CancelFlag::thrown)
    }

    /// `end`, or the call's own when that comes first.
    fn no_later(&self, end: Instant) -> Instant {
        self.deadline.map_or(end, |deadline| deadline.min(end))
    }

    /// Whether the call may still change anything.
    fn check(&self) -> Result<(), DatabaseError> {
        if self.cancel.as_ref().is_some_and(CancelFlag::is_cancelled) {
            return Err(DatabaseError::Budget(BudgetStop::Cancelled));
        }
        if self.deadline.is_some_and(|at| Instant::now() >= at) {
            return Err(DatabaseError::Budget(BudgetStop::Deadline));
        }
        Ok(())
    }
}

/// A publication that committed the definition of `what` `name` and left
/// none to answer with: a broken catalog, not a refusal.
fn left_no_definition(what: &str, name: &str) -> DatabaseError {
    ExecutionError::from(StoreError::Invariant(format!(
        "the publication of {what} '{name}' left no definition of it"
    )))
    .into()
}
