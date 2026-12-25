//! Waiting until a view chosen here holds a given commit. The wait borrows
//! nothing of the database, so a caller that shares it behind a lock takes
//! the wait once it has given the database back.

use std::sync::Arc;
use std::time::Instant;

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::pending::{PendingCommits, ViewScope};

use super::{DatabaseError, wait_in_budget_until};

/// The commit at a timestamp, for the views of one namespace: whether one
/// chosen now holds it, and the wait until one does. A later commit in
/// flight, or one confined to another namespace, holds nothing up.
#[derive(Debug, Clone)]
pub(super) struct ViewHolding {
    pending: Arc<PendingCommits>,
    scope: ViewScope,
    commit_ts: u64,
    /// The views are of what a crash cannot take back.
    durable: bool,
    /// This member applies a group's log, which must bring nothing more
    /// there either.
    applies_log: bool,
}

impl ViewHolding {
    /// The commit at `commit_ts`, for the views `engine` gives of its
    /// namespace, the `durable` ones or the latest.
    pub(super) fn of(engine: &StorageEngine, commit_ts: u64, durable: bool) -> Self {
        Self {
            pending: Arc::clone(engine.pending_commits()),
            scope: engine.view_scope(),
            commit_ts,
            durable,
            applies_log: engine.raft_fence().is_some(),
        }
    }

    /// The commit.
    pub(super) fn commit_ts(&self) -> u64 {
        self.commit_ts
    }

    /// Whether a view chosen now holds the commit.
    pub(super) fn is_met(&self) -> bool {
        !self.is_blocked() && self.is_proved()
    }

    /// Wait until one does.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::Budget`] when `budget`'s deadline or cancellation, or
    /// `until`, ends the wait: the commit stands.
    pub(super) fn outwait(
        &self,
        budget: &QueryBudget,
        until: Option<Instant>,
    ) -> Result<(), DatabaseError> {
        if self.is_blocked() {
            wait_in_budget_until(self.unblocked(), budget, until)?;
        }
        if !self.is_proved() {
            let proved = self.pending.whole_above(self.commit_ts, self.scope);
            wait_in_budget_until(proved, budget, until)?;
        }
        Ok(())
    }

    /// Wait until one does, up to `end`: whether one does then.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::Budget`] when `budget` is cancelled, and
    /// [`DatabaseError::SettingsRefused`] for an end that cannot be
    /// represented.
    pub(super) fn met_by(&self, budget: &QueryBudget, end: Instant) -> Result<bool, DatabaseError> {
        match self.outwait(budget, Some(end)) {
            Ok(()) => Ok(true),
            Err(DatabaseError::Budget(BudgetStop::Deadline)) => Ok(false),
            Err(ended) => Err(ended),
        }
    }

    /// Whether a commit the views see is in flight at or below it, or for
    /// durable ones unsynced.
    fn is_blocked(&self) -> bool {
        if self.durable {
            self.pending.durable_blocked_at(self.commit_ts, self.scope)
        } else {
            self.pending
                .in_flight_at(self.commit_ts, self.scope)
                .is_some()
        }
    }

    fn unblocked(&self) -> coordinode_storage::engine::pending::PendingWait {
        if self.durable {
            self.pending.durable_at(self.commit_ts, self.scope)
        } else {
            self.pending.complete_at(self.commit_ts, self.scope)
        }
    }

    /// Whether the log, if any, brings no more commits at or below it.
    fn is_proved(&self) -> bool {
        !self.applies_log || self.pending.is_whole_above(self.commit_ts, self.scope)
    }
}

/// An answer its caller gives once the database is unlocked: it reports a
/// definition in force, which the caller's next operation may use once a view
/// chosen here holds the commit that put it in force.
#[must_use = "the answer is given by `when_in_view`"]
#[derive(Debug)]
pub struct Answered<T> {
    answer: T,
    in_view: Option<InView>,
}

/// The wait an answer is given after, and the budget of its statement.
#[derive(Debug)]
pub(super) struct InView {
    holding: ViewHolding,
    budget: Arc<QueryBudget>,
}

impl InView {
    pub(super) fn new(holding: ViewHolding, budget: Arc<QueryBudget>) -> Self {
        Self { holding, budget }
    }

    /// Wait within the statement's budget, and by `until` when one is given.
    pub(super) fn outwait(&self, until: Option<Instant>) -> Result<(), DatabaseError> {
        self.holding.outwait(&self.budget, until)
    }
}

impl<T> Answered<T> {
    pub(super) fn new(answer: T, in_view: Option<InView>) -> Self {
        Self { answer, in_view }
    }

    /// The answer, waited for within its statement's own time and, when given,
    /// by `until`. Taken with the database unlocked, so the wait holds up
    /// nobody.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::Budget`] when that time ends first: the definition is
    /// published and stands, and the statement is not to be run again.
    pub fn when_in_view(self, until: Option<Instant>) -> Result<T, DatabaseError> {
        if let Some(in_view) = &self.in_view {
            in_view.outwait(until)?;
        }
        Ok(self.answer)
    }
}
