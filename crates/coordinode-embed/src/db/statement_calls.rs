//! Statements that may wait long: a change of the catalog, for the fold of an
//! earlier change it overlaps, for its own proof or index build, then until a
//! view holds the definition it reports in force. A database shared behind a
//! lock is taken for each step of the statement and given back for each wait,
//! so it serves everyone else, a caller that needs it exclusively included. A
//! statement that waits for nothing takes the database once. The commands of an interactive transaction wait for their turn the same way:
//! the one before may be such a statement, which needs the database again.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use coordinode_core::budget::{BudgetStop, CancelFlag};
use coordinode_core::graph::types::Value;
use coordinode_core::txn::command::{ActingContext, TransactionId};
use coordinode_core::txn::transaction::CommitReceipt;
use coordinode_query::advisor::source::SourceContext;
use coordinode_query::executor::catalog_wait::WaitEnded;
use coordinode_query::executor::row::Row;
use coordinode_query::executor::runner::WriteStats;
use coordinode_storage::engine::transaction::TransactionState;
use parking_lot::RwLock;

use super::catalog::{
    CatalogOptions, ConstraintDeclaration, LabelConstraint, create_operation, created_constraint,
};
use super::interactive::{Arrival, Committed, StatementInTransaction, TurnWait, host_actor};
use super::{
    AdmittedRun, CommitOptions, CypherResult, Database, DatabaseError, HandBack, HandedBack,
    Parameters, ParkedStatement, RollbackOptions, StatementOptions, statement_budget,
};

/// Statements over one database, its own or shared, and the commands ending
/// the transactions they run in.
pub struct StatementCalls<'d> {
    access: Access<'d>,
}

/// How the calls reach their database.
enum Access<'d> {
    /// The caller holds it throughout.
    Held(&'d Database),
    /// Locked for each step, which must start by `deadline`.
    Shared {
        database: &'d RwLock<Database>,
        deadline: Option<Instant>,
    },
}

/// How long a step may wait for a shared database.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Within {
    /// To the calls' deadline.
    Deadline,
    /// Until it is free: a command of an interactive transaction refused
    /// before it starts would leave that transaction open, or its turn taken.
    /// Out of time, it starts and is refused as its transaction ends.
    NoEnd,
}

impl<'d> StatementCalls<'d> {
    /// The statements of a caller that holds `database` itself: their waits
    /// keep it.
    pub(super) fn on(database: &'d Database) -> Self {
        Self {
            access: Access::Held(database),
        }
    }

    /// Statements over `database` shared with other callers, locked for no
    /// longer than a step takes. A step that cannot start by `deadline` is
    /// refused with [`DatabaseError::Budget`].
    pub fn sharing(database: &'d RwLock<Database>, deadline: Option<Instant>) -> Self {
        Self {
            access: Access::Shared { database, deadline },
        }
    }

    /// Run an autonomous statement its caller admitted. One that must wait
    /// for this member to apply what the leaders before it committed is
    /// handed back with its parameters, to be admitted again. A change of the
    /// catalog keeps one end for all its waits and is made at most once.
    ///
    /// # Errors
    ///
    /// As [`Database::execute_cypher_shared_with`]. A statement cancelled or
    /// out of time while it waits for an earlier change made nothing; one
    /// that ends while its change is being proved or its index built leaves the
    /// change, whose proof or build goes on, and one that ends before a view holds the definition it
    /// put in force leaves the definition: neither is to be run again. A
    /// cancellation thrown while the statement waits for the database itself
    /// is heard once it has it, before anything is made.
    pub fn execute_admitted(
        &self,
        query: &str,
        params: Option<HashMap<String, Value>>,
        source: Option<&SourceContext>,
        options: &StatementOptions,
    ) -> Result<AdmittedRun<CypherResult, Option<HashMap<String, Value>>>, DatabaseError> {
        let mut left = None;
        let ran = self.step(Within::Deadline, |database| {
            database.shared_statement(
                query,
                params,
                source,
                options,
                None,
                HandBack::Waits {
                    ended: None,
                    slot: &mut left,
                },
            )
        })?;
        self.to_its_end((ran.rows, ran.write_stats), left)
            .map(|run| match run {
                AdmittedRun::Done((rows, write_stats)) => {
                    AdmittedRun::Done(CypherResult { rows, write_stats })
                }
                AdmittedRun::AdmitAgain(params) => AdmittedRun::AdmitAgain(params),
            })
    }

    /// Create a constraint its caller admitted, as
    /// [`Database::create_constraint_with`]: answered as this call left it,
    /// once the next operation can rely on it. The call ends by the calls'
    /// deadline or once `cancel` is thrown, its waits included. One that must
    /// wait for this member to apply what the leaders before it committed is
    /// handed back, to be admitted again: nothing of it was proposed.
    ///
    /// # Errors
    ///
    /// As there. After [`DatabaseError::Budget`] the constraint may stand,
    /// its proof or build going on.
    pub fn create_constraint(
        &self,
        declaration: ConstraintDeclaration,
        options: &CatalogOptions,
        cancel: Option<CancelFlag>,
    ) -> Result<AdmittedRun<LabelConstraint>, DatabaseError> {
        let deadline = match self.access {
            Access::Held(_) => None,
            Access::Shared { deadline, .. } => deadline,
        };
        let mut left = None;
        let ran = self.step(Within::Deadline, |database| {
            let budget = statement_budget(database.query_memory_limit, deadline, cancel);
            // It may have ended while it waited for the database.
            budget.check()?;
            database.run_catalog_statement(
                options,
                create_operation(declaration.clone()),
                budget,
                HandBack::Waits {
                    ended: None,
                    slot: &mut left,
                },
            )
        })?;
        Ok(match self.to_its_end(ran, left)? {
            AdmittedRun::Done((rows, _)) => {
                AdmittedRun::Done(created_constraint(declaration, &rows)?)
            }
            AdmittedRun::AdmitAgain(_) => AdmittedRun::AdmitAgain(()),
        })
    }

    /// Take an autonomous statement that ran as `ran` and left `left` to its
    /// end, or hand it back to be admitted again.
    #[allow(clippy::type_complexity)]
    fn to_its_end(
        &self,
        ran: (Vec<Row>, WriteStats),
        left: Option<HandedBack>,
    ) -> Result<AdmittedRun<(Vec<Row>, WriteStats), Parameters>, DatabaseError> {
        match left {
            None => Ok(AdmittedRun::Done(ran)),
            Some(HandedBack::UnappliedTerm(params)) => Ok(AdmittedRun::AdmitAgain(params)),
            Some(HandedBack::InView(in_view)) => {
                in_view.outwait(None)?;
                Ok(AdmittedRun::Done(ran))
            }
            Some(HandedBack::Parked(parked)) => {
                let (rows, write_stats, _) = self.carry_on(parked, Within::Deadline)?;
                Ok(AdmittedRun::Done((rows, write_stats)))
            }
        }
    }

    /// Run one statement of an interactive transaction, as
    /// [`Database::execute_in_transaction_with`]. The transaction stays taken
    /// through the statement's waits.
    ///
    /// # Errors
    ///
    /// As there.
    pub fn execute_in_transaction(
        &self,
        id: TransactionId,
        query: &str,
        params: Option<HashMap<String, Value>>,
        options: &StatementOptions,
    ) -> Result<Vec<Row>, DatabaseError> {
        let mut params = params;
        let mut start = |turn| {
            self.step(Within::NoEnd, |database| {
                database.start_in_transaction(id, turn, query, &mut params, options)
            })
        };
        let started = match self.access {
            Access::Held(_) => start(TurnWait::Here)?,
            Access::Shared { .. } => match start(TurnWait::AtCaller)? {
                StatementInTransaction::Queued(registry, turn) => {
                    let actor = host_actor(options.actor.as_ref());
                    // One whose transaction ended meanwhile is told so where
                    // it would have run.
                    registry.await_queued(&id, &actor, turn);
                    start(TurnWait::Handed(turn))?
                }
                started => started,
            },
        };
        match started {
            StatementInTransaction::Ran(rows) => Ok(rows),
            StatementInTransaction::InView {
                in_view,
                rows,
                state,
                taken,
            } => match in_view.outwait(None) {
                Ok(()) => taken.finish(rows, state.map(|state| *state)),
                Err(failed) => Err(taken.fail(failed)),
            },
            StatementInTransaction::Parked { parked, taken } => {
                // Its transaction ends with a wait that fails, whether or not
                // the database can be had again.
                match self.carry_on(parked, Within::Deadline) {
                    Ok((rows, _, state)) => taken.finish(rows, state),
                    Err(failed) => Err(taken.fail(failed)),
                }
            }
            StatementInTransaction::Queued(..) => Err(DatabaseError::Other(
                "a statement at its turn was queued again".into(),
            )),
        }
    }

    /// [`Database::commit_transaction_with`].
    ///
    /// # Errors
    ///
    /// As there.
    pub fn commit_transaction(
        &self,
        id: TransactionId,
        options: &CommitOptions<'_>,
    ) -> Result<CommitReceipt, DatabaseError> {
        // The command's time counts from its call, its turn included.
        let until = options
            .deadline
            .and_then(|left| Instant::now().checked_add(left));
        let actor = host_actor(options.actor);
        self.at_turn(
            id,
            &actor,
            |database| {
                database
                    .interactive
                    .check_operation(&id, &actor, options.operation)
            },
            |database, turn| database.commit_at_turn(id, options, until, turn),
        )
        .map(Committed::when_in_view)
    }

    /// [`Database::rollback_transaction_with`].
    ///
    /// # Errors
    ///
    /// As there.
    pub fn rollback_transaction(
        &self,
        id: TransactionId,
        options: &RollbackOptions<'_>,
    ) -> Result<(), DatabaseError> {
        self.at_turn(
            id,
            &host_actor(options.actor),
            |_| Ok(()),
            |database, turn| database.rollback_at_turn(id, options, turn),
        )
    }

    /// Run `command` ending `id` for `actor`, once `admit` lets it in, at its
    /// turn: one behind other commands gives the database back until then.
    fn at_turn<T>(
        &self,
        id: TransactionId,
        actor: &ActingContext,
        admit: impl FnOnce(&Database) -> Result<(), DatabaseError>,
        command: impl FnOnce(&Database, Option<u64>) -> Result<T, DatabaseError>,
    ) -> Result<T, DatabaseError> {
        let queued = self.step(Within::NoEnd, |database| {
            admit(database)?;
            if let Access::Held(_) = self.access {
                return command(database, None).map(Ok);
            }
            match database.interactive.queue(&id, actor) {
                Ok(Arrival::Due(turn)) => command(database, Some(turn)).map(Ok),
                Ok(Arrival::Queued(turn)) => {
                    Ok(Err((Arc::clone(&database.interactive), turn, command)))
                }
                // The command itself says what became of its transaction.
                Err(_) => command(database, None).map(Ok),
            }
        })?;
        match queued {
            Ok(done) => Ok(done),
            Err((registry, turn, command)) => {
                let turn = registry.await_queued(&id, actor, turn);
                self.step(Within::NoEnd, |database| command(database, turn))
            }
        }
    }

    /// Take a parked statement through its waits, the database given back for
    /// each, to its end.
    #[allow(clippy::type_complexity)]
    fn carry_on(
        &self,
        mut parked: Box<ParkedStatement>,
        within: Within,
    ) -> Result<(Vec<Row>, WriteStats, Option<TransactionState>), DatabaseError> {
        loop {
            let ParkedStatement { wait, rest } = *parked;
            let budget = Arc::clone(&rest.session.budget);
            let ended = wait.outwait(&budget)?;
            let mut left = None;
            let ran = self.step(within, |database| {
                // The statement may have ended while it waited, for the
                // database last: a change still to be made is not begun. One
                // made already stands, and its plan checks the statement's
                // end as it goes on.
                if matches!(ended, WaitEnded::Folded(_)) {
                    budget.check()?;
                }
                database.go_on(
                    rest,
                    HandBack::Waits {
                        ended: Some(ended),
                        slot: &mut left,
                    },
                )
            })?;
            match left {
                None => return Ok(ran),
                Some(HandedBack::InView(in_view)) => {
                    in_view.outwait(None)?;
                    return Ok(ran);
                }
                Some(HandedBack::Parked(next)) => parked = next,
                Some(HandedBack::UnappliedTerm(_)) => {
                    return Err(DatabaseError::Other(
                        "a statement past its first wait was handed back to be admitted".into(),
                    ));
                }
            }
        }
    }

    /// Run `step` on the database, taken for it alone.
    fn step<T>(
        &self,
        within: Within,
        step: impl FnOnce(&Database) -> Result<T, DatabaseError>,
    ) -> Result<T, DatabaseError> {
        let (database, deadline) = match self.access {
            Access::Held(database) => return step(database),
            Access::Shared { database, deadline } => (database, deadline),
        };
        let locked = match database.try_read() {
            Some(locked) => locked,
            None => coordinode_core::blocking::may_block(|| match (within, deadline) {
                (Within::Deadline, Some(at)) => database.try_read_until(at),
                (Within::Deadline, None) | (Within::NoEnd, _) => Some(database.read()),
            })
            .ok_or(DatabaseError::Budget(BudgetStop::Deadline))?,
        };
        step(&locked)
    }
}
