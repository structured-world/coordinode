use std::sync::Arc;

use coordinode_core::budget::{DEFAULT_QUERY_MEMORY_LIMIT, QueryBudget};
#[cfg(feature = "tenancy")]
use coordinode_core::txn::command::Principal;
use coordinode_core::txn::read_concern::ReadConcernLevel;
use coordinode_core::txn::write_concern::WriteConcern;

use super::*;
use crate::Database;
use crate::operation::{IssuerId, OperationOutcome, Resolve};

fn open() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    (db, dir)
}

#[cfg(feature = "tenancy")]
fn principal(subject: &str) -> ActingContext {
    ActingContext::Principal(Principal {
        subject: Arc::from(subject),
        trust_scope: Arc::from("host"),
        namespace: Arc::from("default"),
    })
}

/// Grant `subject` of the `host` scope `role` on the default namespace, as
/// the store's own work.
#[cfg(feature = "tenancy")]
fn grant(db: &Database, subject: &str, role: coordinode_core::access::NamespaceRole) {
    use coordinode_core::access::PrincipalId;
    use coordinode_core::txn::proposal::{AccessChange, GranteeName, Mutation};
    let principal = PrincipalId::new(subject, "host").expect("a valid principal");
    let command = coordinode_storage::engine::access::resolve_change(
        db.engine.deployment(),
        AccessChange::Grant {
            namespace: "default".into(),
            grantee: GranteeName::Principal(principal),
            role,
        },
    )
    .expect("resolve");
    db.propose_mutation(Mutation::Command(command))
        .expect("grant");
}

fn count(db: &Database, label: &str) -> usize {
    db.execute_cypher_shared(
        &format!("MATCH (n:{label}) RETURN n"),
        None,
        None,
        None,
        None,
    )
    .expect("count")
    .rows
    .len()
}

/// A client operation of `db`'s, enrolled for the test.
fn operation(db: &Database) -> OperationDescriptor {
    db.enroll_issuer(IssuerId([0x42; 16]))
        .expect("enroll")
        .next()
        .expect("an operation")
}

/// Take `id`'s context as a command would, to hold it busy.
fn hold(db: &Database, id: &TransactionId) -> CheckedOut {
    db.interactive
        .check_out(id, &ActingContext::Trusted, None)
        .expect("hold the context")
}

/// Commands waiting for their turn on `id`, the running one not counted.
fn waiting(db: &Database, id: &TransactionId) -> u64 {
    db.interactive.contexts.lock().get(id).map_or(0, |context| {
        context.pending() - u64::from(context.state.is_none())
    })
}

/// Until `n` commands wait on `id`: the barrier a test crosses before it
/// releases them, with no sleep standing in for it.
fn until_waiting(db: &Database, id: &TransactionId, n: u64) {
    while waiting(db, id) < n {
        std::thread::yield_now();
    }
}

/// A statement reaching a transaction while another command runs on it waits
/// for its turn and then runs; it is neither refused nor told the
/// transaction is unknown.
#[test]
fn a_statement_waits_for_the_command_running_on_its_transaction() {
    let (db, _dir) = open();
    let id = db.begin_transaction().expect("begin");
    let running = hold(&db, &id);
    std::thread::scope(|s| {
        let next = s.spawn(|| db.execute_in_transaction(id, "CREATE (:Queued {k: 1})", None));
        until_waiting(&db, &id, 1);
        db.interactive
            .check_in(&id, running.state, running.chain)
            .expect("first command done");
        next.join()
            .expect("join")
            .expect("the waiting statement runs");
    });
    db.commit_transaction(id).expect("commit");
    assert_eq!(count(&db, "Queued"), 1);
}

/// How long a test waits for the shared database before it fails.
const PATIENCE: Duration = Duration::from_secs(20);

/// Run `command` over a shared database while another command runs on its
/// transaction: it waits for its turn with the database given back.
fn queued_with_the_database_free<T: Send>(
    command: impl FnOnce(&StatementCalls<'_>, TransactionId) -> Result<T, DatabaseError> + Send,
) -> (Database, TransactionId, T, tempfile::TempDir) {
    let (db, dir) = open();
    let id = db.begin_transaction().expect("begin");
    let running = hold(&db, &id);
    let db = parking_lot::RwLock::new(db);
    let done = std::thread::scope(|s| {
        let next = s.spawn(|| command(&StatementCalls::sharing(&db, None), id));
        until_waiting(&db.read(), &id, 1);
        let free = db.try_write_for(PATIENCE).is_some();
        // Before anything is asserted: the command is joined either way.
        db.read()
            .interactive
            .check_in(&id, running.state, running.chain)
            .expect("the running command is done");
        let done = next.join().expect("join").expect("it has its turn");
        assert!(free, "a command waiting for its turn holds the database");
        done
    });
    (db.into_inner(), id, done, dir)
}

/// A statement behind another one of its transaction gives a shared database
/// back until its turn, then runs.
/// Bug prevented: the one before may itself be waiting to have the database
/// again; behind a caller that needs it exclusively, the two waited for each
/// other.
#[test]
fn a_statement_waiting_for_its_turn_leaves_the_database_free() {
    let (db, id, _, _dir) = queued_with_the_database_free(|calls, id| {
        calls.execute_in_transaction(
            id,
            "CREATE (:Queued {k: $k})",
            Some(HashMap::from([(
                "k".to_string(),
                coordinode_core::graph::types::Value::Int(1),
            )])),
            &StatementOptions::default(),
        )
    });
    db.commit_transaction(id).expect("commit");
    assert_eq!(count(&db, "Queued"), 1);
}

/// So does a commit.
#[test]
fn a_commit_waiting_for_its_turn_leaves_the_database_free() {
    let (db, id, _, _dir) = queued_with_the_database_free(|calls, id| {
        calls.commit_transaction(id, &CommitOptions::default())
    });
    db.rollback_transaction(id)
        .expect_err("the transaction is committed");
}

/// So does a rollback.
#[test]
fn a_rollback_waiting_for_its_turn_leaves_the_database_free() {
    let (db, id, (), _dir) = queued_with_the_database_free(|calls, id| {
        calls.rollback_transaction(id, &RollbackOptions::default())
    });
    assert!(matches!(
        db.commit_transaction(id),
        Err(DatabaseError::TransactionAborted {
            end: TransactionEnd::RolledBack,
            ..
        })
    ));
}

/// A command whose transaction ends while it waits for its turn over a shared
/// database is told so and runs nothing.
#[test]
fn a_queued_command_is_told_its_transaction_ended() {
    let (db, _dir) = open();
    let id = db.begin_transaction().expect("begin");
    let running = hold(&db, &id);
    let db = parking_lot::RwLock::new(db);
    let refused = std::thread::scope(|s| {
        let next = s.spawn(|| {
            StatementCalls::sharing(&db, None).execute_in_transaction(
                id,
                "CREATE (:Queued)",
                None,
                &StatementOptions::default(),
            )
        });
        until_waiting(&db.read(), &id, 1);
        db.read()
            .interactive
            .end(&id, TransactionEnd::StatementFailed);
        next.join().expect("join").expect_err("nothing to run in")
    });
    drop(running);
    assert!(
        matches!(
            refused,
            DatabaseError::TransactionAborted {
                end: TransactionEnd::StatementFailed,
                ..
            }
        ),
        "{refused:?}"
    );
    assert_eq!(count(&db.read(), "Queued"), 0);
}

/// Commands run in the order they reach the transaction, not in the order
/// a wakeup happens to favour: a statement that arrived second, and reads
/// what the first one writes, sees that write.
#[test]
fn commands_run_in_the_order_they_arrive() {
    let (db, _dir) = open();
    let id = db.begin_transaction().expect("begin");
    let running = hold(&db, &id);
    std::thread::scope(|s| {
        let first = s.spawn(|| db.execute_in_transaction(id, "CREATE (:Step {first: 1})", None));
        until_waiting(&db, &id, 1);
        let second = s.spawn(|| {
            db.execute_in_transaction(id, "MATCH (n:Step) SET n.second = n.first + 1", None)
        });
        until_waiting(&db, &id, 2);
        db.interactive
            .check_in(&id, running.state, running.chain)
            .expect("release");
        first.join().expect("join").expect("first");
        second.join().expect("join").expect("second");
    });
    db.commit_transaction(id).expect("commit");
    let rows = db
        .execute_cypher_shared(
            "MATCH (n:Step) RETURN n.second AS s",
            None,
            None,
            None,
            None,
        )
        .expect("read")
        .rows;
    assert_eq!(
        rows[0].get("s"),
        Some(&coordinode_core::graph::types::Value::Int(2)),
        "the second statement ran after the first one and saw its write"
    );
}

/// A commit sent while statements wait their turn commits after them: every
/// command that reached the transaction before it is in it.
#[test]
fn a_commit_runs_after_the_commands_that_arrived_before_it() {
    let (db, _dir) = open();
    let id = db.begin_transaction().expect("begin");
    let running = hold(&db, &id);
    std::thread::scope(|s| {
        let statement =
            s.spawn(|| db.execute_in_transaction(id, "CREATE (:BeforeCommit {k: 1})", None));
        until_waiting(&db, &id, 1);
        let commit = s.spawn(|| db.commit_transaction(id));
        until_waiting(&db, &id, 2);
        db.interactive
            .check_in(&id, running.state, running.chain)
            .expect("release");
        statement.join().expect("join").expect("the statement");
        commit.join().expect("join").expect("the commit");
    });
    assert_eq!(count(&db, "BeforeCommit"), 1);
}

/// The owner holds a bounded queue: past it a command is refused as busy,
/// and the transaction stays usable.
#[test]
fn a_full_queue_refuses_the_next_command_as_busy() {
    let (db, _dir) = open();
    let id = db.begin_transaction().expect("begin");
    let running = hold(&db, &id);
    let set_next_turn = |turn: u64| {
        db.interactive
            .contexts
            .lock()
            .get_mut(&id)
            .expect("context")
            .next_turn = turn;
    };
    // The running command holds turn 0; a full queue holds the next MAILBOX.
    set_next_turn(MAILBOX + 1);
    assert!(matches!(
        db.execute_in_transaction(id, "RETURN 1 AS one", None),
        Err(DatabaseError::TransactionBusy(h)) if h == id
    ));
    set_next_turn(1);
    db.interactive
        .check_in(&id, running.state, running.chain)
        .expect("release");
    db.execute_in_transaction(id, "RETURN 1 AS one", None)
        .expect("usable again");
}

/// A failed statement ends the transaction: later commands for it are told
/// it was aborted, and nothing of it is applied.
#[test]
fn a_failed_statement_aborts_the_transaction() {
    let (db, _dir) = open();
    let id = db.begin_transaction().expect("begin");
    db.execute_in_transaction(id, "CREATE (:Failed {k: 1})", None)
        .expect("first");
    assert!(
        db.execute_in_transaction(id, "RETURN 1 / 0 AS boom", None)
            .is_err()
    );
    for refused in [
        db.execute_in_transaction(id, "RETURN 1 AS one", None)
            .map(drop),
        db.commit_transaction(id).map(drop),
    ] {
        assert!(
            matches!(
                refused,
                Err(DatabaseError::TransactionAborted {
                    end: TransactionEnd::StatementFailed,
                    ..
                })
            ),
            "{refused:?}"
        );
    }
    assert_eq!(count(&db, "Failed"), 0);
}

/// After a rollback or the idle sweep, a command for the transaction says
/// why it ended.
#[test]
fn an_ended_transaction_says_why() {
    let (db, _dir) = open();
    let rolled = db.begin_transaction().expect("begin");
    db.rollback_transaction(rolled).expect("rollback");
    assert!(matches!(
        db.execute_in_transaction(rolled, "RETURN 1 AS one", None),
        Err(DatabaseError::TransactionAborted {
            end: TransactionEnd::RolledBack,
            ..
        })
    ));

    let idle = db.begin_transaction().expect("begin");
    let busy = db.begin_transaction().expect("begin");
    let running = hold(&db, &busy);
    db.reap_idle_transactions(Duration::ZERO);
    assert!(matches!(
        db.commit_transaction(idle),
        Err(DatabaseError::TransactionAborted {
            end: TransactionEnd::IdleExpired,
            ..
        })
    ));
    db.interactive
        .check_in(&busy, running.state, running.chain)
        .expect("a context in use is never idle");
    db.commit_transaction(busy).expect("commit");
}

/// A transaction that commits at idle expiry is committed by the idle sweep,
/// under the operation its start named: its writes land, the operation
/// resolves as committed, and a later command is told it was committed
/// rather than that it was aborted.
#[test]
fn a_transaction_that_commits_on_timeout_is_committed_by_the_sweep() {
    let (db, _dir) = open();
    let op = operation(&db);
    let id = db
        .begin_transaction_with(&TransactionOptions {
            timeout_outcome: Some(TimeoutOutcome::Commit),
            operation: Some(op),
            ..TransactionOptions::trusted()
        })
        .expect("begin");
    db.execute_in_transaction(id, "CREATE (:Kept {k: 1})", None)
        .expect("statement");
    db.reap_idle_transactions(Duration::ZERO);
    assert_eq!(count(&db, "Kept"), 1, "the sweep committed it");
    assert!(matches!(
        db.resolve_operation(&op, Resolve::Lookup).expect("resolve"),
        OperationOutcome::Committed { .. }
    ));
    assert!(matches!(
        db.execute_in_transaction(id, "RETURN 1 AS one", None),
        Err(DatabaseError::TransactionCommittedOnTimeout(h)) if h == id
    ));
}

/// A commit at idle expiry that is refused applied nothing, and the
/// transaction is reported as ended by that refusal, never as committed:
/// expiry chose to commit, only the commit's result says whether it did.
#[test]
fn a_refused_commit_on_timeout_is_not_reported_as_committed() {
    let (db, _dir) = open();
    db.execute_cypher_shared("CREATE (:Account {k: 1, v: 0})", None, None, None, None)
        .expect("seed");
    let op = operation(&db);
    let id = db
        .begin_transaction_with(&TransactionOptions {
            timeout_outcome: Some(TimeoutOutcome::Commit),
            operation: Some(op),
            ..TransactionOptions::trusted()
        })
        .expect("begin");
    db.execute_in_transaction(id, "MATCH (n:Account {k: 1}) SET n.v = 1", None)
        .expect("statement");
    // A writer that commits first: the idle commit loses first-committer-wins.
    db.execute_cypher_shared(
        "MATCH (n:Account {k: 1}) SET n.v = 2",
        None,
        None,
        None,
        None,
    )
    .expect("concurrent write");
    db.reap_idle_transactions(Duration::ZERO);
    for refused in [
        db.execute_in_transaction(id, "RETURN 1 AS one", None)
            .map(drop),
        db.commit_transaction(id).map(drop),
    ] {
        assert!(
            matches!(
                refused,
                Err(DatabaseError::TransactionAborted {
                    end: TransactionEnd::IdleCommitRefused,
                    ..
                })
            ),
            "{refused:?}"
        );
    }
    let rows = db
        .execute_cypher_shared(
            "MATCH (n:Account {k: 1}) RETURN n.v AS v",
            None,
            None,
            None,
            None,
        )
        .expect("read")
        .rows;
    assert_eq!(
        rows[0].get("v"),
        Some(&coordinode_core::graph::types::Value::Int(2)),
        "the refused commit applied nothing"
    );
    assert!(!matches!(
        db.resolve_operation(&op, Resolve::Lookup).expect("resolve"),
        OperationOutcome::Committed { .. }
    ));
}

/// What the next proposal through a [`Gate`] meets.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Armed {
    Open,
    /// Held until [`Gate::release`], then applied.
    Hold,
    /// Applied, then reported failed the way a leader that lost its
    /// authority after handing the entry to its log reports it.
    LoseReply,
}

type Proposed = Result<
    coordinode_core::txn::proposal::ProposalOutcome,
    coordinode_core::txn::proposal::ProposalError,
>;

/// The database's write pipeline with a controllable next proposal.
struct Gate {
    inner: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline>,
    armed: Mutex<Armed>,
    /// `(entered, released)` of a held proposal.
    held: Mutex<(bool, bool)>,
    changed: Condvar,
}

impl Gate {
    /// Put a gate in front of `db`'s pipeline.
    fn install(db: &mut Database) -> Arc<Self> {
        let gate = Arc::new(Self {
            inner: Arc::clone(&db.pipeline),
            armed: Mutex::new(Armed::Open),
            held: Mutex::new((false, false)),
            changed: Condvar::new(),
        });
        db.pipeline =
            Arc::clone(&gate) as Arc<dyn coordinode_core::txn::proposal::ProposalPipeline>;
        gate
    }

    fn arm(&self, armed: Armed) {
        *self.armed.lock() = armed;
    }

    /// Until a held proposal has entered the pipeline.
    fn until_entered(&self) {
        let mut held = self.held.lock();
        while !held.0 {
            self.changed.wait(&mut held);
        }
    }

    fn release(&self) {
        self.held.lock().1 = true;
        self.changed.notify_all();
    }

    fn pass(&self, apply: impl FnOnce() -> Proposed) -> Proposed {
        let armed = core::mem::replace(&mut *self.armed.lock(), Armed::Open);
        match armed {
            Armed::Open => apply(),
            Armed::Hold => {
                let mut held = self.held.lock();
                held.0 = true;
                self.changed.notify_all();
                while !held.1 {
                    self.changed.wait(&mut held);
                }
                drop(held);
                apply()
            }
            Armed::LoseReply => {
                apply()?;
                Err(coordinode_core::txn::proposal::ProposalError::LeadershipLost { term: 1 })
            }
        }
    }
}

impl coordinode_core::txn::proposal::ProposalPipeline for Gate {
    fn propose_and_wait(
        &self,
        proposal: &coordinode_core::txn::proposal::RaftProposal,
    ) -> Proposed {
        self.pass(|| self.inner.propose_and_wait(proposal))
    }

    fn propose_with_timeout(
        &self,
        proposal: &coordinode_core::txn::proposal::RaftProposal,
        timeout: Duration,
    ) -> Proposed {
        self.pass(|| self.inner.propose_with_timeout(proposal, timeout))
    }

    fn propose_with_concern(
        &self,
        proposal: &coordinode_core::txn::proposal::RaftProposal,
        concern: &WriteConcern,
    ) -> Proposed {
        self.pass(|| self.inner.propose_with_concern(proposal, concern))
    }
}

/// A transaction that commits on timeout, under an operation, with one write.
fn committing_on_timeout(db: &Database, label: &str) -> (TransactionId, OperationDescriptor) {
    let op = operation(db);
    let id = db
        .begin_transaction_with(&TransactionOptions {
            timeout_outcome: Some(TimeoutOutcome::Commit),
            operation: Some(op),
            ..TransactionOptions::trusted()
        })
        .expect("begin");
    db.execute_in_transaction(id, &format!("CREATE (:{label} {{k: 1}})"), None)
        .expect("statement");
    (id, op)
}

/// While the commit made at idle expiry is in flight the transaction is
/// neither open nor ended: a command arriving then waits for the commit and
/// is told its result, and nothing reports the transaction committed before
/// the commit has.
#[test]
fn a_command_during_a_commit_on_timeout_waits_for_its_result() {
    let (mut db, _dir) = open();
    let gate = Gate::install(&mut db);
    let (id, _op) = committing_on_timeout(&db, "Held");
    gate.arm(Armed::Hold);
    std::thread::scope(|s| {
        let sweep = s.spawn(|| db.reap_idle_transactions(Duration::ZERO));
        gate.until_entered();
        assert_eq!(
            db.interactive.ended_with(&id),
            None,
            "not reported ended before the commit's result"
        );
        let late = s.spawn(|| db.execute_in_transaction(id, "RETURN 1 AS one", None));
        until_waiting(&db, &id, 1);
        gate.release();
        sweep.join().expect("join");
        assert!(matches!(
            late.join().expect("join"),
            Err(DatabaseError::TransactionCommittedOnTimeout(h)) if h == id
        ));
    });
    assert_eq!(count(&db, "Held"), 1);
}

/// An explicit COMMIT or ROLLBACK reaching a transaction while its commit at
/// idle expiry is in flight competes for the same context: it waits for that
/// commit and answers its outcome. Neither starts an outcome of its own: the
/// rollback undoes nothing, and the commit applies nothing a second time.
#[test]
fn an_explicit_end_during_a_commit_on_timeout_answers_its_outcome() {
    let (mut db, _dir) = open();
    let gate = Gate::install(&mut db);
    let (id, op) = committing_on_timeout(&db, "Once");
    gate.arm(Armed::Hold);
    std::thread::scope(|s| {
        let sweep = s.spawn(|| db.reap_idle_transactions(Duration::ZERO));
        gate.until_entered();
        let plain = s.spawn(|| db.commit_transaction(id));
        let named = s.spawn(|| db.commit_transaction_as(id, &op));
        let rollback = s.spawn(|| db.rollback_transaction(id));
        until_waiting(&db, &id, 3);
        gate.release();
        sweep.join().expect("join");
        let plain = plain.join().expect("join");
        assert!(
            matches!(plain, Err(DatabaseError::TransactionCommittedOnTimeout(h)) if h == id),
            "{plain:?}"
        );
        let named = named.join().expect("join");
        assert!(
            matches!(
                named,
                Err(DatabaseError::OperationSettled {
                    outcome: OperationOutcome::Committed { .. },
                    intent_differs: false,
                    ..
                })
            ),
            "{named:?}"
        );
        let rollback = rollback.join().expect("join");
        assert!(
            matches!(rollback, Err(DatabaseError::TransactionCommittedOnTimeout(h)) if h == id),
            "{rollback:?}"
        );
    });
    assert_eq!(count(&db, "Once"), 1, "committed exactly once");
}

/// An explicit COMMIT that took the context first owns the outcome: a sweep
/// while that commit is in flight finds nothing to end, and the transaction
/// commits once, under the operation its start named.
#[test]
fn a_sweep_during_an_explicit_commit_finds_nothing_to_end() {
    let (mut db, _dir) = open();
    let gate = Gate::install(&mut db);
    let (id, op) = committing_on_timeout(&db, "Explicit");
    gate.arm(Armed::Hold);
    std::thread::scope(|s| {
        let commit = s.spawn(|| db.commit_transaction(id));
        gate.until_entered();
        assert_eq!(db.reap_idle_transactions(Duration::ZERO), None);
        gate.release();
        commit.join().expect("join").expect("the explicit commit");
    });
    assert_eq!(db.reap_idle_transactions(Duration::ZERO), None);
    assert_eq!(count(&db, "Explicit"), 1, "committed exactly once");
    assert!(matches!(
        db.resolve_operation(&op, Resolve::Lookup).expect("resolve"),
        OperationOutcome::Committed { .. }
    ));
    assert!(matches!(
        db.commit_transaction(id),
        Err(DatabaseError::UnknownTransaction(h)) if h == id
    ));
}

/// A transaction rolled back explicitly before it expired is gone: a later
/// sweep commits nothing of it, even though its start chose to commit at
/// expiry.
#[test]
fn a_sweep_after_an_explicit_rollback_commits_nothing() {
    let (db, _dir) = open();
    let (id, op) = committing_on_timeout(&db, "RolledBack");
    db.rollback_transaction(id).expect("rollback");
    assert_eq!(db.reap_idle_transactions(Duration::ZERO), None);
    assert_eq!(count(&db, "RolledBack"), 0);
    assert!(!matches!(
        db.resolve_operation(&op, Resolve::Lookup).expect("resolve"),
        OperationOutcome::Committed { .. }
    ));
}

/// Leadership lost while a commit at idle expiry is in flight drops the
/// context with its tenure, and the commit's late result does not bring it
/// back: a command for it is told no such transaction is known, as the new
/// leader tells it, and the commit that may have escaped is resolved by its
/// operation, which here says it landed.
#[test]
fn a_tenure_change_during_a_commit_on_timeout_leaves_it_to_its_operation() {
    let (mut db, _dir) = open();
    let gate = Gate::install(&mut db);
    let (id, op) = committing_on_timeout(&db, "Escaped");
    gate.arm(Armed::Hold);
    std::thread::scope(|s| {
        let sweep = s.spawn(|| db.reap_idle_transactions(Duration::ZERO));
        gate.until_entered();
        db.set_execution_tenure(1, Some(2), 9);
        assert!(matches!(
            db.execute_in_transaction(id, "RETURN 1 AS one", None),
            Err(DatabaseError::UnknownTransaction(h)) if h == id
        ));
        gate.release();
        sweep.join().expect("join");
    });
    assert!(
        !db.interactive.contexts.lock().contains_key(&id),
        "the late result put the context back"
    );
    for refused in [
        db.commit_transaction(id).map(drop),
        db.rollback_transaction(id),
    ] {
        assert!(
            matches!(refused, Err(DatabaseError::UnknownTransaction(h)) if h == id),
            "{refused:?}"
        );
    }
    assert!(matches!(
        db.resolve_operation(&op, Resolve::Lookup).expect("resolve"),
        OperationOutcome::Committed { .. }
    ));
    assert_eq!(count(&db, "Escaped"), 1);
}

/// An explicit COMMIT under an operation, begun with one write.
fn submitting(db: &Database, label: &str) -> (TransactionId, OperationDescriptor) {
    let op = operation(db);
    let id = db
        .begin_transaction_with(&TransactionOptions {
            operation: Some(op),
            ..TransactionOptions::trusted()
        })
        .expect("begin");
    db.execute_in_transaction(id, &format!("CREATE (:{label} {{k: 1}})"), None)
        .expect("statement");
    (id, op)
}

/// Leadership lost while an explicit COMMIT is being submitted: the commit
/// already left the context, so the tenure change cannot abort it or bring
/// the context back, and its operation says it committed.
#[test]
fn a_tenure_change_during_an_explicit_commit_does_not_undo_it() {
    let (mut db, _dir) = open();
    let gate = Gate::install(&mut db);
    let (id, op) = submitting(&db, "Submitted");
    gate.arm(Armed::Hold);
    std::thread::scope(|s| {
        let commit = s.spawn(|| db.commit_transaction(id));
        gate.until_entered();
        db.set_execution_tenure(1, Some(2), 9);
        gate.release();
        commit
            .join()
            .expect("join")
            .expect("the commit that escaped commits");
    });
    assert!(
        !db.interactive.contexts.lock().contains_key(&id),
        "the late result put the context back"
    );
    assert!(matches!(
        db.commit_transaction(id),
        Err(DatabaseError::UnknownTransaction(h)) if h == id
    ));
    assert!(matches!(
        db.resolve_operation(&op, Resolve::Lookup).expect("resolve"),
        OperationOutcome::Committed { .. }
    ));
    assert_eq!(count(&db, "Submitted"), 1);
}

/// An explicit COMMIT whose leader lost its authority after handing the entry
/// to its log fails without saying how it went. Committing it again under its
/// operation answers the outcome and runs nothing twice, also once the lead
/// has moved; a commit without the operation learns only that the
/// transaction is gone.
#[test]
fn a_commit_whose_reply_is_lost_is_resolved_by_its_operation() {
    let (mut db, _dir) = open();
    let gate = Gate::install(&mut db);
    let (id, op) = submitting(&db, "LostReply");
    gate.arm(Armed::LoseReply);
    let lost = db.commit_transaction(id);
    // Not an abort: the entry may have been applied.
    assert!(
        matches!(
            lost,
            Err(ref e) if !matches!(
                e,
                DatabaseError::TransactionAborted { .. }
                    | DatabaseError::TransactionConflict { .. }
                    | DatabaseError::UnknownTransaction(_)
                    | DatabaseError::NotLeader { .. }
            )
        ),
        "the reply was lost: {lost:?}"
    );
    db.set_execution_tenure(1, Some(1), 9);
    let again = db.commit_transaction_as(id, &op);
    assert!(
        matches!(
            again,
            Err(DatabaseError::OperationSettled {
                outcome: OperationOutcome::Committed { .. },
                intent_differs: false,
                ..
            })
        ),
        "{again:?}"
    );
    assert!(matches!(
        db.commit_transaction(id),
        Err(DatabaseError::UnknownTransaction(h)) if h == id
    ));
    assert_eq!(count(&db, "LostReply"), 1, "committed exactly once");
}

/// A commit made at idle expiry that failed after its entry may have been
/// applied is reported with an unknown outcome, never as aborted, and its
/// operation tells how it went: here the write had landed.
#[test]
fn a_commit_on_timeout_whose_reply_is_lost_has_an_unknown_outcome() {
    let (mut db, _dir) = open();
    let gate = Gate::install(&mut db);
    let (id, op) = committing_on_timeout(&db, "Landed");
    gate.arm(Armed::LoseReply);
    db.reap_idle_transactions(Duration::ZERO);
    for refused in [
        db.execute_in_transaction(id, "RETURN 1 AS one", None)
            .map(drop),
        db.rollback_transaction(id),
    ] {
        assert!(
            matches!(refused, Err(DatabaseError::TransactionOutcomeUnknown(h)) if h == id),
            "{refused:?}"
        );
    }
    assert!(matches!(
        db.resolve_operation(&op, Resolve::Lookup).expect("resolve"),
        OperationOutcome::Committed { .. }
    ));
    assert_eq!(count(&db, "Landed"), 1);
}

/// An early successful w:0 acknowledgement is not proof of COMMIT. Model
/// the interval after acceptance but before the background apply: the
/// operation remains unknown and the timeout must not report committed.
#[test]
fn an_early_ack_on_timeout_is_not_reported_as_committed() {
    use coordinode_core::txn::proposal::{ProposalOutcome, ProposalPipeline, RaftProposal};

    struct EarlyAck(Arc<dyn ProposalPipeline>);
    impl ProposalPipeline for EarlyAck {
        fn propose_and_wait(&self, proposal: &RaftProposal) -> Proposed {
            self.0.propose_and_wait(proposal)
        }

        fn propose_with_concern(
            &self,
            proposal: &RaftProposal,
            concern: &WriteConcern,
        ) -> Proposed {
            if concern.w.is_fire_and_forget() {
                return Ok(ProposalOutcome::local());
            }
            self.0.propose_with_concern(proposal, concern)
        }
    }

    let (mut db, _dir) = open();
    let op = operation(&db);
    let id = db
        .begin_transaction_with(&TransactionOptions {
            timeout_outcome: Some(TimeoutOutcome::Commit),
            operation: Some(op),
            write_concern: Some(WriteConcern::w0()),
            ..TransactionOptions::trusted()
        })
        .expect("begin");
    db.execute_in_transaction(id, "CREATE (:EarlyAck {k: 1})", None)
        .expect("statement");
    db.pipeline = Arc::new(EarlyAck(Arc::clone(&db.pipeline)));
    db.reap_idle_transactions(Duration::ZERO);
    assert_eq!(
        db.resolve_operation(&op, Resolve::Lookup).expect("resolve"),
        OperationOutcome::Unknown
    );
    assert!(matches!(
        db.execute_in_transaction(id, "RETURN 1 AS one", None),
        Err(DatabaseError::TransactionOutcomeUnknown(h)) if h == id
    ));
}

/// How a commit at idle expiry ended is read from its result: success is a
/// candidate for committed, which the sweep confirms against the operation's
/// record, a refusal that proves nothing was applied is refused, and any
/// failure that proves nothing is unknown, for the client to resolve by its
/// operation. A settled operation is unknown too: its record, not this
/// attempt, says whether the operation took effect.
#[test]
fn the_end_of_a_commit_on_timeout_follows_its_result() {
    let receipt = coordinode_core::txn::transaction::CommitReceipt {
        commit_ts: coordinode_core::txn::timestamp::Timestamp::from_raw(7),
        applied_index: None,
    };
    let id = TransactionId::from_raw([0x11; 16]);
    assert_eq!(idle_commit_end(&Ok(receipt)), TransactionEnd::IdleCommitted);
    assert_eq!(
        idle_commit_end(&Err(DatabaseError::TransactionConflict {
            transaction: Some(id),
            message: "lost".into(),
        })),
        TransactionEnd::IdleCommitRefused
    );
    assert_eq!(
        idle_commit_end(&Err(DatabaseError::NotLeader { leader_id: None })),
        TransactionEnd::IdleCommitRefused
    );
    assert_eq!(
        idle_commit_end(&Err(DatabaseError::Other("pipeline failed".into()))),
        TransactionEnd::IdleCommitUnknown
    );
    let op = coordinode_core::txn::operation::OperationId {
        issuer: IssuerId([0x12; 16]),
        incarnation: 1,
        sequence: 1,
    };
    assert_eq!(
        idle_commit_end(&Err(DatabaseError::OperationSettled {
            op,
            outcome: OperationOutcome::Unknown,
            intent_differs: false,
        })),
        TransactionEnd::IdleCommitUnknown
    );
}

/// The database's timeout outcome applies to a transaction whose start
/// names none, and a start that would commit at expiry without an operation
/// to resolve it by is refused before anything opens.
#[test]
fn a_commit_on_timeout_needs_an_operation() {
    let (db, _dir) = open();
    db.set_interactive_timeout_outcome(TimeoutOutcome::Commit);
    let id = TransactionId::from_raw([0x7c; 16]);
    assert!(matches!(
        db.begin_transaction_as(id, &TransactionOptions::trusted()),
        Err(DatabaseError::OperationRequired(h)) if h == id
    ));
    assert!(matches!(
        db.execute_in_transaction(id, "RETURN 1 AS one", None),
        Err(DatabaseError::UnknownTransaction(_))
    ));
    db.begin_transaction_as(
        id,
        &TransactionOptions {
            timeout_outcome: Some(TimeoutOutcome::Rollback),
            ..TransactionOptions::trusted()
        },
    )
    .expect("a rollback outcome needs none");
}

/// A transaction one of whose statements failed is rolled back at expiry
/// even when it commits on timeout: nothing it ran is published.
#[test]
fn a_failed_transaction_is_never_committed_on_timeout() {
    let (db, _dir) = open();
    let op = operation(&db);
    let id = db
        .begin_transaction_with(&TransactionOptions {
            timeout_outcome: Some(TimeoutOutcome::Commit),
            operation: Some(op),
            ..TransactionOptions::trusted()
        })
        .expect("begin");
    db.execute_in_transaction(id, "CREATE (:Doomed {k: 1})", None)
        .expect("statement");
    assert!(
        db.execute_in_transaction(id, "RETURN 1 / 0 AS boom", None)
            .is_err()
    );
    db.reap_idle_transactions(Duration::ZERO);
    assert_eq!(count(&db, "Doomed"), 0);
    assert!(!matches!(
        db.resolve_operation(&op, Resolve::Lookup).expect("resolve"),
        OperationOutcome::Committed { .. }
    ));
}

/// The commit of a transaction started under an operation binds it without
/// naming it again, and one naming another operation is refused and leaves
/// the transaction open.
#[test]
fn a_commit_binds_the_operation_its_start_named() {
    let (db, _dir) = open();
    let issuer = db.enroll_issuer(IssuerId([0x43; 16])).expect("enroll");
    let started = issuer.next().expect("operation");
    let other = issuer.next().expect("operation");
    let id = db
        .begin_transaction_with(&TransactionOptions {
            operation: Some(started),
            ..TransactionOptions::trusted()
        })
        .expect("begin");
    db.execute_in_transaction(id, "CREATE (:Bound {k: 1})", None)
        .expect("statement");
    assert!(matches!(
        db.commit_transaction_as(id, &other),
        Err(DatabaseError::OperationDiffers(h)) if h == id
    ));
    db.commit_transaction(id).expect("commit");
    assert!(matches!(
        db.resolve_operation(&started, Resolve::Lookup)
            .expect("resolve"),
        OperationOutcome::Committed { .. }
    ));
    assert_eq!(count(&db, "Bound"), 1);
}

/// The end of the tenure that opened a transaction drops it: a command for
/// it is told no such transaction is known, as a new leader that never held
/// it tells it, nothing of it is applied, and the same member leading again
/// does not bring it back.
#[test]
fn a_tenure_change_drops_open_transactions_for_good() {
    let (db, _dir) = open();
    let id = db.begin_transaction().expect("begin");
    db.execute_in_transaction(id, "CREATE (:Lost {k: 1})", None)
        .expect("statement");

    db.set_execution_tenure(7, Some(7), 41);
    for refused in [
        db.execute_in_transaction(id, "CREATE (:Lost {k: 2})", None)
            .map(drop),
        db.commit_transaction(id).map(drop),
        db.rollback_transaction(id),
    ] {
        assert!(
            matches!(refused, Err(DatabaseError::UnknownTransaction(h)) if h == id),
            "{refused:?}"
        );
    }

    db.set_execution_tenure(7, Some(7), 42);
    assert!(matches!(
        db.commit_transaction(id),
        Err(DatabaseError::UnknownTransaction(_))
    ));
    assert_eq!(count(&db, "Lost"), 0, "nothing of it was applied");

    let fresh = db.begin_transaction().expect("a new transaction");
    assert_ne!(fresh, id);
    db.execute_in_transaction(fresh, "CREATE (:Lost {k: 3})", None)
        .expect("statement");
    db.commit_transaction(fresh).expect("commit");
    assert_eq!(count(&db, "Lost"), 1);
}

/// A command still running when its tenure ends cannot put the transaction
/// back, and commands waiting behind it are told no such transaction is
/// known.
#[test]
fn a_running_command_cannot_revive_a_dropped_transaction() {
    let (db, _dir) = open();
    let id = db.begin_transaction().expect("begin");
    let running = hold(&db, &id);
    std::thread::scope(|s| {
        let queued = s.spawn(|| db.execute_in_transaction(id, "RETURN 1 AS one", None));
        until_waiting(&db, &id, 1);
        db.set_execution_tenure(3, Some(3), 9);
        assert!(matches!(
            queued.join().expect("join"),
            Err(DatabaseError::UnknownTransaction(_))
        ));
    });
    assert!(matches!(
        db.interactive.check_in(&id, running.state, running.chain),
        Err(DatabaseError::UnknownTransaction(_))
    ));
    assert!(matches!(
        db.commit_transaction(id),
        Err(DatabaseError::UnknownTransaction(_))
    ));
}

/// A member that does not lead holds no transactions: BEGIN is refused
/// naming the leader it knows of, or none during an election, and nothing is
/// opened.
#[test]
fn a_member_without_a_tenure_refuses_begin() {
    let (db, _dir) = open();
    db.set_execution_tenure(2, Some(5), 7);
    assert!(matches!(
        db.begin_transaction(),
        Err(DatabaseError::NotLeader { leader_id: Some(5) })
    ));
    db.set_execution_tenure(2, None, 8);
    assert!(matches!(
        db.begin_transaction(),
        Err(DatabaseError::NotLeader { leader_id: None })
    ));
    db.set_execution_tenure(2, Some(2), 9);
    let id = db.begin_transaction().expect("leads now");
    db.execute_in_transaction(id, "RETURN 1 AS one", None)
        .expect("the transaction is open on the leader");
}

/// A transaction is used only by the caller that began it: another caller,
/// or the host's trusted access, is told nothing is known of it, which does
/// not reveal that it exists. Callers are principals: built with `tenancy`.
#[cfg(feature = "tenancy")]
#[test]
fn another_caller_cannot_use_a_transaction() {
    let (db, _dir) = open();
    let id = db
        .begin_transaction_with(&TransactionOptions {
            actor: Some(principal("alice")),
            ..TransactionOptions::trusted()
        })
        .expect("begin");
    let as_bob = StatementOptions {
        actor: Some(principal("bob")),
        ..StatementOptions::default()
    };
    let as_alice = StatementOptions {
        actor: Some(principal("alice")),
        ..StatementOptions::default()
    };
    let bob = principal("bob");
    let alice = principal("alice");

    for refused in [
        db.execute_in_transaction_with(id, "CREATE (:Owned {k: 1})", None, &as_bob)
            .map(drop),
        db.execute_in_transaction(id, "CREATE (:Owned {k: 1})", None)
            .map(drop),
        db.commit_transaction_with(
            id,
            &CommitOptions {
                actor: Some(&bob),
                ..CommitOptions::default()
            },
        )
        .map(drop),
        db.rollback_transaction_with(id, &RollbackOptions { actor: Some(&bob) }),
    ] {
        assert!(
            matches!(refused, Err(DatabaseError::UnknownTransaction(h)) if h == id),
            "{refused:?}"
        );
    }

    // The owner writes with the rights a write needs; bob's refusals above
    // are for the transaction he does not own, whatever his rights.
    grant(&db, "alice", coordinode_core::access::NamespaceRole::Writer);
    db.execute_in_transaction_with(id, "CREATE (:Owned {k: 1})", None, &as_alice)
        .expect("the owner's statement");
    db.commit_transaction_with(
        id,
        &CommitOptions {
            actor: Some(&alice),
            ..CommitOptions::default()
        },
    )
    .expect("the owner's commit");
    assert_eq!(count(&db, "Owned"), 1);
}

/// A transaction of an earlier open of the same store names nothing in this
/// one.
#[test]
fn a_transaction_of_an_earlier_open_names_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let earlier = {
        let db = Database::open(dir.path()).expect("open");
        db.begin_transaction().expect("begin")
    };
    let db = Database::open(dir.path()).expect("reopen");
    let fresh = db.begin_transaction().expect("begin");
    assert_ne!(fresh, earlier, "every transaction draws a new ID");
    assert!(matches!(
        db.execute_in_transaction(earlier, "CREATE (:Stale {k: 1})", None),
        Err(DatabaseError::UnknownTransaction(h)) if h == earlier
    ));
}

/// A transaction opens under the ID its client drew, and runs under it.
#[test]
fn a_transaction_opens_under_the_id_its_client_drew() {
    let (db, _dir) = open();
    let id = TransactionId::from_raw([0x5a; 16]);
    db.begin_transaction_as(id, &TransactionOptions::trusted())
        .expect("begin");
    db.execute_in_transaction(id, "CREATE (:Drawn {k: 1})", None)
        .expect("statement");
    db.commit_transaction(id).expect("commit");
    assert_eq!(count(&db, "Drawn"), 1);
}

/// An ID names one transaction: a start under an ID that is open, or that
/// ended recently, is refused and leaves that transaction as it was; it is
/// never joined to it.
#[test]
fn a_start_under_an_id_in_use_is_refused() {
    let (db, _dir) = open();
    let id = TransactionId::from_raw([0x11; 16]);
    db.begin_transaction_as(id, &TransactionOptions::trusted())
        .expect("begin");
    db.execute_in_transaction(id, "CREATE (:Taken {k: 1})", None)
        .expect("statement");
    assert!(matches!(
        db.begin_transaction_as(id, &TransactionOptions::trusted()),
        Err(DatabaseError::TransactionIdInUse(taken)) if taken == id
    ));
    db.execute_in_transaction(id, "MATCH (n:Taken) RETURN n", None)
        .expect("the open transaction is untouched");
    db.rollback_transaction(id).expect("rollback");
    assert!(matches!(
        db.begin_transaction_as(id, &TransactionOptions::trusted()),
        Err(DatabaseError::TransactionIdInUse(_))
    ));
    assert_eq!(count(&db, "Taken"), 0);
}

/// The concerns a transaction began with are its own until it ends.
#[test]
fn a_transaction_keeps_the_concerns_it_began_with() {
    let (mut db, _dir) = open();
    let id = db
        .begin_transaction_with(&TransactionOptions {
            read_concern: Some(ReadConcernLevel::Majority),
            write_concern: Some(WriteConcern::memory()),
            ..TransactionOptions::trusted()
        })
        .expect("begin");
    db.set_write_concern(WriteConcern::majority());
    let checked = hold(&db, &id);
    assert_eq!(checked.read_concern, ReadConcernLevel::Majority);
    assert_eq!(checked.write_concern, WriteConcern::memory());
    db.interactive
        .check_in(&id, checked.state, checked.chain)
        .expect("check in");
}

/// A transaction started with a causal bound pins a snapshot no earlier than
/// it: bounded by a write's commit time it sees that write; bounded past
/// anything this store committed it is refused as not ready, opening nothing,
/// rather than reading from before its bound.
#[test]
fn a_causal_start_pins_no_earlier_than_its_bound() {
    let (db, _dir) = open();
    let written = db
        .execute_cypher_shared("CREATE (:Bounded {k: 1})", None, None, None, None)
        .expect("write")
        .write_stats
        .commit_ts
        .expect("its commit time");

    let id = db
        .begin_transaction_with(&TransactionOptions {
            read_concern: Some(ReadConcernLevel::Majority),
            after_ts: Some(written),
            ..TransactionOptions::trusted()
        })
        .expect("a bound already met");
    let rows = db
        .execute_in_transaction(id, "MATCH (n:Bounded) RETURN n.k AS k", None)
        .expect("read");
    assert_eq!(
        rows.len(),
        1,
        "the transaction sees the write it is bounded by"
    );
    db.rollback_transaction(id).expect("rollback");

    let refused = db.begin_transaction_with(&TransactionOptions {
        read_concern: Some(ReadConcernLevel::Majority),
        after_ts: Some(u64::MAX - 1),
        readiness: coordinode_core::txn::read_concern::Readiness::Immediate,
        ..TransactionOptions::trusted()
    });
    assert!(
        matches!(refused, Err(DatabaseError::ReadNotReady { requested, .. }) if requested == u64::MAX - 1),
        "{refused:?}"
    );
    let room = QueryBudget::new(DEFAULT_QUERY_MEMORY_LIMIT);
    let open = db
        .transactions_view()
        .transactions(&mut room.empty_charge());
    assert!(
        open.expect("room").is_empty(),
        "a refused start opens nothing"
    );
}

/// Listing the open transactions is refused without room for the list, and
/// the transactions go on.
#[test]
fn a_listing_of_transactions_is_paid_for() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let mut opened: Vec<_> = (0..8)
        .map(|_| db.begin_transaction().expect("begin"))
        .collect();

    let short = QueryBudget::new(8);
    let refused = db
        .transactions_view()
        .transactions(&mut short.empty_charge());
    assert!(
        matches!(refused, Err(BudgetStop::Memory { .. })),
        "{refused:?}"
    );
    assert_eq!(short.memory_used(), 0);

    let room = QueryBudget::new(DEFAULT_QUERY_MEMORY_LIMIT);
    let mut paid = room.empty_charge();
    let listed = db.transactions_view().transactions(&mut paid);
    let listed = listed.expect("room");
    let slots = listed.capacity() * core::mem::size_of::<TransactionSnapshot>();
    assert_eq!(paid.bytes(), slots as u64);
    let mut listed: Vec<_> = listed.iter().map(|t| t.transaction).collect();
    listed.sort_by_key(TransactionId::to_bytes);
    opened.sort_by_key(TransactionId::to_bytes);
    assert_eq!(listed, opened);
    db.rollback_transaction(opened[0]).expect("still open");
}

/// A host transaction that writes a node every concurrent writer guards (a
/// setting each commit is decided on) loses to whichever guarded commit is
/// in flight, at once, unless its commit waits its turn. With an overlap
/// wait it reserves its keys and waits for the guarded commit admitted
/// before it: a guarded commit arriving meanwhile is refused and retries
/// after it, and once the earlier one has landed the transition commits; a
/// commit later decided on the old setting is refused with the new version.
#[test]
fn a_host_commit_with_an_overlap_wait_takes_its_turn_on_a_guarded_node() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_core::txn::transaction::CommitReceipt;
    use coordinode_storage::engine::partition::Partition;

    let (db, _dir) = open();
    for create in ["CREATE (:Setting {level: 0})", "CREATE (:Item {k: 0})"] {
        db.execute_cypher_shared(create, None, None, None, None)
            .expect("seed");
    }
    // The first node of a fresh database: the version read also asserts it.
    let setting = NodeId::from_raw(1);
    let old = db
        .node_version(setting)
        .expect("version")
        .expect("the setting exists");
    let key = coordinode_core::graph::node::encode_node_key(db.shard_id, setting);

    // A commit guarding the setting, admitted and still in flight.
    let pending = Arc::clone(db.engine.pending_commits());
    let (_, held) = pending
        .admit_allocated(
            || db.oracle.next().as_raw(),
            Vec::new(),
            vec![(db.engine.tree_id(Partition::Node), key)],
            None,
        )
        .expect("admit a guarded commit");

    let transition = || {
        let id = db.begin_transaction().expect("begin");
        db.execute_in_transaction(id, "MATCH (n:Setting) SET n.level = 1", None)
            .expect("statement");
        id
    };
    let guarded = |k: i64| -> Result<CommitReceipt, DatabaseError> {
        let id = db.begin_transaction()?;
        // A node of its own: the guarded writers conflict with nobody but
        // the transition, through the setting they all guard.
        db.execute_in_transaction(id, &format!("CREATE (:Item {{k: {k}}})"), None)?;
        db.expect_node_version(id, setting, Some(old))?;
        db.commit_transaction(id)
    };

    // An ordinary commit still refuses at once on the overlap.
    let refused = db.commit_transaction_with(transition(), &CommitOptions::default());
    assert!(
        matches!(refused, Err(DatabaseError::TransactionConflict { .. })),
        "{refused:?}"
    );

    std::thread::scope(|s| {
        let id = transition();
        let db = &db;
        let waiting = s.spawn(move || {
            db.commit_transaction_with(
                id,
                &CommitOptions {
                    overlap_wait: Some(Duration::from_secs(20)),
                    ..CommitOptions::default()
                },
            )
        });
        // Once it waits its keys are reserved: a guarded commit arriving
        // then is refused, while the earlier one is still in flight. Before
        // that, a guarded commit lands beside the held one.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match guarded(1) {
                Err(DatabaseError::TransactionConflict { message, .. })
                    if message.contains("reserved") =>
                {
                    break;
                }
                Ok(_) => {}
                other => panic!("a guarded commit lands or is refused as reserved: {other:?}"),
            }
            assert!(
                Instant::now() < deadline,
                "the transition never reserved its keys"
            );
            std::thread::yield_now();
        }
        assert!(
            !waiting.is_finished(),
            "the transition waits for the commit admitted before it"
        );
        drop(held);
        waiting
            .join()
            .expect("the committing thread")
            .expect("the transition commits once the earlier commit landed");
    });

    match guarded(2) {
        Err(DatabaseError::RevisionMismatch {
            expected, current, ..
        }) => {
            assert_eq!(expected, Some(old));
            assert_ne!(current, Some(old), "the transition moved the version");
        }
        other => panic!("a commit decided on the old setting is refused: {other:?}"),
    }
    let level = db
        .execute_cypher_shared(
            "MATCH (n:Setting) RETURN n.level AS level",
            None,
            None,
            None,
            None,
        )
        .expect("read")
        .rows;
    assert_eq!(
        level[0].get("level"),
        Some(&coordinode_core::graph::types::Value::Int(1))
    );
}

/// The setting, its version, and a guarded writer of a fresh database:
/// `guarded(k)` creates an `Item` and commits only while the setting is at
/// the version read here.
fn guarded_setting(db: &Database) -> (coordinode_core::graph::node::NodeId, u64) {
    db.execute_cypher_shared("CREATE (:Setting {level: 0})", None, None, None, None)
        .expect("seed");
    let setting = coordinode_core::graph::node::NodeId::from_raw(1);
    let old = db
        .node_version(setting)
        .expect("version")
        .expect("the setting exists");
    (setting, old)
}

/// One guarded writer's commit: an `Item` of its own, committed only while
/// the setting is still at `old`.
fn commit_guarded(
    db: &Database,
    setting: coordinode_core::graph::node::NodeId,
    old: u64,
    k: i64,
) -> Result<coordinode_core::txn::transaction::CommitReceipt, DatabaseError> {
    let id = db.begin_transaction()?;
    db.execute_in_transaction(id, &format!("CREATE (:Item {{k: {k}}})"), None)?;
    db.expect_node_version(id, setting, Some(old))?;
    db.commit_transaction(id)
}

/// Under eight guarded writers committing in a tight loop, a transition of
/// the setting they all guard commits within its overlap wait; every writer
/// is then refused with the new version and stops. Without the wait such a
/// transition lost to some guarded commit on every attempt.
#[test]
fn a_waiting_host_commit_takes_its_turn_under_eight_steady_writers() {
    let (db, _dir) = open();
    let (setting, old) = guarded_setting(&db);
    let landed = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for writer in 0..8i64 {
            let (db, landed) = (&db, &landed);
            s.spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(30);
                let mut k = writer * 1_000_000;
                loop {
                    k += 1;
                    match commit_guarded(db, setting, old, k) {
                        Ok(_) => {
                            landed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        // Arrived while the transition waited: retried.
                        Err(DatabaseError::TransactionConflict { .. }) => {}
                        // The transition landed: the old setting is gone.
                        Err(DatabaseError::RevisionMismatch { .. }) => return,
                        Err(other) => panic!("writer {writer}: {other:?}"),
                    }
                    assert!(Instant::now() < deadline, "writer {writer} never stopped");
                }
            });
        }
        // Let the writers fill the window first.
        while landed.load(std::sync::atomic::Ordering::Relaxed) < 64 {
            std::thread::yield_now();
        }
        let id = db.begin_transaction().expect("begin");
        db.execute_in_transaction(id, "MATCH (n:Setting) SET n.level = 1", None)
            .expect("statement");
        db.commit_transaction_with(
            id,
            &CommitOptions {
                overlap_wait: Some(Duration::from_secs(10)),
                ..CommitOptions::default()
            },
        )
        .expect("the transition commits within its wait under steady writes");
    });
    assert_ne!(db.node_version(setting).expect("version"), Some(old));
}

/// A wait that runs out with the earlier commit still in flight refuses the
/// commit as an overlap, and gives its reservation back: guarded commits
/// are no longer refused as reserved behind it.
#[test]
fn a_host_commit_whose_wait_runs_out_releases_its_reservation() {
    use coordinode_storage::engine::partition::Partition;

    let (db, _dir) = open();
    let (setting, old) = guarded_setting(&db);
    let key = coordinode_core::graph::node::encode_node_key(db.shard_id, setting);
    let pending = Arc::clone(db.engine.pending_commits());
    let (_, held) = pending
        .admit_allocated(
            || db.oracle.next().as_raw(),
            Vec::new(),
            vec![(db.engine.tree_id(Partition::Node), key)],
            None,
        )
        .expect("admit a guarded commit");

    let id = db.begin_transaction().expect("begin");
    db.execute_in_transaction(id, "MATCH (n:Setting) SET n.level = 1", None)
        .expect("statement");
    let started = Instant::now();
    let refused = db.commit_transaction_with(
        id,
        &CommitOptions {
            overlap_wait: Some(Duration::from_millis(100)),
            ..CommitOptions::default()
        },
    );
    assert!(
        matches!(&refused, Err(DatabaseError::TransactionConflict { message, .. }) if message.contains("already being written")),
        "{refused:?}"
    );
    assert!(
        started.elapsed() >= Duration::from_millis(100),
        "it waited its turn first"
    );
    commit_guarded(&db, setting, old, 1).expect("no reservation is left behind");
    drop(held);
    assert_eq!(
        db.node_version(setting).expect("version"),
        Some(old),
        "the refused transition wrote nothing"
    );
}

/// A host commit cancelled from its entry point while it waits its turn,
/// before submission, ends with its cancellation and gives its reservation
/// back at once: a later guarded writer uses the key while the commit it
/// waited for is still in flight, and releasing that commit does not apply
/// the cancelled transition. Before, nothing but the overlap allowance ended
/// the wait.
#[test]
fn a_host_commit_cancelled_while_it_waits_releases_its_reservation() {
    use coordinode_storage::engine::partition::Partition;

    let (db, _dir) = open();
    let (setting, old) = guarded_setting(&db);
    let key = coordinode_core::graph::node::encode_node_key(db.shard_id, setting);
    let pending = Arc::clone(db.engine.pending_commits());
    let (_, held) = pending
        .admit_allocated(
            || db.oracle.next().as_raw(),
            Vec::new(),
            vec![(db.engine.tree_id(Partition::Node), key)],
            None,
        )
        .expect("admit a guarded commit");
    let id = db.begin_transaction().expect("begin");
    db.execute_in_transaction(id, "MATCH (n:Setting) SET n.level = 1", None)
        .expect("statement");
    let cancel = coordinode_core::budget::CancelFlag::new();
    let started = Instant::now();
    let refused = std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            cancel.cancel();
        });
        db.commit_transaction_with(
            id,
            &CommitOptions {
                overlap_wait: Some(Duration::from_secs(20)),
                cancel: Some(&cancel),
                ..CommitOptions::default()
            },
        )
    });
    assert!(
        matches!(
            refused,
            Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled
            ))
        ),
        "{refused:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the cancellation ended the wait"
    );
    commit_guarded(&db, setting, old, 1)
        .expect("a compatible writer uses the key while the holder is present");
    drop(held);
    assert!(
        db.node_version(setting).expect("version").is_some(),
        "the setting is still there"
    );
    let level = db
        .execute_cypher_shared(
            "MATCH (n:Setting) RETURN n.level AS level",
            None,
            None,
            None,
            None,
        )
        .expect("read")
        .rows;
    assert_eq!(
        level[0].get("level"),
        Some(&coordinode_core::graph::types::Value::Int(0)),
        "the cancelled transition never applied"
    );
}

/// The commit command's own time ends its overlap wait when it comes first:
/// a deadline shorter than the allowance stops the commit as a deadline,
/// within the deadline, not the allowance.
#[test]
fn a_host_commit_waits_no_longer_than_its_command_time() {
    use coordinode_storage::engine::partition::Partition;

    let (db, _dir) = open();
    let (setting, _) = guarded_setting(&db);
    let key = coordinode_core::graph::node::encode_node_key(db.shard_id, setting);
    let pending = Arc::clone(db.engine.pending_commits());
    let (_, held) = pending
        .admit_allocated(
            || db.oracle.next().as_raw(),
            Vec::new(),
            vec![(db.engine.tree_id(Partition::Node), key)],
            None,
        )
        .expect("admit a guarded commit");
    let id = db.begin_transaction().expect("begin");
    db.execute_in_transaction(id, "MATCH (n:Setting) SET n.level = 1", None)
        .expect("statement");
    let started = Instant::now();
    let refused = db.commit_transaction_with(
        id,
        &CommitOptions {
            overlap_wait: Some(Duration::from_secs(20)),
            deadline: Some(Duration::from_millis(300)),
            ..CommitOptions::default()
        },
    );
    assert!(
        matches!(
            refused,
            Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Deadline
            ))
        ),
        "{refused:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the command's time ended the wait, not the allowance"
    );
    drop(held);
}

/// A start cancelled before it publishes its transaction opens nothing:
/// with the registry's lock held, a begin whose bound is already met cannot
/// get past it; cancelled before the lock is let go, it is refused as
/// cancelled and the same ID stays unknown. A start whose deadline passes
/// while the lock is held is refused the same way. Before, the start decided
/// only on its way in and published the transaction once it had the lock.
#[test]
fn a_start_cancelled_while_it_waits_to_publish_opens_nothing() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let id = crate::db::draw_transaction_id();
    let cancel = CancelFlag::new();
    let begun = std::thread::scope(|scope| {
        let held = db.interactive.contexts.lock();
        let start = scope.spawn(|| {
            db.begin_transaction_as(
                id,
                &TransactionOptions {
                    cancel: Some(cancel.clone()),
                    ..TransactionOptions::trusted()
                },
            )
        });
        // Cancelled while the lock it needs is held, wherever it has got.
        cancel.cancel();
        drop(held);
        start.join().expect("the start's thread")
    });
    assert!(
        matches!(begun, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
        "a start cancelled before it published its transaction opened it: {begun:?}"
    );
    db.begin_transaction_as(id, &TransactionOptions::trusted())
        .expect("the same ID begins afresh: it stayed unknown");
    db.rollback_transaction(id).expect("rollback");

    let late = crate::db::draw_transaction_id();
    // Fixed before the start exists, so the lock is let go only once it has
    // passed, however late the start's thread runs.
    let deadline = Instant::now() + Duration::from_millis(100);
    let begun = std::thread::scope(|scope| {
        let held = db.interactive.contexts.lock();
        let start = scope.spawn(|| {
            db.begin_transaction_as(
                late,
                &TransactionOptions {
                    deadline: Some(deadline),
                    ..TransactionOptions::trusted()
                },
            )
        });
        while Instant::now() <= deadline {
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
        }
        drop(held);
        start.join().expect("the start's thread")
    });
    assert!(
        matches!(begun, Err(DatabaseError::Budget(BudgetStop::Deadline))),
        "a start past its deadline before it published its transaction opened it: {begun:?}"
    );
    db.begin_transaction_as(late, &TransactionOptions::trusted())
        .expect("the same ID begins afresh: it stayed unknown");
}

/// A statement run autonomously, as another session's write.
fn autonomous(db: &Database, query: &str) {
    db.execute_cypher_shared(query, None, None, None, None)
        .unwrap_or_else(|e| panic!("{query}: {e}"));
}

/// The integer `column` of the only row `query` returns.
fn read_int(db: &Database, query: &str, column: &str) -> i64 {
    let rows = db
        .execute_cypher_shared(query, None, None, None, None)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .rows;
    match rows.first().and_then(|row| row.get(column)) {
        Some(coordinode_core::graph::types::Value::Int(v)) => *v,
        other => panic!("{query}: expected an integer {column}, got {other:?}"),
    }
}

/// What another session does to the stored nodes while a transaction reads
/// A and writes B from it.
#[derive(Debug, Clone, Copy)]
enum Meanwhile {
    Nothing,
    /// Updates A after the transaction's snapshot, before its read.
    UpdateABeforeRead,
    /// Updates A after the transaction read it.
    UpdateAAfterRead,
    /// Deletes A after the transaction read it.
    DeleteAAfterRead,
    /// Updates only C, a node the transaction never read.
    UpdateC,
}

/// How the statement reading A finds it.
#[derive(Debug, Clone, Copy)]
enum Lookup {
    /// By its id.
    Id,
    /// By its key, through a B-tree index on it.
    Index,
    /// By its key, scanning the label (no index).
    Scan,
}

impl Lookup {
    const ALL: [Self; 3] = [Self::Id, Self::Index, Self::Scan];
}

/// Seed A (v 1), B (v 0) and C (v 5); begin; let `meanwhile` happen around a
/// read of A (for update when `for_update`, found as `find` says) in one
/// statement and a write of B from it in a later one; commit. Returns the
/// commit's result and B's v.
fn read_a_write_b(
    for_update: bool,
    find: Lookup,
    meanwhile: Meanwhile,
) -> (Result<(), DatabaseError>, i64) {
    read_a(for_update, find, meanwhile, true)
}

/// [`read_a_write_b`], writing B only when `write_b`: without it the
/// transaction commits having only read.
fn read_a(
    for_update: bool,
    find: Lookup,
    meanwhile: Meanwhile,
    write_b: bool,
) -> (Result<(), DatabaseError>, i64) {
    let (db, _dir) = open();
    if let Lookup::Index = find {
        autonomous(&db, "CREATE INDEX acct_k ON :Acct(k)");
    }
    autonomous(
        &db,
        "CREATE (:Acct {k: 'a', v: 1}), (:Acct {k: 'b', v: 0}), (:Acct {k: 'c', v: 5})",
    );
    let a = read_int(&db, "MATCH (n:Acct {k: 'a'}) RETURN id(n) AS id", "id");
    let (query, params) = match find {
        Lookup::Id => (
            "MATCH (n) WHERE id(n) = $a RETURN n.v AS v",
            Some(HashMap::from([(
                "a".to_owned(),
                coordinode_core::graph::types::Value::Int(a),
            )])),
        ),
        Lookup::Index | Lookup::Scan => ("MATCH (n:Acct {k: 'a'}) RETURN n.v AS v", None),
    };
    // The plan is the one the case names: an index lookup with the index,
    // a label scan without it.
    let plan = db.explain_cypher(query).expect("explain");
    match find {
        Lookup::Index => assert!(plan.contains("IndexScan"), "{plan}"),
        Lookup::Scan => assert!(
            plan.contains("NodeScan") && !plan.contains("IndexScan"),
            "{plan}"
        ),
        Lookup::Id => {}
    }
    let id = db.begin_transaction().expect("begin");
    // A statement fixes the transaction's view before the other session moves.
    db.execute_in_transaction(id, "MATCH (n:Acct {k: 'c'}) RETURN n.v AS v", None)
        .expect("a first statement");
    if let Meanwhile::UpdateABeforeRead = meanwhile {
        autonomous(&db, "MATCH (n:Acct {k: 'a'}) SET n.v = 7");
    }
    let rows = db
        .execute_in_transaction_with(
            id,
            query,
            params,
            &StatementOptions {
                for_update,
                ..StatementOptions::default()
            },
        )
        .expect("read A");
    let seen = match rows.first().and_then(|row| row.get("v")) {
        Some(coordinode_core::graph::types::Value::Int(v)) => *v,
        other => panic!("expected A's v, got {other:?}"),
    };
    assert_eq!(seen, 1, "the read sees A as of the transaction's view");
    match meanwhile {
        Meanwhile::UpdateAAfterRead => autonomous(&db, "MATCH (n:Acct {k: 'a'}) SET n.v = 9"),
        Meanwhile::DeleteAAfterRead => autonomous(&db, "MATCH (n:Acct {k: 'a'}) DELETE n"),
        Meanwhile::UpdateC => autonomous(&db, "MATCH (n:Acct {k: 'c'}) SET n.v = 6"),
        Meanwhile::Nothing | Meanwhile::UpdateABeforeRead => {}
    }
    if write_b {
        db.execute_in_transaction(
            id,
            "MATCH (n:Acct {k: 'b'}) SET n.v = $v",
            Some(HashMap::from([(
                "v".to_owned(),
                coordinode_core::graph::types::Value::Int(seen + 100),
            )])),
        )
        .expect("write B from the read");
    }
    let committed = db.commit_transaction(id).map(drop);
    let b = read_int(&db, "MATCH (n:Acct {k: 'b'}) RETURN n.v AS v", "v");
    (committed, b)
}

/// A transaction that reads A for update and writes B from it does not
/// commit over a change of A made after its snapshot, whether that change
/// came before the read or after it, an update or a delete: the commit is a
/// conflict and B is left as it was. A change of another node only, or no
/// change, lets it commit. The protection is stated by the read alone and
/// lasts past the statement that read: no version, timestamp or lookup
/// before the transaction is needed. The node read is protected whatever
/// plan found it: by id, through a B-tree index (its records read as one
/// batch), or by a label scan.
#[test]
fn a_read_for_update_refuses_a_commit_over_a_change_of_what_it_read() {
    for find in Lookup::ALL {
        for meanwhile in [
            Meanwhile::UpdateABeforeRead,
            Meanwhile::UpdateAAfterRead,
            Meanwhile::DeleteAAfterRead,
        ] {
            let (committed, b) = read_a_write_b(true, find, meanwhile);
            assert!(
                matches!(committed, Err(DatabaseError::TransactionConflict { .. })),
                "{find:?} {meanwhile:?}: {committed:?}"
            );
            assert_eq!(b, 0, "{find:?} {meanwhile:?}: B changed");
        }
        for meanwhile in [Meanwhile::Nothing, Meanwhile::UpdateC] {
            let (committed, b) = read_a_write_b(true, find, meanwhile);
            committed.unwrap_or_else(|e| panic!("{find:?} {meanwhile:?}: {e}"));
            assert_eq!(b, 101, "{find:?} {meanwhile:?}: B was not written");
        }
    }
}

/// A transaction that only reads, for update, commits as a conflict when
/// what it read changed: its commit vouches for the read as one that writes
/// does. A change of another node only, or none, lets it commit.
#[test]
fn a_read_only_transaction_reading_for_update_refuses_a_commit_over_a_change() {
    for find in Lookup::ALL {
        for meanwhile in [Meanwhile::UpdateAAfterRead, Meanwhile::DeleteAAfterRead] {
            let (committed, _) = read_a(true, find, meanwhile, false);
            assert!(
                matches!(committed, Err(DatabaseError::TransactionConflict { .. })),
                "{find:?} {meanwhile:?}: {committed:?}"
            );
        }
        for meanwhile in [Meanwhile::Nothing, Meanwhile::UpdateC] {
            let (committed, _) = read_a(true, find, meanwhile, false);
            committed.unwrap_or_else(|e| panic!("{find:?} {meanwhile:?}: {e}"));
        }
    }
}

/// Only a node the statement read is protected: a value the query names
/// itself, even an id under columns shaped like a node's, protects nothing,
/// and the commit goes through over another session's change of that node.
#[test]
fn a_read_for_update_protects_no_value_the_query_names_itself() {
    let (db, _dir) = open();
    autonomous(
        &db,
        "CREATE (:Acct {k: 'a', v: 1}), (:Acct {k: 'b', v: 0}), (:Acct {k: 'c', v: 5})",
    );
    let c = read_int(&db, "MATCH (n:Acct {k: 'c'}) RETURN id(n) AS id", "id");
    let id = db.begin_transaction().expect("begin");
    db.execute_in_transaction(id, "MATCH (n:Acct {k: 'a'}) RETURN n.v AS v", None)
        .expect("a first statement");
    db.execute_in_transaction_with(
        id,
        "WITH $c AS x, 'Acct' AS `x.__label__` RETURN x",
        Some(HashMap::from([(
            "c".to_owned(),
            coordinode_core::graph::types::Value::Int(c),
        )])),
        &StatementOptions {
            for_update: true,
            ..StatementOptions::default()
        },
    )
    .expect("a statement naming C's id");
    autonomous(&db, "MATCH (n:Acct {k: 'c'}) SET n.v = 6");
    db.execute_in_transaction(id, "MATCH (n:Acct {k: 'b'}) SET n.v = 1", None)
        .expect("write B");
    db.commit_transaction(id)
        .expect("C was never read: the commit goes through");
}

/// Reading for update is the caller's choice: an ordinary read of A protects
/// nothing, and the same transaction commits over a change of A, with a
/// write or without one (snapshot isolation as before).
#[test]
fn an_ordinary_read_protects_nothing() {
    for find in Lookup::ALL {
        let (committed, b) = read_a_write_b(false, find, Meanwhile::UpdateAAfterRead);
        committed.unwrap_or_else(|e| panic!("{find:?}: {e}"));
        assert_eq!(b, 101, "{find:?}");
        let (committed, _) = read_a(false, find, Meanwhile::UpdateAAfterRead, false);
        committed.unwrap_or_else(|e| panic!("{find:?} read only: {e}"));
    }
}

/// Reading for update needs a transaction to protect until: an autonomous
/// statement asking for it is refused before it runs.
#[test]
fn an_autonomous_read_for_update_is_refused() {
    let (db, _dir) = open();
    let refused = db.execute_cypher_shared_with(
        "MATCH (n) RETURN n",
        None,
        None,
        &StatementOptions {
            for_update: true,
            ..StatementOptions::default()
        },
    );
    assert!(
        matches!(refused, Err(DatabaseError::Semantic(_))),
        "{refused:?}"
    );
}
