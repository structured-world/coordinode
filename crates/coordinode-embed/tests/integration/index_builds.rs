//! Index builds through the database: a build runs on the engine whatever
//! its statement does, inspection shows where it stands, and cancellation,
//! a drop, a timeout of the wait for older transactions and a restart each
//! leave the catalog in the state the build's outcome names.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::{Duration, Instant};

use coordinode_core::budget::BudgetStop;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::{ConstraintKind, ConstraintState};
use coordinode_embed::db::StatementOptions;
use coordinode_embed::{ConstraintDeclaration, Database, DatabaseError};
use coordinode_modality::IndexState;
use coordinode_query::index::{BuildPhase, BuildState, BuildStatus, IndexBuildConfig};

use super::helpers::{admit_index, index_named};

fn open_db() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE (:User {email: 'a@x'}), (:User {email: 'b@x'})")
        .expect("seed users");
    (db, dir)
}

/// The build of the index named `name`, as inspection lists it.
fn status_of(db: &Database, name: &str) -> Option<BuildStatus> {
    let def = index_named(db.engine(), name)?;
    db.index_build_status()
        .expect("inspect")
        .into_iter()
        .find(|s| s.generation == def.generation)
}

/// Wait until the build of `name` waits for older transactions, which the
/// caller holds open.
fn await_held(db: &Database, name: &str) -> BuildStatus {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(status) = status_of(db, name)
            && status.phase == Some(BuildPhase::AwaitingOlderTransactions)
        {
            return status;
        }
        assert!(Instant::now() < deadline, "the build never waited");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn create_index(db: &Database, statement: &str) -> Result<(), String> {
    db.execute_cypher_shared(statement, None, None, None, None)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// A statement of the embedding host that runs out of its own time while its
/// index is being built is refused as late; the index stands and its build
/// goes on.
/// Bug prevented: waiting with the database in hand, it was answered
/// BUILDING after its deadline.
#[test]
fn a_statement_out_of_time_before_its_index_is_built_is_late() {
    let (db, _dir) = open_db();
    let older = db.begin_transaction().expect("begin");
    let options = StatementOptions {
        deadline: Some(Instant::now() + Duration::from_secs(2)),
        ..StatementOptions::default()
    };
    let late = db.execute_cypher_shared_with(
        "CREATE INDEX user_email ON :User(email)",
        None,
        None,
        &options,
    );
    assert!(
        matches!(late, Err(DatabaseError::Budget(BudgetStop::Deadline))),
        "{:?}",
        late.map(|answered| answered.rows)
    );

    let held = await_held(&db, "user_email");
    db.rollback_transaction(older)
        .expect("end the older transaction");
    let built = db
        .index_build(held.generation, Duration::from_secs(20))
        .expect("inspect")
        .expect("the build is known");
    assert_eq!(built.record.map(|r| r.state), Some(BuildState::Published));
}

fn holders(db: &mut Database, email: &str) -> usize {
    db.execute_cypher(&format!(
        "MATCH (u:User) WHERE u.email = '{email}' RETURN u"
    ))
    .expect("match")
    .len()
}

/// A build held behind an older transaction is listed as running and
/// waiting; once the transaction ends the statement returns, the index is
/// ready and serves lookups, and inspection keeps the published record with
/// no phase.
#[test]
fn a_running_build_is_inspectable_and_publishes_the_index() {
    let (mut db, _dir) = open_db();
    let older = db.begin_transaction().expect("begin");

    std::thread::scope(|s| {
        let created = s.spawn(|| create_index(&db, "CREATE INDEX user_email ON :User(email)"));
        let held = await_held(&db, "user_email");
        assert!(
            matches!(
                held.record.as_ref().map(|r| &r.state),
                Some(BuildState::Running { .. })
            ),
            "{held:?}"
        );
        assert!(!created.is_finished(), "the statement waits for its build");
        db.rollback_transaction(older)
            .expect("end the older transaction");
        created.join().expect("join").expect("create index");
    });

    let status = status_of(&db, "user_email").expect("listed");
    assert_eq!(status.record.map(|r| r.state), Some(BuildState::Published));
    assert_eq!(status.phase, None);
    assert_eq!(
        index_named(db.engine(), "user_email")
            .expect("defined")
            .state,
        IndexState::Ready
    );
    assert_eq!(holders(&mut db, "a@x"), 1);
}

/// Cancelling a running build of a new index fails its statement, withdraws
/// the index, and leaves the name free for a new one.
#[test]
fn a_cancelled_build_withdraws_its_new_index() {
    let (mut db, _dir) = open_db();
    let older = db.begin_transaction().expect("begin");
    let mut operation = None;

    std::thread::scope(|s| {
        let created = s.spawn(|| create_index(&db, "CREATE INDEX user_email ON :User(email)"));
        operation = Some(await_held(&db, "user_email").generation);
        assert!(
            db.cancel_index_build(operation.expect("held"))
                .expect("cancel"),
            "a running build cancels"
        );
        db.rollback_transaction(older)
            .expect("end the older transaction");
        let error = created.join().expect("join").expect_err("cancelled");
        assert!(error.contains("cancelled"), "{error}");
    });

    assert!(index_named(db.engine(), "user_email").is_none());
    assert!(
        !db.cancel_index_build(operation.expect("held"))
            .expect("cancel again"),
        "nothing is left to cancel"
    );
    db.execute_cypher("CREATE INDEX user_email ON :User(email)")
        .expect("the name is free");
    assert_eq!(holders(&mut db, "b@x"), 1);
}

/// DROP INDEX while the index's build runs ends the build: its statement
/// fails cancelled, no record or definition remains, and no entry lands.
#[test]
fn dropping_an_index_during_its_build_ends_the_build() {
    let (mut db, _dir) = open_db();
    let older = db.begin_transaction().expect("begin");
    let mut generation = None;

    std::thread::scope(|s| {
        let created = s.spawn(|| create_index(&db, "CREATE INDEX user_email ON :User(email)"));
        generation = Some(await_held(&db, "user_email").generation);
        db.execute_cypher_shared("DROP INDEX user_email", None, None, None, None)
            .expect("drop during the build");
        db.rollback_transaction(older)
            .expect("end the older transaction");
        let error = created.join().expect("join").expect_err("ended");
        assert!(error.contains("cancelled"), "{error}");
    });

    assert!(index_named(db.engine(), "user_email").is_none());
    let generation = generation.expect("seen");
    assert!(
        db.index_build_status()
            .expect("inspect")
            .iter()
            .all(|s| s.generation != generation),
        "the build's record went with its index"
    );
    assert_eq!(holders(&mut db, "a@x"), 1, "the data is untouched");
}

/// A build that outwaits the configured wait for older transactions fails
/// its statement, names the open transactions, records the failure, and
/// withdraws the new index.
#[test]
fn a_build_outwaited_by_an_older_transaction_fails() {
    let (db, _dir) = open_db();
    db.set_index_build_config(IndexBuildConfig {
        older_transactions_wait: Duration::from_millis(100),
        ..db.index_build_config()
    });
    let older = db.begin_transaction().expect("begin");

    let error =
        create_index(&db, "CREATE INDEX user_email ON :User(email)").expect_err("outwaited");
    db.rollback_transaction(older)
        .expect("end the older transaction");

    assert!(error.contains("still open"), "{error}");
    assert!(index_named(db.engine(), "user_email").is_none());
    assert!(
        db.index_build_status()
            .expect("inspect")
            .iter()
            .any(|s| matches!(
                s.record.as_ref().map(|r| &r.state),
                Some(BuildState::Failed { .. })
            )),
        "the failure is recorded"
    );
}

/// Two statements creating an index under one name at the same time, on
/// different properties: exactly one wins, the loser is refused without an
/// index of its own, and the winner's index alone is defined and built.
/// Repeated so that the two publications actually overlap.
#[test]
fn concurrent_creates_of_one_index_name_have_one_winner() {
    let (db, _dir) = open_db();
    for round in 0..16 {
        let name = format!("idx_{round}");
        let statements = [
            format!("CREATE INDEX {name} ON :User(email)"),
            format!("CREATE INDEX {name} ON :User(name)"),
        ];
        let start = std::sync::Barrier::new(2);
        let outcomes: Vec<Result<(), String>> = std::thread::scope(|s| {
            let handles: Vec<_> = statements
                .iter()
                .map(|statement| {
                    let (db, start) = (&db, &start);
                    s.spawn(move || {
                        start.wait();
                        create_index(db, statement)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("the statement thread"))
                .collect()
        });

        let winners: Vec<&str> = outcomes
            .iter()
            .zip(["email", "name"])
            .filter(|(outcome, _)| outcome.is_ok())
            .map(|(_, property)| property)
            .collect();
        assert_eq!(winners.len(), 1, "round {round}: {outcomes:?}");
        let def = index_named(db.engine(), &name).expect("the winner's index");
        assert_eq!(def.properties, [winners[0]], "round {round}");
        assert_eq!(def.state, IndexState::Ready, "round {round}");
        assert!(
            status_of(&db, &name)
                .and_then(|s| s.record)
                .is_some_and(|r| r.state == BuildState::Published),
            "round {round}"
        );
    }
}

/// Run `body` while the build of the unique index on `:User(email)` waits
/// for an older transaction: the index is registered with the writers, and
/// none of the stored users has an entry yet. The build then finishes.
fn while_unique_build_waits(db: &Database, body: impl FnOnce()) -> Result<(), String> {
    let older = db.begin_transaction().map_err(|e| e.to_string())?;
    std::thread::scope(|s| {
        let created =
            s.spawn(|| create_index(db, "CREATE UNIQUE INDEX user_email ON :User(email)"));
        await_held(db, "user_email");
        body();
        db.rollback_transaction(older)
            .expect("end the older transaction");
        created.join().expect("join")
    })
}

fn write(db: &Database, statement: &str) -> Result<(), String> {
    db.execute_cypher_shared(statement, None, None, None, None)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// While a unique index is being built, a value a stored node holds is
/// refused as a duplicate naming its holder, though the build has not given
/// that node an entry, whether the write creates a node or moves one onto
/// the value; a free value is taken, and the index the build publishes holds
/// each value once.
#[test]
fn a_unique_value_a_stored_node_holds_is_refused_during_the_build() {
    let (mut db, _dir) = open_db();

    while_unique_build_waits(&db, || {
        let created = write(&db, "CREATE (:User {email: 'a@x'})").expect_err("held");
        assert!(created.contains("unique constraint violated"), "{created}");
        assert!(created.contains("a@x"), "{created}");
        let moved =
            write(&db, "MATCH (u:User {email: 'b@x'}) SET u.email = 'a@x'").expect_err("held");
        assert!(moved.contains("unique constraint violated"), "{moved}");
        write(&db, "CREATE (:User {email: 'c@x'})").expect("a free value");
    })
    .expect("the build publishes");

    assert_eq!(holders(&mut db, "a@x"), 1);
    assert_eq!(holders(&mut db, "b@x"), 1);
    assert_eq!(holders(&mut db, "c@x"), 1);
    assert_eq!(
        index_named(db.engine(), "user_email")
            .expect("defined")
            .state,
        IndexState::Ready
    );
}

/// One statement taking many values while the index is being built is
/// decided as a whole: a single held value among them refuses it and
/// nothing of it is written; the free values alone are written.
#[test]
fn a_statement_taking_many_values_during_the_build_is_decided_whole() {
    let (mut db, _dir) = open_db();
    let many: Vec<String> = (0..200).map(|i| format!("'n{i}@x'")).collect();

    while_unique_build_waits(&db, || {
        let refused = write(
            &db,
            &format!(
                "UNWIND [{}, 'b@x'] AS e CREATE (:User {{email: e}})",
                many.join(", ")
            ),
        )
        .expect_err("b@x is held");
        assert!(refused.contains("unique constraint violated"), "{refused}");
        write(
            &db,
            &format!(
                "UNWIND [{}] AS e CREATE (:User {{email: e}})",
                many.join(", ")
            ),
        )
        .expect("free values");
    })
    .expect("the build publishes");

    assert_eq!(holders(&mut db, "b@x"), 1);
    assert_eq!(holders(&mut db, "n0@x"), 1);
    assert_eq!(holders(&mut db, "n199@x"), 1);
}

/// The same refusals reach an interactive transaction at its commit: a
/// value a stored node holds is a duplicate naming the index and the value,
/// and past the read limit the commit is unresolved, not a duplicate.
#[test]
fn an_interactive_commit_is_refused_like_a_statement_during_the_build() {
    let (db, _dir) = open_db();

    while_unique_build_waits(&db, || {
        let txn = db.begin_transaction().expect("begin");
        db.execute_in_transaction(txn, "CREATE (:User {email: 'a@x'})", None)
            .expect("staged");
        let held = db.commit_transaction(txn).expect_err("held").to_string();
        assert!(held.contains("unique constraint violated"), "{held}");
        assert!(held.contains("user_email"), "{held}");
        assert!(held.contains("a@x"), "{held}");

        db.set_index_build_config(IndexBuildConfig {
            unique_admission_read_limit: 1,
            ..db.index_build_config()
        });
        let txn = db.begin_transaction().expect("begin");
        db.execute_in_transaction(txn, "CREATE (:User {email: 'z@x'})", None)
            .expect("staged");
        let unresolved = db
            .commit_transaction(txn)
            .expect_err("unresolved")
            .to_string();
        assert!(unresolved.contains("still being built"), "{unresolved}");
        assert!(
            !unresolved.contains("unique constraint violated"),
            "{unresolved}"
        );
    })
    .expect("the build publishes");
}

/// While a partial unique index is being built, only stored nodes its
/// filter admits hold its values: a value an excluded node has is free, one
/// an admitted node has is refused.
#[test]
fn a_partial_unique_index_holds_only_admitted_nodes_during_the_build() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "CREATE (:User {email: 'on@x', active: true}), (:User {email: 'off@x', active: false})",
    )
    .expect("seed");
    let older = db.begin_transaction().expect("begin");

    std::thread::scope(|s| {
        let created = s.spawn(|| {
            create_index(
                &db,
                "CREATE UNIQUE INDEX active_email ON :User(email) WHERE n.active = true",
            )
        });
        await_held(&db, "active_email");
        let held = write(&db, "CREATE (:User {email: 'on@x', active: true})").expect_err("held");
        assert!(held.contains("unique constraint violated"), "{held}");
        write(&db, "CREATE (:User {email: 'off@x', active: true})")
            .expect("the stored holder is outside the filter");
        write(&db, "CREATE (:User {email: 'on@x', active: false})")
            .expect("the new node is outside the filter");
        db.rollback_transaction(older)
            .expect("end the older transaction");
        created.join().expect("join").expect("the build publishes");
    });

    assert_eq!(holders(&mut db, "on@x"), 2);
    assert_eq!(holders(&mut db, "off@x"), 2);
}

/// A write whose proof would read more stored nodes than the configured
/// limit is refused as unresolved, not as a duplicate, and the same write
/// succeeds once the build is done.
#[test]
fn a_unique_value_past_the_read_limit_is_unresolved_until_the_build_is_done() {
    let (mut db, _dir) = open_db();
    db.set_index_build_config(IndexBuildConfig {
        unique_admission_read_limit: 1,
        ..db.index_build_config()
    });

    while_unique_build_waits(&db, || {
        let refused = write(&db, "CREATE (:User {email: 'z@x'})").expect_err("unresolved");
        assert!(refused.contains("still being built"), "{refused}");
        assert!(!refused.contains("unique constraint violated"), "{refused}");
    })
    .expect("the build publishes");

    write(&db, "CREATE (:User {email: 'z@x'})").expect("the build is done");
    assert_eq!(holders(&mut db, "z@x"), 1);
}

/// A transaction that wrote before a partial unique index existed keeps no
/// entry of it and states no claim on its values, so its commit is refused
/// once the index is published, rather than landing a second holder of a
/// value under the build.
#[test]
fn a_writer_older_than_a_partial_unique_index_is_refused() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:User {email: 'p@x', active: true})")
        .expect("the holder");
    let older = db.begin_transaction().expect("begin");
    db.execute_in_transaction(older, "CREATE (:User {email: 'p@x', active: true})", None)
        .expect("written before the index");

    std::thread::scope(|s| {
        let created = s.spawn(|| {
            create_index(
                &db,
                "CREATE UNIQUE INDEX active_email ON :User(email) WHERE n.active = true",
            )
        });
        await_held(&db, "active_email");
        assert!(
            db.commit_transaction(older).is_err(),
            "a writer older than the index committed"
        );
        created.join().expect("join").expect("the build publishes");
    });

    assert_eq!(holders(&mut db, "p@x"), 1);
}

/// A build its statement never saw finish, as after a crash, is taken up
/// when the database opens again: the index ends ready and serves lookups.
#[test]
fn an_interrupted_build_finishes_after_a_restart() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE (:User {email: 'a@x'})")
            .expect("seed");
        admit_index(
            db.engine(),
            coordinode_modality::IndexDescriptor::btree("user_email", "User", "email"),
        );
    }

    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(
        index_named(db.engine(), "user_email")
            .expect("defined")
            .state,
        IndexState::Ready
    );
    assert_eq!(
        status_of(&db, "user_email")
            .and_then(|s| s.record)
            .map(|r| r.state),
        Some(BuildState::Published)
    );
    assert_eq!(holders(&mut db, "a@x"), 1);
    let rows = db
        .execute_cypher("MATCH (u:User) WHERE u.email = 'a@x' RETURN u.email AS e")
        .expect("match");
    assert_eq!(rows[0].get("e"), Some(&Value::String("a@x".into())));
}

/// A database closed while one of its builds waits for an older transaction
/// lets the storage go when it closes: the directory opens again at once,
/// and the build, never finished, is finished by the new opening.
#[test]
fn closing_a_database_with_a_held_build_releases_its_storage() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE (:User {email: 'a@x'})")
            .expect("seed");
        let _older = db.begin_transaction().expect("begin");
        db.create_constraint(email_constraint(Duration::ZERO, false))
            .expect("admitted");
        await_held(&db, "user_email");
    }

    let started = Instant::now();
    let mut db = Database::open(dir.path()).expect("the storage was released");
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "the close waited out the build: {:?}",
        started.elapsed()
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    while status_of(&db, "user_email")
        .and_then(|s| s.record)
        .map(|r| r.state)
        != Some(BuildState::Published)
    {
        assert!(Instant::now() < deadline, "the build was never finished");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(holders(&mut db, "a@x"), 1);
}

/// A uniqueness constraint over `:User(email)` named `user_email`, waiting
/// `wait` for its build.
fn email_constraint(wait: Duration, if_not_exists: bool) -> ConstraintDeclaration {
    ConstraintDeclaration {
        name: Some("user_email".into()),
        label: "User".into(),
        properties: vec!["email".into()],
        kind: ConstraintKind::Unique,
        if_not_exists,
        wait: Some(wait),
        on_duplicate_rename: None,
        scope: None,
    }
}

/// A call whose wait runs out before the build ends returns the constraint
/// validating, with its build's operation, and the build goes on: it is
/// inspectable while held, enforces the constraint on writes meanwhile, and
/// publishes the constraint active once the older transaction ends. Asking
/// again with IF NOT EXISTS, as after a lost reply, returns the same
/// operation and admits no second build.
#[test]
fn a_constraint_that_outwaits_its_call_validates_on_as_an_operation() {
    let (mut db, _dir) = open_db();
    let older = db.begin_transaction().expect("begin");

    let created = db
        .create_constraint(email_constraint(Duration::ZERO, false))
        .expect("admitted");
    assert_eq!(created.constraint.state, ConstraintState::Validating);
    let operation = created.operation.expect("the build's operation");
    // Long enough for the build to look at the open transactions many times
    // after the call's own transaction ended: that one never held the build,
    // and its end must not let the build past the older one.
    let held = db
        .index_build(operation, Duration::from_millis(300))
        .expect("inspect")
        .expect("the build is listed");
    assert!(
        !held.record.as_ref().expect("recorded").state.is_terminal(),
        "{held:?}"
    );
    assert_eq!(
        held.index.as_ref().and_then(|i| i.name.as_deref()),
        Some("user_email")
    );

    let retried = db
        .create_constraint(email_constraint(Duration::ZERO, true))
        .expect("found");
    assert_eq!(retried.operation, Some(operation), "the same build");
    assert_eq!(retried.constraint.state, ConstraintState::Validating);
    assert_eq!(
        db.index_build_status()
            .expect("inspect")
            .iter()
            .filter(|b| !b.index.as_ref().is_some_and(|i| i.builtin))
            .count(),
        1,
        "no second build"
    );
    write(&db, "CREATE (:User {email: 'a@x'})").expect_err("enforced while validating");

    db.rollback_transaction(older)
        .expect("end the older transaction");
    let done = db
        .index_build(operation, Duration::from_secs(20))
        .expect("inspect")
        .expect("listed");
    assert_eq!(done.record.map(|r| r.state), Some(BuildState::Published));
    let listed = db.constraints().expect("constraints");
    assert_eq!(listed[0].constraint.state, ConstraintState::Active);
    assert_eq!(listed[0].operation, Some(operation));
    assert_eq!(holders(&mut db, "a@x"), 1);
}

/// Cancelling the build of a constraint whose call stopped waiting withdraws
/// the constraint with its index in one catalog change, and a later
/// cancellation of the same operation finds nothing left to stop.
#[test]
fn cancelling_a_validating_constraint_build_withdraws_the_constraint() {
    let (db, _dir) = open_db();
    let older = db.begin_transaction().expect("begin");
    let operation = db
        .create_constraint(email_constraint(Duration::ZERO, false))
        .expect("admitted")
        .operation
        .expect("operation");

    assert!(db.cancel_index_build(operation).expect("cancel"));
    db.rollback_transaction(older)
        .expect("end the older transaction");
    assert!(db.constraints().expect("constraints").is_empty());
    assert!(index_named(db.engine(), "user_email").is_none());
    assert_eq!(
        db.index_build(operation, Duration::ZERO)
            .expect("inspect")
            .and_then(|s| s.record)
            .map(|r| r.state),
        Some(BuildState::Cancelled)
    );
    assert!(
        !db.cancel_index_build(operation).expect("cancel again"),
        "an outcome stays"
    );
    write(&db, "CREATE (:User {email: 'a@x'})").expect("no constraint holds the value");
}

/// The same operations through CALL: db.indexBuild waits for the outcome
/// the statement did not, db.indexBuilds lists the build, an unknown
/// operation is refused, and db.cancelIndexBuild reports a build that
/// already published as not cancelled.
#[test]
fn index_build_procedures_inspect_await_and_cancel() {
    let (mut db, _dir) = open_db();
    db.set_index_build_config(IndexBuildConfig {
        statement_wait: Duration::ZERO,
        ..db.index_build_config()
    });
    let older = db.begin_transaction().expect("begin");
    let rows = db
        .execute_cypher("CREATE INDEX user_email ON :User(email)")
        .expect("admitted");
    assert_eq!(
        rows[0].get("state"),
        Some(&Value::String("BUILDING".into()))
    );
    let Some(Value::Int(operation)) = rows[0].get("operation").cloned() else {
        panic!("no operation: {rows:?}");
    };
    db.rollback_transaction(older)
        .expect("end the older transaction");

    let awaited = db
        .execute_cypher(&format!(
            "CALL db.indexBuild({operation}, 20000) YIELD state, index RETURN state, index"
        ))
        .expect("inspect");
    assert_eq!(
        awaited[0].get("state"),
        Some(&Value::String("PUBLISHED".into()))
    );
    assert_eq!(
        awaited[0].get("index"),
        Some(&Value::String("user_email".into()))
    );
    let listed = db
        .execute_cypher("CALL db.indexBuilds() YIELD operation RETURN operation")
        .expect("list");
    assert!(
        listed
            .iter()
            .any(|r| r.get("operation") == Some(&Value::Int(operation)))
    );
    let cancelled = db
        .execute_cypher(&format!(
            "CALL db.cancelIndexBuild({operation}) YIELD cancelled, state RETURN cancelled, state"
        ))
        .expect("cancel");
    assert_eq!(cancelled[0].get("cancelled"), Some(&Value::Bool(false)));
    assert_eq!(
        cancelled[0].get("state"),
        Some(&Value::String("PUBLISHED".into()))
    );
    assert!(
        db.execute_cypher("CALL db.indexBuild(999999) YIELD state RETURN state")
            .is_err(),
        "an unknown operation is refused"
    );
    assert_eq!(
        index_named(db.engine(), "user_email")
            .expect("defined")
            .state,
        IndexState::Ready
    );
}

/// CREATE TEXT INDEX waits for its build with no bound of its own; cancelled
/// or out of time it ends with that, and the index it published is built
/// without it. Bug prevented: the statement could not be stopped while its
/// build waited for a seat.
#[test]
fn a_stopped_statement_leaves_its_text_index_to_be_built() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use coordinode_embed::DatabaseError;
    use coordinode_embed::db::StatementOptions;

    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "CREATE (:User {email: 'c@x', bio: 'a needle', notes: 'a thread'}), \
         (:User {email: 'd@x', bio: 'a pin', notes: 'a rope'})",
    )
    .expect("users with texts");
    // The only seat is held by a build waiting for an older transaction.
    db.set_index_build_config(IndexBuildConfig {
        max_running: 1,
        older_transactions_wait: Duration::from_secs(60),
        statement_wait: Duration::from_millis(10),
        ..db.index_build_config()
    });
    let older = db.begin_transaction().expect("begin");
    create_index(&db, "CREATE INDEX user_email ON :User(email)").expect("left building");
    await_held(&db, "user_email");
    let phase = |name: &str| status_of(&db, name).and_then(|status| status.phase);

    let cancel = CancelFlag::new();
    let cancelled = std::thread::scope(|s| {
        let created = s.spawn(|| {
            let options = StatementOptions {
                cancel: Some(cancel.clone()),
                ..StatementOptions::default()
            };
            let create = "CREATE TEXT INDEX user_bio ON :User(bio)";
            db.execute_cypher_shared_with(create, None, None, &options)
        });
        // Cancelled once it sleeps until its build ends and the build has
        // come to wait for a seat, and not before.
        let deadline = Instant::now() + Duration::from_secs(20);
        while db.statements_waiting_for_builds() == 0
            || phase("user_bio") != Some(BuildPhase::AwaitingSeat)
        {
            assert!(Instant::now() < deadline, "the statement never waited");
            std::thread::yield_now();
        }
        assert!(!created.is_finished());
        cancel.cancel();
        created.join().expect("the statement")
    });
    assert!(
        matches!(cancelled, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
        "{cancelled:?}"
    );
    let options = StatementOptions {
        deadline: Some(Instant::now() + Duration::from_secs(1)),
        ..StatementOptions::default()
    };
    // The language is named: that of two words is a guess otherwise.
    let create = "CREATE TEXT INDEX user_notes ON :User { notes: { analyzer: \"english\" } } \
                  DEFAULT LANGUAGE \"english\"";
    let late = db.execute_cypher_shared_with(create, None, None, &options);
    assert!(
        matches!(late, Err(DatabaseError::Budget(BudgetStop::Deadline))),
        "{late:?}"
    );
    for name in ["user_bio", "user_notes"] {
        let left = phase(name);
        assert_eq!(left, Some(BuildPhase::AwaitingSeat), "{name} goes on");
    }

    db.rollback_transaction(older)
        .expect("end the older transaction");
    let deadline = Instant::now() + Duration::from_secs(20);
    for name in ["user_email", "user_bio", "user_notes"] {
        while status_of(&db, name).is_some_and(|status| status.phase.is_some()) {
            assert!(Instant::now() < deadline, "{name} was never built");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    for (property, word) in [("bio", "needle"), ("notes", "thread")] {
        let query = format!(
            "MATCH (u:User) WHERE text_match(u.{property}, '{word}') RETURN u.email AS email"
        );
        let found = db.execute_cypher(&query).expect(&query);
        let emails: Vec<_> = found.iter().map(|row| row.get("email")).collect();
        assert_eq!(emails, [Some(&Value::String("c@x".into()))], "{query}");
    }
    assert_eq!(holders(&mut db, "c@x"), 1);
}
