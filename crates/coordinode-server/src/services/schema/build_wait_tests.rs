//! Calls that wait for an index to be built, while the build itself waits for
//! a transaction opened before the index: that transaction ends as any other
//! does, and the build then goes on, whoever else needs the database. A call
//! given up ends its wait, never the build.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use coordinode_core::budget::CancelFlag;
use coordinode_core::schema::definition::ConstraintState;
use coordinode_core::txn::command::TransactionId;
use coordinode_query::index::{BuildPhase, IndexBuildConfig};
use coordinode_session::{CommitWait, ConnectionSettings, CursorEngine, InTransaction};

use super::SchemaServiceImpl;
use super::alter_wait_tests::{begin, call, session};
use super::fold_wait_tests::{PATIENCE, ServedApart, hold_next_proof, service};
use super::tests::unique;
use crate::proto::common::property_value;
use crate::proto::query::ExecuteCypherResponse;
use crate::proto::query::cypher_service_server::CypherService;
use crate::proto::v2::graph as schema;
use crate::proto::v2::graph::schema_service_server::SchemaService;
use crate::services::cypher::CypherServiceImpl;
use crate::services::namespace::NamedRequest as Request;
use crate::services::session::DatabaseCursorEngine;

/// How long a call waits for its build before it answers without it.
const BUILD_WAIT: Duration = Duration::from_secs(10);

/// How long the commit the build waits for may take: far more than it needs,
/// and well inside [`BUILD_WAIT`].
const COMMIT_WAIT: Duration = Duration::from_secs(4);

/// The time of a call that ends before [`BUILD_WAIT`] does.
const CALL_TIME: Duration = Duration::from_secs(2);

/// Whether a build of `svc` waits for the transactions opened before it.
fn a_build_awaits_older(svc: &SchemaServiceImpl) -> bool {
    svc.database()
        .read()
        .index_build_status()
        .expect("inspect")
        .iter()
        .any(|build| build.phase == Some(BuildPhase::AwaitingOlderTransactions))
}

/// Wait until a build of `svc` waits for the transactions opened before it.
async fn until_a_build_awaits_older(svc: &SchemaServiceImpl) {
    let waits = async {
        while !a_build_awaits_older(svc) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::time::timeout(PATIENCE, waits)
        .await
        .expect("the build waits for the open transaction");
}

/// Commit `older`, which `session` holds.
fn commit(session: &DatabaseCursorEngine, older: TransactionId) -> Result<(), String> {
    session
        .commit_transaction(
            older,
            None,
            &[],
            CommitWait {
                overlap: None,
                until: None,
                cancel: &CancelFlag::new(),
            },
        )
        .map(drop)
        .map_err(|refused| refused.0.message)
}

/// A database with a constraint on `Org` where `before` ran, and a session's
/// transaction that wrote a node of a label of its own and is still open.
async fn with_an_open_transaction(
    before: &[&str],
) -> (
    Arc<SchemaServiceImpl>,
    Arc<DatabaseCursorEngine>,
    TransactionId,
    tempfile::TempDir,
) {
    let (svc, dir) = service();
    svc.create_constraint(Request::new(unique("org_name", "Org", "name")))
        .await
        .expect("the constraint to drop");
    let database = svc.database();
    {
        let database = database.read();
        database.set_index_build_config(IndexBuildConfig {
            statement_wait: BUILD_WAIT,
            ..database.index_build_config()
        });
    }
    let cypher = CypherServiceImpl::new(Arc::clone(database));
    for statement in before {
        cypher
            .execute_cypher(call(statement))
            .await
            .expect(statement);
    }
    let session = Arc::new(session(database));
    let older = begin(&session);
    session
        .open_cursor(
            "CREATE (:Note {text: 'kept'})",
            HashMap::new(),
            Some(&InTransaction {
                id: older,
                start: None,
                for_update: false,
            }),
            &ConnectionSettings::default(),
            None,
            None,
            &CancelFlag::new(),
            None,
        )
        .map(drop)
        .map_err(|refused| refused.0.message)
        .expect("a write of the transaction");
    (svc, session, older, dir)
}

/// With `calling` waiting for a build that waits for `older`, drop another
/// constraint, then commit `older`: the commit goes through and lets the
/// build, and so the call, finish. Returns the call's answer.
async fn commit_beside_a_drop<T: Send + 'static>(
    svc: &Arc<SchemaServiceImpl>,
    session: Arc<DatabaseCursorEngine>,
    older: TransactionId,
    calling: tokio::task::JoinHandle<T>,
) -> T {
    until_a_build_awaits_older(svc).await;
    let dropping = tokio::spawn({
        let svc = Arc::clone(svc);
        async move {
            svc.drop_constraint(Request::new(schema::DropConstraintRequest {
                name: "org_name".to_string(),
                ..Default::default()
            }))
            .await
            .map(drop)
            .expect("dropped");
        }
    });
    commit_beside(svc, session, older, calling, dropping).await
}

/// The same beside a host of the database that takes it to itself.
async fn commit_beside_an_exclusive_host<T: Send + 'static>(
    svc: &Arc<SchemaServiceImpl>,
    session: Arc<DatabaseCursorEngine>,
    older: TransactionId,
    calling: tokio::task::JoinHandle<T>,
) -> T {
    until_a_build_awaits_older(svc).await;
    let database = Arc::clone(svc.database());
    let host = tokio::task::spawn_blocking(move || drop(database.write()));
    commit_beside(svc, session, older, calling, host).await
}

/// Commit `older` once `other`, a call of somebody else, has ended or
/// waits for the database; the answer of `calling`.
async fn commit_beside<T: Send + 'static>(
    svc: &Arc<SchemaServiceImpl>,
    session: Arc<DatabaseCursorEngine>,
    older: TransactionId,
    calling: tokio::task::JoinHandle<T>,
    other: tokio::task::JoinHandle<()>,
) -> T {
    // Done, inside, or queued: a writer keeps new readers out from the moment
    // it queues, and nobody else here asks for the database to itself.
    let asked = async {
        while !other.is_finished() && svc.database().try_read().is_some() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::time::timeout(COMMIT_WAIT, asked)
        .await
        .expect("the other call asks for the database");

    let committing = tokio::task::spawn_blocking(move || commit(&session, older));
    match tokio::time::timeout(COMMIT_WAIT, committing).await {
        Ok(committed) => committed.expect("the commit ends").expect("committed"),
        // Nothing here waits for a lock, as the commit does.
        Err(_) => {
            let database = svc.database();
            let other_stands = if other.is_finished() {
                "done"
            } else if database.is_locked_exclusive() {
                "inside, with the database to itself"
            } else if database.is_locked() && database.try_read().is_none() {
                "queued behind a reader"
            } else {
                "not asking for the database"
            };
            panic!(
                "the commit the build waits for does not get in: the other call is \
                 {other_stands}, the waiting one answered: {}",
                calling.is_finished(),
            )
        }
    }

    let answered = tokio::time::timeout(PATIENCE, calling)
        .await
        .expect("the build goes on once the transaction ended")
        .expect("the call ends");
    tokio::time::timeout(PATIENCE, other)
        .await
        .expect("the other call goes on")
        .expect("the other call ends");
    answered
}

/// A unique constraint waiting for its index lets the transaction the build
/// waits for commit, though another call wants the database to itself, and
/// is answered active.
/// Bug prevented: the call kept the database shared while it waited, the
/// other call queued for it, and behind that one so did the commit the build
/// was waiting for; all of them stood until the wait ran out.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_constraint_being_built_lets_the_transaction_it_awaits_commit() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[]).await;
    let creating = tokio::spawn({
        let svc = Arc::clone(&svc);
        async move {
            svc.create_constraint(Request::new(unique("user_email", "User", "email")))
                .await
        }
    });
    let created = commit_beside_an_exclusive_host(&svc, session, older, creating)
        .await
        .expect("created")
        .into_inner();
    assert_eq!(
        created.state,
        schema::ConstraintState::Active as i32,
        "answered with its index still being built: {created:?}"
    );
}

/// One stored data breaks is refused once its build has read that data, and
/// nothing of it is left.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_constraint_refused_by_its_build_is_withdrawn() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[
        "CREATE (:User {email: 'a@x'})",
        "CREATE (:User {email: 'a@x'})",
    ])
    .await;
    let creating = tokio::spawn({
        let svc = Arc::clone(&svc);
        async move {
            svc.create_constraint(Request::new(unique("user_email", "User", "email")))
                .await
        }
    });
    let refused = commit_beside_an_exclusive_host(&svc, session, older, creating)
        .await
        .expect_err("two nodes hold the value");
    assert_eq!(refused.code(), tonic::Code::AlreadyExists, "{refused:?}");
    // The host's own constraint stands, as it did before the call.
    let left = svc.database().read().constraints().expect("list");
    let left: Vec<_> = left.iter().map(|c| c.constraint.name.as_str()).collect();
    assert_eq!(left, ["org_name"]);
}

/// A client leaving while its constraint is being built ends the call at
/// once, and the build goes on to make the constraint active.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_leaving_a_build_leaves_it_running() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[]).await;
    let creating = ServedApart::new({
        let svc = Arc::clone(&svc);
        async move {
            let request = schema::CreateConstraintRequest {
                wait: Some(prost_types::Duration::try_from(PATIENCE * 10).expect("a wait")),
                ..unique("user_email", "User", "email")
            };
            let answered = svc.create_constraint(Request::new(request)).await;
            panic!("answered with its build waiting: {answered:?}");
        }
    });
    until_a_build_awaits_older(&svc).await;
    creating.client_leaves().await;

    let state = || {
        let constraints = svc.database().read().constraints().expect("list");
        constraints
            .iter()
            .find(|c| c.constraint.name == "user_email")
            .map(|c| (c.constraint.state, c.operation))
    };
    let (standing, operation) = state().expect("published");
    assert_eq!(standing, ConstraintState::Validating);
    commit(&session, older).expect("committed");
    svc.database()
        .read()
        .index_build(operation.expect("its build"), PATIENCE)
        .expect("inspect")
        .expect("the build is known");
    assert_eq!(state(), Some((ConstraintState::Active, operation)));
}

/// The state and the operation of constraint `user_email`.
fn user_email(svc: &SchemaServiceImpl) -> (ConstraintState, u64) {
    let constraints = svc.database().read().constraints().expect("list");
    let stands = constraints
        .iter()
        .find(|c| c.constraint.name == "user_email")
        .expect("it stands");
    (
        stands.constraint.state,
        stands.operation.expect("its build").as_raw(),
    )
}

/// Commit `older` and wait for the build of `operation`, published as if
/// nobody had ever waited for it.
async fn the_build_goes_on(
    svc: &SchemaServiceImpl,
    session: &DatabaseCursorEngine,
    older: TransactionId,
    operation: u64,
) {
    commit(session, older).expect("committed");
    let built = svc
        .get_index_build(Request::new(schema::GetIndexBuildRequest {
            operation: Some(operation),
            wait: Some(prost_types::Duration::try_from(PATIENCE).expect("a wait")),
        }))
        .await
        .expect("inspect")
        .into_inner();
    assert_eq!(
        built.state,
        schema::IndexBuildState::Published as i32,
        "{built:?}"
    );
}

/// A constraint whose wait for its build ends while the call has time left
/// is answered as it stands, validating, with the build going on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_constraint_outwaiting_its_build_is_answered_validating() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[]).await;
    let mut request = Request::new(schema::CreateConstraintRequest {
        wait: Some(prost_types::Duration::try_from(Duration::from_millis(200)).expect("a wait")),
        ..unique("user_email", "User", "email")
    });
    request.set_timeout(PATIENCE);
    let created = svc
        .create_constraint(request)
        .await
        .expect("answered within its time")
        .into_inner();
    assert_eq!(
        created.state,
        schema::ConstraintState::Validating as i32,
        "{created:?}"
    );
    let operation = created.build.expect("its build").operation;
    the_build_goes_on(&svc, &session, older, operation).await;
    assert_eq!(user_email(&svc), (ConstraintState::Active, operation));
}

/// A constraint whose call runs out of time before the wait for its build
/// ends is refused as late; it stands, and its build makes it active.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_constraint_whose_call_ends_before_its_build_is_late() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[]).await;
    let mut request = Request::new(unique("user_email", "User", "email"));
    request.set_timeout(CALL_TIME);
    let creating = tokio::spawn({
        let svc = Arc::clone(&svc);
        async move { svc.create_constraint(request).await }
    });
    until_a_build_awaits_older(&svc).await;
    let late = tokio::time::timeout(COMMIT_WAIT, creating)
        .await
        .expect("it ends with its own time")
        .expect("the call ends")
        .expect_err("out of time");
    assert_eq!(late.code(), tonic::Code::DeadlineExceeded, "{late:?}");
    let (state, operation) = user_email(&svc);
    assert_eq!(state, ConstraintState::Validating);
    the_build_goes_on(&svc, &session, older, operation).await;
    assert_eq!(user_email(&svc), (ConstraintState::Active, operation));
}

/// The same of a statement creating an index.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_whose_statement_ends_before_its_build_is_late() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[]).await;
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    let mut request = call("CREATE INDEX user_email ON :User(email)");
    request.set_timeout(CALL_TIME);
    let creating = tokio::spawn(async move { cypher.execute_cypher(request).await });
    until_a_build_awaits_older(&svc).await;
    let late = tokio::time::timeout(COMMIT_WAIT, creating)
        .await
        .expect("it ends with its own time")
        .expect("the statement ends")
        .expect_err("out of time");
    assert_eq!(late.code(), tonic::Code::DeadlineExceeded, "{late:?}");
    let building = svc
        .database()
        .read()
        .index_build_status()
        .expect("inspect")
        .into_iter()
        .find(|build| build.phase == Some(BuildPhase::AwaitingOlderTransactions))
        .expect("the build goes on");
    the_build_goes_on(&svc, &session, older, building.generation.as_raw()).await;
}

/// The same of a called rebuild whose wait is longer than its statement has.
/// Bug prevented: the call waited out its own waitMs, past the end of the
/// statement.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rebuild_called_for_ends_with_its_statement() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[
        "CREATE (:User {email: 'a@x'})",
        "CREATE INDEX user_email ON :User(email)",
    ])
    .await;
    let statement = format!("CALL db.reindex('user_email', {})", BUILD_WAIT.as_millis());
    a_late_call_leaves_its_build_running(&svc, &session, older, statement).await;
}

/// The same of a call waiting for a build another statement left running.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_build_called_for_ends_with_its_statement() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[
        "CREATE (:User {email: 'a@x'})",
        "CREATE INDEX user_email ON :User(email)",
    ])
    .await;
    CypherServiceImpl::new(Arc::clone(svc.database()))
        .execute_cypher(call("CALL db.reindex('user_email', 0)"))
        .await
        .expect("started");
    until_a_build_awaits_older(&svc).await;
    let statement = format!(
        "CALL db.indexBuild({}, {})",
        operation_awaiting_older(&svc),
        BUILD_WAIT.as_millis()
    );
    a_late_call_leaves_its_build_running(&svc, &session, older, statement).await;
}

/// `statement` waits for a build that waits for `older` and is refused as
/// late when its own time ends; the build then finishes once `older` has.
async fn a_late_call_leaves_its_build_running(
    svc: &Arc<SchemaServiceImpl>,
    session: &DatabaseCursorEngine,
    older: TransactionId,
    statement: String,
) {
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    let mut request = call(&statement);
    request.set_timeout(CALL_TIME);
    let calling = tokio::spawn(async move { cypher.execute_cypher(request).await });
    let late = tokio::time::timeout(COMMIT_WAIT, calling)
        .await
        .expect("it ends with its own time")
        .expect("the statement ends")
        .expect_err("out of time");
    assert_eq!(late.code(), tonic::Code::DeadlineExceeded, "{late:?}");
    let operation = u64::try_from(operation_awaiting_older(svc)).expect("an operation");
    the_build_goes_on(svc, session, older, operation).await;
}

/// A call cancelled while it waits for its rebuild ends at once, long before
/// its waitMs, and the same rebuild goes on.
/// Bug prevented: the call sat out its waitMs, deaf to the cancellation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rebuild_called_for_ends_with_its_cancellation() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[
        "CREATE (:User {email: 'a@x'})",
        "CREATE INDEX user_email ON :User(email)",
    ])
    .await;
    let (parked, waits) = std::sync::mpsc::channel();
    *coordinode_query::index::lifecycle::ON_OPERATION_WAIT.lock() =
        Some(Box::new(move || parked.send(()).unwrap_or_default()));
    let cancel = CancelFlag::new();
    let calling = tokio::task::spawn_blocking({
        let session = Arc::clone(&session);
        let cancel = cancel.clone();
        move || {
            let statement = format!("CALL db.reindex('user_email', {})", BUILD_WAIT.as_millis());
            session
                .open_cursor(
                    &statement,
                    HashMap::new(),
                    None,
                    &ConnectionSettings::default(),
                    None,
                    None,
                    &cancel,
                    None,
                )
                .map(drop)
                .map_err(|refused| refused.0.code)
        }
    });
    waits
        .recv_timeout(PATIENCE)
        .expect("the call waits for the rebuild");
    until_a_build_awaits_older(&svc).await;
    let operation = operation_awaiting_older(&svc);
    cancel.cancel();
    let ended = tokio::time::timeout(COMMIT_WAIT, calling)
        .await
        .expect("it ends with its cancellation")
        .expect("the statement ends");
    assert_eq!(ended, Err(coordinode_session::ErrorCode::Cancelled));
    assert_eq!(operation_awaiting_older(&svc), operation);
    let operation = u64::try_from(operation).expect("an operation");
    the_build_goes_on(&svc, &session, older, operation).await;
}

/// A presence constraint, which no index is built for, waits for the proof of
/// the stored nodes the same way: a caller needing the database to itself
/// gets it meanwhile.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_constraint_being_proved_leaves_the_database_to_others() {
    let (svc, _dir) = service();
    let (reached, resume) = hold_next_proof();
    let creating = tokio::spawn({
        let svc = Arc::clone(&svc);
        async move {
            let request = schema::CreateConstraintRequest {
                kind: schema::ConstraintKind::NotNull as i32,
                ..unique("user_email", "User", "email")
            };
            svc.create_constraint(Request::new(request)).await
        }
    });
    reached
        .recv_timeout(PATIENCE)
        .expect("the proof is reached");
    assert!(
        svc.database().try_write_for(COMMIT_WAIT).is_some(),
        "the call keeps the database while it waits for its proof"
    );
    assert!(!creating.is_finished(), "answered with the proof held");
    resume.send(()).expect("the proof is held");
    let created = tokio::time::timeout(PATIENCE, creating)
        .await
        .expect("the proof goes on")
        .expect("the call ends")
        .expect("created")
        .into_inner();
    assert_eq!(
        created.state,
        schema::ConstraintState::Active as i32,
        "{created:?}"
    );
}

/// The value of column `name` in the only row of `answer`.
fn column(answer: &ExecuteCypherResponse, name: &str) -> Option<property_value::Value> {
    let at = answer
        .columns
        .iter()
        .position(|c| c == name)
        .expect("the column");
    assert_eq!(answer.rows.len(), 1, "{answer:?}");
    answer.rows[0].values[at].value.clone()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_being_built_lets_the_transaction_it_awaits_commit() {
    a_statement_building_an_index_lets_older_commit(
        &["CREATE (:User {email: 'a@x'})"],
        "CREATE INDEX user_email ON :User(email)",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_unique_index_being_built_lets_the_transaction_it_awaits_commit() {
    a_statement_building_an_index_lets_older_commit(
        &["CREATE (:User {email: 'a@x'})"],
        "CREATE UNIQUE INDEX user_email ON :User(email)",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_being_rebuilt_lets_the_transaction_it_awaits_commit() {
    a_statement_building_an_index_lets_older_commit(
        &[
            "CREATE (:User {email: 'a@x'})",
            "CREATE INDEX user_email ON :User(email)",
        ],
        "REINDEX user_email",
    )
    .await;
}

/// `CALL db.reindex` with a wait lets the transaction its rebuild waits for
/// commit, though a constraint is dropped meanwhile, and answers it
/// published.
/// Bug prevented: the drop took the database to itself, queued behind the
/// call, and kept the commit out until the call's wait ran out.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rebuild_called_for_lets_the_transaction_it_awaits_commit() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[
        "CREATE (:User {email: 'a@x'})",
        "CREATE INDEX user_email ON :User(email)",
    ])
    .await;
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    let calling = tokio::spawn(async move {
        let statement = format!("CALL db.reindex('user_email', {})", BUILD_WAIT.as_millis());
        cypher.execute_cypher(call(&statement)).await
    });
    let rebuilt = commit_beside_a_drop(&svc, session, older, calling)
        .await
        .expect("rebuilt")
        .into_inner();
    assert_eq!(
        column(&rebuilt, "state"),
        Some(property_value::Value::StringValue("PUBLISHED".to_string())),
        "{rebuilt:?}"
    );
}

/// `CALL db.indexBuild` with a wait, for a build another call left running,
/// lets the transaction that build waits for commit the same way.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_build_called_for_lets_the_transaction_it_awaits_commit() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[]).await;
    let created = svc
        .create_constraint(Request::new(schema::CreateConstraintRequest {
            wait: Some(prost_types::Duration::default()),
            ..unique("user_email", "User", "email")
        }))
        .await
        .expect("admitted")
        .into_inner();
    let operation = created.build.expect("its build").operation;
    until_a_build_awaits_older(&svc).await;

    let (parked, waits) = std::sync::mpsc::channel();
    *coordinode_query::index::lifecycle::ON_OPERATION_WAIT.lock() =
        Some(Box::new(move || parked.send(()).unwrap_or_default()));
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    let calling = tokio::spawn(async move {
        let statement = format!(
            "CALL db.indexBuild({operation}, {})",
            BUILD_WAIT.as_millis()
        );
        cypher.execute_cypher(call(&statement)).await
    });
    waits
        .recv_timeout(PATIENCE)
        .expect("the call waits for the build");
    let inspected = commit_beside_a_drop(&svc, session, older, calling)
        .await
        .expect("inspected")
        .into_inner();
    assert_eq!(
        column(&inspected, "state"),
        Some(property_value::Value::StringValue("PUBLISHED".to_string())),
        "{inspected:?}"
    );
}

/// The operation of the build of `svc` that waits for older transactions.
fn operation_awaiting_older(svc: &SchemaServiceImpl) -> i64 {
    let builds = svc.database().read().index_build_status().expect("inspect");
    let waiting = builds
        .iter()
        .find(|build| build.phase == Some(BuildPhase::AwaitingOlderTransactions))
        .expect("a build waits");
    i64::try_from(waiting.generation.as_raw()).expect("an operation")
}

/// A call made for each row of the clause before it goes on, once its wait
/// has ended, from the row it waited for: that row is answered with the
/// rebuild started for it, and the next one gets its own.
/// Bug prevented: the plan run again from its beginning, which starts
/// another rebuild for a row already answered.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_for_each_row_goes_on_from_the_row_it_waited_for() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[
        "CREATE (:User {email: 'a@x'})",
        "CREATE (:User {email: 'b@x'})",
        "CREATE INDEX user_email ON :User(email)",
    ])
    .await;
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    let calling = tokio::spawn(async move {
        let statement = format!(
            "MATCH (u:User) CALL db.reindex('user_email', {}) YIELD operation, state \
             RETURN u.email AS email, operation, state",
            BUILD_WAIT.as_millis()
        );
        cypher.execute_cypher(call(&statement)).await
    });
    until_a_build_awaits_older(&svc).await;
    let first = operation_awaiting_older(&svc);
    let answer = commit_beside_a_drop(&svc, session, older, calling)
        .await
        .expect("rebuilt twice")
        .into_inner();

    assert_eq!(answer.columns, ["email", "operation", "state"]);
    let rows: Vec<_> = answer
        .rows
        .iter()
        .map(|row| match &row.values[..] {
            [email, operation, state] => match (&email.value, &operation.value, &state.value) {
                (
                    Some(property_value::Value::StringValue(email)),
                    Some(property_value::Value::IntValue(operation)),
                    Some(property_value::Value::StringValue(state)),
                ) => (email.as_str(), *operation, state.as_str()),
                other => panic!("{other:?}"),
            },
            other => panic!("{other:?}"),
        })
        .collect();
    let [(one, started, published), (other, second, again)] = rows[..] else {
        panic!("one row for each node: {rows:?}");
    };
    let mut emails = [one, other];
    emails.sort_unstable();
    assert_eq!(emails, ["a@x", "b@x"]);
    assert_eq!((published, again), ("PUBLISHED", "PUBLISHED"), "{rows:?}");
    assert_eq!(started, first, "the rebuild it waited for: {rows:?}");
    assert_ne!(second, first, "each row has its own rebuild: {rows:?}");
}

/// A call in a later branch of a UNION does the same: the rows of the branch
/// before it stay, and one rebuild is started.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_in_a_later_branch_lets_the_transaction_it_awaits_commit() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[
        "CREATE (:User {email: 'a@x'})",
        "CREATE INDEX user_email ON :User(email)",
    ])
    .await;
    let builds = || {
        let builds = svc.database().read().index_build_status().expect("inspect");
        let operations = builds.iter().map(|build| build.generation.as_raw());
        operations.collect::<std::collections::BTreeSet<_>>()
    };
    let before = builds();
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    let calling = tokio::spawn(async move {
        let statement = format!(
            "MATCH (u:User) RETURN 0 AS operation, u.email AS state \
             UNION ALL \
             CALL db.reindex('user_email', {}) YIELD operation, state \
             RETURN operation, state",
            BUILD_WAIT.as_millis()
        );
        cypher.execute_cypher(call(&statement)).await
    });
    until_a_build_awaits_older(&svc).await;
    let started = operation_awaiting_older(&svc);
    let answer = commit_beside_a_drop(&svc, session, older, calling)
        .await
        .expect("both branches")
        .into_inner();

    assert_eq!(answer.columns, ["operation", "state"]);
    let rows: Vec<_> = answer
        .rows
        .iter()
        .map(|row| {
            let values = row.values.iter().map(|value| value.value.clone());
            values.collect::<Vec<_>>()
        })
        .collect();
    let row = |operation, state: &str| {
        vec![
            Some(property_value::Value::IntValue(operation)),
            Some(property_value::Value::StringValue(state.to_string())),
        ]
    };
    assert_eq!(rows, [row(0, "a@x"), row(started, "PUBLISHED")]);
    // The dropped constraint takes the record of its own build with it.
    let after = builds();
    let new: Vec<_> = after.difference(&before).copied().collect();
    let started = u64::try_from(started).expect("an operation");
    assert_eq!(new, [started], "the call is made once");
}

/// What a statement wrote before a call that waits is written once, and the
/// rebuild the call started is the one it answers with.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_write_before_a_call_that_waits_is_made_once() {
    let (svc, session, older, _dir) = with_an_open_transaction(&[
        "CREATE (:User {email: 'a@x'})",
        "CREATE INDEX user_email ON :User(email)",
    ])
    .await;
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    let answer = cypher
        .execute_cypher(call(
            "CREATE (m:Mark {at: 1}) WITH m \
             CALL db.reindex('user_email', 200) YIELD operation, state \
             RETURN operation, state",
        ))
        .await
        .expect("answered with the rebuild going on")
        .into_inner();
    assert_eq!(
        column(&answer, "state"),
        Some(property_value::Value::StringValue("RUNNING".to_string())),
        "{answer:?}"
    );
    until_a_build_awaits_older(&svc).await;
    let operation = operation_awaiting_older(&svc);
    assert_eq!(
        column(&answer, "operation"),
        Some(property_value::Value::IntValue(operation)),
        "{answer:?}"
    );
    let marks = cypher
        .execute_cypher(call("MATCH (m:Mark) RETURN count(m) AS marks"))
        .await
        .expect("read")
        .into_inner();
    assert_eq!(
        column(&marks, "marks"),
        Some(property_value::Value::IntValue(1))
    );
    let operation = u64::try_from(operation).expect("an operation");
    the_build_goes_on(&svc, &session, older, operation).await;
}

/// The same of index `user_email` that `statement` builds after `before`
/// ran, which answers it ready with the node stored before it, and lookups
/// use it.
async fn a_statement_building_an_index_lets_older_commit(before: &[&str], statement: &'static str) {
    let (svc, session, older, _dir) = with_an_open_transaction(before).await;
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    let creating = tokio::spawn(async move { cypher.execute_cypher(call(statement)).await });
    let created = commit_beside_an_exclusive_host(&svc, session, older, creating)
        .await
        .expect("created")
        .into_inner();
    // What it was answered with, whatever has happened since.
    assert_eq!(
        column(&created, "state"),
        Some(property_value::Value::StringValue("READY".to_string())),
        "{created:?}"
    );
    assert_eq!(
        column(&created, "nodes_indexed"),
        Some(property_value::Value::IntValue(1)),
        "{created:?}"
    );
    let plan = svc
        .database()
        .read()
        .explain_cypher("MATCH (u:User {email: 'a@x'}) RETURN u.email")
        .expect("plan");
    assert!(plan.contains("IndexScan"), "{plan}");
}
