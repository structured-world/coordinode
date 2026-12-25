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

/// With `creating` waiting for a build that waits for `older`, drop another
/// constraint, which needs the database to itself, then commit `older`: the
/// commit goes through and lets the build, and so the call, finish. Returns
/// the call's answer.
async fn commit_beside_a_drop<T: Send + 'static>(
    svc: &Arc<SchemaServiceImpl>,
    session: Arc<DatabaseCursorEngine>,
    older: TransactionId,
    creating: tokio::task::JoinHandle<T>,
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
        }
    });
    // Queued behind the call, before anything of it is admitted, inside, or
    // already made: a writer keeps new readers out from the moment it queues,
    // and nobody else here asks for the database to itself.
    let asked = async {
        while !dropping.is_finished() && svc.database().try_read().is_some() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::time::timeout(COMMIT_WAIT, asked)
        .await
        .expect("the drop asks for the database");

    let committing = tokio::task::spawn_blocking(move || commit(&session, older));
    match tokio::time::timeout(COMMIT_WAIT, committing).await {
        Ok(committed) => committed.expect("the commit ends").expect("committed"),
        // Nothing here waits for a lock, as the commit does.
        Err(_) => {
            let database = svc.database();
            let drop_stands = if dropping.is_finished() {
                "done"
            } else if database.is_locked_exclusive() {
                "inside, with the database to itself"
            } else if database.is_locked() && database.try_read().is_none() {
                "queued behind a reader"
            } else {
                "not asking for the database"
            };
            panic!(
                "the commit the build waits for does not get in: the drop is {drop_stands}, \
                 the call answered: {}",
                creating.is_finished(),
            )
        }
    }

    let answered = tokio::time::timeout(PATIENCE, creating)
        .await
        .expect("the build goes on once the transaction ended")
        .expect("the call ends");
    tokio::time::timeout(PATIENCE, dropping)
        .await
        .expect("the drop goes on")
        .expect("the drop ends")
        .expect("dropped");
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
    let created = commit_beside_a_drop(&svc, session, older, creating)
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
    let refused = commit_beside_a_drop(&svc, session, older, creating)
        .await
        .expect_err("two nodes hold the value");
    assert_eq!(refused.code(), tonic::Code::AlreadyExists, "{refused:?}");
    assert_eq!(svc.database().read().constraints().expect("list"), []);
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

/// The same of index `user_email` that `statement` builds after `before`
/// ran, which answers it ready with the node stored before it, and lookups
/// use it.
async fn a_statement_building_an_index_lets_older_commit(before: &[&str], statement: &'static str) {
    let (svc, session, older, _dir) = with_an_open_transaction(before).await;
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    let creating = tokio::spawn(async move { cypher.execute_cypher(call(statement)).await });
    let created = commit_beside_a_drop(&svc, session, older, creating)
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
