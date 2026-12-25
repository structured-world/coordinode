//! Calls that wait for an index to be built, while the build itself waits for
//! a transaction opened before the index: that transaction ends as any other
//! does, and the build then goes on, whoever else needs the database.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use coordinode_core::budget::CancelFlag;
use coordinode_core::txn::command::TransactionId;
use coordinode_query::index::{BuildPhase, IndexBuildConfig};
use coordinode_session::{CommitWait, ConnectionSettings, CursorEngine, InTransaction};

use super::SchemaServiceImpl;
use super::alter_wait_tests::{begin, call, session};
use super::fold_wait_tests::{PATIENCE, service};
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

/// Whether a build of `svc` waits for the transactions opened before it.
fn a_build_awaits_older(svc: &SchemaServiceImpl) -> bool {
    svc.database()
        .read()
        .index_build_status()
        .expect("inspect")
        .iter()
        .any(|build| build.phase == Some(BuildPhase::AwaitingOlderTransactions))
}

/// A database with a constraint on `Org`, and a session's transaction that
/// wrote a node of a label of its own and is still open.
async fn with_an_open_transaction() -> (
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
    let waits = async {
        while !a_build_awaits_older(svc) {
            assert!(!creating.is_finished(), "it answered before its build");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::time::timeout(PATIENCE, waits)
        .await
        .expect("the build waits for the open transaction");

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

    let committing = tokio::task::spawn_blocking(move || {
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
    });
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
    let (svc, session, older, _dir) = with_an_open_transaction().await;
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

/// The same of an index created by a statement, which answers it ready with
/// the node stored before it, and lookups use it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_being_built_lets_the_transaction_it_awaits_commit() {
    let (svc, session, older, _dir) = with_an_open_transaction().await;
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    cypher
        .execute_cypher(call("CREATE (:User {email: 'a@x'})"))
        .await
        .expect("a node to index");
    let creating = tokio::spawn(async move {
        cypher
            .execute_cypher(call("CREATE INDEX user_email ON :User(email)"))
            .await
    });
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
