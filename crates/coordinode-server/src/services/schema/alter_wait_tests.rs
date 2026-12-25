//! `ALTER NODE TYPE ... SET IMPLIES` waiting for the fold of an earlier change
//! held back by a commit in flight, or for its own proof, through each way a
//! client sends it: a unary call, a session statement and a statement of a
//! session's transaction. The database serves everyone else meanwhile. Given
//! up before its commit the change is not made; after it, the change stands.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use coordinode_core::budget::CancelFlag;
use coordinode_core::txn::command::TransactionId;
use coordinode_embed::Database;
use coordinode_session::{ConnectionSettings, CursorEngine, InTransaction};
use parking_lot::RwLock;

use super::fold_wait_tests::{
    FoldHeld, PATIENCE, ServedApart, hold_next_proof, label, service, stored,
};
use crate::proto::query::ExecuteCypherRequest;
use crate::proto::query::cypher_service_server::CypherService;
use crate::proto::v2::graph as schema;
use crate::proto::v2::graph::schema_service_server::SchemaService;
use crate::services::cypher::CypherServiceImpl;
use crate::services::namespace::NamedRequest as Request;
use crate::services::session::DatabaseCursorEngine;
use crate::services::statement::StatementExecutor;

const CHORE_IMPLIES_THING: &str = "ALTER NODE TYPE Chore SET IMPLIES (Thing)";

fn call(query: &str) -> tonic::Request<ExecuteCypherRequest> {
    Request::new(ExecuteCypherRequest {
        query: query.to_string(),
        ..Default::default()
    })
}

/// A session over `database`.
fn session(database: &Arc<RwLock<Database>>) -> DatabaseCursorEngine {
    DatabaseCursorEngine::from_executor(StatementExecutor::new(Arc::clone(database)))
}

/// Run the change as a session does, in `transaction` when there is one;
/// what it was refused with.
fn change_in_session(
    session: &DatabaseCursorEngine,
    transaction: Option<TransactionId>,
    cancel: &CancelFlag,
) -> Result<(), String> {
    let transaction = transaction.map(|id| InTransaction {
        id,
        start: None,
        for_update: false,
    });
    session
        .open_cursor(
            CHORE_IMPLIES_THING,
            HashMap::new(),
            transaction.as_ref(),
            &ConnectionSettings::default(),
            None,
            None,
            cancel,
            None,
        )
        .map(|_| ())
        .map_err(|refused| refused.0.message)
}

/// A transaction begun in `session`.
fn begin(session: &DatabaseCursorEngine) -> TransactionId {
    let id = coordinode_embed::db::draw_transaction_id();
    session
        .begin_transaction(
            id,
            &ConnectionSettings::default(),
            None,
            None,
            &CancelFlag::new(),
        )
        .expect("begin");
    id
}

/// `Chore` implies `Thing` in `database`, and nothing of the change is left
/// to prove.
fn assert_changed(svc: &super::SchemaServiceImpl) {
    let chore = stored(svc, "Chore").expect("Chore");
    assert_eq!(chore.implies(), ["Thing"]);
    assert!(chore.candidate().is_none(), "{chore:?}");
}

/// Nothing of the change is in the catalog.
fn assert_unchanged(svc: &super::SchemaServiceImpl, revision: u64) {
    let chore = stored(svc, "Chore").expect("Chore");
    assert!(chore.implies().is_empty(), "{chore:?}");
    assert!(chore.candidate().is_none(), "{chore:?}");
    assert_eq!(chore.schema_revision, revision);
}

/// A unary change waiting for a fold leaves the database to others and is
/// made, at its one call, once the fold goes through.
/// Bug prevented: it kept the database locked through the wait, so a caller
/// needing it exclusively, and every call behind that one, waited too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_unary_change_waiting_for_a_fold_serves_others() {
    let held = FoldHeld::new().await;
    let cypher = CypherServiceImpl::new(Arc::clone(held.svc.database()));
    let changing =
        tokio::spawn(async move { cypher.execute_cypher(call(CHORE_IMPLIES_THING)).await });
    held.waits.recv_timeout(PATIENCE).expect("it waits");

    held.assert_serves_others().await;
    assert_unchanged(&held.svc, held.chore);

    let (svc, _dir) = held.release();
    changing.await.expect("the call ends").expect("changed");
    assert_changed(&svc);
}

/// The same of a session's autonomous statement.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_session_change_waiting_for_a_fold_serves_others() {
    let held = FoldHeld::new().await;
    let session = session(held.svc.database());
    let changing =
        tokio::task::spawn_blocking(move || change_in_session(&session, None, &CancelFlag::new()));
    held.waits.recv_timeout(PATIENCE).expect("it waits");

    held.assert_serves_others().await;
    assert_unchanged(&held.svc, held.chore);

    let (svc, _dir) = held.release();
    changing
        .await
        .expect("the statement ends")
        .expect("changed");
    assert_changed(&svc);
}

/// The same of a statement of a transaction, which goes on after it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_in_a_transaction_waiting_for_a_fold_serves_others() {
    let held = FoldHeld::new().await;
    let session = Arc::new(session(held.svc.database()));
    let id = begin(&session);
    let changing = tokio::task::spawn_blocking({
        let session = Arc::clone(&session);
        move || change_in_session(&session, Some(id), &CancelFlag::new())
    });
    held.waits.recv_timeout(PATIENCE).expect("it waits");

    held.assert_serves_others().await;
    assert_unchanged(&held.svc, held.chore);

    let (svc, _dir) = held.release();
    changing
        .await
        .expect("the statement ends")
        .expect("changed");
    assert_changed(&svc);
    session
        .rollback_transaction(id)
        .expect("the transaction is still open");
    // The change committed in a transaction of its own while the statement
    // ran: read anew after the rollback, it is there.
    assert_changed(&svc);
}

/// A unary change whose client leaves while it waits for a fold ends with the
/// fold still held back and is not made afterwards; the same change is then
/// made.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_whose_client_left_the_wait_is_not_made() {
    let held = FoldHeld::new().await;
    let cypher = CypherServiceImpl::new(Arc::clone(held.svc.database()));
    let changing = ServedApart::new(async move {
        let answered = cypher.execute_cypher(call(CHORE_IMPLIES_THING)).await;
        panic!("answered with the fold held: {answered:?}");
    });
    held.waits.recv_timeout(PATIENCE).expect("it waits");

    changing.client_leaves().await;
    assert_unchanged(&held.svc, held.chore);

    let chore = held.chore;
    let (svc, _dir) = held.release();
    assert_unchanged(&svc, chore);
    CypherServiceImpl::new(Arc::clone(svc.database()))
        .execute_cypher(call(CHORE_IMPLIES_THING))
        .await
        .expect("changed");
    assert_changed(&svc);
}

/// A change of a transaction cancelled while it waits for a fold ends with the
/// fold still held back, changes nothing and ends its transaction, as any
/// statement that fails does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_cancelled_in_a_transaction_is_not_made() {
    let held = FoldHeld::new().await;
    let session = Arc::new(session(held.svc.database()));
    let id = begin(&session);
    let cancel = CancelFlag::new();
    let changing = tokio::task::spawn_blocking({
        let (session, cancel) = (Arc::clone(&session), cancel.clone());
        move || change_in_session(&session, Some(id), &cancel)
    });
    held.waits.recv_timeout(PATIENCE).expect("it waits");

    cancel.cancel();
    let refused = tokio::time::timeout(PATIENCE, changing)
        .await
        .expect("it went on waiting")
        .expect("the statement ends")
        .expect_err("cancelled");
    assert!(refused.contains("cancel"), "{refused}");
    session
        .rollback_transaction(id)
        .expect_err("the transaction ended with its statement");

    let chore = held.chore;
    let (svc, _dir) = held.release();
    assert_unchanged(&svc, chore);
}

/// A change out of time while it waits for a fold ends then and is not made.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_change_out_of_time_in_the_wait_is_not_made() {
    let held = FoldHeld::new().await;
    let cypher = CypherServiceImpl::new(Arc::clone(held.svc.database()));
    let mut request = call(CHORE_IMPLIES_THING);
    request.set_timeout(Duration::from_secs(2));
    let changing = tokio::spawn(async move { cypher.execute_cypher(request).await });
    held.waits.recv_timeout(PATIENCE).expect("it waits");

    let refused = tokio::time::timeout(PATIENCE, changing)
        .await
        .expect("it went on past its end")
        .expect("the call ends")
        .expect_err("out of time");
    assert_eq!(refused.code(), tonic::Code::DeadlineExceeded, "{refused:?}");

    let chore = held.chore;
    let (svc, _dir) = held.release();
    assert_unchanged(&svc, chore);
}

/// A change waiting for its proof leaves the database to others too. Its
/// client leaving ends the wait alone: the change was committed, and its proof
/// puts it in force.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_leaving_the_proof_leaves_the_change_standing() {
    let (svc, _dir) = service();
    for name in ["Thing", "Chore"] {
        svc.create_label(Request::new(label(name, &[])))
            .await
            .expect("create");
    }
    let (reached, resume) = hold_next_proof();
    let cypher = CypherServiceImpl::new(Arc::clone(svc.database()));
    let changing = ServedApart::new(async move {
        let answered = cypher.execute_cypher(call(CHORE_IMPLIES_THING)).await;
        panic!("answered with the proof held: {answered:?}");
    });
    reached
        .recv_timeout(PATIENCE)
        .expect("the proof is reached");
    assert!(
        svc.database().try_write_for(PATIENCE).is_some(),
        "the waiting change holds the database"
    );
    changing.client_leaves().await;

    let operation = stored(&svc, "Chore")
        .expect("Chore")
        .candidate()
        .expect("still being proved")
        .operation
        .as_raw();
    resume.send(()).expect("the proof is held");
    let ready = svc
        .await_schema(Request::new(schema::AwaitSchemaRequest {
            operations: vec![operation],
            wait: Some(prost_types::Duration::try_from(PATIENCE).expect("a wait")),
        }))
        .await
        .expect("await")
        .into_inner();
    assert_eq!(
        ready.operations[0].state,
        schema::SchemaReadinessState::Ready as i32,
        "{ready:?}"
    );
    assert_changed(&svc);
}
