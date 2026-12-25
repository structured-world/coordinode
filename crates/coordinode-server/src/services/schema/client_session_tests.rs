//! What the official client does after a publication made beside a commit
//! still in flight below it.

use std::sync::Arc;

use coordinode_client::schema::{self, SchemaMode, SchemaPackage};
use coordinode_client::{CoordinodeClient, Reason};
use coordinode_embed::Database;
use parking_lot::RwLock;
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;

use super::SchemaServiceImpl;
use crate::services::cypher::CypherServiceImpl;
use crate::services::statement::StatementExecutor;

/// The schema, statement and session services over one database.
async fn served() -> (Arc<RwLock<Database>>, String, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(Database::open(dir.path()).expect("open")));
    let executor = StatementExecutor::new(Arc::clone(&database));
    let sessions = crate::services::session::SessionSvc::new(
        executor.clone(),
        Arc::new(coordinode_session::SessionRegistry::new()),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let endpoint = format!("http://{}", listener.local_addr().expect("address"));
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(
                crate::proto::v2::graph::schema_service_server::SchemaServiceServer::new(
                    SchemaServiceImpl::new(Arc::clone(&database)),
                ),
            )
            .add_service(
                crate::proto::query::cypher_service_server::CypherServiceServer::new(
                    CypherServiceImpl::from_executor(executor),
                ),
            )
            .add_service(
                crate::proto::session::session_service_server::SessionServiceServer::new(sessions),
            )
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    (database, endpoint, dir)
}

async fn client(endpoint: &str, immediate: bool) -> CoordinodeClient {
    let builder = CoordinodeClient::builder(endpoint)
        .namespace(coordinode_core::namespace::DEFAULT_NAMESPACE);
    let builder = if immediate {
        builder.immediate_reads()
    } else {
        builder
    };
    builder.build().await.expect("connect")
}

/// A publication in force is READY with no operation left to wait for, and
/// its receipt, which the client folds into its session by itself, bounds
/// the next statement and the next transaction: they are held until the
/// commit below lands, then write under the definition. PENDING there would
/// name no work the client could wait for.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_next_operation_after_a_ready_publication_is_bounded_by_its_receipt() {
    const WRITE: &str = "CREATE (:Note {text: 'a'})";

    let (database, endpoint, _dir) = served().await;
    let engine = database.read().engine_handle();
    let oracle = engine.oracle().expect("an oracle");
    let pending = Arc::clone(engine.pending_commits());
    let (_, held) = pending
        .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("hold a commit in flight");

    let mut app = client(&endpoint, false).await;
    let published = app
        .publish_schema(SchemaPackage {
            labels: vec![schema::label(
                "Note",
                SchemaMode::Flexible,
                vec![schema::property("text", schema::ScalarType::String, false)],
            )],
            ..SchemaPackage::default()
        })
        .await
        .expect("published beside the commit in flight");
    assert!(published.committed && published.is_ready(), "{published:?}");
    assert!(published.operations().is_empty(), "{published:?}");
    assert_eq!(app.causal_bookmark(), published.receipt);

    // A client that waits for nothing is told that the bound is not met: the
    // bound is on the wire of a statement and of a transaction alike.
    let mut hasty = client(&endpoint, true).await;
    hasty.advance_causal_bookmark(published.receipt);
    let refused = hasty.execute_cypher(WRITE).await.expect_err("not ready");
    assert_eq!(refused.reason(), Some(Reason::ReadNotReady), "{refused}");
    let refused = match hasty.begin().await {
        Ok(mut tx) => tx.execute(WRITE).await.expect_err("not ready"),
        Err(refused) => refused,
    };
    assert_eq!(refused.reason(), Some(Reason::ReadNotReady), "{refused}");

    // An ordinary client needs nothing but its next call. That the bound
    // holds it is what the refusals above show; this one is answered once
    // the commit below lands, whichever comes first here.
    let writing = tokio::spawn(async move {
        app.execute_cypher(WRITE).await.expect("the statement");
        let mut tx = app.begin().await.expect("begin");
        tx.execute(WRITE).await.expect("in the transaction");
        tx.commit(coordinode_client::CommitOptions::default())
            .await
            .expect("commit");
        app.execute_cypher("MATCH (n:Note) RETURN count(n) AS n")
            .await
            .expect("count")
    });
    drop(held);
    let rows = writing.await.expect("the client's task");
    assert_eq!(
        rows[0].get("n"),
        Some(&coordinode_client::Value::Int(2)),
        "{rows:?}"
    );
}
