//! Namespaces created, written, indexed and dropped at once over the network
//! never stop the member: a namespace's work ordered in the log after its
//! drop is refused to its caller as a namespace that is gone, while a
//! neighbouring namespace keeps being served throughout.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

// Each test binary uses part of the shared members.
#[allow(dead_code)]
#[path = "support/members.rs"]
mod members;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use coordinode_server::proto::common::property_value::Value;
use coordinode_server::proto::query::cypher_service_client::CypherServiceClient;
use coordinode_server::proto::query::{ExecuteCypherRequest, ExecuteCypherResponse};
use coordinode_test_fixtures::alloc_port;
use coordinode_test_fixtures::client::NAMESPACE_HEADER;
use tonic::Code;
use tonic_types::StatusExt as _;

/// Run `query` in `namespace` on the member at `port`.
async fn run(
    port: u16,
    namespace: &str,
    query: &str,
) -> Result<ExecuteCypherResponse, tonic::Status> {
    let mut client = CypherServiceClient::connect(format!("http://127.0.0.1:{port}"))
        .await
        .unwrap();
    let mut request = tonic::Request::new(ExecuteCypherRequest {
        query: query.to_owned(),
        ..ExecuteCypherRequest::default()
    });
    request
        .metadata_mut()
        .insert(NAMESPACE_HEADER, namespace.parse().unwrap());
    client
        .execute_cypher(request)
        .await
        .map(tonic::Response::into_inner)
}

/// The value of `column` in the first row of `response`.
fn cell<'r>(response: &'r ExecuteCypherResponse, column: &str) -> &'r Value {
    let at = response
        .columns
        .iter()
        .position(|c| c == column)
        .unwrap_or_else(|| panic!("no column {column} in {:?}", response.columns));
    response.rows[0].values[at]
        .value
        .as_ref()
        .unwrap_or_else(|| panic!("{column} is null"))
}

/// The refusal reason `status` carries.
fn reason(status: &tonic::Status) -> String {
    status
        .get_details_error_info()
        .map(|info| info.reason)
        .unwrap_or_default()
}

/// Whether `status` is the namespace being gone: what a statement ordered
/// after its namespace's drop is told.
fn namespace_gone(status: &tonic::Status) -> bool {
    status.code() == Code::NotFound && reason(status) == "UNKNOWN_NAMESPACE"
}

/// Rounds of namespaces each created, then at once indexed, written to (a
/// label's first use binds it in the namespace's catalog) and dropped, beside
/// a namespace written to throughout.
///
/// Every drop succeeds and leaves the namespace gone. A write either lands,
/// creating its node, or meets the namespace gone. An index statement either
/// answers the index ready, meets the namespace gone, or is told to retry
/// because the drop changed the catalog record it was writing; none waits
/// out its build. The member leads to the end and every write of the
/// neighbour reads back. Before, an index build whose namespace was dropped
/// under it was taken for lost to another executor, and its statement waited
/// a minute for a record that would never move.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn namespaces_churned_at_once_never_stop_the_member() {
    // What the member logs about its connections and its warnings, kept with
    // the test's output: a call cut off is matched to why its connection
    // ended (refused, a handshake out of time, a server-side error).
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(
            "warn,coordinode_wire=debug",
        ))
        .with_test_writer()
        .try_init();
    let port = alloc_port();
    let node = members::open_node(1, port, None).await;
    while !node.raft.is_leader().await {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let stop = Arc::new(AtomicBool::new(false));
    let kept = Arc::new(AtomicU64::new(0));
    let neighbour = {
        let (stop, kept) = (Arc::clone(&stop), Arc::clone(&kept));
        tokio::spawn(async move {
            let mut i = 0i64;
            while !stop.load(Ordering::Acquire) {
                run(port, "default", &format!("CREATE (:Kept {{i: {i}}})"))
                    .await
                    .unwrap_or_else(|e| panic!("the neighbour's write {i} failed: {e}"));
                kept.fetch_add(1, Ordering::Relaxed);
                i += 1;
            }
        })
    };

    let mut names = Vec::new();
    for round in 0..8 {
        let mut churn = Vec::new();
        for k in 0..6 {
            let name = format!("churn{round}x{k}");
            names.push(name.clone());
            churn.push(tokio::spawn(async move {
                run(port, "default", &format!("CREATE NAMESPACE {name}"))
                    .await
                    .unwrap_or_else(|e| panic!("create {name}: {e}"));
                let drop_statement = format!("DROP NAMESPACE {name}");
                let started = std::time::Instant::now();
                let (index, write, dropped) = tokio::join!(
                    run(port, &name, "CREATE INDEX churn_p ON :Churned(p)"),
                    run(port, &name, "CREATE (:Churned {p: 1})"),
                    run(port, "default", &drop_statement),
                );
                assert!(
                    started.elapsed() < Duration::from_secs(30),
                    "{name}: its statements took {:?}",
                    started.elapsed()
                );
                dropped.unwrap_or_else(|e| panic!("drop {name}: {e:?}"));
                match index {
                    Ok(answer) => assert_eq!(
                        cell(&answer, "state"),
                        &Value::StringValue("READY".into()),
                        "{name}: the index answered {answer:?}"
                    ),
                    Err(status) => assert!(
                        namespace_gone(&status)
                            || (status.code() == Code::Aborted
                                && reason(&status) == "TRANSACTION_CONFLICT"),
                        "{name} index: {status:?}"
                    ),
                }
                match write {
                    Ok(answer) => assert_eq!(
                        answer.stats.as_ref().expect("stats").nodes_created,
                        1,
                        "{name}: the write answered {answer:?}"
                    ),
                    Err(status) => assert!(namespace_gone(&status), "{name} write: {status:?}"),
                }
                // Gone for every statement ordered after its drop.
                let after = run(port, &name, "MATCH (n:Churned) RETURN n")
                    .await
                    .expect_err("a dropped namespace answered");
                assert!(namespace_gone(&after), "{name} after its drop: {after:?}");
            }));
        }
        for task in churn {
            task.await.unwrap();
        }
    }

    stop.store(true, Ordering::Release);
    neighbour.await.unwrap();
    assert!(node.raft.is_leader().await, "the member stopped leading");
    let written = i64::try_from(kept.load(Ordering::Relaxed)).unwrap();
    assert!(written > 0, "the neighbour wrote nothing");
    let read = run(
        port,
        "default",
        "MATCH (n:Kept) RETURN count(n) AS c, count(DISTINCT n.i) AS d, max(n.i) AS m",
    )
    .await
    .expect("the member still serves");
    assert_eq!(cell(&read, "c"), &Value::IntValue(written), "{read:?}");
    assert_eq!(cell(&read, "d"), &Value::IntValue(written), "{read:?}");
    assert_eq!(cell(&read, "m"), &Value::IntValue(written - 1), "{read:?}");
    let db = node.db.read();
    for name in &names {
        assert_eq!(
            coordinode_storage::engine::metadata::namespace_by_name(db.engine().deployment(), name)
                .unwrap(),
            None,
            "{name} is still live"
        );
    }
}
