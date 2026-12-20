#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::convert::Infallible;

use tower::ServiceExt as _;

use super::*;

/// An inner service that answers 200 and counts its calls.
fn answering(
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
) -> impl Service<
    http::Request<()>,
    Response = http::Response<tonic::body::Body>,
    Error = Infallible,
    Future = Ready<Result<http::Response<tonic::body::Body>, Infallible>>,
> + Clone {
    tower::service_fn(move |_: http::Request<()>| {
        calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        ready(Ok(http::Response::new(tonic::body::Body::empty())))
    })
}

// A transcoded call reaches the services; a native one never does and is
// answered UNIMPLEMENTED naming where gRPC is served.
#[tokio::test]
async fn only_transcoded_calls_reach_the_services() {
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let gate = TranscodedOnly::new(answering(std::sync::Arc::clone(&calls)));

    let native = gate
        .clone()
        .oneshot(http::Request::new(()))
        .await
        .expect("an answer");
    let status = tonic::Status::from_header_map(native.headers()).expect("a gRPC status");
    assert_eq!(status.code(), tonic::Code::Unimplemented);
    assert!(status.message().contains("gRPC port"), "{status:?}");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);

    let mut transcoded = http::Request::new(());
    transcoded
        .extensions_mut()
        .insert(structured_proxy::ReceivedRequest::new(
            http::Method::POST,
            http::uri::PathAndQuery::from_static("/v1/query/cypher"),
            http::uri::PathAndQuery::from_static(
                "/coordinode.v1.query.CypherService/ExecuteCypher",
            ),
        ));
    let answer = gate.oneshot(transcoded).await.expect("an answer");
    assert_eq!(answer.status(), http::StatusCode::OK);
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

// Only the timeout itself becomes CANCELLED; any other failure passes as it is.
#[test]
fn a_timeout_ends_as_the_grpc_port_ends_it() {
    let elapsed: tower::BoxError = Box::new(tower::timeout::error::Elapsed::new());
    let status = timeout_status(elapsed)
        .downcast::<tonic::Status>()
        .expect("a status");
    assert_eq!(status.code(), tonic::Code::Cancelled);
    assert_eq!(status.message(), "Timeout expired");

    let other: tower::BoxError = "unrelated".into();
    assert_eq!(timeout_status(other).to_string(), "unrelated");
}
