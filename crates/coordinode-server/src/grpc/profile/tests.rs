#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::atomic::{AtomicUsize, Ordering};

use tower::ServiceExt as _;

use super::*;

/// An inner service that answers 200 and counts its calls.
fn answering(
    calls: Arc<AtomicUsize>,
) -> impl Service<
    http::Request<()>,
    Response = http::Response<tonic::body::Body>,
    Error = std::convert::Infallible,
    Future = Ready<Result<http::Response<tonic::body::Body>, std::convert::Infallible>>,
> + Clone {
    tower::service_fn(move |_: http::Request<()>| {
        calls.fetch_add(1, Ordering::SeqCst);
        ready(Ok(http::Response::new(tonic::body::Body::empty())))
    })
}

fn call_to(path: &str, info: Option<PeerConnectInfo>) -> http::Request<()> {
    let mut request = http::Request::builder()
        .uri(path)
        .body(())
        .expect("request");
    if let Some(info) = info {
        request.extensions_mut().insert(info);
    }
    request
}

// A client, whether it reached the port in plain text or over TLS, reaches
// every service: the layer admits by connection profile, and only a node
// connection is held to the inter-node methods.
#[tokio::test]
async fn a_client_connection_reaches_the_client_services() {
    let calls = Arc::new(AtomicUsize::new(0));
    let layer = ConnectionProfileLayer::new(["/coordinode.raft.v1.Raft/AppendEntries"]);
    let service = layer.layer(answering(Arc::clone(&calls)));
    let client = PeerConnectInfo {
        remote: None,
        node: None,
        client_tls: None,
        client: None,
    };
    for info in [None, Some(client)] {
        let answer = service
            .clone()
            .oneshot(call_to(
                "/coordinode.v1.query.CypherService/ExecuteCypher",
                info,
            ))
            .await
            .expect("an answer");
        assert_eq!(answer.status(), http::StatusCode::OK);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

// The forwarded self-decommission is the one client method the layer lets a
// node connection reach; the cluster service then admits it by the peer
// admission.
#[test]
fn the_forwarded_decommission_is_among_the_node_methods() {
    let layer = ConnectionProfileLayer::new(Vec::<String>::new());
    assert!(layer.node_methods.contains(FORWARDED_DECOMMISSION));
    assert!(
        !layer
            .node_methods
            .contains("/coordinode.v1.query.CypherService/ExecuteCypher")
    );
}
