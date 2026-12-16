use std::convert::Infallible;
use std::future::{Ready, ready};
use std::task::{Context, Poll};

use tower::{Layer, Service};

use super::{HEADER_HOPS, HEADER_LEADER, HEADER_NODE, Leadership, NodeInfoLayer};

/// Answers every request with a fixed set of response headers.
struct Respond(Vec<(&'static str, &'static str)>);

impl Service<http::Request<()>> for Respond {
    type Response = http::Response<()>;
    type Error = Infallible;
    type Future = Ready<Result<Self::Response, Infallible>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Infallible>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _req: http::Request<()>) -> Self::Future {
        let mut response = http::Response::new(());
        for (name, value) in &self.0 {
            response.headers_mut().insert(
                http::header::HeaderName::from_static(name),
                http::HeaderValue::from_static(value),
            );
        }
        ready(Ok(response))
    }
}

async fn call(inner: Respond) -> http::Response<()> {
    let mut service = NodeInfoLayer::new(7).layer(inner);
    service
        .call(http::Request::new(()))
        .await
        .expect("infallible")
}

/// A response served locally reports zero hops and this node's id.
#[tokio::test]
async fn a_local_response_reports_zero_hops() {
    let response = call(Respond(Vec::new())).await;
    assert_eq!(response.headers()[HEADER_HOPS], "0");
    assert_eq!(response.headers()[HEADER_NODE], "7");
}

/// Every call is counted under its method, with its duration, and a call
/// refused with a status in the headers is counted as an error with its code.
#[test]
fn calls_are_counted_by_method_and_refusals_by_code() {
    use std::future::Future as _;

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        for (status, method) in [
            (None, "/coordinode.v1.query.CypherService/ExecuteCypher"),
            (
                Some("5"),
                "/coordinode.v1.query.CypherService/ExecuteCypher",
            ),
            (None, "/coordinode.v1.session.SessionService/Session"),
        ] {
            let headers = status.map(|s| vec![("grpc-status", s)]).unwrap_or_default();
            let mut service = NodeInfoLayer::new(7)
                .serving([
                    "/coordinode.v1.query.CypherService/ExecuteCypher",
                    "/coordinode.v1.session.SessionService/Session",
                ])
                .layer(Respond(headers));
            let request = http::Request::builder()
                .uri(method)
                .body(())
                .expect("request");
            let mut call = std::pin::pin!(service.call(request));
            let mut cx = Context::from_waker(std::task::Waker::noop());
            assert!(call.as_mut().poll(&mut cx).is_ready());
        }
    });
    let text = handle.render();
    assert!(
        text.contains(r#"coordinode_grpc_requests_total{method="/coordinode.v1.query.CypherService/ExecuteCypher"} 2"#),
        "{text}"
    );
    assert!(
        text.contains(r#"coordinode_grpc_requests_total{method="/coordinode.v1.session.SessionService/Session"} 1"#),
        "{text}"
    );
    assert!(
        text.contains(r#"coordinode_grpc_errors_total{method="/coordinode.v1.query.CypherService/ExecuteCypher",code="5"} 1"#),
        "{text}"
    );
    assert!(text.contains("coordinode_grpc_duration_seconds"), "{text}");
}

/// One layer serving many calls keeps counting each under its method with
/// the handles it resolved once, and a path it does not route adds nothing
/// to its table: the request path is the client's choice.
#[test]
fn repeated_calls_count_through_kept_handles_and_unknown_paths_are_not_kept() {
    use std::future::Future as _;

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let layer = NodeInfoLayer::new(7).serving(["/coordinode.v1.query.CypherService/ExecuteCypher"]);
    metrics::with_local_recorder(&recorder, || {
        let calls = [
            (None, "/coordinode.v1.query.CypherService/ExecuteCypher"),
            (None, "/coordinode.v1.query.CypherService/ExecuteCypher"),
            (Some("12"), "/no.such.Service/Method"),
            (None, "/coordinode.v1.query.CypherService/ExecuteCypher"),
        ];
        for (status, method) in calls {
            let headers = status.map(|s| vec![("grpc-status", s)]).unwrap_or_default();
            let mut service = layer.layer(Respond(headers));
            let request = http::Request::builder()
                .uri(method)
                .body(())
                .expect("request");
            let mut call = std::pin::pin!(service.call(request));
            let mut cx = Context::from_waker(std::task::Waker::noop());
            let Poll::Ready(response) = call.as_mut().poll(&mut cx) else {
                unreachable!("the inner service answers at once");
            };
            let response = response.expect("infallible");
            assert_eq!(response.headers()[HEADER_NODE], "7");
        }
    });
    let text = handle.render();
    assert!(
        text.contains(r#"coordinode_grpc_requests_total{method="/coordinode.v1.query.CypherService/ExecuteCypher"} 3"#),
        "{text}"
    );
    assert!(
        text.contains(r#"coordinode_grpc_errors_total{method="unknown",code="12"} 1"#),
        "{text}"
    );
    let table = &layer.methods;
    assert_eq!(table.slots.len(), 2, "unknown plus the one routed method");
    assert!(
        table
            .index
            .contains_key("/coordinode.v1.query.CypherService/ExecuteCypher")
    );
    assert!(
        !table.index.contains_key("/no.such.Service/Method"),
        "an unknown path was kept"
    );
    assert!(table.slots.iter().all(|slot| slot.handles.get().is_some()));
}

/// The routed methods come from the service definitions themselves: every
/// method of the server's own descriptor set is listed by its path.
#[test]
fn routed_methods_lists_every_method_of_a_descriptor_set() {
    let methods = super::routed_methods(crate::serve::CLIENT_DESCRIPTOR_SET).expect("decodes");
    assert!(
        methods
            .iter()
            .any(|m| m == "/coordinode.v1.query.CypherService/ExecuteCypher"),
        "{methods:?}"
    );
    assert!(
        methods.iter().all(|m| m.starts_with("/coordinode.")),
        "{methods:?}"
    );
    assert!(super::routed_methods(b"\xff\xff").is_err());
}

/// Every service the server routes on the gRPC port is named by the
/// descriptor sets the server builds its method table from, so none of
/// them is counted as `unknown`.
#[test]
fn every_routed_service_has_its_methods_in_the_table() {
    use tonic::server::NamedService;

    type Handshake =
        coordinode_raft::proto::internode::version_handshake_server::VersionHandshakeServer<()>;
    let served = [
        crate::serve::CLIENT_DESCRIPTOR_SET,
        coordinode_raft::proto::HANDSHAKE_DESCRIPTOR_SET,
        coordinode_raft::proto::RAFT_DESCRIPTOR_SET,
        coordinode_raft::proto::ROUTING_DESCRIPTOR_SET,
        coordinode_replicate::transfer::proto::DESCRIPTOR_SET,
    ];
    let methods: Vec<String> = served
        .into_iter()
        .flat_map(|set| super::routed_methods(set).expect("decodes"))
        .collect();
    use crate::proto;
    use coordinode_raft::proto as raft;
    for name in [
        <proto::graph::graph_service_server::GraphServiceServer<()> as NamedService>::NAME,
        <proto::v2::graph::schema_service_server::SchemaServiceServer<()> as NamedService>::NAME,
        <proto::query::cypher_service_server::CypherServiceServer<()> as NamedService>::NAME,
        <proto::operation::operation_service_server::OperationServiceServer<()> as NamedService>::NAME,
        <proto::session::session_service_server::SessionServiceServer<()> as NamedService>::NAME,
        <proto::query::vector_service_server::VectorServiceServer<()> as NamedService>::NAME,
        <proto::query::text_service_server::TextServiceServer<()> as NamedService>::NAME,
        <proto::health::health_service_server::HealthServiceServer<()> as NamedService>::NAME,
        <proto::graph::blob_service_server::BlobServiceServer<()> as NamedService>::NAME,
        <proto::replication::cdc::change_stream_service_server::ChangeStreamServiceServer<()> as NamedService>::NAME,
        <proto::admin::cluster::cluster_service_server::ClusterServiceServer<()> as NamedService>::NAME,
        <Handshake as NamedService>::NAME,
        <raft::replication::raft_service_server::RaftServiceServer<()> as NamedService>::NAME,
        <raft::internode::routing::command_routing_service_server::CommandRoutingServiceServer<()> as NamedService>::NAME,
        <coordinode_replicate::transfer::proto::segment_transfer_service_server::SegmentTransferServiceServer<()> as NamedService>::NAME,
    ] {
        let prefix = format!("/{name}/");
        assert!(
            methods.iter().any(|m| m.starts_with(&prefix)),
            "{name} is routed but none of its methods is in the table"
        );
    }
}

/// Paths the server does not route are the client's choice, so they never
/// become label values: any number of them is one `unknown` series, while a
/// method the server routes keeps its name, also when it refuses the call.
#[test]
fn unrouted_paths_share_one_unknown_series() {
    use std::future::Future as _;

    const ROUTED: &str = "/coordinode.v1.query.CypherService/ExecuteCypher";
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let layer = NodeInfoLayer::new(7).serving([ROUTED]);
    metrics::with_local_recorder(&recorder, || {
        for (status, path) in [
            (Some("12"), "/no.such.Service/Method"),
            (
                Some("16"),
                "/coordinode.v1.query.CypherService/NoSuchMethod",
            ),
            (Some("12"), ROUTED),
        ] {
            let mut service = layer.layer(Respond(vec![("grpc-status", status.unwrap_or("0"))]));
            let request = http::Request::builder()
                .uri(path)
                .body(())
                .expect("request");
            let mut call = std::pin::pin!(service.call(request));
            let mut cx = Context::from_waker(std::task::Waker::noop());
            assert!(call.as_mut().poll(&mut cx).is_ready());
        }
    });
    let text = handle.render();
    assert!(
        text.contains(r#"coordinode_grpc_requests_total{method="unknown"} 2"#),
        "{text}"
    );
    assert!(
        text.contains(r#"coordinode_grpc_duration_seconds_count{method="unknown"} 2"#),
        "{text}"
    );
    assert!(
        text.contains(r#"coordinode_grpc_errors_total{method="unknown",code="12"} 1"#),
        "{text}"
    );
    assert!(
        text.contains(r#"coordinode_grpc_errors_total{method="unknown",code="16"} 1"#),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            r#"coordinode_grpc_errors_total{{method="{ROUTED}",code="12"}} 1"#
        )),
        "{text}"
    );
    assert!(!text.contains("no.such"), "{text}");
    assert!(!text.contains("NoSuchMethod"), "{text}");
}

/// A diagnostic build tells the client how long this layer held the call,
/// in microseconds, and when on the wall clock it took the call; an ordinary
/// build sends neither header.
#[tokio::test]
async fn the_server_interval_is_reported_only_by_a_diagnostic_build() {
    let before = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("after the epoch")
        .as_micros();
    let response = call(Respond(Vec::new())).await;
    let after = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("after the epoch")
        .as_micros();
    let micros = |name: &str| -> Option<u128> {
        response.headers().get(name).map(|value| {
            value
                .to_str()
                .expect("ascii")
                .parse()
                .expect("microseconds")
        })
    };
    let interval = micros("x-coordinode-server-us");
    let start = micros("x-coordinode-server-start-us");
    if cfg!(feature = "stage-timing") {
        let interval = interval.expect("a diagnostic build reports the interval");
        assert!(interval < 60_000_000, "{interval}");
        // The start lies within the test's own call, read on the same clock.
        let start = start.expect("a diagnostic build reports the start");
        assert!(
            before <= start && start <= after,
            "{before} {start} {after}"
        );
    } else {
        assert!(interval.is_none());
        assert!(start.is_none());
    }
}

/// A request forwarded to the leader comes back with the hop count the
/// forwarding handler set; the layer must not overwrite it with zero.
#[tokio::test]
async fn a_forwarded_response_keeps_its_hop_count() {
    let response = call(Respond(vec![(HEADER_HOPS, "1")])).await;
    assert_eq!(response.headers()[HEADER_HOPS], "1");
}

async fn call_seeing(leadership: Leadership) -> http::Response<()> {
    let mut service = NodeInfoLayer::new(7)
        .with_leadership(std::sync::Arc::new(move || leadership))
        .layer(Respond(Vec::new()));
    service
        .call(http::Request::new(()))
        .await
        .expect("infallible")
}

/// A member that does not lead tells the client, on every answer, which
/// member does, so a client that came to it works on and can move to the
/// leader when it chooses. The address members reach each other at is not
/// disclosed.
#[tokio::test]
async fn a_member_that_does_not_lead_names_the_leader() {
    let response = call_seeing(Leadership::Elsewhere(2)).await;
    assert_eq!(response.headers()[HEADER_LEADER], "2");
    assert!(
        response
            .headers()
            .keys()
            .all(|name| !name.as_str().contains("addr")),
        "{:?}",
        response.headers()
    );
}

/// The leader's answers carry no hint: the client is already where it should
/// be.
#[tokio::test]
async fn the_leader_adds_no_hint() {
    let response = call_seeing(Leadership::Here).await;
    assert!(response.headers().get(HEADER_LEADER).is_none());
}

/// During an election the member says no leader is known rather than naming a
/// stale one.
#[tokio::test]
async fn without_a_leader_the_hint_says_none_is_known() {
    let response = call_seeing(Leadership::Unknown).await;
    assert_eq!(response.headers()[HEADER_LEADER], "none");
}

/// A standalone server leads itself and says nothing about leadership.
#[tokio::test]
async fn a_standalone_server_adds_no_hint() {
    let response = call(Respond(Vec::new())).await;
    assert!(response.headers().get(HEADER_LEADER).is_none());
}
