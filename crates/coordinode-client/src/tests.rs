use super::*;

/// Builder defaults: source tracking disabled, empty app fields.
#[test]
fn builder_defaults() {
    let builder = CoordinodeClient::builder("http://localhost:7080");
    // Build into config directly for inspection
    let config = ClientConfig {
        endpoint: "http://localhost:7080".into(),
        debug_source_tracking: builder.debug_source_tracking,
        app_name: builder.app_name.clone(),
        app_version: builder.app_version.clone(),
        transport: builder.transport,
        immediate_reads: builder.immediate_reads,
        statement_timeout_ms: builder.statement_timeout_ms,
        namespace: None,
        endpoints: builder.endpoints.clone(),
        security: crate::transport::Security::Plaintext,
        api_key: None,
    };
    assert!(builder.tls.is_none(), "no TLS unless configured");
    assert!(builder.api_key.is_none(), "no API key unless configured");
    assert!(
        !config.immediate_reads,
        "a causal read waits for its bound unless the client asks to refuse at once"
    );
    assert_eq!(builder.namespace, None, "no namespace unless named");
    assert!(
        !config.debug_source_tracking,
        "tracking disabled by default"
    );
    assert!(config.app_name.is_empty());
    assert!(config.app_version.is_empty());
    assert_eq!(
        config.transport,
        Transport::Session,
        "the session by default"
    );
}

/// Builder properly stores configured values.
#[test]
fn builder_custom() {
    let builder = CoordinodeClient::builder("http://prod:7080")
        .namespace("tenant")
        .debug_source_tracking(true)
        .app_name("my-svc")
        .app_version("v2.0")
        .immediate_reads();

    assert_eq!(builder.namespace.as_deref(), Some("tenant"));
    assert!(builder.immediate_reads);
    assert!(builder.debug_source_tracking);
    assert_eq!(builder.app_name, "my-svc");
    assert_eq!(builder.app_version, "v2.0");
    assert_eq!(builder.endpoint, "http://prod:7080");
}

/// source_tracking_enabled reflects the config.
///
/// We test through the config struct directly (no live server needed).
#[test]
fn source_tracking_flag_reflects_config() {
    let config_on = ClientConfig {
        endpoint: "http://localhost:7080".into(),
        debug_source_tracking: true,
        app_name: String::new(),
        app_version: String::new(),
        transport: Transport::default(),
        immediate_reads: false,
        statement_timeout_ms: None,
        namespace: None,
        endpoints: Vec::new(),
        security: crate::transport::Security::Plaintext,
        api_key: None,
    };
    let config_off = ClientConfig {
        debug_source_tracking: false,
        ..config_on.clone()
    };

    // Build a minimal client without connecting (just check the flag)
    // We can't call connect() without a server, so test via config fields.
    assert!(config_on.debug_source_tracking);
    assert!(!config_off.debug_source_tracking);
}

/// Location is captured from the real call site when tracking is on.
///
/// Validates #[track_caller] semantics: the location should point to
/// THIS test file, not to lib.rs internals.
#[test]
fn track_caller_captures_call_site() {
    // Simulate what the execute methods do:
    // Mark this function itself as the "caller" by calling Location::caller()
    // at the point where execute_cypher would call it.
    let tracking_enabled = true;

    #[track_caller]
    fn simulate_execute(enabled: bool) -> Option<&'static Location<'static>> {
        // Must call Location::caller() directly here — passing it as a
        // function pointer to bool::then() loses track_caller propagation
        // because the call goes through FnOnce in function.rs.
        if enabled {
            Some(Location::caller())
        } else {
            None
        }
    }

    let loc = simulate_execute(tracking_enabled);
    assert!(loc.is_some());
    let loc = loc.unwrap();

    // The location must point to this test file (not to the simulate_execute body).
    assert!(
        loc.file().contains("tests.rs"),
        "expected call site in this test file, got: {}",
        loc.file()
    );
    assert!(loc.line() > 0);
}

/// When tracking is disabled, no location is captured.
#[test]
fn track_caller_disabled() {
    #[track_caller]
    fn simulate_execute(enabled: bool) -> Option<&'static Location<'static>> {
        if enabled {
            Some(Location::caller())
        } else {
            None
        }
    }

    let loc = simulate_execute(false);
    assert!(loc.is_none());
}

/// invalid endpoint URI returns ClientError::InvalidEndpoint, not a panic.
#[tokio::test]
async fn connect_invalid_endpoint_returns_error() {
    let result = CoordinodeClient::connect("not a valid uri !!!").await;
    assert!(
        matches!(result, Err(ClientError::InvalidEndpoint(_))),
        "expected InvalidEndpoint error"
    );
}

/// A client given an API key without TLS is refused when it is built, before
/// it connects or probes any endpoint, so the key never leaves the process in
/// plain text. Bug prevented: building with several endpoints probed each with
/// the key in clear text before the first statement.
#[tokio::test]
async fn an_api_key_without_tls_is_refused_before_any_connection() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let built = CoordinodeClient::builder(endpoint.clone())
        .namespace("default")
        .endpoints([endpoint])
        .api_key("a-fictitious-key")
        .build()
        .await;
    assert!(
        matches!(built, Err(ClientError::Tls(_))),
        "{:?}",
        built.err()
    );
    let accepted =
        tokio::time::timeout(std::time::Duration::from_millis(200), listener.accept()).await;
    assert!(accepted.is_err(), "the client connected to its endpoint");
}

// ── CausalToken tests ─────────────────────────────────────────────────────

/// CausalToken wraps the operation time and exposes it via as_u64.
#[test]
fn causal_token_as_u64() {
    let token = CausalToken(42);
    assert_eq!(token.as_u64(), 42);
}

/// CausalToken::from(u64) round-trips through as_u64.
#[test]
fn causal_token_from_u64() {
    let token = CausalToken::from(100);
    assert_eq!(token.as_u64(), 100);
}

/// The default token bounds nothing: a session that has observed nothing.
#[test]
fn causal_token_default_is_no_bound() {
    assert_eq!(CausalToken::default().as_u64(), 0);
}

/// Tokens order by time, and a session keeps the later of two: an older
/// receipt never lowers its bound.
#[test]
fn causal_token_ordering() {
    let earlier = CausalToken(10);
    let later = CausalToken(20);
    assert!(later > earlier);
    assert_eq!(earlier.max(later), later);
    assert_eq!(later.max(earlier), later);
}

/// The operation time is read from the statement's receipt, zero without one.
#[test]
fn operation_time_comes_from_the_receipt() {
    let stats = proto::query::QueryStats {
        receipt: Some(proto::replication::CausalReceipt {
            operation_time: 1234,
            position: None,
        }),
        ..Default::default()
    };
    assert_eq!(operation_time(Some(&stats)), 1234);
    assert_eq!(
        operation_time(Some(&proto::query::QueryStats::default())),
        0
    );
    assert_eq!(operation_time(None), 0);
}

/// A statement passed on keeps what is left of its time: no limit stays no
/// limit, a limit not spent loses what passed, and a spent one is refused
/// with DEADLINE_EXCEEDED rather than passed on as 0, which would lift it.
#[test]
fn what_is_left_of_a_statements_time() {
    let now = std::time::Instant::now();
    assert_eq!(remaining_ms(None, now).unwrap(), None, "the server's limit");
    assert_eq!(
        remaining_ms(Some(0), now).unwrap(),
        Some(0),
        "no limit stays no limit"
    );
    // Started 20 s ago: the 20 s spent are taken off, so a limit passed on
    // whole would fail here.
    let earlier = now - std::time::Duration::from_secs(20);
    let left = remaining_ms(Some(60_000), earlier).unwrap().unwrap();
    assert!(
        left > 0 && left <= 40_000,
        "what is left is passed on: {left}"
    );
    // A spent limit is refused before anything is sent again.
    let long_ago = now - std::time::Duration::from_secs(2);
    let spent = remaining_ms(Some(500), long_ago).unwrap_err();
    assert_eq!(
        spent.server().map(|s| s.code()),
        Some(tonic::Code::DeadlineExceeded),
        "{spent:?}"
    );
}

/// CausalToken is Copy: can be used multiple times without moving.
#[test]
fn causal_token_is_copy() {
    let token = CausalToken(7);
    // If CausalToken were not Copy, the second line would fail to compile.
    let _a = token;
    let _b = token;
    assert_eq!(_a, _b);
}

/// A member a test runs: it answers every read with one row and keeps the
/// reads that reached it.
#[derive(Clone, Default)]
struct ServingMember {
    received: Arc<parking_lot::Mutex<Vec<ExecuteCypherRequest>>>,
}

impl tonic::server::NamedService for ServingMember {
    const NAME: &'static str = "coordinode.v1.query.CypherService";
}

impl tonic::server::UnaryService<ExecuteCypherRequest> for ServingMember {
    type Response = proto::query::ExecuteCypherResponse;
    type Future = tonic::codegen::BoxFuture<tonic::Response<Self::Response>, tonic::Status>;

    fn call(&mut self, request: tonic::Request<ExecuteCypherRequest>) -> Self::Future {
        self.received.lock().push(request.into_inner());
        Box::pin(async {
            Ok(tonic::Response::new(proto::query::ExecuteCypherResponse {
                columns: vec!["k".to_string()],
                rows: vec![proto::query::Row {
                    values: vec![proto::common::PropertyValue {
                        value: Some(proto::common::property_value::Value::IntValue(5)),
                    }],
                }],
                stats: None,
            }))
        })
    }
}

impl tonic::codegen::Service<tonic::codegen::http::Request<tonic::body::Body>> for ServingMember {
    type Response = tonic::codegen::http::Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future = tonic::codegen::BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(
        &mut self,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        std::task::Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: tonic::codegen::http::Request<tonic::body::Body>) -> Self::Future {
        let member = self.clone();
        Box::pin(async move {
            let mut grpc = tonic::server::Grpc::new(tonic_prost::ProstCodec::default());
            Ok(grpc.unary(member, request).await)
        })
    }
}

/// The URL of a port nothing listens on any more.
async fn refusing_endpoint() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    url
}

/// Serve a [`ServingMember`] on a fresh port: its endpoint, and how many
/// connections it has accepted so far.
async fn serve_counting() -> (String, Arc<std::sync::atomic::AtomicUsize>) {
    use tokio_stream::StreamExt as _;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let accepted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = Arc::clone(&accepted);
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener).map(move |socket| {
        counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        socket
    });
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(ServingMember::default())
            .serve_with_incoming(incoming),
    );
    (url, accepted)
}

/// A client built for an endpoint nobody listens on fails with the
/// connection error: the endpoint and the socket's own error.
#[tokio::test]
async fn building_a_client_no_connection_takes_fails_with_why() {
    let endpoint = refusing_endpoint().await;
    let Err(ClientError::Connection(failed)) = CoordinodeClient::builder(&endpoint).build().await
    else {
        panic!("not a connection error");
    };
    assert_eq!(failed.endpoint(), endpoint);
    let source = std::error::Error::source(&failed).expect("the attempt's error");
    assert_eq!(
        source
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind),
        Some(std::io::ErrorKind::ConnectionRefused),
        "{source:?}"
    );
}

/// A client given further endpoints probes each once and reaches the one it
/// was built for over the connection it made to it, however often the list
/// names it: one connection per endpoint.
#[tokio::test]
async fn building_a_client_opens_one_connection_per_endpoint() {
    let (main, main_accepted) = serve_counting().await;
    let (other, other_accepted) = serve_counting().await;
    let client = CoordinodeClient::builder(&main)
        .endpoints([other.clone(), main.clone(), other.clone()])
        .build()
        .await
        .unwrap();
    assert_eq!(
        client.routes.as_ref().map(|r| r.members().len()),
        Some(2),
        "each endpoint probed once"
    );
    assert_eq!(main_accepted.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(other_accepted.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// A route over a channel that has not connected yet: its first call dials.
fn route_to(endpoint: &str, rtt_ms: u64, node: u64) -> routing::Route {
    routing::Route {
        endpoint: endpoint.to_owned(),
        cypher: CypherServiceClient::new(
            transport::Connection::lazy(endpoint, &transport::Security::Plaintext).unwrap(),
        ),
        rtt: std::time::Duration::from_millis(rtt_ms),
        node: Some(node),
    }
}

/// A read sent straight to the named leader over a route that cannot be
/// connected to, and has never been (no connection of it is left to take
/// the read), goes once to where it would have gone otherwise, as asked and
/// with the same statement limit, and later reads stay there.
#[tokio::test]
async fn a_read_whose_leader_cannot_be_connected_to_goes_once_where_it_would_have_gone() {
    let near = ServingMember::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let near_url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(near.clone())
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
    );
    let leader_url = refusing_endpoint().await;

    let mut client = CoordinodeClient::builder(&near_url)
        .immediate_reads()
        .statement_timeout(std::time::Duration::from_secs(30))
        .build()
        .await
        .unwrap();
    let mut routes =
        routing::Routes::measured(vec![route_to(&near_url, 1, 3), route_to(&leader_url, 9, 1)]);
    // A forwarded answer named member 1 the leader: reads go straight there.
    let mut forwarded = tonic::metadata::MetadataMap::new();
    forwarded.insert("x-coordinode-hops", "1".parse().unwrap());
    forwarded.insert("x-coordinode-leader", "1".parse().unwrap());
    routes.observe(&forwarded);
    assert_eq!(routes.for_read(ReadPreference::Nearest), Some((1, true)));
    client.routes = Some(routes);

    let (rows, _) = client
        .execute_causal_read_with_preference(
            "MATCH (n:Doc {k: $k}) RETURN n.k AS k",
            HashMap::from([("k".to_string(), Value::Int(5))]),
            CausalToken::from(7_000),
            ReadPreference::Nearest,
        )
        .await
        .expect("served by the near member");
    assert_eq!(rows.len(), 1);
    {
        let received = near.received.lock();
        assert_eq!(received.len(), 1, "one read, sent there once");
        let sent = &received[0];
        assert_eq!(sent.query, "MATCH (n:Doc {k: $k}) RETURN n.k AS k");
        assert_eq!(
            sent.parameters.get("k").and_then(|v| v.value.clone()),
            Some(proto::common::property_value::Value::IntValue(5))
        );
        let concern = sent.read_concern.as_ref().expect("a read concern");
        assert_eq!(concern.after_ts, 7_000, "the causal bound");
        assert_eq!(concern.readiness, Readiness::Immediate as i32);
        assert_eq!(
            sent.read_preference,
            proto::replication::ReadPreference::Nearest as i32
        );
        let left = sent.statement_timeout_ms.expect("the statement's limit");
        assert!(
            0 < left && left <= 30_000,
            "what is left of the same limit: {left}"
        );
    }
    assert_eq!(
        client
            .routes
            .as_ref()
            .and_then(|r| r.for_read(ReadPreference::Nearest)),
        Some((0, false)),
        "the lost route is forgotten"
    );
    client
        .execute_causal_read_with_preference(
            "MATCH (n:Doc {k: $k}) RETURN n.k AS k",
            HashMap::from([("k".to_string(), Value::Int(5))]),
            CausalToken::from(7_000),
            ReadPreference::Nearest,
        )
        .await
        .expect("the next read is served at the near member too");
    assert_eq!(near.received.lock().len(), 2, "and goes there directly");
}
