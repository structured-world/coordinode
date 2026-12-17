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
    };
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

/// An HTTP/2 connection whose peer is gone, its connection task ended, with
/// the handle a channel still holds to it.
async fn ended_connection() -> hyper::client::conn::http2::SendRequest<String> {
    let (ours, theirs) = tokio::io::duplex(64 * 1024);
    let (sender, connection) = hyper::client::conn::http2::handshake(
        hyper_util::rt::TokioExecutor::new(),
        hyper_util::rt::TokioIo::new(ours),
    )
    .await
    .expect("handshake");
    drop(theirs);
    // It ends with an error or without one; either way it is gone.
    let ended = connection.await;
    drop(ended);
    sender
}

/// A call the connection had ended before taking is refused before anything
/// of it is sent, so a read refused that way may go once to another member.
/// A channel whose connection was just cut hands its next call to it this
/// way; the call failed CANCELLED and was not passed on.
#[tokio::test]
async fn a_call_the_connection_refused_before_taking_it_was_never_sent() {
    let mut sender = ended_connection().await;
    let refused = sender
        .send_request(hyper::Request::new(String::new()))
        .await
        .expect_err("refused");
    let status = tonic::Status::from_error(Box::new(refused));
    assert_eq!(status.code(), tonic::Code::Cancelled, "{status:?}");
    assert!(never_sent(&status), "refused before sending: {status:?}");
}

/// A call the connection took and then lost may have reached the server: its
/// CANCELLED is not proof that nothing was sent, however it came to an end.
#[tokio::test]
async fn a_call_the_connection_took_and_lost_may_have_been_sent() {
    let (ours, theirs) = tokio::io::duplex(64 * 1024);
    let (mut sender, connection) = hyper::client::conn::http2::handshake(
        hyper_util::rt::TokioExecutor::new(),
        hyper_util::rt::TokioIo::new(ours),
    )
    .await
    .expect("handshake");
    let connection = tokio::spawn(connection);
    // Taken: the connection is still running when it is handed over.
    let call = sender.send_request(hyper::Request::new(String::new()));
    tokio::task::yield_now().await;
    drop(theirs);
    let lost = call.await.expect_err("lost with its connection");
    let ended = connection.await;
    drop(ended);
    let status = tonic::Status::from_error(Box::new(lost));
    assert!(!never_sent(&status), "it may have been sent: {status:?}");
    assert!(
        !never_sent(&tonic::Status::cancelled("operation was canceled")),
        "a CANCELLED alone proves nothing"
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
