//! coordinode-client causal session API integration tests.
//!
//! These tests exercise the `coordinode-client` Rust driver's causal session
//! API against a real `coordinode` binary. They verify that:
//!
//!   - `execute_causal_write` returns the write's commit time as its
//!     `CausalToken`, from the statement's receipt.
//!   - A causal read bounded by it observes the write, and returns a token
//!     no earlier than the one it was given (monotonic reads).
//!   - A bound the server cannot meet is refused as not ready.
//!
//! ## Running
//!
//! ```bash
//! cargo build -p coordinode-server
//! cargo nextest run -p coordinode-integration --test client
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_client::{CausalToken, CoordinodeClient, Value};
use coordinode_integration::harness::CoordinodeProcess;

// ── Causal session API round-trip ─────────────────────────────────────────────

/// `execute_causal_write` sends the write with MAJORITY concern and returns
/// its commit time as a `CausalToken`; a causal read bounded by it returns
/// the written node.
#[tokio::test]
async fn causal_write_returns_token_and_causal_read_sees_write() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        // Causal write: CREATE a node with a unique marker.
        let mut client = causal_client(&server).await;
        let (rows, token) = client
            .execute_causal_write(
                "CREATE (n:CausalTest {marker: 'causal_round_trip'}) RETURN n.marker AS m",
            )
            .await
            .expect("causal write must succeed");

        // The write returns the projected column.
        assert_eq!(rows.len(), 1, "expected 1 row from CREATE...RETURN");
        let marker_val = rows[0].get("m").expect("column 'm' must be present");
        assert_eq!(
            *marker_val,
            Value::String("causal_round_trip".into()),
            "returned marker must match"
        );

        // The token is the write's commit timestamp, never zero.
        assert!(
            token.as_u64() > 0,
            "CausalToken must be the write's commit time, got {token:?}"
        );

        // Causal read: bounded by the token, must observe the write we just made.
        let (read_rows, after_read) = client
            .execute_causal_read(
                "MATCH (n:CausalTest {marker: 'causal_round_trip'}) RETURN n.marker AS m",
                token,
            )
            .await
            .expect("causal read must succeed");

        assert_eq!(
            read_rows.len(),
            1,
            "causal read must find the node written before the token"
        );
        assert_eq!(
            read_rows[0].get("m").expect("column 'm'"),
            &Value::String("causal_round_trip".into()),
        );
        // Monotonic reads: the session's token never goes back, and the read's
        // own view is at or after the write it observed.
        assert!(
            after_read >= token,
            "a causal read never lowers the session's token: {after_read:?} < {token:?}"
        );
    }
    server.stop().await;
}

/// The session's token after a read is that read's view, which the next
/// causal read is bounded by: a second read observes everything the first
/// one saw.
#[tokio::test]
async fn causal_reads_are_monotonic() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = causal_client(&server).await;

        let (_, written) = client
            .execute_causal_write("CREATE (n:Monotonic {v: 1})")
            .await
            .expect("write");
        let (first, after_first) = client
            .execute_causal_read("MATCH (n:Monotonic) RETURN count(n) AS c", written)
            .await
            .expect("first read");
        let (second, after_second) = client
            .execute_causal_read("MATCH (n:Monotonic) RETURN count(n) AS c", after_first)
            .await
            .expect("second read");
        assert_eq!(first, second, "the second read sees what the first saw");
        assert!(after_second >= after_first, "the token never goes back");
    }
    server.stop().await;
}

/// A token past anything this server committed (another database's clock,
/// a fabricated value) is never answered from before its bound: a client
/// built for immediate reads is refused as not ready at once, and an
/// ordinary one waits out its statement time and ends with
/// DEADLINE_EXCEEDED.
#[tokio::test]
async fn a_token_from_another_clock_is_refused_as_not_ready() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut immediate = CoordinodeClient::builder(server.endpoint())
            .namespace(coordinode_integration::harness::NAMESPACE)
            .immediate_reads()
            .build()
            .await
            .expect("connect coordinode-client");
        let err = immediate
            .execute_causal_read("MATCH (n) RETURN n LIMIT 1", CausalToken::from(u64::MAX))
            .await
            .expect_err("a bound never met here");
        let status = err.server().expect("a server refusal");
        assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
        assert_eq!(
            status.reason(),
            Some(coordinode_client::Reason::ReadNotReady),
            "{status:?}"
        );

        let mut ordinary = CoordinodeClient::builder(server.endpoint())
            .namespace(coordinode_integration::harness::NAMESPACE)
            .statement_timeout(std::time::Duration::from_millis(300))
            .build()
            .await
            .expect("connect coordinode-client");
        let err = ordinary
            .execute_causal_read("MATCH (n) RETURN n LIMIT 1", CausalToken::from(u64::MAX))
            .await
            .expect_err("a bound never met here");
        let status = err.server().expect("a server refusal");
        assert_eq!(status.code(), tonic::Code::DeadlineExceeded, "{status:?}");
    }
    server.stop().await;
}

/// The unary transport keeps the same readiness contract as the session: an
/// immediate read is refused at once, and an ordinary read waits out the
/// client's statement time.
#[tokio::test]
async fn the_unary_transport_keeps_readiness_and_the_statement_time() {
    let server = CoordinodeProcess::start().await;
    let unary = |builder: coordinode_client::CoordinodeClientBuilder| {
        builder
            .namespace(coordinode_integration::harness::NAMESPACE)
            .transport(coordinode_client::Transport::Unary)
    };
    let never = CausalToken::from(u64::MAX);

    let mut immediate = unary(CoordinodeClient::builder(server.endpoint()))
        .immediate_reads()
        .build()
        .await
        .expect("connect");
    let err = bounded_call(immediate.execute_causal_read("MATCH (n) RETURN n LIMIT 1", never))
        .await
        .expect_err("a bound never met here");
    assert_eq!(
        err.server().and_then(|s| s.reason()),
        Some(coordinode_client::Reason::ReadNotReady),
        "{err:?}"
    );

    let mut ordinary = unary(CoordinodeClient::builder(server.endpoint()))
        .statement_timeout(std::time::Duration::from_millis(300))
        .build()
        .await
        .expect("connect");
    let err = bounded_call(ordinary.execute_causal_read("MATCH (n) RETURN n LIMIT 1", never))
        .await
        .expect_err("a bound never met here");
    assert_eq!(
        err.server().map(|s| s.code()),
        Some(tonic::Code::DeadlineExceeded),
        "{err:?}"
    );
    server.stop().await;
}

/// A read this client routes itself (a preference that lets a follower
/// serve it, with endpoints to choose from) carries the client's statement
/// time like every other call: the server's own limit never replaces it.
#[tokio::test]
async fn a_routed_read_keeps_the_clients_statement_time() {
    let server = CoordinodeProcess::start().await;
    let limit = std::time::Duration::from_millis(300);
    let mut client = CoordinodeClient::builder(server.endpoint())
        .namespace(coordinode_integration::harness::NAMESPACE)
        .endpoints([server.endpoint()])
        .statement_timeout(limit)
        .build()
        .await
        .expect("connect");
    assert!(
        !client.endpoints_by_latency().is_empty(),
        "the client routes reads itself"
    );
    let started = std::time::Instant::now();
    let err = bounded_call(client.execute_causal_read_with_preference(
        "MATCH (n) RETURN n LIMIT 1",
        std::collections::HashMap::new(),
        CausalToken::from(u64::MAX),
        coordinode_client::ReadPreference::Nearest,
    ))
    .await
    .expect_err("a bound never met here");
    assert_eq!(
        err.server().map(|s| s.code()),
        Some(tonic::Code::DeadlineExceeded),
        "{err:?}"
    );
    assert!(started.elapsed() >= limit, "{:?}", started.elapsed());
    server.stop().await;
}

/// A transaction begun under a causal bound keeps the client's settings: an
/// immediate client's first statement is refused as not ready at once, and
/// an ordinary client's first statement ends with its statement time, the
/// bound never met.
#[tokio::test]
async fn a_transaction_keeps_the_clients_readiness_and_statement_time() {
    let server = CoordinodeProcess::start().await;
    let begin_never = coordinode_client::BeginOptions {
        after: Some(CausalToken::from(u64::MAX)),
        ..Default::default()
    };
    let first = |client: CoordinodeClient| {
        let options = begin_never.clone();
        async move {
            let mut client = client;
            let mut tx = client.begin_with(options).await.expect("begin");
            bounded_call(tx.execute("MATCH (n) RETURN n LIMIT 1")).await
        }
    };

    let immediate = CoordinodeClient::builder(server.endpoint())
        .namespace(coordinode_integration::harness::NAMESPACE)
        .immediate_reads()
        .build()
        .await
        .expect("connect");
    let err = first(immediate).await.expect_err("a bound never met here");
    assert_eq!(
        err.server().and_then(|s| s.reason()),
        Some(coordinode_client::Reason::ReadNotReady),
        "{err:?}"
    );

    let limit = std::time::Duration::from_millis(300);
    let ordinary = CoordinodeClient::builder(server.endpoint())
        .namespace(coordinode_integration::harness::NAMESPACE)
        .statement_timeout(limit)
        .build()
        .await
        .expect("connect");
    let started = std::time::Instant::now();
    let err = first(ordinary).await.expect_err("a bound never met here");
    assert_eq!(
        err.server().map(|s| s.code()),
        Some(tonic::Code::DeadlineExceeded),
        "{err:?}"
    );
    assert!(started.elapsed() >= limit, "{:?}", started.elapsed());
    server.stop().await;
}

/// A transaction that wrote nothing leaves its session readable, for a client
/// with default settings: the receipt of such a commit is what its view saw,
/// a point the member closes, so the session bound it raises is met and the
/// next read is answered at once. Committed with no statements (the caller
/// whose every write was refused before the commit), with and without a
/// client operation; and after reading a marker in the transaction, the
/// session reads the same marker with the same value after the commit.
#[tokio::test]
async fn an_empty_commit_leaves_its_session_readable() {
    let server = CoordinodeProcess::start().await;
    for (case, reads, bound) in [
        ("no statements", false, false),
        ("no statements, an operation", false, true),
        ("a read", true, false),
    ] {
        let mut client = named_client(&server).await;
        let key = format!("empty-commit-{}", case.replace([' ', ','], "-"));
        let params =
            || std::collections::HashMap::from([("key".to_owned(), Value::String(key.clone()))]);
        let marker = "MATCH (p:EmptyCommitProbe {key: $key}) RETURN p.value AS value";
        client
            .execute_cypher_with_params(
                "CREATE (:EmptyCommitProbe {key: $key, value: $key})",
                params(),
            )
            .await
            .expect("a write before the commit");
        let mut options = coordinode_client::BeginOptions::default();
        if bound {
            let issuer = client
                .enroll_issuer(*b"empty-commit-001", None)
                .await
                .expect("enroll");
            options.operation = Some(issuer.allocate().expect("allocate"));
        }
        let mut tx = client.begin_with(options).await.expect("begin");
        let seen = if reads {
            tx.execute_with_params(marker, params())
                .await
                .expect("a read in the transaction")
        } else {
            Vec::new()
        };
        tx.commit(coordinode_client::CommitOptions::default())
            .await
            .expect("a commit without writes succeeds");
        let after = bounded_call(client.execute_cypher_with_params(marker, params()))
            .await
            .unwrap_or_else(|e| panic!("{case}: the session reads after the commit: {e}"));
        let value = |rows: &[coordinode_client::Row]| {
            rows.iter()
                .map(|row| row.get("value").cloned())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            value(&after),
            vec![Some(Value::String(key.clone()))],
            "{case}: the session reads its own write, once"
        );
        if reads {
            assert_eq!(
                value(&seen),
                value(&after),
                "{case}: the marker read in the transaction"
            );
        }
    }
    server.stop().await;
}

/// `call`, failed as a client error if it has not ended within ten seconds:
/// longer than every limit these tests set, shorter than any the server
/// would apply in their place.
async fn bounded_call<T>(
    call: impl std::future::Future<Output = Result<T, coordinode_client::ClientError>>,
) -> Result<T, coordinode_client::ClientError> {
    tokio::time::timeout(std::time::Duration::from_secs(10), call)
        .await
        .unwrap_or_else(|_| {
            Err(coordinode_client::ClientError::InvalidArgument(
                "no answer within ten seconds: a limit the client set was not applied".into(),
            ))
        })
}

/// A client working in the server's namespace.
async fn named_client(server: &CoordinodeProcess) -> CoordinodeClient {
    CoordinodeClient::builder(server.endpoint())
        .namespace(coordinode_integration::harness::NAMESPACE)
        .build()
        .await
        .expect("connect coordinode-client")
}

/// A client for causal reads, which wait for the member to catch up with
/// their bound within the statement time.
async fn causal_client(server: &CoordinodeProcess) -> CoordinodeClient {
    CoordinodeClient::builder(server.endpoint())
        .namespace(coordinode_integration::harness::NAMESPACE)
        .build()
        .await
        .expect("connect coordinode-client")
}

/// `execute_causal_write_with_params` exercises the parameterised variant.
/// Verifies that parameters are correctly forwarded through the causal write path.
#[tokio::test]
async fn causal_write_with_params_round_trip() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = causal_client(&server).await;

        let mut params = std::collections::HashMap::new();
        params.insert("id".to_string(), Value::Int(8901));

        let (rows, token) = client
            .execute_causal_write_with_params(
                "CREATE (n:CausalParam {id: $id}) RETURN n.id AS id",
                params,
            )
            .await
            .expect("causal write with params must succeed");

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get("id").expect("column 'id'"), &Value::Int(8901));
        assert!(token.as_u64() > 0, "token must be non-zero");

        // Read back with params.
        let mut read_params = std::collections::HashMap::new();
        read_params.insert("id".to_string(), Value::Int(8901));

        let (read_rows, _) = client
            .execute_causal_read_with_params(
                "MATCH (n:CausalParam {id: $id}) RETURN n.id AS id",
                read_params,
                token,
            )
            .await
            .expect("causal read with params must succeed");

        assert_eq!(read_rows.len(), 1);
        assert_eq!(
            read_rows[0].get("id").expect("column 'id'"),
            &Value::Int(8901)
        );
    }
    server.stop().await;
}

/// A linearizable read of one client sees what another client wrote and had
/// answered before it, with no token handed between them, and its token
/// joins the reader's session.
#[tokio::test]
async fn a_linearizable_read_sees_another_clients_answered_write() {
    let server = CoordinodeProcess::start().await;
    {
        let mut writer = named_client(&server).await;
        let mut reader = named_client(&server).await;
        writer
            .execute_cypher("MERGE (:SeenByAnother {k: 1})")
            .await
            .expect("the write");
        let (rows, token) = reader
            .execute_linearizable_read(
                "MATCH (n:SeenByAnother) RETURN n.k AS k",
                std::collections::HashMap::new(),
            )
            .await
            .expect("the linearizable read");
        assert_eq!(
            rows.iter().map(|r| r.get("k").cloned()).collect::<Vec<_>>(),
            vec![Some(Value::Int(1))],
            "the other client's write"
        );
        assert!(token.as_u64() > 0, "the read's token");
        assert!(
            reader.causal_bookmark() >= token,
            "the token joins the session"
        );
    }
    server.stop().await;
}

/// The default token bounds nothing: the first read of a session that has
/// observed nothing is served at once, and returns a token of its own.
#[tokio::test]
async fn zero_token_causal_read_is_accepted() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = named_client(&server).await;

        let (rows, token) = client
            .execute_causal_read("MATCH (n) RETURN n LIMIT 0", CausalToken::default())
            .await
            .expect("zero-token causal read must succeed");

        // LIMIT 0 always returns empty rows regardless.
        assert!(rows.is_empty(), "LIMIT 0 must return no rows");
        assert!(token.as_u64() > 0, "the read reports the time it read at");
    }
    server.stop().await;
}

/// Creating a namespace that exists is refused with a typed reason the
/// caller branches on, naming the namespace; before, the client handed the
/// server's reason back as an unnamed string.
#[tokio::test]
async fn creating_a_namespace_that_exists_is_refused_typed() {
    let server = CoordinodeProcess::start().await;
    // The scenario's clients end with it, before the server is stopped.
    {
        let mut client = named_client(&server).await;
        client
            .execute_cypher("CREATE NAMESPACE twice_created")
            .await
            .expect("the first creation");
        let err = client
            .execute_cypher("CREATE NAMESPACE twice_created")
            .await
            .expect_err("the second creation is refused");
        assert_eq!(
            err.reason(),
            Some(coordinode_client::Reason::NamespaceExists),
            "{err}"
        );
        assert_eq!(
            err.server().and_then(|e| e.meta("namespace")),
            Some("twice_created")
        );
    }
    server.stop().await;
}
