use std::pin::Pin;
use std::time::Duration;

use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};

use super::*;
use crate::proto::common::{PropertyValue, property_value::Value as Wire};
use crate::proto::query::{
    ExecuteCypherRequest, ExecuteCypherResponse, Row, cypher_service_client::CypherServiceClient,
};
use crate::proto::session::{
    ClientFrame, ServerFrame, session_service_client::SessionServiceClient,
};

/// The plain-text calls to `endpoint`, nothing connected yet.
fn plain(endpoint: &str) -> Connection {
    Connection::lazy(endpoint, &Security::Plaintext).unwrap()
}

/// A client's security never admits the other kind of endpoint: a TLS
/// client refuses an `http` endpoint, a plain-text client an `https` one,
/// and neither takes another scheme. Bug prevented: a member named with
/// `http` among TLS endpoints was reached in plain text, so a routed read
/// left the protection the client was built with.
#[test]
fn a_clients_security_admits_only_its_own_endpoints() {
    let config = Arc::new(
        rustls::ClientConfig::builder_with_provider(Arc::new(
            sid_crypto::tls::rustcrypto::provider(),
        ))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_root_certificates(rustls::RootCertStore::empty())
        .with_no_client_auth(),
    );
    let tls = Security::Tls(config);
    assert!(Connection::lazy("https://db.example:7080", &tls).is_ok());
    assert!(Connection::lazy("http://db.example:7080", &Security::Plaintext).is_ok());
    for (endpoint, security) in [
        ("http://db.example:7080", &tls),
        ("https://db.example:7080", &Security::Plaintext),
        ("ftp://db.example:7080", &tls),
    ] {
        assert!(
            matches!(
                Connection::lazy(endpoint, security),
                Err(crate::ClientError::InvalidEndpoint(_))
            ),
            "{endpoint} under {security:?} was admitted"
        );
    }
}

/// A statement member: it answers a statement with its length in bytes, and
/// holds the statement `hold` until the call goes away, saying when it starts
/// holding it and when the call went away.
#[derive(Clone)]
struct Member {
    holding: tokio::sync::mpsc::UnboundedSender<()>,
    released: tokio::sync::mpsc::UnboundedSender<()>,
}

/// Says the held call went away when the handler holding it is dropped.
struct Released(tokio::sync::mpsc::UnboundedSender<()>);

impl Drop for Released {
    fn drop(&mut self) {
        let _sent = self.0.send(());
    }
}

impl tonic::server::NamedService for Member {
    const NAME: &str = "coordinode.v1.query.CypherService";
}

impl tonic::server::UnaryService<ExecuteCypherRequest> for Member {
    type Response = ExecuteCypherResponse;
    type Future = tonic::codegen::BoxFuture<tonic::Response<Self::Response>, tonic::Status>;

    fn call(&mut self, request: tonic::Request<ExecuteCypherRequest>) -> Self::Future {
        let query = request.into_inner().query;
        let released = Released(self.released.clone());
        let holding = self.holding.clone();
        Box::pin(async move {
            if query == "hold" {
                let _held = released;
                let _sent = holding.send(());
                std::future::pending::<()>().await;
            }
            let len = i64::try_from(query.len()).unwrap_or(i64::MAX);
            Ok(tonic::Response::new(ExecuteCypherResponse {
                columns: vec!["len".to_owned()],
                rows: vec![Row {
                    values: vec![PropertyValue {
                        value: Some(Wire::IntValue(len)),
                    }],
                }],
                stats: None,
            }))
        })
    }
}

impl tonic::codegen::Service<Request<tonic::body::Body>> for Member {
    type Response = Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future = tonic::codegen::BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: Request<tonic::body::Body>) -> Self::Future {
        let member = self.clone();
        Box::pin(async move {
            let mut grpc = tonic::server::Grpc::new(tonic_prost::ProstCodec::default());
            Ok(grpc.unary(member, request).await)
        })
    }
}

/// A session that answers each frame with one of the same request id, as
/// soon as it arrives, and reports once its client's side ends what it
/// received and how that side ended.
#[derive(Clone)]
struct Echo {
    seen: tokio::sync::mpsc::UnboundedSender<SessionSeen>,
}

/// What a session received before its client's side ended.
#[derive(Debug)]
struct SessionSeen {
    /// The request ids of the frames received, in order.
    ids: Vec<u64>,
    /// Whether the client's side ended cleanly (END_STREAM), not in error.
    clean: bool,
}

type Frames = Pin<Box<dyn tokio_stream::Stream<Item = Result<ServerFrame, tonic::Status>> + Send>>;

impl tonic::server::NamedService for Echo {
    const NAME: &str = "coordinode.v1.session.SessionService";
}

impl tonic::server::StreamingService<ClientFrame> for Echo {
    type Response = ServerFrame;
    type ResponseStream = Frames;
    type Future = tonic::codegen::BoxFuture<tonic::Response<Frames>, tonic::Status>;

    fn call(&mut self, request: tonic::Request<tonic::Streaming<ClientFrame>>) -> Self::Future {
        let mut inbound = request.into_inner();
        let seen = self.seen.clone();
        Box::pin(async move {
            let (out, answers) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let mut ids = Vec::new();
                let clean = loop {
                    match inbound.message().await {
                        Ok(Some(frame)) => {
                            ids.push(frame.request_id);
                            let answer = ServerFrame {
                                request_id: frame.request_id,
                                ..Default::default()
                            };
                            // The client may have gone; the report still goes.
                            let _sent = out.send(Ok(answer)).await;
                        }
                        Ok(None) => break true,
                        Err(_) => break false,
                    }
                };
                let _sent = seen.send(SessionSeen { ids, clean });
            });
            Ok(tonic::Response::new(
                Box::pin(ReceiverStream::new(answers)) as Frames
            ))
        })
    }
}

impl tonic::codegen::Service<Request<tonic::body::Body>> for Echo {
    type Response = Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future = tonic::codegen::BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: Request<tonic::body::Body>) -> Self::Future {
        let echo = self.clone();
        Box::pin(async move {
            let mut grpc = tonic::server::Grpc::new(tonic_prost::ProstCodec::default());
            Ok(grpc.streaming(echo, request).await)
        })
    }
}

/// A server of both services: its endpoint, what says a statement is held and
/// that a held statement went away, and what each session received.
struct Served {
    endpoint: String,
    holding: tokio::sync::mpsc::UnboundedReceiver<()>,
    went_away: tokio::sync::mpsc::UnboundedReceiver<()>,
    sessions: tokio::sync::mpsc::UnboundedReceiver<SessionSeen>,
}

/// Serve both services on a fresh port whose streams take `window` bytes
/// before a window update.
async fn serve(window: u32) -> Served {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (holds, holding) = tokio::sync::mpsc::unbounded_channel();
    let (released, went_away) = tokio::sync::mpsc::unbounded_channel();
    let (seen, sessions) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(
        tonic::transport::Server::builder()
            .initial_stream_window_size(window)
            .add_service(Member {
                holding: holds,
                released,
            })
            .add_service(Echo { seen })
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    Served {
        endpoint,
        holding,
        went_away,
        sessions,
    }
}

/// A session frame with a statement `len` bytes long.
fn frame(request_id: u64, len: usize) -> ClientFrame {
    ClientFrame {
        request_id,
        op: Some(crate::proto::session::client_frame::Op::Execute(
            crate::proto::session::Execute {
                query: "x".repeat(len),
                ..Default::default()
            },
        )),
    }
}

fn statement(query: impl Into<String>) -> ExecuteCypherRequest {
    ExecuteCypherRequest {
        query: query.into(),
        ..Default::default()
    }
}

/// The length the member answered.
fn answered_len(answer: &ExecuteCypherResponse) -> i64 {
    match answer.rows[0].values[0].value {
        Some(Wire::IntValue(len)) => len,
        ref other => panic!("not a length: {other:?}"),
    }
}

/// One HTTP/2 frame a write carried: its type, flags, stream and the write
/// it ended in.
#[derive(Debug)]
struct WrittenFrame {
    kind: u8,
    flags: u8,
    stream: u32,
    write: usize,
}

/// The frames of the client's writes, each with the write it ended in.
fn frames_of(writes: &[Vec<u8>]) -> Vec<WrittenFrame> {
    const PREFACE: &[u8] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
    let mut bytes = Vec::new();
    let mut ends = Vec::new();
    for write in writes {
        bytes.extend_from_slice(write);
        ends.push(bytes.len());
    }
    let mut at = if bytes.starts_with(PREFACE) {
        PREFACE.len()
    } else {
        0
    };
    let mut frames = Vec::new();
    while at + 9 <= bytes.len() {
        let len = usize::from(bytes[at]) << 16
            | usize::from(bytes[at + 1]) << 8
            | usize::from(bytes[at + 2]);
        let stream =
            u32::from_be_bytes([bytes[at + 5], bytes[at + 6], bytes[at + 7], bytes[at + 8]])
                & 0x7fff_ffff;
        let end = at + 9 + len;
        let write = ends.iter().position(|&e| end <= e).unwrap_or(ends.len());
        frames.push(WrittenFrame {
            kind: bytes[at + 3],
            flags: bytes[at + 4],
            stream,
            write,
        });
        at = end;
    }
    frames
}

/// A ready unary message leaves in the same socket write as its headers,
/// END_STREAM on it, on a warm connection driven by other worker threads,
/// call after call: the connection never writes the headers alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_ready_unary_message_leaves_with_its_headers_in_one_write() {
    let served = serve(65_535).await;
    let connection = plain(&served.endpoint);
    let mut client = CypherServiceClient::new(connection.clone());
    // Warm: connected, settings exchanged.
    client.execute_cypher(statement("warm")).await.unwrap();
    // Each call lets the connection take its turn right after the headers
    // are queued, the turn on which they would otherwise leave alone.
    connection.await_writer_between_frames();
    for round in 0..200 {
        connection.take_written();
        let answer = client.execute_cypher(statement("RETURN 1")).await.unwrap();
        assert_eq!(answered_len(answer.get_ref()), 8);
        let frames = frames_of(&connection.take_written());
        let headers = frames
            .iter()
            .find(|f| f.kind == 0x1 && f.stream % 2 == 1)
            .unwrap_or_else(|| panic!("round {round}: no request headers in {frames:?}"));
        let data = frames
            .iter()
            .find(|f| f.kind == 0x0 && f.stream == headers.stream)
            .unwrap_or_else(|| panic!("round {round}: no request data in {frames:?}"));
        assert_eq!(
            data.flags & 0x1,
            0x1,
            "round {round}: the message ends the stream"
        );
        assert_eq!(
            headers.write, data.write,
            "round {round}: headers and message in one write: {frames:?}"
        );
    }
}

/// A message larger than the stream's window is sent as the peer's window
/// admits it, whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_message_larger_than_the_window_goes_as_the_window_admits() {
    let served = serve(65_535).await;
    let mut client = CypherServiceClient::new(plain(&served.endpoint));
    let big = "x".repeat(300_000);
    let answer = client.execute_cypher(statement(big)).await.unwrap();
    assert_eq!(answered_len(answer.get_ref()), 300_000);
}

/// A call dropped before its answer resets its stream: the server stops the
/// held statement. The call is dropped only once the server holds it, so a
/// slow connect cannot drop it before there is a stream to reset.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_dropped_before_its_answer_resets_its_stream() {
    let mut served = serve(65_535).await;
    let mut client = CypherServiceClient::new(plain(&served.endpoint));
    let held = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            answer = client.execute_cypher(statement("hold")) => {
                panic!("the held call has no answer: {answer:?}")
            }
            holding = served.holding.recv() => holding,
        }
    });
    // Leaving the select drops the call while the server holds it.
    held.await
        .expect("the server holds the statement")
        .expect("the member is up");
    tokio::time::timeout(Duration::from_secs(5), served.went_away.recv())
        .await
        .expect("the server stopped the held statement")
        .expect("the member is up");
}

/// A session runs both ways at once: each frame is answered before the next
/// is sent, on one stream.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_session_stream_runs_both_ways_at_once() {
    let served = serve(65_535).await;
    let mut client = SessionServiceClient::new(plain(&served.endpoint));
    let (out, frames) = tokio::sync::mpsc::channel(1);
    let mut answers = client
        .session(ReceiverStream::new(frames))
        .await
        .unwrap()
        .into_inner();
    for request_id in 1..=3 {
        out.send(ClientFrame {
            request_id,
            ..Default::default()
        })
        .await
        .unwrap();
        let answer = tokio::time::timeout(Duration::from_secs(5), answers.message())
            .await
            .expect("answered while the stream stays open")
            .unwrap()
            .expect("a frame");
        assert_eq!(answer.request_id, request_id);
    }
    drop(out);
    assert!(
        answers.message().await.unwrap().is_none(),
        "the session ends with the client's side"
    );
}

/// A client whose session's answers ended opens another for its next call,
/// though the transport still holds the ended one's outbound side. Bug
/// prevented: the ended session passed for an open one and was used again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_opens_another_session_once_its_answers_ended() {
    use crate::session::SessionLink;

    let served = serve(65_535).await;
    let mut client = crate::CoordinodeClient::connect(&served.endpoint)
        .await
        .unwrap();
    let (out, _held) = tokio::sync::mpsc::channel(4);
    let ended = SessionLink::start(out, tokio_stream::pending());
    client.session = Some(Arc::clone(&ended));
    let reused = client.session().await.unwrap();
    assert!(
        Arc::ptr_eq(&reused, &ended),
        "an open session is used again"
    );

    let (out, _held) = tokio::sync::mpsc::channel(4);
    let (answers, inbound) = tokio::sync::mpsc::channel(1);
    let ended = SessionLink::start(out, ReceiverStream::new(inbound));
    let (_id, mut waiting) = ended.request(1).unwrap();
    drop(answers);
    assert!(waiting.recv().await.is_none(), "its reader has ended");
    client.session = Some(Arc::clone(&ended));

    let next = client.session().await.unwrap();
    assert!(!Arc::ptr_eq(&next, &ended), "the ended session is reused");
    let answered = tokio::time::timeout(
        Duration::from_secs(5),
        next.call(crate::proto::session::client_frame::Op::Cancel(
            Default::default(),
        )),
    )
    .await
    .expect("the new session answers");
    assert!(answered.is_ok(), "{answered:?}");
}

/// Two frames ready before the stream opens, the first larger than the
/// encoder's yield threshold so they arrive as two body frames, both reach
/// the server once and in order, and the stream ends cleanly after them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn frames_ready_before_the_stream_opens_each_arrive_once_in_order() {
    let mut served = serve(65_535).await;
    let mut client = SessionServiceClient::new(plain(&served.endpoint));
    let (out, frames) = tokio::sync::mpsc::channel(2);
    out.send(frame(1, 40_000)).await.unwrap();
    out.send(frame(2, 10)).await.unwrap();
    drop(out);
    let mut answers = client
        .session(ReceiverStream::new(frames))
        .await
        .unwrap()
        .into_inner();
    let mut answered = Vec::new();
    while let Some(answer) = tokio::time::timeout(Duration::from_secs(5), answers.message())
        .await
        .expect("the session answers and ends")
        .unwrap()
    {
        answered.push(answer.request_id);
    }
    assert_eq!(answered, vec![1, 2], "each frame answered once, in order");
    let seen = tokio::time::timeout(Duration::from_secs(5), served.sessions.recv())
        .await
        .expect("the server saw the session end")
        .expect("a report");
    assert_eq!(seen.ids, vec![1, 2]);
    assert!(seen.clean, "ended by END_STREAM after both frames");
}

/// A body whose second frame, ready right after the first, fails before
/// anything of the request was sent ends the call at once with the body's
/// own status: no stream is opened for a part of it, and no window (here one
/// too small for the first frame) is waited for.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_body_failing_before_anything_is_sent_ends_with_its_status() {
    let mut served = serve(1_024).await;
    let connection = plain(&served.endpoint);
    // The second frame is larger than the client lets a message be: its
    // encoding fails.
    let mut client =
        SessionServiceClient::new(connection.clone()).max_encoding_message_size(45_000);
    let (out, frames) = tokio::sync::mpsc::channel(2);
    out.send(frame(1, 40_000)).await.unwrap();
    out.send(frame(2, 50_000)).await.unwrap();
    drop(out);
    let failed = tokio::time::timeout(
        Duration::from_secs(5),
        client.session(ReceiverStream::new(frames)),
    )
    .await
    .expect("refused without waiting for window")
    .expect_err("the body's own failure");
    assert_eq!(failed.code(), tonic::Code::OutOfRange, "{failed:?}");

    // The next session on the same connection is the first the server sees.
    let mut client = SessionServiceClient::new(connection);
    let (out, frames) = tokio::sync::mpsc::channel(1);
    out.send(frame(7, 10)).await.unwrap();
    drop(out);
    let mut answers = client
        .session(ReceiverStream::new(frames))
        .await
        .unwrap()
        .into_inner();
    while answers.message().await.unwrap().is_some() {}
    let seen = tokio::time::timeout(Duration::from_secs(5), served.sessions.recv())
        .await
        .expect("the server saw a session")
        .expect("a report");
    assert_eq!(
        seen.ids,
        vec![7],
        "no stream was opened for the failed body"
    );
    assert!(seen.clean);
}

/// An endpoint is reached at its host and port: one naming no port on its
/// scheme's default, 80 for `http` and 443 for `https`, and an IPv6 literal
/// without its brackets.
#[test]
fn an_endpoint_is_reached_at_its_host_and_port() {
    let at = |scheme: &Scheme, authority: &'static str| {
        let authority = Authority::from_static(authority);
        let (host, port) = socket_address(scheme, &authority);
        (host.to_owned(), port)
    };
    let (http, https) = (Scheme::HTTP, Scheme::HTTPS);
    assert_eq!(at(&http, "db.example"), ("db.example".to_owned(), 80));
    assert_eq!(at(&https, "db.example"), ("db.example".to_owned(), 443));
    assert_eq!(
        at(&https, "db.example:7080"),
        ("db.example".to_owned(), 7080)
    );
    assert_eq!(at(&http, "[::1]:7080"), ("::1".to_owned(), 7080));
    assert_eq!(at(&https, "[::1]"), ("::1".to_owned(), 443));
}

/// A call to an IPv6 endpoint is answered.
#[tokio::test]
async fn a_call_to_an_ipv6_endpoint_is_answered() {
    let Ok(listener) = tokio::net::TcpListener::bind("[::1]:0").await else {
        // A host without IPv6 loopback has nothing to reach.
        return;
    };
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (holding, _holds) = tokio::sync::mpsc::unbounded_channel();
    let (released, _went_away) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(Member { holding, released })
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let mut client = CypherServiceClient::new(plain(&endpoint));
    let answer = client.execute_cypher(statement("RETURN 1")).await.unwrap();
    assert_eq!(answered_len(answer.get_ref()), 8);
}

/// A call to an endpoint that cannot be connected to never left: it ends
/// UNAVAILABLE, and the client may send it elsewhere.
#[tokio::test]
async fn a_call_no_connection_took_was_never_sent() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    let mut client = CypherServiceClient::new(plain(&endpoint));
    let status = client
        .execute_cypher(statement("RETURN 1"))
        .await
        .unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert!(crate::never_sent(&status), "{status:?}");
}

/// A call whose connection is lost after the server received it may have
/// run there: its failure is not taken as proof that nothing was sent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_lost_after_the_server_took_it_may_have_been_sent() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (received, arrived) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        let mut connection = h2::server::handshake(socket).await.unwrap();
        if let Some(Ok(request)) = connection.accept().await {
            let _sent = received.send(());
            // The connection goes with the request unanswered.
            drop(request);
        }
    });
    let mut client = CypherServiceClient::new(plain(&endpoint));
    let status = client
        .execute_cypher(statement("RETURN 1"))
        .await
        .unwrap_err();
    arrived.await.expect("the server took the request");
    assert!(!crate::never_sent(&status), "{status:?}");
    assert!(
        !crate::never_sent(&tonic::Status::cancelled("operation was canceled")),
        "a CANCELLED alone proves nothing"
    );
}
