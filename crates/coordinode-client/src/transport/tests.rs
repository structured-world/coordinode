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

/// A statement member: it answers a statement with its length in bytes, and
/// holds the statement `hold` until the call goes away, saying so then.
#[derive(Clone)]
struct Member {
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
    const NAME: &'static str = "coordinode.v1.query.CypherService";
}

impl tonic::server::UnaryService<ExecuteCypherRequest> for Member {
    type Response = ExecuteCypherResponse;
    type Future = tonic::codegen::BoxFuture<tonic::Response<Self::Response>, tonic::Status>;

    fn call(&mut self, request: tonic::Request<ExecuteCypherRequest>) -> Self::Future {
        let query = request.into_inner().query;
        let released = Released(self.released.clone());
        Box::pin(async move {
            if query == "hold" {
                let _held = released;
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
/// soon as it arrives.
#[derive(Clone)]
struct Echo;

type Frames = Pin<Box<dyn tokio_stream::Stream<Item = Result<ServerFrame, tonic::Status>> + Send>>;

impl tonic::server::NamedService for Echo {
    const NAME: &'static str = "coordinode.v1.session.SessionService";
}

impl tonic::server::StreamingService<ClientFrame> for Echo {
    type Response = ServerFrame;
    type ResponseStream = Frames;
    type Future = tonic::codegen::BoxFuture<tonic::Response<Frames>, tonic::Status>;

    fn call(&mut self, request: tonic::Request<tonic::Streaming<ClientFrame>>) -> Self::Future {
        let mut inbound = request.into_inner();
        Box::pin(async move {
            let (out, answers) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(frame)) = inbound.message().await {
                    let answer = ServerFrame {
                        request_id: frame.request_id,
                        ..Default::default()
                    };
                    if out.send(Ok(answer)).await.is_err() {
                        break;
                    }
                }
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
        Box::pin(async move {
            let mut grpc = tonic::server::Grpc::new(tonic_prost::ProstCodec::default());
            Ok(grpc.streaming(Echo, request).await)
        })
    }
}

/// Serve both services on a fresh port whose streams take `window` bytes
/// before a window update; the endpoint, and what says a held call went
/// away.
async fn serve(window: u32) -> (String, tokio::sync::mpsc::UnboundedReceiver<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (released, went_away) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(
        tonic::transport::Server::builder()
            .initial_stream_window_size(window)
            .add_service(Member { released })
            .add_service(Echo)
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    (endpoint, went_away)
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
    let (endpoint, _went_away) = serve(65_535).await;
    let connection = Connection::lazy(&endpoint).unwrap();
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
    let (endpoint, _went_away) = serve(65_535).await;
    let mut client = CypherServiceClient::new(Connection::lazy(&endpoint).unwrap());
    let big = "x".repeat(300_000);
    let answer = client.execute_cypher(statement(big)).await.unwrap();
    assert_eq!(answered_len(answer.get_ref()), 300_000);
}

/// A call dropped before its answer resets its stream: the server stops the
/// held statement.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_call_dropped_before_its_answer_resets_its_stream() {
    let (endpoint, mut went_away) = serve(65_535).await;
    let mut client = CypherServiceClient::new(Connection::lazy(&endpoint).unwrap());
    let call = tokio::time::timeout(
        Duration::from_millis(300),
        client.execute_cypher(statement("hold")),
    );
    assert!(call.await.is_err(), "the held call has no answer");
    tokio::time::timeout(Duration::from_secs(5), went_away.recv())
        .await
        .expect("the server stopped the held statement")
        .expect("the member is up");
}

/// A session runs both ways at once: each frame is answered before the next
/// is sent, on one stream.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_session_stream_runs_both_ways_at_once() {
    let (endpoint, _went_away) = serve(65_535).await;
    let mut client = SessionServiceClient::new(Connection::lazy(&endpoint).unwrap());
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

/// A call to an endpoint that cannot be connected to never left: it ends
/// UNAVAILABLE, and the client may send it elsewhere.
#[tokio::test]
async fn a_call_no_connection_took_was_never_sent() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    let mut client = CypherServiceClient::new(Connection::lazy(&endpoint).unwrap());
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
    let mut client = CypherServiceClient::new(Connection::lazy(&endpoint).unwrap());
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
