//! A read the client sends straight to the leader a forwarded answer named:
//! whatever the leader answers is the caller's answer and keeps the route;
//! only a leader the client cannot connect to sends the read once to the
//! endpoint the client would have used.
//!
//! The members are scripted gRPC services: each answers the client's probe
//! with its node id, answers reads as its script says, and keeps the reads
//! that reach it, so every assertion names the member a call went to and
//! what it carried.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use coordinode_client::{CausalToken, CoordinodeClient, ReadPreference, Reason, Value};
use coordinode_server::proto::{common, query, replication};
use coordinode_server::services::error_details::{self, status_with_reason};
use query::cypher_service_server::{CypherService, CypherServiceServer};
use tonic::{Code, Request, Response, Status};

const PROBE: &str = "RETURN 1";
const READ: &str = "MATCH (n:Doc {k: $k}) RETURN n.k AS k";
/// The causal bound every read names.
const BOUND: u64 = 7_000;

/// How a scripted member answers its next read.
enum Answer {
    /// One row, with the hop and leader headers a real member sets.
    Rows { hops: u8, leader: Option<u64> },
    /// A refusal, sent after the member received the read.
    Refuse(Status),
    /// No answer: the member says it received the read and then holds it.
    Hold(tokio::sync::oneshot::Sender<()>),
}

#[derive(Clone)]
struct Member {
    node: u64,
    script: Arc<parking_lot::Mutex<VecDeque<Answer>>>,
    /// Every read that reached this member.
    received: Arc<parking_lot::Mutex<Vec<query::ExecuteCypherRequest>>>,
}

impl Member {
    fn new(node: u64) -> Self {
        Self {
            node,
            script: Arc::default(),
            received: Arc::default(),
        }
    }

    /// Answer the next reads with `answers`, in turn.
    fn script(&self, answers: impl IntoIterator<Item = Answer>) {
        self.script.lock().extend(answers);
    }

    fn reads(&self) -> usize {
        self.received.lock().len()
    }

    /// The last read here carried the statement the client was asked for.
    fn assert_last_read_as_asked(&self) {
        let received = self.received.lock();
        let read = received.last().expect("a read");
        assert_eq!(read.query, READ);
        assert_eq!(
            read.parameters.get("k").and_then(|v| v.value.clone()),
            Some(common::property_value::Value::IntValue(5)),
            "the parameter"
        );
        let concern = read.read_concern.as_ref().expect("a read concern");
        assert_eq!(concern.after_ts, BOUND, "the causal bound");
        assert_eq!(
            concern.readiness,
            replication::Readiness::Immediate as i32,
            "refuse at once, as the client was built"
        );
        assert_eq!(
            read.read_preference,
            replication::ReadPreference::Nearest as i32
        );
    }

    fn rows(&self, hops: u8, leader: Option<u64>) -> Response<query::ExecuteCypherResponse> {
        let mut response = Response::new(query::ExecuteCypherResponse {
            columns: vec!["k".to_string()],
            rows: vec![query::Row {
                values: vec![common::PropertyValue {
                    value: Some(common::property_value::Value::IntValue(5)),
                }],
            }],
            stats: None,
        });
        let headers = response.metadata_mut();
        headers.insert("x-coordinode-node", self.node.to_string().parse().unwrap());
        headers.insert("x-coordinode-hops", hops.to_string().parse().unwrap());
        if let Some(leader) = leader {
            headers.insert("x-coordinode-leader", leader.to_string().parse().unwrap());
        }
        response
    }
}

#[tonic::async_trait]
impl CypherService for Member {
    async fn execute_cypher(
        &self,
        request: Request<query::ExecuteCypherRequest>,
    ) -> Result<Response<query::ExecuteCypherResponse>, Status> {
        let request = request.into_inner();
        if request.query == PROBE {
            return Ok(self.rows(0, None));
        }
        self.received.lock().push(request);
        let answer = self.script.lock().pop_front();
        match answer {
            Some(Answer::Rows { hops, leader }) => Ok(self.rows(hops, leader)),
            Some(Answer::Refuse(status)) => Err(status),
            Some(Answer::Hold(received)) => {
                let _ = received.send(());
                std::future::pending().await
            }
            None => Err(Status::internal(format!(
                "member {} has no read scripted",
                self.node
            ))),
        }
    }

    async fn explain_cypher(
        &self,
        _request: Request<query::ExplainCypherRequest>,
    ) -> Result<Response<query::ExplainCypherResponse>, Status> {
        Err(Status::unimplemented("not scripted"))
    }
}

/// Serve `member`, returning its port once it accepts connections.
async fn serve(member: Member) -> u16 {
    let port = coordinode_test_fixtures::alloc_port();
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(CypherServiceServer::new(member))
            .serve(addr),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .is_err()
    {
        assert!(Instant::now() < deadline, "port {port} accepts");
        tokio::task::yield_now().await;
    }
    port
}

/// A TCP relay in front of `upstream` whose path can be lost, as the path to
/// a member that went down is: its port stops accepting, and the connections
/// it carries are closed.
struct Relay {
    port: u16,
    cut: tokio::sync::watch::Sender<bool>,
    /// The task that owns the listener: ended, the port refuses.
    accept: Option<tokio::task::JoinHandle<()>>,
    /// Connections whose client has not closed its side yet.
    open: Arc<AtomicUsize>,
    closed: Arc<tokio::sync::Notify>,
}

impl Relay {
    /// Lose the path; returns once the port refuses and every client that
    /// was connected has closed its connection. A read the client sends
    /// after this may still be taken by its old connection's dispatcher, so
    /// nothing here says whether such a read was sent.
    async fn cut(&mut self) {
        self.cut.send_replace(true);
        // The listener goes first: a connection accepted before it did is
        // counted in `open` by then.
        if let Some(accept) = self.accept.take() {
            accept.await.expect("the accept task ends");
        }
        loop {
            let closed = self.closed.notified();
            if self.open.load(Ordering::SeqCst) == 0 {
                return;
            }
            closed.await;
        }
    }
}

async fn relay(upstream: u16) -> Relay {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let port = coordinode_test_fixtures::alloc_port();
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .unwrap();
    let (cut, watch) = tokio::sync::watch::channel(false);
    let open = Arc::new(AtomicUsize::new(0));
    let closed = Arc::new(tokio::sync::Notify::new());
    let mut relay = Relay {
        port,
        cut,
        accept: None,
        open: Arc::clone(&open),
        closed: Arc::clone(&closed),
    };
    relay.accept = Some(tokio::spawn(async move {
        let mut lost = watch.clone();
        loop {
            // Lost: the listener is dropped and the port refuses.
            let client = tokio::select! {
                accepted = listener.accept() => match accepted {
                    Ok((client, _)) => client,
                    Err(_) => break,
                },
                _ = lost.wait_for(|cut| *cut) => break,
            };
            let Ok(server) = tokio::net::TcpStream::connect(("127.0.0.1", upstream)).await else {
                continue;
            };
            open.fetch_add(1, Ordering::SeqCst);
            let (open, closed, mut lost) = (Arc::clone(&open), Arc::clone(&closed), watch.clone());
            tokio::spawn(async move {
                let (mut client_read, mut client_write) = client.into_split();
                let (mut server_read, mut server_write) = server.into_split();
                let up = async {
                    let mut buf = vec![0u8; 64 * 1024];
                    while let Ok(n) = client_read.read(&mut buf).await {
                        if n == 0 || server_write.write_all(&buf[..n]).await.is_err() {
                            break;
                        }
                    }
                };
                let down = async {
                    let mut buf = vec![0u8; 64 * 1024];
                    while let Ok(n) = server_read.read(&mut buf).await {
                        if n == 0 || client_write.write_all(&buf[..n]).await.is_err() {
                            break;
                        }
                    }
                };
                let lost_here = tokio::select! {
                    () = up => false,
                    () = down => false,
                    _ = lost.wait_for(|cut| *cut) => true,
                };
                if lost_here {
                    // The member's side goes away; the client learns it and
                    // closes its side, which ends this read.
                    // A client already gone has nothing left to close.
                    if client_write.shutdown().await.is_ok() {
                        let mut buf = [0u8; 1024];
                        while matches!(client_read.read(&mut buf).await, Ok(n) if n > 0) {}
                    }
                }
                open.fetch_sub(1, Ordering::SeqCst);
                closed.notify_waiters();
            });
        }
    }));
    relay
}

fn url(port: u16) -> String {
    format!("http://127.0.0.1:{port}")
}

/// A client of the two members served at the given ports, and what came with
/// each port: first the near member's, whose probe took less time and which
/// the client reads from, then the other's, which is to lead. Which of them
/// is nearer is the client's measurement, so the roles follow it.
async fn client<T>(members: [(u16, T); 2]) -> (CoordinodeClient, T, T) {
    let [(a, at_a), (b, at_b)] = members;
    let client = CoordinodeClient::builder(url(a))
        .endpoints([url(b)])
        .immediate_reads()
        .build()
        .await
        .unwrap();
    let order = client.endpoints_by_latency();
    if order == [url(a), url(b)] {
        (client, at_a, at_b)
    } else {
        assert_eq!(order, [url(b), url(a)], "both members answer the probe");
        (client, at_b, at_a)
    }
}

/// [`client`] of two members reached with nothing between.
async fn connected() -> (CoordinodeClient, Member, Member) {
    let (a, b) = (Member::new(3), Member::new(1));
    let ports = (serve(a.clone()).await, serve(b.clone()).await);
    client([(ports.0, a), (ports.1, b)]).await
}

async fn read(client: &mut CoordinodeClient) -> Result<usize, coordinode_client::ClientError> {
    client
        .execute_causal_read_with_preference(
            READ,
            HashMap::from([("k".to_string(), Value::Int(5))]),
            CausalToken::from(BOUND),
            ReadPreference::Nearest,
        )
        .await
        .map(|(rows, _)| rows.len())
}

fn served_after_a_hop_to(leader: &Member) -> Answer {
    Answer::Rows {
        hops: 1,
        leader: Some(leader.node),
    }
}

fn served_here() -> Answer {
    Answer::Rows {
        hops: 0,
        leader: None,
    }
}

/// The leader's typed refusal of a read sent straight to it (here: not ready
/// at once) is the answer: it reaches the caller with its reason, details
/// and retry delay, no second read is sent anywhere, and the next read goes
/// to the leader again.
#[tokio::test(flavor = "multi_thread")]
async fn a_typed_refusal_on_the_direct_route_is_the_answer_and_keeps_the_route() {
    let not_ready = status_with_reason(
        Code::Unavailable,
        "read not ready",
        error_details::Reason::ReadNotReady,
        [("requested_ts", BOUND.to_string())],
    );
    let (mut client, near, leader) = connected().await;
    near.script([served_after_a_hop_to(&leader)]);
    leader.script([Answer::Refuse(not_ready), served_here()]);

    // Served after a hop, naming the leader: later reads go straight there.
    assert_eq!(read(&mut client).await.unwrap(), 1);
    assert_eq!((near.reads(), leader.reads()), (1, 0));
    near.assert_last_read_as_asked();

    let refused = read(&mut client).await.expect_err("the leader's refusal");
    let server = refused.server().expect("a server refusal");
    assert_eq!(server.code(), Code::Unavailable, "{refused:?}");
    assert_eq!(refused.reason(), Some(Reason::ReadNotReady), "{refused:?}");
    assert_eq!(
        server.metadata().get("requested_ts"),
        Some(&BOUND.to_string()),
        "the refusal's details reach the caller"
    );
    assert_eq!(
        server.retry_delay(),
        Some(Duration::from_millis(50)),
        "and its retry delay"
    );
    assert_eq!(
        (near.reads(), leader.reads()),
        (1, 1),
        "one read, sent to the leader only"
    );
    leader.assert_last_read_as_asked();

    assert_eq!(read(&mut client).await.unwrap(), 1);
    assert_eq!(
        (near.reads(), leader.reads()),
        (1, 2),
        "the next read goes straight to the leader again"
    );
}

/// An UNAVAILABLE the leader returns without details, having received the
/// read, is its answer too: the client cannot know the read was not run
/// there, so it passes the answer on as it came and sends nothing else.
#[tokio::test(flavor = "multi_thread")]
async fn an_unavailable_answer_from_the_direct_route_is_the_answer() {
    let (mut client, near, leader) = connected().await;
    near.script([served_after_a_hop_to(&leader)]);
    leader.script([
        Answer::Refuse(Status::unavailable("stale read fence")),
        served_here(),
    ]);

    assert_eq!(read(&mut client).await.unwrap(), 1);
    assert_eq!((near.reads(), leader.reads()), (1, 0));
    let answered = read(&mut client).await.expect_err("the leader's answer");
    let server = answered.server().expect("a server answer");
    assert_eq!(
        (server.code(), server.message()),
        (Code::Unavailable, "stale read fence"),
        "{answered:?}"
    );
    assert_eq!((near.reads(), leader.reads()), (1, 1), "nothing sent again");

    assert_eq!(read(&mut client).await.unwrap(), 1);
    assert_eq!(
        (near.reads(), leader.reads()),
        (1, 2),
        "the next read goes straight to the leader again"
    );
}

/// The path to the leader is lost after the leader received the read: the
/// read may have run there, so its outcome is the caller's and it is sent
/// nowhere else. (A read whose leader cannot be connected to at all goes
/// once to the near member; the client's own tests cover that with a route
/// that never had a connection to take it.)
#[tokio::test(flavor = "multi_thread")]
async fn a_read_lost_after_the_leader_received_it_is_not_sent_again() {
    // Either member may turn out to be the one to lead: both paths can be cut.
    let (a, b) = (Member::new(3), Member::new(1));
    let path_a = relay(serve(a.clone()).await).await;
    let path_b = relay(serve(b.clone()).await).await;
    let members = [(path_a.port, (a, path_a)), (path_b.port, (b, path_b))];
    let (mut client, (near, _near_path), (leader, mut path)) = client(members).await;
    let (received, arrived) = tokio::sync::oneshot::channel();
    near.script([served_after_a_hop_to(&leader)]);
    leader.script([Answer::Hold(received)]);

    assert_eq!(read(&mut client).await.unwrap(), 1);
    assert_eq!((near.reads(), leader.reads()), (1, 0));
    let (answered, ()) = tokio::join!(read(&mut client), async {
        arrived.await.expect("the leader received the read");
        path.cut().await;
    });
    let lost = answered.expect_err("the read's outcome is unknown");
    assert_eq!(lost.reason(), None, "no server reason: {lost:?}");
    assert_eq!(
        (near.reads(), leader.reads()),
        (1, 1),
        "the read reached the leader once and was sent nowhere else"
    );
    leader.assert_last_read_as_asked();
}
