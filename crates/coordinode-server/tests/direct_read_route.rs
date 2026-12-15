//! A read the client sends straight to the leader a forwarded answer named:
//! the leader's typed refusal is the caller's answer and keeps the route,
//! while a lost path to the leader sends the read once to the endpoint the
//! client would have used, within what is left of its time.
//!
//! The members are scripted gRPC services: each answers the client's probe
//! with its node id, answers reads as its script says, and counts the reads
//! that reach it, so every assertion names the member a call went to.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use coordinode_client::{CoordinodeClient, ReadPreference, Reason};
use coordinode_server::proto::{common, query};
use coordinode_server::services::error_details::{self, status_with_reason};
use query::cypher_service_server::{CypherService, CypherServiceServer};
use tonic::{Code, Request, Response, Status};

const PROBE: &str = "RETURN 1";
const READ: &str = "MATCH (n:Doc) RETURN n.k AS k";
const STATEMENT_TIME: Duration = Duration::from_secs(5);

/// How a scripted member answers its next read.
enum Answer {
    /// One row, with the hop and leader headers a real member sets.
    Rows { hops: u8, leader: Option<u64> },
    /// The refusal as the server builds it.
    Refuse(Status),
}

/// The statement time each read carried, and when it arrived.
type Received = Arc<parking_lot::Mutex<Vec<(Option<u64>, Instant)>>>;

#[derive(Clone)]
struct Member {
    node: u64,
    /// How long the probe takes here: orders the client's endpoints.
    probe_delay: Duration,
    reads: Arc<AtomicUsize>,
    script: Arc<parking_lot::Mutex<VecDeque<Answer>>>,
    received: Received,
}

impl Member {
    fn new(node: u64, probe_delay: Duration, script: impl IntoIterator<Item = Answer>) -> Self {
        Self {
            node,
            probe_delay,
            reads: Arc::default(),
            script: Arc::new(parking_lot::Mutex::new(script.into_iter().collect())),
            received: Arc::default(),
        }
    }

    fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }

    fn rows(&self, hops: u8, leader: Option<u64>) -> Response<query::ExecuteCypherResponse> {
        let mut response = Response::new(query::ExecuteCypherResponse {
            columns: vec!["k".to_string()],
            rows: vec![query::Row {
                values: vec![common::PropertyValue {
                    value: Some(common::property_value::Value::IntValue(1)),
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
            tokio::time::sleep(self.probe_delay).await;
            return Ok(self.rows(0, None));
        }
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.received
            .lock()
            .push((request.statement_timeout_ms, Instant::now()));
        match self.script.lock().pop_front() {
            Some(Answer::Rows { hops, leader }) => Ok(self.rows(hops, leader)),
            Some(Answer::Refuse(status)) => Err(status),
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
    accepting(port).await;
    port
}

async fn accepting(port: u16) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .is_err()
    {
        assert!(Instant::now() < deadline, "port {port} accepts");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A TCP relay in front of `upstream` whose path can be lost: once cut, the
/// connections it carries close at once and its port refuses new ones, as
/// the port of a member that went down does.
struct Relay {
    port: u16,
    cut: tokio::sync::watch::Sender<bool>,
}

impl Relay {
    fn cut(&self) {
        self.cut.send_replace(true);
    }
}

async fn relay(upstream: u16) -> Relay {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let port = coordinode_test_fixtures::alloc_port();
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .unwrap();
    let (cut, watch) = tokio::sync::watch::channel(false);
    tokio::spawn(async move {
        let mut closing = watch.clone();
        loop {
            // Cut: the listener is dropped and the port refuses.
            let client = tokio::select! {
                accepted = listener.accept() => match accepted {
                    Ok((client, _)) => client,
                    Err(_) => break,
                },
                _ = closing.wait_for(|cut| *cut) => break,
            };
            let Ok(server) = tokio::net::TcpStream::connect(("127.0.0.1", upstream)).await else {
                continue;
            };
            let mut lost = watch.clone();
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
                // Either way ending, or the path being lost, closes both
                // sockets.
                tokio::select! {
                    () = up => {}
                    () = down => {}
                    _ = lost.wait_for(|cut| *cut) => {}
                }
            });
        }
    });
    Relay { port, cut }
}

fn url(port: u16) -> String {
    format!("http://127.0.0.1:{port}")
}

async fn client(near: u16, leader: u16) -> CoordinodeClient {
    let client = CoordinodeClient::builder(url(near))
        .endpoints([url(leader)])
        .statement_timeout(STATEMENT_TIME)
        .build()
        .await
        .unwrap();
    assert_eq!(
        client.endpoints_by_latency(),
        vec![url(near), url(leader)],
        "the near member answers the probe first"
    );
    client
}

async fn read(client: &mut CoordinodeClient) -> Result<usize, coordinode_client::ClientError> {
    client
        .execute_cypher_with_read_preference(READ, Default::default(), ReadPreference::Nearest)
        .await
        .map(|rows| rows.len())
}

/// The leader's typed refusal of a read sent straight to it (here: not ready
/// at once) is the answer: it reaches the caller with its reason and details,
/// no second read is sent anywhere, and the next read goes to the leader
/// again. A client that took the refusal for a lost route would resend the
/// read to the near member and stop going straight to the leader.
#[tokio::test(flavor = "multi_thread")]
async fn a_typed_refusal_on_the_direct_route_is_the_answer_and_keeps_the_route() {
    let not_ready = status_with_reason(
        Code::Unavailable,
        "read not ready",
        error_details::Reason::ReadNotReady,
        [("requested_ts", "7".to_string())],
    );
    let near = Member::new(
        3,
        Duration::ZERO,
        [Answer::Rows {
            hops: 1,
            leader: Some(1),
        }],
    );
    let leader = Member::new(
        1,
        Duration::from_millis(80),
        [
            Answer::Refuse(not_ready),
            Answer::Rows {
                hops: 0,
                leader: None,
            },
        ],
    );
    let mut client = client(serve(near.clone()).await, serve(leader.clone()).await).await;

    // Served after a hop, naming the leader: later reads go straight there.
    assert_eq!(read(&mut client).await.unwrap(), 1);
    assert_eq!((near.reads(), leader.reads()), (1, 0));

    let refused = read(&mut client).await.expect_err("the leader's refusal");
    let server = refused.server().expect("a server refusal");
    assert_eq!(server.code(), Code::Unavailable, "{refused:?}");
    assert_eq!(refused.reason(), Some(Reason::ReadNotReady), "{refused:?}");
    assert_eq!(
        server.metadata().get("requested_ts").map(String::as_str),
        Some("7"),
        "the refusal's details reach the caller"
    );
    assert_eq!(
        (near.reads(), leader.reads()),
        (1, 1),
        "one read, sent to the leader only"
    );

    assert_eq!(read(&mut client).await.unwrap(), 1);
    assert_eq!(
        (near.reads(), leader.reads()),
        (1, 2),
        "the next read goes straight to the leader again"
    );
}

/// The direct path to the leader is lost: the next read, unable to reach the
/// leader, goes once to the near member with what is left of its statement
/// time, and, served there without a hop, later reads stay there.
#[tokio::test(flavor = "multi_thread")]
async fn a_read_whose_direct_route_is_lost_goes_once_where_it_would_have_gone() {
    let near = Member::new(
        3,
        Duration::ZERO,
        [
            Answer::Rows {
                hops: 1,
                leader: Some(1),
            },
            Answer::Rows {
                hops: 0,
                leader: None,
            },
            Answer::Rows {
                hops: 0,
                leader: None,
            },
        ],
    );
    let leader = Member::new(
        1,
        Duration::from_millis(80),
        [Answer::Rows {
            hops: 0,
            leader: None,
        }],
    );
    let path = relay(serve(leader.clone()).await).await;
    let mut client = client(serve(near.clone()).await, path.port).await;

    assert_eq!(read(&mut client).await.unwrap(), 1);
    assert_eq!(read(&mut client).await.unwrap(), 1);
    assert_eq!(
        (near.reads(), leader.reads()),
        (1, 1),
        "the second read went straight to the leader"
    );

    // The path is lost between calls: the client's connection there closes
    // and the endpoint no longer answers. The pause only lets the client
    // see its connection close; the budget below is read from the call.
    path.cut();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let started = Instant::now();
    assert_eq!(
        read(&mut client).await.unwrap(),
        1,
        "served where it would have gone"
    );
    assert_eq!(
        (near.reads(), leader.reads()),
        (2, 1),
        "one more read, at the near member"
    );
    let (sent, arrived) = *near.received.lock().last().unwrap();
    let sent = sent.expect("a statement time");
    // One budget: the retry carries no more than the statement had left when
    // it was sent, and no less than what was left when it arrived.
    let full = u64::try_from(STATEMENT_TIME.as_millis()).unwrap();
    let spent = u64::try_from(arrived.duration_since(started).as_millis()).unwrap();
    assert!(
        sent <= full && sent + spent + 1 >= full,
        "the retry carries what is left: {sent} ms of {full} after {spent} ms"
    );

    assert_eq!(read(&mut client).await.unwrap(), 1);
    assert_eq!(
        (near.reads(), leader.reads()),
        (3, 1),
        "the lost route is forgotten"
    );
}
