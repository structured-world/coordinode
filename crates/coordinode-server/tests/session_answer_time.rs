//! A statement's time ends its answer only where nothing of the statement is
//! lost by it. A write a follower carries to the leader commits there before
//! its client reads its answer: a client that stops reading past the
//! statement's time still gets every row and the commit once it reads again,
//! and the write takes effect once. A transaction's write runs once at the
//! leader whatever becomes of its answer, and the transaction moves on when
//! the statement ran, not when its answer was read.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

// Each test binary uses part of the shared members.
#[allow(dead_code)]
#[path = "support/members.rs"]
mod members;

use std::time::Duration;

use coordinode_core::graph::types::Value;
use coordinode_server::proto::common::property_value;
use coordinode_server::proto::session::{
    Begin, ClientFrame, Commit, Configure, Execute, Rollback, ServerFrame, client_frame,
    server_frame::Event, session_service_client::SessionServiceClient,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use coordinode_embed::replication::routing::RoutingLimits;
use members::{leader_and_follower, leader_and_follower_routing};

/// The statement time of this test: far shorter than the client's pause.
const TIMEOUT_MS: u64 = 300;

/// How long the client stops reading: well past the statement's time.
const PAUSE: Duration = Duration::from_millis(1500);

/// Rows the answer carries: an answer goes out in events of at most a
/// thousand rows, and the server buffers a few hundred events per stream, so
/// this is more than it holds for a client that does not read.
const ROWS: usize = 600_000;

/// The size a batch of rows routed to the leader's client grows to before it
/// is sent, in the transaction test: a few rows a batch, so each reaches the
/// follower's session as an event of its own.
const ROUTED_BATCH_BYTES: usize = 512;

/// Rows of the transaction test's answer: in batches of a few rows they are
/// far more events than the session's queues and the stream's window hold
/// for a client that does not read, and the leader runs them in a fraction
/// of the statement's time.
const TX_ROWS: usize = 32_768;

/// A column every row of the transaction test's answer carries, so a batch of
/// a few rows is a frame of a few hundred bytes: a client's HTTP/2 stack
/// counts frames far smaller than that, held unread, as a flood and closes
/// the connection.
const PAD: &str = "padpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpadpad";

/// One session stream of a client.
struct Session {
    send: mpsc::Sender<ClientFrame>,
    frames: tonic::Streaming<ServerFrame>,
}

impl Session {
    async fn open(port: u16) -> Self {
        // The protocol's smallest windows: a client that stops reading holds
        // back the server after tens of kilobytes, not megabytes.
        let channel = tonic::transport::Endpoint::from_shared(format!("http://127.0.0.1:{port}"))
            .unwrap()
            .initial_stream_window_size(65_535)
            .initial_connection_window_size(65_535)
            .connect()
            .await
            .unwrap();
        let mut client = SessionServiceClient::new(channel).max_decoding_message_size(64 << 20);
        let (send, outgoing) = mpsc::channel(16);
        // The session is bound to the namespace its stream names.
        let frames = client
            .session(coordinode_test_fixtures::client::named(
                ReceiverStream::new(outgoing),
            ))
            .await
            .unwrap()
            .into_inner();
        let mut session = Self { send, frames };
        // Room for an answer this large in memory: it is the stream, not the
        // statement's memory, this test holds back.
        session
            .send(
                0,
                client_frame::Op::Configure(Configure {
                    query_memory_limit_mb: Some(1024),
                    ..Configure::default()
                }),
            )
            .await;
        let (_, configured) = session.answer(0).await;
        assert!(
            matches!(configured, Event::ConnectionStatus(_)),
            "{configured:?}"
        );
        session
    }

    async fn send(&self, request_id: u64, op: client_frame::Op) {
        self.send
            .send(ClientFrame {
                request_id,
                op: Some(op),
            })
            .await
            .unwrap();
    }

    /// How many rows answer `request_id`, and the event that ends its answer.
    async fn answer(&mut self, request_id: u64) -> (usize, Event) {
        tokio::time::timeout(Duration::from_secs(60), async {
            let mut rows = 0;
            loop {
                let frame = self.frames.message().await.unwrap().expect("a frame");
                if frame.request_id != request_id {
                    continue;
                }
                match frame.event.expect("an event") {
                    Event::CursorOpen(_) => {}
                    Event::Rows(batch) => rows += batch.rows.len(),
                    end => return (rows, end),
                }
            }
        })
        .await
        .expect("answered")
    }

    /// The first column of every row answering `request_id`, and the event
    /// that ends its answer.
    async fn values(&mut self, request_id: u64) -> (Vec<property_value::Value>, Event) {
        tokio::time::timeout(Duration::from_secs(60), async {
            let mut values = Vec::new();
            loop {
                let frame = self.frames.message().await.unwrap().expect("a frame");
                if frame.request_id != request_id {
                    continue;
                }
                match frame.event.expect("an event") {
                    Event::CursorOpen(_) => {}
                    Event::Rows(batch) => values.extend(batch.rows.into_iter().map(|row| {
                        row.values
                            .into_iter()
                            .next()
                            .and_then(|cell| cell.value)
                            .expect("a value in the first column")
                    })),
                    end => return (values, end),
                }
            }
        })
        .await
        .expect("answered")
    }
}

/// A write a follower carries to the leader commits there; its client stops
/// reading its answer until well past the statement's time, the stream's
/// buffers full meanwhile. Once it reads again it gets every row and the
/// commit, never a deadline for a write that took effect, and the write took
/// effect once.
#[tokio::test(flavor = "multi_thread")]
async fn a_forwarded_write_whose_client_pauses_past_its_time_is_answered_whole() {
    let ((leader, _leader_port), (_follower, follower_port)) = leader_and_follower().await;
    let mut session = Session::open(follower_port).await;

    session
        .send(
            1,
            client_frame::Op::Execute(Execute {
                query: format!(
                    "CREATE (n:PausedWrite {{k: 1}}) WITH n UNWIND range(1, {ROWS}) AS i RETURN i"
                ),
                statement_timeout_ms: Some(TIMEOUT_MS),
                ..Execute::default()
            }),
        )
        .await;
    // The client reads nothing meanwhile: the answer waits for it.
    tokio::time::sleep(PAUSE).await;

    let (rows, end) = session.answer(1).await;
    match end {
        Event::CursorEnd(end) => {
            let stats = end.stats.expect("its statistics");
            assert!(stats.commit_ts > 0, "the commit it made: {stats:?}");
            assert_eq!(stats.nodes_created, 1, "{stats:?}");
        }
        other => panic!("a committed write keeps its outcome, got {other:?}"),
    }
    assert_eq!(rows, ROWS, "its whole answer");
    tokio::time::sleep(Duration::from_millis(300)).await;
    let written = leader
        .db
        .write()
        .execute_cypher("MATCH (n:PausedWrite) RETURN n.k AS k")
        .unwrap();
    assert_eq!(written.len(), 1, "the write took effect once");
}

/// The boundary between running a transaction's statement and delivering its
/// answer, through a follower. Stream A runs a large write in a transaction
/// and stops reading after its first rows. Before A has read the answer,
/// stream B, the same caller under the same transaction ID, sees the write at
/// once: the leader passed the transaction on when the statement ran, not
/// when its answer was read. A's answer then ends with its original cause,
/// DEADLINE_EXCEEDED, while its stream is still there, and B commits the
/// write exactly once. This is the owner's behaviour; a client that lost A's
/// answer would not continue the transaction itself.
#[tokio::test(flavor = "multi_thread")]
async fn a_transactions_write_runs_once_whatever_becomes_of_its_answer() {
    /// Long enough for the write to run, short against the pause after it.
    const TX_TIMEOUT_MS: u64 = 4000;
    let ((leader, _leader_port), (_follower, follower_port)) =
        leader_and_follower_routing(RoutingLimits {
            row_batch_bytes: ROUTED_BATCH_BYTES,
            ..RoutingLimits::default()
        })
        .await;
    let mut a = Session::open(follower_port).await;
    let mut b = Session::open(follower_port).await;
    let txid = vec![0x6c; 16];

    // What the group's first node of this label and field needs besides the
    // node (the label, the field, a range of node IDs) is recorded before A's
    // time starts, by a transaction that writes such a node and rolls it
    // back: A's time covers its own statement and answer, and no node but
    // A's is ever written.
    let prepared = vec![0x5a; 16];
    b.send(
        10,
        client_frame::Op::Begin(Begin {
            txid: prepared.clone(),
            ..Begin::default()
        }),
    )
    .await;
    b.send(
        11,
        client_frame::Op::Execute(Execute {
            query: "CREATE (n:LiveCut {k: 0}) RETURN n.k AS k".into(),
            txid: prepared.clone(),
            ..Execute::default()
        }),
    )
    .await;
    let (_, end) = b.answer(11).await;
    assert!(matches!(end, Event::CursorEnd(_)), "{end:?}");
    b.send(12, client_frame::Op::Rollback(Rollback { txid: prepared }))
        .await;

    a.send(
        1,
        client_frame::Op::Begin(Begin {
            txid: txid.clone(),
            ..Begin::default()
        }),
    )
    .await;
    let sent = std::time::Instant::now();
    a.send(
        2,
        client_frame::Op::Execute(Execute {
            query: format!(
                "CREATE (n:LiveCut {{k: 1}}) WITH n UNWIND range(1, {TX_ROWS}) AS i \
                 RETURN i, '{PAD}' AS pad"
            ),
            txid: txid.clone(),
            statement_timeout_ms: Some(TX_TIMEOUT_MS),
            ..Execute::default()
        }),
    )
    .await;
    // A's first rows: the statement ran. Then A stops reading. Any other end
    // of the start or the statement fails here with its own cause and time,
    // rather than as a wait for rows that will not come.
    let first = tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            let frame = a.frames.message().await.unwrap().expect("a frame");
            match (frame.request_id, frame.event.expect("an event")) {
                (2, Event::Rows(batch)) => return batch.rows.len(),
                (2, Event::CursorOpen(_)) => {}
                (request @ (1 | 2), event @ Event::Error(_)) | (request @ 2, event) => panic!(
                    "request {request} ended before A's first rows, {:?} after sending: {event:?}",
                    sent.elapsed()
                ),
                _ => {}
            }
        }
    })
    .await
    .expect("A's first rows");
    // A batch of the leader's answer is a few rows, not a session batch's
    // worth: the answer reaches the session as many events.
    assert!(
        first > 0 && first * 64 < TX_ROWS,
        "A's first event carries a small batch: {first} rows"
    );

    // B sees the write while A's answer is still unread.
    b.send(
        1,
        client_frame::Op::Execute(Execute {
            query: "MATCH (n:LiveCut) RETURN n.k AS k".into(),
            txid: txid.clone(),
            ..Execute::default()
        }),
    )
    .await;
    let (seen, end) = b.values(1).await;
    assert!(matches!(end, Event::CursorEnd(_)), "{end:?}");
    assert_eq!(
        seen,
        [property_value::Value::IntValue(1)],
        "B sees the one node A's statement wrote"
    );
    assert!(
        sent.elapsed() < Duration::from_millis(TX_TIMEOUT_MS),
        "B was answered before A's time ran out, not after A's answer ended"
    );

    // A's time runs out while its answer waits: it ends with that cause.
    tokio::time::sleep_until(tokio::time::Instant::from_std(
        sent + Duration::from_millis(TX_TIMEOUT_MS) + PAUSE,
    ))
    .await;
    let (rows, end) = a.answer(2).await;
    assert!(
        matches!(&end, Event::Error(error) if error.code == tonic::Code::DeadlineExceeded as u32),
        "A's answer ends with its own deadline after {rows} more rows: {end:?}"
    );
    assert!(first + rows < TX_ROWS, "A's answer was cut");

    // B commits, and the write lands once.
    b.send(
        2,
        client_frame::Op::Commit(Commit {
            txid,
            ..Commit::default()
        }),
    )
    .await;
    let (_, committed) = b.answer(2).await;
    assert!(matches!(committed, Event::Committed(_)), "{committed:?}");
    tokio::time::sleep(Duration::from_millis(300)).await;
    let written = leader
        .db
        .write()
        .execute_cypher("MATCH (n:LiveCut) RETURN n.k AS k")
        .unwrap();
    assert_eq!(written.len(), 1, "the write took effect once");
    assert_eq!(
        written[0].get("k"),
        Some(&Value::Int(1)),
        "only A's node is written: {written:?}"
    );
}
