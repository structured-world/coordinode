//! A statement's time ends its answer only where nothing of the statement is
//! lost by it. A write a follower carries to the leader commits there before
//! its client reads its answer: a client that stops reading past the
//! statement's time still gets every row and the commit once it reads again,
//! and the write takes effect once. A transaction's write whose answer is
//! held at the follower keeps its transaction's turn at the leader: a commit
//! pipelined behind it waits there until the answer is settled.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

// Each test binary uses part of the shared members.
#[allow(dead_code)]
#[path = "support/members.rs"]
mod members;

use std::time::Duration;

use coordinode_server::proto::session::{
    Begin, Cancel, ClientFrame, Commit, Configure, Execute, ServerFrame, client_frame,
    server_frame::Event, session_service_client::SessionServiceClient,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use members::leader_and_follower;

/// The statement time of this test: far shorter than the client's pause.
const TIMEOUT_MS: u64 = 300;

/// How long the client stops reading: well past the statement's time.
const PAUSE: Duration = Duration::from_millis(1500);

/// Rows the answer carries: an answer goes out in events of at most a
/// thousand rows, and the server buffers a few hundred events per stream, so
/// this is more than it holds for a client that does not read.
const ROWS: usize = 600_000;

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

    /// The rows answering `request_id` and the event that ends its answer.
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

    /// Read until each of `requests` has its terminal event, in whatever
    /// order they come, with the rows each had before it.
    async fn terminals(
        &mut self,
        requests: &[u64],
    ) -> std::collections::HashMap<u64, (usize, Event)> {
        let mut rows = std::collections::HashMap::<u64, usize>::new();
        let mut ended = std::collections::HashMap::new();
        tokio::time::timeout(Duration::from_secs(60), async {
            while ended.len() < requests.len() {
                let frame = self.frames.message().await.unwrap().expect("a frame");
                if !requests.contains(&frame.request_id) {
                    continue;
                }
                match frame.event.expect("an event") {
                    Event::CursorOpen(_) => {}
                    Event::Rows(batch) => {
                        *rows.entry(frame.request_id).or_default() += batch.rows.len();
                    }
                    end => {
                        let seen = rows.get(&frame.request_id).copied().unwrap_or(0);
                        ended.insert(frame.request_id, (seen, end));
                    }
                }
            }
        })
        .await
        .expect("every request answered");
        ended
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

/// A transaction's write and its commit sent through a follower one after
/// the other, before the client reads anything of the write's answer, which
/// is too large for the stream to hold. The leader runs the write at once
/// and keeps the transaction's turn until the follower settles its answer:
/// - the write cancelled while its answer waits ends the transaction, so the
///   commit behind it is refused and nothing of the write is committed;
/// - the write's answer read whole lets the commit through.
///
/// Before, the write handed its turn on as soon as it ran at the leader, and
/// the commit applied it while its answer still waited at the follower.
async fn a_commit_pipelined_through_a_follower_waits_for_the_writes_answer(cut: bool) {
    let ((leader, _leader_port), (_follower, follower_port)) = leader_and_follower().await;
    let mut session = Session::open(follower_port).await;
    let txid = vec![if cut { 0x61 } else { 0x62 }; 16];
    let label = if cut { "PipedCut" } else { "PipedWhole" };

    session
        .send(
            1,
            client_frame::Op::Begin(Begin {
                txid: txid.clone(),
                ..Begin::default()
            }),
        )
        .await;
    session
        .send(
            2,
            client_frame::Op::Execute(Execute {
                query: format!(
                    "CREATE (n:{label} {{k: 1}}) WITH n UNWIND range(1, {ROWS}) AS i RETURN i"
                ),
                txid: txid.clone(),
                ..Execute::default()
            }),
        )
        .await;
    session
        .send(
            3,
            client_frame::Op::Commit(Commit {
                txid,
                ..Commit::default()
            }),
        )
        .await;
    // The client reads nothing meanwhile: the write's answer waits for it.
    tokio::time::sleep(PAUSE).await;
    if cut {
        session
            .send(
                4,
                client_frame::Op::Cancel(Cancel {
                    target_request_id: 2,
                }),
            )
            .await;
    }

    let mut ended = session.terminals(&[2, 3]).await;
    let (rows, write) = ended.remove(&2).expect("the write");
    let (_, committed) = ended.remove(&3).expect("the commit");
    tokio::time::sleep(Duration::from_millis(300)).await;
    let written = leader
        .db
        .write()
        .execute_cypher(&format!("MATCH (n:{label}) RETURN n.k AS k"))
        .unwrap()
        .len();
    if cut {
        assert!(
            matches!(&write, Event::Error(error) if error.code == tonic::Code::Cancelled as u32),
            "the write is cancelled after {rows} rows: {write:?}"
        );
        assert!(rows < ROWS, "its answer was cut: {rows} of {ROWS} rows");
        assert!(
            matches!(committed, Event::Error(_)),
            "the commit behind it is refused: {committed:?}"
        );
        assert_eq!(written, 0, "nothing of the cut write is committed");
    } else {
        assert!(
            matches!(write, Event::CursorEnd(_)) && rows == ROWS,
            "the write's answer is read whole: {rows} rows, {write:?}"
        );
        assert!(
            matches!(committed, Event::Committed(_)),
            "the commit behind it goes through: {committed:?}"
        );
        assert_eq!(written, 1, "the write is committed once");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_commit_pipelined_through_a_follower_behind_a_cut_write_is_refused() {
    a_commit_pipelined_through_a_follower_waits_for_the_writes_answer(true).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_commit_pipelined_through_a_follower_behind_a_write_read_whole_goes_through() {
    a_commit_pipelined_through_a_follower_waits_for_the_writes_answer(false).await;
}
