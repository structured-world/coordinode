//! gRPC binding for the multiplexed session protocol.
//!
//! This is the transport adapter: it maps the gRPC `Session` frame protocol to
//! and from the neutral [`coordinode_session`] core, which owns the actual
//! dispatch, request correlation, and single outbound writer. Three tasks
//! bridge the one bidirectional stream to the core: a reader (proto frames ->
//! neutral ops), the core itself ([`coordinode_session::Session::run`]), and a
//! writer (neutral events -> proto frames). The core never sees a gRPC type.
//!
//! Change-stream subscriptions ride the same stream but are served here, not
//! by the core: each reads through the change-stream service and writes its
//! batches straight to the session's outbound frames, within the credit its
//! client granted.

use std::pin::Pin;
use std::sync::Arc;

use coordinode_core::graph::node::NodeId;
use coordinode_core::txn::command::{ExpectedVersion, StatementTimeout, TimeoutOutcome};
use coordinode_query::advisor::source::grpc_keys;
use coordinode_raft::cluster::RaftNode;
use coordinode_session::{
    ConnectionSettings, ConnectionState, ErrorCode, Failure, InOp, OutEvent, SessionEvent,
    SessionOp, SessionRegistry, SessionStats, StatementSource,
};
use tokio::sync::{mpsc, watch};
use tokio_stream::StreamExt as _;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Code, Request, Response, Status, Streaming};

pub(crate) use self::engine::DatabaseCursorEngine;
use super::cdc::{
    ChangeEventServiceImpl, Credit, Delivery, Outgoing, SessionEnd, Subscriptions, session_error,
};
use super::cypher::{
    build_wait, build_wait_ms, proto_to_value, read_concern_level, read_preference,
    value_to_proto_pub, vector_consistency, vector_consistency_to_proto, write_concern_from_proto,
    write_concern_to_proto,
};
use super::statement::StatementExecutor;
use crate::proto::query;
use crate::proto::replication;
use crate::proto::session::server_frame::Event;
use crate::proto::session::session_service_server::SessionService as SessionServiceTrait;
use crate::proto::session::{
    Acknowledged, ClientFrame, Committed, Configure, ConnectionStatus as ProtoConnectionStatus,
    CursorEnd, CursorOpen, Execute, RowBatch, ServerFrame, Subscribed, SubscriptionCancelled,
    TimeoutOutcome as ProtoTimeoutOutcome, client_frame,
};

/// In-flight messages buffered per channel before backpressure: a producer that
/// outruns the client blocks on the channel, which lets HTTP/2 flow control
/// stall it.
const BUFFER: usize = 256;

/// gRPC binding for the session core.
pub struct SessionSvc {
    /// What every session shares; each opens on its own engine, bound to
    /// its namespace and principal.
    host: coordinode_session::SessionHost,
    /// The statement path every session takes, bound to its session's
    /// namespace when the session opens.
    executor: StatementExecutor,
    /// What subscriptions read through; without it a subscription is refused.
    change_streams: Option<Arc<ChangeEventServiceImpl>>,
    /// The cluster this node belongs to, whose history qualifies the log
    /// position of a commit; `None` for a standalone node.
    cluster: Option<Arc<RaftNode>>,
}

impl SessionSvc {
    /// Create the binding, running its sessions' statements through
    /// `executor` (the path the unary RPC takes too) and registering each
    /// session in the shared `registry` so it is visible to `SHOW SESSIONS` /
    /// `SHOW TRANSACTIONS`.
    pub fn new(executor: StatementExecutor, registry: Arc<SessionRegistry>) -> Self {
        // A session's commands take the member's slots, as unary calls and
        // the commands peers route here do.
        let slots = executor.command_slots().clone();
        Self {
            host: coordinode_session::SessionHost::new(registry).with_command_slots(slots),
            executor,
            change_streams: None,
            cluster: None,
        }
    }

    /// Serve change-stream subscriptions on the session through `service`,
    /// the same one that serves the change-stream RPCs.
    pub fn with_change_streams(mut self, service: Arc<ChangeEventServiceImpl>) -> Self {
        self.change_streams = Some(service);
        self
    }

    /// Report connection state from the cluster this node belongs to.
    ///
    /// Without this a session says it is always writable, which is the truth
    /// for a standalone node and a lie for one in a cluster. A watcher task
    /// translates Raft's view into connection state and publishes it; sessions
    /// read the current value and are woken on change, which is what turns
    /// "your writes are failing" into "your node reached a leader again".
    pub fn with_cluster(mut self, raft: Arc<RaftNode>) -> Self {
        let (tx, rx) = watch::channel(connection_state(&raft));
        self.cluster = Some(Arc::clone(&raft));
        tokio::spawn(async move {
            let mut seen = (None, 0u64);
            loop {
                seen = raft.next_leadership_change(seen).await;
                // A closed receiver set means every session is gone; nothing
                // left to tell.
                if tx.send(connection_state(&raft)).is_err() {
                    break;
                }
            }
        });
        self.host = self.host.with_connection(rx);
        self
    }
}

/// Translate what Raft currently reports into what it means for a client.
///
/// Writable covers the follower case deliberately: a write arriving at a
/// follower is carried to the leader, so knowing a leader is what decides
/// whether this connection can serve one, not being the leader.
fn connection_state(raft: &RaftNode) -> ConnectionState {
    let leader_id = raft.current_leader();
    let voters = raft.voter_ids();
    ConnectionState {
        writable: leader_id.is_some(),
        connected: leader_id.is_some(),
        leader_id,
        served_by_leader: leader_id == Some(raft.node_id()),
        raft_term: raft.current_term(),
        voters: voters.len() as u32,
        // Reachability is a leader-side measurement: a follower knows it can
        // reach the leader and nothing about its peers, so it reports the
        // quorum it is part of rather than inventing a count it cannot take.
        voters_reachable: raft
            .replication_status()
            .map(|s| s.len() as u32 + 1)
            .unwrap_or(if leader_id.is_some() { 2 } else { 1 }),
    }
}

#[tonic::async_trait]
impl SessionServiceTrait for SessionSvc {
    type SessionStream =
        Pin<Box<dyn tokio_stream::Stream<Item = Result<ServerFrame, Status>> + Send>>;

    async fn session(
        &self,
        request: Request<Streaming<ClientFrame>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        // Who the session acts as for its whole life, established once from
        // its connection's verified certificate or the API key it carries: a
        // session that proves no principal where principals are required
        // opens nothing.
        let authenticated = self.executor.authenticate(&request)?;
        // Capture the peer before consuming the request, so the session shows
        // up in introspection tagged with its remote address. A cluster's
        // shared port reports the address through the peer listener's own
        // connection info.
        let peer = request
            .remote_addr()
            .or_else(|| {
                request
                    .extensions()
                    .get::<coordinode_wire::peer::PeerConnectInfo>()
                    .and_then(|info| info.remote)
            })
            .map(|a| a.to_string())
            .unwrap_or_default();
        let client = ClientApp::from_metadata(request.metadata());
        // The session works in the namespace its stream named when it opened,
        // for its whole life: a session that cannot be bound performs nothing.
        let namespace = super::namespace::required(request.metadata())?;
        let bound = self
            .executor
            .bound_as(&namespace, &authenticated)
            .map_err(super::cypher::db_error_to_status)?;
        // Its subscriptions read the same namespace's changes.
        let session_namespace: Arc<str> = namespace.into();
        let engine: Arc<dyn coordinode_session::CursorEngine> =
            Arc::new(DatabaseCursorEngine::acting(bound)?);
        let mut inbound = request.into_inner();
        let (op_tx, op_rx) = mpsc::channel::<InOp>(BUFFER);
        let (ev_tx, mut ev_rx) = mpsc::channel::<OutEvent>(BUFFER);
        // A subscription's batch holds its slot in here until the transport
        // takes it: a session queues one batch per subscription at most.
        let (frame_tx, frame_rx) = mpsc::channel::<Outgoing<Result<ServerFrame, Status>>>(BUFFER);

        // The core: concurrent dispatch + correlation + single writer, all
        // transport-agnostic.
        let origin = SessionOrigin {
            namespace: session_namespace,
            reader: authenticated
                .principal()
                .map(|proved| proved.principal.clone()),
            peer: peer.as_str().into(),
        };
        let opened = self
            .host
            .open_on(peer, engine, authenticated.principal().cloned());
        #[cfg(feature = "test-faults")]
        record_session_principal(opened.authenticated());
        tokio::spawn(opened.run(op_rx, ev_tx.clone()));

        // The diagnostic build follows each request from its frame's receipt
        // to its last answer handed to the transport.
        #[cfg(feature = "stage-timing")]
        let traced = SlowTrace::default();
        #[cfg(feature = "stage-timing")]
        let (reader_trace, writer_trace) = (traced.clone(), traced);

        // Reader: map each proto frame to a neutral op. A frame with no op, or
        // one whose settings the server cannot honour, is a malformed request,
        // answered directly with an Error event.
        let err_tx = ev_tx;
        let sub_frames = frame_tx.clone();
        let change_streams = self.change_streams.clone();
        tokio::spawn(async move {
            // This session's subscriptions, by the request id that opened them.
            // A subscription that ends on the server side (refused at its
            // open, or ended by an error) removes itself.
            let subscriptions = Subscriptions::default();
            // Ends when the client half-closes (`Ok(None)`) or on a transport
            // error: both leave the `while let Ok(Some(_))`.
            while let Ok(Some(frame)) = inbound.message().await {
                let request_id = frame.request_id;
                #[cfg(feature = "stage-timing")]
                if matches!(frame.op, Some(client_frame::Op::Execute(_))) {
                    reader_trace.received(request_id);
                }
                let Some(op) = serve_subscription_op(
                    frame.op,
                    request_id,
                    &subscriptions,
                    change_streams.as_ref(),
                    &sub_frames,
                    &origin,
                ) else {
                    continue;
                };
                match to_op(op, &client) {
                    Ok(op) => {
                        if op_tx.send((request_id, op)).await.is_err() {
                            break;
                        }
                    }
                    Err(status) => {
                        let _ = err_tx
                            .send((request_id, SessionEvent::Error(failure(&status))))
                            .await;
                    }
                }
            }
            // The session is over: its subscriptions stop delivering, their
            // registrations stay.
            let open: Vec<_> = subscriptions.lock().drain().map(|(_, c)| c).collect();
            for credit in open {
                credit.cancel();
            }
        });

        // Writer: map each neutral event back to a proto frame. It stops as
        // soon as the client is gone, not at its next event: dropping the
        // events' receiver is how the core learns a statement's answer has
        // nowhere to go.
        let cluster = self.cluster.clone();
        #[cfg(feature = "test-faults")]
        let mut withhold = WithheldCommit::from_env();
        tokio::spawn(async move {
            loop {
                let (request_id, event) = tokio::select! {
                    next = ev_rx.recv() => match next {
                        Some(next) => next,
                        None => break,
                    },
                    () = frame_tx.closed() => break,
                };
                #[cfg(feature = "test-faults")]
                if withhold.holds(request_id, &event) {
                    continue;
                }
                // Only a commit's position is qualified by the history; a
                // row or cursor frame does not read it.
                let history = match event {
                    SessionEvent::Committed { .. } => {
                        cluster.as_ref().and_then(|node| node.history())
                    }
                    _ => None,
                };
                #[cfg(feature = "stage-timing")]
                let last = writer_trace.event(request_id, &event);
                if frame_tx
                    .send(Outgoing::free(Ok(event_to_frame(
                        request_id, event, history,
                    ))))
                    .await
                    .is_err()
                {
                    break;
                }
                #[cfg(feature = "stage-timing")]
                if last {
                    writer_trace.sent(request_id);
                }
            }
        });

        // The transport takes each frame here, which returns its slot.
        Ok(Response::new(Box::pin(
            ReceiverStream::new(frame_rx).map(Outgoing::into_inner),
        )))
    }
}

/// Diagnostic builds only: each statement of a session from its frame's
/// receipt to its last answer handed to the transport, the slow ones printed
/// with the moment each of their answers reached the writer.
#[cfg(feature = "stage-timing")]
#[derive(Clone, Default)]
struct SlowTrace(
    Arc<
        parking_lot::Mutex<
            rustc_hash::FxHashMap<u64, (u64, coordinode_storage::stage_timing::slow::Marks)>,
        >,
    >,
);

#[cfg(feature = "stage-timing")]
impl SlowTrace {
    /// The statement `request_id` was received now.
    fn received(&self, request_id: u64) {
        use coordinode_storage::stage_timing::slow;
        let start = (
            slow::wall_us(),
            slow::Marks::from(std::time::Instant::now()),
        );
        self.0.lock().insert(request_id, start);
    }

    /// An answer to `request_id` reached the writer; whether it is its last.
    fn event(&self, request_id: u64, event: &SessionEvent) -> bool {
        let (stage, last) = match event {
            SessionEvent::CursorOpen { .. } => ("open", false),
            SessionEvent::Rows { .. } => ("rows", false),
            SessionEvent::CursorEnd { .. } => ("end", true),
            SessionEvent::Committed { .. } => ("committed", true),
            SessionEvent::Error(_) => ("error", true),
            SessionEvent::ConnectionStatus { .. } => return false,
        };
        if let Some((_, marks)) = self.0.lock().get_mut(&request_id) {
            marks.mark(stage);
        }
        last
    }

    /// The last answer to `request_id` was handed to the transport.
    fn sent(&self, request_id: u64) {
        use coordinode_storage::stage_timing::slow;
        let Some((wall, mut marks)) = self.0.lock().remove(&request_id) else {
            return;
        };
        marks.mark("sent");
        let total = marks.elapsed();
        if slow::is_slow(total) {
            slow::print("session", wall, total, &marks.render());
        }
    }
}

/// Test builds only: `COORDINODE_TEST_WITHHOLD_COMMIT` names a request id
/// whose Committed answer a session never sends, as a reply lost on the way;
/// from then on the session delivers nothing more. The commit has happened:
/// `COORDINODE_TEST_WITHHOLD_MARKS` names a file that gets a line
/// `withheld <request id> <commit_ts>` when the answer is held back.
#[cfg(feature = "test-faults")]
struct WithheldCommit {
    request: Option<u64>,
    held: bool,
}

#[cfg(feature = "test-faults")]
impl WithheldCommit {
    fn from_env() -> Self {
        Self {
            request: std::env::var("COORDINODE_TEST_WITHHOLD_COMMIT")
                .ok()
                .and_then(|id| id.parse().ok()),
            held: false,
        }
    }

    /// Whether `event`, answering `request_id`, is held back.
    fn holds(&mut self, request_id: u64, event: &SessionEvent) -> bool {
        use std::io::Write;

        if self.held {
            return true;
        }
        let SessionEvent::Committed { receipt } = event else {
            return false;
        };
        if self.request != Some(request_id) {
            return false;
        }
        self.held = true;
        tracing::warn!(request_id, "test fault: a Committed answer is held back");
        if let Some(path) = std::env::var_os("COORDINODE_TEST_WITHHOLD_MARKS") {
            let written = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .and_then(|mut marks| {
                    writeln!(
                        marks,
                        "withheld {request_id} {}",
                        receipt.commit_ts.as_raw()
                    )
                });
            if let Err(e) = written {
                tracing::error!(%e, "test fault: writing the withheld mark");
            }
        }
        true
    }
}

/// Test builds only: `COORDINODE_TEST_SESSION_PRINCIPALS` names a file that
/// gets one line per opened session with the principal it was opened by,
/// `<subject>\t<trust scope>\t<certificate|api-key>:<sha256 hex>`, or `none`, so a test
/// reads what the session itself holds without any client seeing it.
#[cfg(feature = "test-faults")]
fn record_session_principal(
    authenticated: Option<&coordinode_core::access::AuthenticatedPrincipal>,
) {
    use std::fmt::Write as _;
    use std::io::Write as _;

    let Some(path) = std::env::var_os("COORDINODE_TEST_SESSION_PRINCIPALS") else {
        return;
    };
    let line = match authenticated {
        None => "none".to_owned(),
        Some(authenticated) => {
            use coordinode_core::access::AuthenticationBasis;
            let (kind, sha256) = match authenticated.basis {
                AuthenticationBasis::ClientCertificate { sha256 } => ("certificate", sha256),
                AuthenticationBasis::ApiKey { sha256 } => ("api-key", sha256),
            };
            let mut line = format!(
                "{}\t{}\t{kind}:",
                authenticated.principal.subject, authenticated.principal.trust_scope
            );
            for byte in sha256 {
                // Writing to a String does not fail.
                let _ = write!(line, "{byte:02x}");
            }
            line
        }
    };
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| writeln!(file, "{line}"));
    if let Err(e) = written {
        tracing::error!(%e, "test fault: recording a session's principal");
    }
}

/// Where a session's subscriptions come from.
struct SessionOrigin {
    /// The namespace the session works in, which its subscriptions read.
    namespace: Arc<str>,
    /// The principal the session's connection proved, which its
    /// subscriptions read for; `None` under explicitly trusted access.
    reader: Option<coordinode_core::access::PrincipalId>,
    /// The client's address as the transport knows it; empty when unknown.
    peer: Arc<str>,
}

/// Serve `op` if it concerns a subscription, answering on `request_id`, and
/// hand any other op back for the core. A Cancel naming a subscription of the
/// session ends its delivery; any other Cancel goes to the core. A
/// subscription reads the namespace the session works in, and is listed under
/// the session's peer.
fn serve_subscription_op(
    op: Option<client_frame::Op>,
    request_id: u64,
    subscriptions: &Subscriptions,
    change_streams: Option<&Arc<ChangeEventServiceImpl>>,
    frames: &mpsc::Sender<Outgoing<Result<ServerFrame, Status>>>,
    origin: &SessionOrigin,
) -> Option<Option<client_frame::Op>> {
    let namespace = &origin.namespace;
    let reply = move |event: Event| ServerFrame {
        request_id,
        event: Some(event),
    };
    let refuse = |status: Status| {
        let frames = frames.clone();
        tokio::spawn(async move {
            let _ = frames
                .send(Outgoing::free(Ok(ServerFrame {
                    request_id,
                    event: Some(Event::Error(session_error(&status))),
                })))
                .await;
        });
    };
    let subscription_op = matches!(
        op,
        Some(
            client_frame::Op::Subscribe(_)
                | client_frame::Op::Credit(_)
                | client_frame::Op::Acknowledge(_)
                | client_frame::Op::CancelSubscription(_)
        )
    );
    if subscription_op && change_streams.is_none() {
        refuse(Status::failed_precondition(
            "this node serves no change streams",
        ));
        return None;
    }
    match op {
        Some(client_frame::Op::Subscribe(sub)) => {
            let (Some(service), Some(request)) = (change_streams.cloned(), sub.request) else {
                refuse(Status::invalid_argument("subscribe needs a request"));
                return None;
            };
            // Nothing of the stream, a batch or the error that ends it, goes
            // before Subscribed: the credit opens once that answer is queued.
            let credit = Arc::new(Credit::unopened());
            let earlier = subscriptions.lock().insert(request_id, Arc::clone(&credit));
            if let Some(earlier) = earlier {
                earlier.cancel();
            }
            let frames = frames.clone();
            let namespace = Arc::clone(namespace);
            let reader = origin.reader.clone();
            let peer = Arc::clone(&origin.peer);
            let end = SessionEnd::new(request_id, Arc::clone(&credit), Arc::clone(subscriptions));
            tokio::spawn(async move {
                let delivery = Delivery::Session {
                    frames: frames.clone(),
                    request_id,
                    credit: Arc::clone(&credit),
                    end,
                };
                let frame = match service
                    .open(&namespace, reader, &peer, request, delivery)
                    .await
                {
                    Ok(opened) => reply(Event::Subscribed(Subscribed {
                        incarnation: opened.incarnation.unwrap_or(0),
                        cursor: opened.cursor,
                    })),
                    Err(status) => {
                        credit.cancel();
                        reply(Event::Error(session_error(&status)))
                    }
                };
                let _ = frames.send(Outgoing::free(Ok(frame))).await;
                credit.open(u64::from(sub.credit));
            });
            None
        }
        Some(client_frame::Op::Credit(grant)) => {
            let open = subscriptions.lock().get(&grant.target_request_id).cloned();
            match open {
                Some(_) if grant.events == 0 => {
                    refuse(Status::invalid_argument("credit must be above zero"));
                }
                Some(credit) => credit.grant(u64::from(grant.events)),
                None => refuse(Status::not_found(format!(
                    "no subscription opened by request {} on this session",
                    grant.target_request_id
                ))),
            }
            None
        }
        Some(client_frame::Op::Acknowledge(ack)) => {
            let (service, frames) = (change_streams.cloned()?, frames.clone());
            let namespace = Arc::clone(namespace);
            let reader = origin.reader.clone();
            tokio::spawn(async move {
                let frame = match service.acknowledge(&namespace, reader.as_ref(), ack).await {
                    Ok(()) => reply(Event::Acknowledged(Acknowledged {})),
                    Err(status) => reply(Event::Error(session_error(&status))),
                };
                let _ = frames.send(Outgoing::free(Ok(frame))).await;
            });
            None
        }
        Some(client_frame::Op::CancelSubscription(cancel)) => {
            let (service, frames) = (change_streams.cloned()?, frames.clone());
            let namespace = Arc::clone(namespace);
            let reader = origin.reader.clone();
            tokio::spawn(async move {
                let frame = match service.cancel(&namespace, reader.as_ref(), cancel).await {
                    Ok(()) => reply(Event::SubscriptionCancelled(SubscriptionCancelled {})),
                    Err(status) => reply(Event::Error(session_error(&status))),
                };
                let _ = frames.send(Outgoing::free(Ok(frame))).await;
            });
            None
        }
        Some(client_frame::Op::Cancel(cancel)) => {
            let open = subscriptions.lock().remove(&cancel.target_request_id);
            match open {
                Some(credit) => {
                    credit.cancel();
                    None
                }
                None => Some(Some(client_frame::Op::Cancel(cancel))),
            }
        }
        other => Some(other),
    }
}

/// Map a gRPC client op to a neutral one. `Err` is the INVALID_ARGUMENT
/// answer: the frame has no op, or names a setting the server does not know
/// or cannot honour. `client` is the application the session's metadata
/// names, which every statement's source carries.
fn to_op(op: Option<client_frame::Op>, client: &ClientApp) -> Result<SessionOp, Status> {
    let op = op.ok_or_else(|| Status::invalid_argument("client frame had no op"))?;
    Ok(match op {
        // A read protected until a commit needs a transaction to commit.
        client_frame::Op::Execute(e) if e.for_update && e.txid.is_empty() => {
            return Err(super::error_details::invalid_field(
                "execute.for_update",
                "a statement reads for update only within a transaction; name its txid",
            ));
        }
        client_frame::Op::Execute(e) => SessionOp::Execute {
            for_update: e.for_update,
            transaction: (!e.txid.is_empty())
                .then(|| super::error_details::transaction_id("execute.txid", &e.txid))
                .transpose()?,
            settings: statement_settings(&e)?,
            operation: super::operation::optional_descriptor(
                "execute.operation",
                e.operation.as_ref(),
            )?,
            source: e.source.map(|s| {
                Box::new(StatementSource {
                    file: s.file,
                    line: s.line,
                    function: s.function,
                    app: client.app.clone(),
                    version: client.version.clone(),
                })
            }),
            query: e.query,
            params: e
                .parameters
                .iter()
                .map(|(k, v)| {
                    let value = proto_to_value(v).map_err(|problem| {
                        super::error_details::invalid_field(
                            format!("execute.parameters.{k}"),
                            problem,
                        )
                    })?;
                    Ok((k.clone(), value))
                })
                .collect::<Result<_, Status>>()?,
        },
        client_frame::Op::Begin(b) => SessionOp::Begin {
            transaction: super::error_details::transaction_id("begin.txid", &b.txid)?,
            operation: super::operation::optional_descriptor(
                "begin.operation",
                b.operation.as_ref(),
            )?,
        },
        client_frame::Op::Commit(c) => SessionOp::Commit {
            operation: super::operation::optional_descriptor(
                "commit.operation",
                c.operation.as_ref(),
            )?,
            transaction: super::error_details::transaction_id("commit.txid", &c.txid)?,
            expect: c
                .expect
                .iter()
                .map(|e| ExpectedVersion {
                    node: NodeId::from_raw(e.node_id),
                    version: e.version,
                })
                .collect(),
            // Zero is the ordinary commit, refused at once on an overlap.
            overlap_wait: (c.overlap_wait_ms > 0)
                .then(|| std::time::Duration::from_millis(u64::from(c.overlap_wait_ms))),
        },
        client_frame::Op::Rollback(r) => SessionOp::Rollback {
            transaction: super::error_details::transaction_id("rollback.txid", &r.txid)?,
        },
        client_frame::Op::Cancel(c) => SessionOp::Cancel {
            target_request_id: c.target_request_id,
        },
        client_frame::Op::Configure(c) => SessionOp::Configure(settings_from_proto(&c)?),
        // Served by `serve_subscription_op` before an op reaches here.
        client_frame::Op::Subscribe(_)
        | client_frame::Op::Credit(_)
        | client_frame::Op::Acknowledge(_)
        | client_frame::Op::CancelSubscription(_) => {
            return Err(Status::internal(
                "a subscription op is served by the session binding",
            ));
        }
    })
}

/// Read a Configure as a settings change.
///
/// An absent field means "leave this as it is", which is what lets a client
/// change one setting without restating the rest. The concern messages carry
/// more than a level, and each part is optional in the same way: a read
/// concern that sets a level but no fence leaves the fence alone.
fn settings_from_proto(c: &Configure) -> Result<ConnectionSettings, Status> {
    Ok(ConnectionSettings {
        // UNSPECIFIED is kept here: it hands the level back to the server's
        // default, which is how a client undoes a level it set.
        read_concern: c
            .read_concern
            .as_ref()
            .map(|rc| known_level("read_concern.level", rc.level))
            .transpose()?,
        after_ts: c
            .read_concern
            .as_ref()
            .and_then(|rc| (rc.after_ts != 0).then_some(rc.after_ts)),
        after_position: super::causal::position_from_proto(
            "read_concern.after_position",
            c.read_concern
                .as_ref()
                .and_then(|rc| rc.after_position.as_ref()),
        )?,
        // An unspecified readiness leaves the session's as it is; AWAIT sets
        // it back to waiting.
        readiness: super::causal::readiness_from_proto(
            c.read_concern.as_ref().map_or(0, |rc| rc.readiness),
        )?,
        at_timestamp: c
            .read_concern
            .as_ref()
            .and_then(|rc| (rc.at_timestamp != 0).then_some(rc.at_timestamp)),
        write_concern: c
            .write_concern
            .as_ref()
            .map(write_concern_from_proto)
            .transpose()?,
        read_preference: c
            .read_preference
            .map(|p| known_preference("read_preference", p))
            .transpose()?,
        timeout_outcome: c
            .timeout_outcome
            .map(timeout_outcome_from_proto)
            .transpose()?
            .flatten(),
        vector_consistency: c
            .vector_consistency
            .map(|mode| vector_consistency("vector_consistency", mode))
            .transpose()?
            .flatten(),
        vector_build_wait: build_wait(c.vector_build_wait_ms),
        query_memory_limit: super::cypher::memory_limit_from_proto(c.query_memory_limit_mb)?,
        statement_timeout: c.statement_timeout_ms.map(StatementTimeout::from_millis),
    })
}

/// The settings an Execute names for itself. Unlike a Configure, an
/// UNSPECIFIED level or preference and a zero position leave that setting to
/// the session: a statement that names nothing changes nothing.
fn statement_settings(e: &Execute) -> Result<ConnectionSettings, Status> {
    let rc = e.read_concern.as_ref();
    Ok(ConnectionSettings {
        read_concern: rc
            .map(|rc| known_level("read_concern.level", rc.level))
            .transpose()?
            .filter(|&level| level != 0),
        after_ts: rc.and_then(|rc| (rc.after_ts != 0).then_some(rc.after_ts)),
        after_position: super::causal::position_from_proto(
            "read_concern.after_position",
            rc.and_then(|rc| rc.after_position.as_ref()),
        )?,
        // An unspecified readiness inherits the session's.
        readiness: super::causal::readiness_from_proto(rc.map_or(0, |rc| rc.readiness))?,
        at_timestamp: rc.and_then(|rc| (rc.at_timestamp != 0).then_some(rc.at_timestamp)),
        write_concern: e
            .write_concern
            .as_ref()
            .map(write_concern_from_proto)
            .transpose()?,
        read_preference: e
            .read_preference
            .map(|p| known_preference("read_preference", p))
            .transpose()?
            .filter(|&preference| preference != 0),
        // A transaction setting, which a statement does not name.
        timeout_outcome: None,
        // A statement names its vector settings in a hint in its query, and
        // runs under its session's memory limit.
        vector_consistency: None,
        vector_build_wait: None,
        query_memory_limit: None,
        // Its own time limit, over its session's.
        statement_timeout: e.statement_timeout_ms.map(StatementTimeout::from_millis),
    })
}

/// A timeout outcome a Configure names: `None` for UNSPECIFIED, which leaves
/// the setting as it is.
fn timeout_outcome_from_proto(outcome: i32) -> Result<Option<TimeoutOutcome>, Status> {
    match ProtoTimeoutOutcome::try_from(outcome) {
        Ok(ProtoTimeoutOutcome::Unspecified) => Ok(None),
        Ok(ProtoTimeoutOutcome::Rollback) => Ok(Some(TimeoutOutcome::Rollback)),
        Ok(ProtoTimeoutOutcome::Commit) => Ok(Some(TimeoutOutcome::Commit)),
        Err(_) => Err(Status::invalid_argument(format!(
            "timeout_outcome {outcome} is not one this server knows"
        ))),
    }
}

/// A read concern level the server knows, in the session's encoding.
fn known_level(field: &str, level: i32) -> Result<u8, Status> {
    read_concern_level(field, level)?;
    // A known level is one of the enum's few values.
    u8::try_from(level).map_err(|_| Status::internal("read concern level out of range"))
}

/// A read preference the server knows, in the session's encoding.
fn known_preference(field: &str, preference: i32) -> Result<u8, Status> {
    read_preference(field, preference)?;
    // A known preference is one of the enum's few values.
    u8::try_from(preference).map_err(|_| Status::internal("read preference out of range"))
}

/// The client application a session's metadata names, carried into the
/// source of each of its statements.
#[derive(Debug, Clone, Default)]
struct ClientApp {
    app: String,
    version: String,
}

impl ClientApp {
    fn from_metadata(metadata: &tonic::metadata::MetadataMap) -> Self {
        let get = |key: &str| {
            metadata
                .get(key)
                .and_then(|v| v.to_str().ok())
                .map(String::from)
                .unwrap_or_default()
        };
        Self {
            app: get(grpc_keys::APP),
            version: get(grpc_keys::VERSION),
        }
    }
}

/// Render settings back for the client, so a Configure is confirmed by what is
/// in effect rather than by what was asked for.
fn settings_to_proto(s: &ConnectionSettings) -> Configure {
    // A fence or a pin set without a level is still in effect, so the read
    // concern is reported when any of its parts is.
    let read_concern_set = s.read_concern.is_some()
        || s.after_ts.is_some()
        || s.after_position.is_some()
        || s.readiness.is_some()
        || s.at_timestamp.is_some();
    Configure {
        read_concern: read_concern_set.then(|| replication::ReadConcern {
            level: s.read_concern.map_or(0, i32::from),
            after_ts: s.after_ts.unwrap_or(0),
            after_position: s.after_position.map(super::causal::position_to_proto),
            readiness: s.readiness.map_or(
                replication::Readiness::Unspecified,
                super::causal::readiness_to_proto,
            ) as i32,
            at_timestamp: s.at_timestamp.unwrap_or(0),
        }),
        write_concern: s.write_concern.as_ref().map(write_concern_to_proto),
        read_preference: s.read_preference.map(i32::from),
        timeout_outcome: s.timeout_outcome.map(|outcome| {
            match outcome {
                TimeoutOutcome::Rollback => ProtoTimeoutOutcome::Rollback,
                TimeoutOutcome::Commit => ProtoTimeoutOutcome::Commit,
            }
            .into()
        }),
        vector_consistency: s.vector_consistency.map(vector_consistency_to_proto),
        vector_build_wait_ms: s.vector_build_wait.map(build_wait_ms),
        // Set in whole MiB within the 4096 MiB ceiling, so it fits.
        query_memory_limit_mb: s
            .query_memory_limit
            .and_then(|bytes| u32::try_from(bytes >> 20).ok()),
        statement_timeout_ms: s.statement_timeout.map(StatementTimeout::as_millis),
    }
}

/// Map a neutral event back to a gRPC server frame; `history` qualifies a
/// commit's log position.
fn event_to_frame(
    request_id: u64,
    event: SessionEvent,
    history: Option<coordinode_core::txn::read_concern::HistoryId>,
) -> ServerFrame {
    let event = match event {
        SessionEvent::CursorOpen { columns } => Event::CursorOpen(CursorOpen { columns }),
        SessionEvent::Rows { rows } => Event::Rows(RowBatch {
            rows: rows
                .into_iter()
                .map(|values| query::Row {
                    values: values.iter().map(value_to_proto_pub).collect(),
                })
                .collect(),
        }),
        SessionEvent::CursorEnd { stats } => Event::CursorEnd(CursorEnd {
            stats: Some(stats_to_proto(stats)),
        }),
        // `commit_ts` is present in every mode; a position only where there
        // is a log, qualified by its history.
        SessionEvent::Committed { receipt } => Event::Committed(Committed {
            commit_ts: receipt.commit_ts.as_raw(),
            position: history.zip(receipt.applied_index).map(|(history, index)| {
                super::causal::position_to_proto(
                    coordinode_core::txn::read_concern::HistoryPosition { history, index },
                )
            }),
        }),
        SessionEvent::Error(f) => Event::Error(session_error(&status(f))),
        SessionEvent::ConnectionStatus { state, settings } => {
            Event::ConnectionStatus(ProtoConnectionStatus {
                writable: state.writable,
                connected: state.connected,
                leader_id: state.leader_id,
                served_by_leader: state.served_by_leader,
                raft_term: state.raft_term,
                voters: state.voters,
                voters_reachable: state.voters_reachable,
                settings: Some(settings_to_proto(&settings)),
            })
        }
    };
    ServerFrame {
        request_id,
        event: Some(event),
    }
}

fn stats_to_proto(stats: SessionStats) -> query::QueryStats {
    query::QueryStats {
        nodes_created: stats.nodes_created,
        nodes_deleted: stats.nodes_deleted,
        edges_created: stats.edges_created,
        edges_deleted: stats.edges_deleted,
        properties_set: stats.properties_set,
        execution_time_ms: stats.execution_time_ms,
        receipt: Some(super::causal::receipt_to_proto(stats.receipt)),
        served_by_leader: stats.served_by_leader,
        commit_ts: stats.commit_ts,
        read_as_of_ts: stats.read_as_of_ts,
    }
}

/// Carry a status through the session core: its code, message and encoded
/// details, which [`status`] turns back into the same status.
pub(crate) fn failure(status: &Status) -> Failure {
    let code = match status.code() {
        // A failure always has a non-OK class; an OK status here would be a
        // bug upstream, and Unknown is the honest answer for it.
        Code::Ok | Code::Unknown => ErrorCode::Unknown,
        Code::Cancelled => ErrorCode::Cancelled,
        Code::InvalidArgument => ErrorCode::InvalidArgument,
        Code::DeadlineExceeded => ErrorCode::DeadlineExceeded,
        Code::NotFound => ErrorCode::NotFound,
        Code::AlreadyExists => ErrorCode::AlreadyExists,
        Code::PermissionDenied => ErrorCode::PermissionDenied,
        Code::ResourceExhausted => ErrorCode::ResourceExhausted,
        Code::FailedPrecondition => ErrorCode::FailedPrecondition,
        Code::Aborted => ErrorCode::Aborted,
        Code::OutOfRange => ErrorCode::OutOfRange,
        Code::Unimplemented => ErrorCode::Unimplemented,
        Code::Internal => ErrorCode::Internal,
        Code::Unavailable => ErrorCode::Unavailable,
        Code::DataLoss => ErrorCode::DataLoss,
        Code::Unauthenticated => ErrorCode::Unauthenticated,
    };
    Failure {
        code,
        message: status.message().to_string(),
        details: status.details().to_vec(),
    }
}

/// The status a failure carried through the session core stands for.
pub(crate) fn status(f: Failure) -> Status {
    let code = match f.code {
        ErrorCode::Cancelled => Code::Cancelled,
        ErrorCode::Unknown => Code::Unknown,
        ErrorCode::InvalidArgument => Code::InvalidArgument,
        ErrorCode::DeadlineExceeded => Code::DeadlineExceeded,
        ErrorCode::NotFound => Code::NotFound,
        ErrorCode::AlreadyExists => Code::AlreadyExists,
        ErrorCode::PermissionDenied => Code::PermissionDenied,
        ErrorCode::ResourceExhausted => Code::ResourceExhausted,
        ErrorCode::FailedPrecondition => Code::FailedPrecondition,
        ErrorCode::Aborted => Code::Aborted,
        ErrorCode::OutOfRange => Code::OutOfRange,
        ErrorCode::Unimplemented => Code::Unimplemented,
        ErrorCode::Internal => Code::Internal,
        ErrorCode::Unavailable => Code::Unavailable,
        ErrorCode::DataLoss => Code::DataLoss,
        ErrorCode::Unauthenticated => Code::Unauthenticated,
    };
    Status::with_details(code, f.message, f.details.into())
}

mod engine;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
