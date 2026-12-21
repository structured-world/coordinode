//! Session lifecycle and dispatch.
//!
//! [`SessionManager`] opens [`Session`]s; a session is driven by [`Session::run`],
//! which reads neutral ops from one channel and funnels neutral events to
//! another, with the single outbound writer living here, not in the transport
//! binding. Every request runs on its own task, so three concurrent queries
//! are three independent cursors. An interactive transaction is not the
//! session's: it lives on its owner, which runs its commands one at a time
//! in the order they arrive and ends it; the session only attaches to it. The
//! commands one stream sends for one transaction keep their order on the way
//! there: each is passed on once the one before it has its place at the
//! owner (runs, or waits in the owner's queue), not once it has answered, so
//! a pipelined chain flows. Closing the stream between commands detaches it;
//! the transactions stay open for another stream to continue. A statement of
//! a transaction whose answer cannot reach the client, because the stream
//! went away while it ran, aborts the transaction: the client cannot know
//! what it did, and a statement never runs twice. A query is run by opening
//! a server-side cursor through the injected [`CursorEngine`] and paging it
//! into `CursorOpen` / `Rows`* / `CursorEnd`.

use std::collections::HashMap;
use std::sync::Arc;

use coordinode_core::access::AuthenticatedPrincipal;
use coordinode_core::graph::types::Value;
use coordinode_core::txn::command::TransactionId;
use parking_lot::Mutex;
use tokio::sync::{Notify, mpsc, watch};

use coordinode_core::budget::CancelFlag;
use coordinode_core::txn::operation::OperationDescriptor;

use crate::engine::{
    BeginStep, CursorEngine, EngineError, InTransaction, StatementCall, TransactionStart,
};
use crate::registry::SessionRegistry;
use crate::slots::{
    Claim, CommandSlot, CommandSlots, SessionSlots, SlotCount, SlotWaitEnd, SlotWaitFailed,
    TurnPlace, TurnRefused,
};
use crate::types::{
    ConnectionSettings, ConnectionState, ErrorCode, Failure, SessionEvent, SessionOp, SessionStats,
    StatementSource,
};

/// An inbound op tagged with its session-scoped request id.
pub type InOp = (u64, SessionOp);

/// An outbound event tagged with the request id it answers.
pub type OutEvent = (u64, SessionEvent);

/// Rows pulled from a cursor per batch before the next `Rows` event is emitted.
const CURSOR_BATCH: usize = 1024;

/// What every session of a member shares, whatever engine it runs on: the
/// registry, the connection state and the member's command slots. A binding
/// that opens each session on its own engine (bound to the session's
/// namespace and principal) holds this alone.
pub struct SessionHost {
    registry: Arc<SessionRegistry>,
    connection: watch::Receiver<ConnectionState>,
    /// The member's slots its sessions' commands run in.
    slots: CommandSlots,
}

/// Opens sessions backed by one engine and one shared registry.
pub struct SessionManager {
    engine: Arc<dyn CursorEngine>,
    host: SessionHost,
}

impl SessionHost {
    /// Sessions registered in the shared session `registry` that powers
    /// operational introspection (`SHOW SESSIONS` / `SHOW TRANSACTIONS`).
    /// Clients draw their transaction IDs.
    ///
    /// Sessions report a connection that is always writable, which is the truth
    /// for an embedded database: there is no cluster to lose touch with. Use
    /// [`Self::with_connection`] where there is one.
    pub fn new(registry: Arc<SessionRegistry>) -> Self {
        let (_tx, rx) = watch::channel(ConnectionState {
            writable: true,
            connected: true,
            leader_id: None,
            served_by_leader: true,
            raft_term: 0,
            voters: 1,
            voters_reachable: 1,
        });
        Self {
            registry,
            connection: rx,
            // As many as can be counted: the binding that serves clients
            // names the member's own with `with_command_slots`.
            slots: CommandSlots::new(UNBOUNDED, UNBOUNDED, 0),
        }
    }

    /// Run every session's commands in `slots`, the member's: a command past
    /// the member's or its session's slots is refused before it runs.
    pub fn with_command_slots(mut self, slots: CommandSlots) -> Self {
        self.slots = slots;
        self
    }

    /// Report connection state from `connection` instead of assuming a
    /// standalone node.
    ///
    /// The sender behind it is whatever watches the cluster: sessions read the
    /// current value and are woken on change, which is what lets a client be
    /// told that its node reached a leader again rather than having to ask.
    pub fn with_connection(mut self, connection: watch::Receiver<ConnectionState>) -> Self {
        self.connection = connection;
        self
    }

    /// Open a new session for `peer` whose statements run on `engine`, the
    /// engine of the namespace the session was established in, opened by
    /// `authenticated` when its connection proved a principal: both fixed
    /// for the session's life.
    pub fn open_on(
        &self,
        peer: String,
        engine: Arc<dyn CursorEngine>,
        authenticated: Option<Arc<AuthenticatedPrincipal>>,
    ) -> Session {
        let session_id = self.registry.register_session(peer);
        Session {
            session_id,
            authenticated,
            engine,
            registry: Arc::clone(&self.registry),
            connection: self.connection.clone(),
            settings: Mutex::new(ConnectionSettings::default()),
            cancels: Cancels::default(),
            slots: self.slots.session(),
        }
    }
}

impl SessionManager {
    /// Create a session manager backed by `engine` and the shared session
    /// `registry`; see [`SessionHost::new`].
    pub fn new(engine: Arc<dyn CursorEngine>, registry: Arc<SessionRegistry>) -> Self {
        Self {
            engine,
            host: SessionHost::new(registry),
        }
    }

    /// See [`SessionHost::with_command_slots`].
    pub fn with_command_slots(mut self, slots: CommandSlots) -> Self {
        self.host = self.host.with_command_slots(slots);
        self
    }

    /// See [`SessionHost::with_connection`].
    pub fn with_connection(mut self, connection: watch::Receiver<ConnectionState>) -> Self {
        self.host = self.host.with_connection(connection);
        self
    }

    /// Open a new session for `peer` on this manager's engine, registering it
    /// so it is visible to introspection until its stream closes.
    pub fn open(&self, peer: String) -> Session {
        self.host.open_on(peer, Arc::clone(&self.engine), None)
    }

    /// See [`SessionHost::open_on`].
    pub fn open_on(
        &self,
        peer: String,
        engine: Arc<dyn CursorEngine>,
        authenticated: Option<Arc<AuthenticatedPrincipal>>,
    ) -> Session {
        self.host.open_on(peer, engine, authenticated)
    }
}

/// The most slots there can be.
const UNBOUNDED: SlotCount = match SlotCount::new(SlotCount::MAX) {
    Some(slots) => slots,
    None => unreachable!(),
};

/// A live multiplexed session.
///
/// Transport-agnostic: it consumes neutral [`SessionOp`]s and produces neutral
/// [`SessionEvent`]s. It holds the query engine and the shared session
/// registry; clients draw their transaction IDs, and the transactions
/// themselves live on the leader.
pub struct Session {
    session_id: u64,
    /// The principal the session's connection proved and the evidence it
    /// proved it with; `None` for a connection that proved none.
    authenticated: Option<Arc<AuthenticatedPrincipal>>,
    engine: Arc<dyn CursorEngine>,
    registry: Arc<SessionRegistry>,
    /// What the serving node can currently do for this connection. Read on
    /// demand and watched for changes, which are pushed to the client.
    connection: watch::Receiver<ConnectionState>,
    /// Settings this connection applies to statements that carry none. Behind
    /// a lock because a Configure lands on the session task while statements
    /// dispatched from it read the settings.
    settings: Mutex<ConnectionSettings>,
    /// The statements in flight, for a Cancel to reach.
    cancels: Cancels,
    /// The slots this session's commands run in, within the member's.
    slots: SessionSlots,
}

impl Session {
    /// The principal the session was opened by and the evidence that
    /// authenticated it; `None` when its connection proved no principal.
    pub fn authenticated(&self) -> Option<&AuthenticatedPrincipal> {
        self.authenticated.as_deref()
    }

    /// Drive the session: read ops until the inbound channel closes, dispatch
    /// each on its own task so concurrent requests do not block one another, and
    /// funnel every event to `out`. Returns once the inbound channel is closed;
    /// in-flight dispatch tasks keep `out` alive until they complete, so the
    /// receiver observes end-of-stream only after every event is sent.
    ///
    /// The registry tracks each request as in-flight for its lifetime and drops
    /// the session when the stream closes. The transactions the session used
    /// stay open on their owner: closing a stream detaches it, it does not roll
    /// anything back.
    pub async fn run(mut self, mut ops: mpsc::Receiver<InOp>, out: mpsc::Sender<OutEvent>) {
        let mut lanes = Lanes::default();
        loop {
            tokio::select! {
                maybe_op = ops.recv() => {
                    let Some((request_id, op)) = maybe_op else { break };
                    self.handle_op(request_id, op, &mut lanes, &out).await;
                }
                // The node's ability to serve this connection changed. Tell the
                // client unsolicited, under request_id zero: the change it
                // usually waits for is one nobody asked about, and being told
                // beats polling with an interval guessed from how long an
                // election might take.
                Ok(()) = self.connection.changed() => {
                    let state = self.connection.borrow().clone();
                    let settings = self.settings.lock().clone();
                    let _ = out
                        .send((0, SessionEvent::ConnectionStatus { state, settings }))
                        .await;
                }
            }
        }
        self.registry.close_session(self.session_id);
    }

    /// Dispatch one inbound op: a statement, a transaction command or a
    /// session control.
    async fn handle_op(
        &self,
        request_id: u64,
        op: SessionOp,
        lanes: &mut Lanes,
        out: &mpsc::Sender<OutEvent>,
    ) {
        // A session SET changes this session's settings, on this task like a
        // Configure so the next statement already runs under it, and answers
        // with the empty result the statement has. Never the engine's own
        // settings: those are every other session's too.
        if let SessionOp::Execute { query, .. } = &op
            && let Some(change) = self.engine.session_setting(query)
        {
            let change = match change {
                Ok(change) => change,
                Err(refused) => {
                    send_error(out, request_id, refused.0).await;
                    return;
                }
            };
            self.settings.lock().apply(&change);
            let opened = SessionEvent::CursorOpen {
                columns: Vec::new(),
            };
            if out.send((request_id, opened)).await.is_ok() {
                let ended = SessionEvent::CursorEnd {
                    stats: SessionStats::default(),
                };
                let _ = out.send((request_id, ended)).await;
            }
            return;
        }
        match op {
            // A transaction's operation is named on its begin or its commit:
            // one named on a statement inside it would bind part of the
            // transaction.
            SessionOp::Execute {
                transaction: Some(_),
                operation: Some(_),
                ..
            } => {
                send_error(
                    out,
                    request_id,
                    Failure::new(
                        ErrorCode::InvalidArgument,
                        "a statement inside a transaction carries no operation; name it on \
                         the transaction's begin or commit",
                    ),
                )
                .await;
            }
            // A transaction runs under the settings fixed at its begin: a
            // statement naming its own would silently not get them.
            SessionOp::Execute {
                transaction: Some(_),
                ref settings,
                ..
            } if settings.names_concern() => {
                send_error(
                    out,
                    request_id,
                    Failure::new(
                        ErrorCode::InvalidArgument,
                        "a statement inside a transaction names no concern or read \
                         preference; the transaction runs under those its begin took from \
                         the session",
                    ),
                )
                .await;
            }
            // A read protected until a commit needs a transaction to commit.
            SessionOp::Execute {
                transaction: None,
                for_update: true,
                ..
            } => {
                send_error(
                    out,
                    request_id,
                    Failure::new(
                        ErrorCode::InvalidArgument,
                        "a statement reads for update only within a transaction",
                    ),
                )
                .await;
            }
            // Its settings are taken now, so a Configure that arrives after
            // it does not reach back.
            SessionOp::Execute {
                query,
                params,
                transaction,
                settings,
                source,
                operation,
                for_update,
            } => {
                // Its time counts from here, a wait for a slot included.
                let received = std::time::Instant::now();
                // Claimed before anything of the statement is placed: a
                // refused one leaves its transaction's order and begin as
                // they were.
                let Some(claim) = self.claim(transaction.is_some_and(|id| lanes.waits(id))) else {
                    send_error(out, request_id, self.engine.busy()).await;
                    return;
                };
                let settings = self.settings.lock().under(&settings);
                let until = self.engine.statement_deadline(received, &settings);
                let statement = Statement {
                    request_id,
                    query,
                    params,
                    settings,
                    source,
                    operation,
                    cancel: self.cancels.register(request_id),
                    until,
                };
                match transaction {
                    None => self.spawn(out, |engine, _, out| async move {
                        let request_id = statement.request_id;
                        let slot = match seated(&engine, &out, claim, until, &statement.cancel.flag)
                            .await
                        {
                            Ok(slot) => slot,
                            Err(Unseated { failure, kept }) => {
                                drop(statement);
                                let last = Some(SessionEvent::Error(failure));
                                finish(&out, kept, request_id, last).await;
                                return;
                            }
                        };
                        let last = execute(&engine, statement, None, &out).await;
                        finish(&out, slot, request_id, last).await;
                    }),
                    Some(id) => {
                        // The transaction's first statement carries its begin.
                        let start = lanes.starts.remove(&id).map(|pending| pending.start);
                        let lane = lanes.step(id);
                        self.registry.attach(self.session_id, id);
                        self.spawn(out, move |engine, _, out| async move {
                            let request_id = statement.request_id;
                            // A Cancel or the stream closing ends its wait for
                            // its turn: it passes its place to the command
                            // before it, so the ones after it wait for that
                            // one, and is answered, keeping its claim until
                            // the answer has room.
                            let flag = &statement.cancel.flag;
                            if !cancel_on_close(&out, flag, lane.turn_unless(flag)).await {
                                drop(statement);
                                lane.pass();
                                let cancelled = Failure::new(
                                    ErrorCode::Cancelled,
                                    "the statement was cancelled",
                                );
                                let last = Some(SessionEvent::Error(cancelled));
                                finish(&out, claim, request_id, last).await;
                                return;
                            }
                            // Its turn first, then its slot: a slot never sits
                            // with a command waiting for the one before it.
                            let slot =
                                match seated(&engine, &out, claim, until, &statement.cancel.flag)
                                    .await
                                {
                                    Ok(slot) => slot,
                                    Err(Unseated { failure, kept }) => {
                                        drop(statement);
                                        lane.pass();
                                        let last = Some(SessionEvent::Error(failure));
                                        finish(&out, kept, request_id, last).await;
                                        return;
                                    }
                                };
                            let transaction = InTransaction {
                                id,
                                start,
                                for_update,
                            };
                            let last =
                                execute(&engine, statement, Some((&transaction, &lane)), &out)
                                    .await;
                            // A statement that ran stays in its transaction
                            // whether or not its answer gets through: a client
                            // without it does not continue, and another may.
                            finish(&out, slot, request_id, last).await;
                        });
                    }
                }
            }

            // Nothing is sent: the transaction's first command carries the
            // begin, so opening it costs no call of its own. The session's
            // settings are taken now: they are the transaction's for its
            // life. A refused start answers on the command that carried it.
            SessionOp::Begin {
                transaction,
                operation,
            } => {
                let pending = PendingStart {
                    start: TransactionStart {
                        settings: self.settings.lock().clone(),
                        operation,
                    },
                    request_id,
                };
                self.registry.attach(self.session_id, transaction);
                // A second begin under an ID whose first was not sent yet:
                // the first opens it, and this one is refused on its own
                // request as a start naming an open ID, as when the first
                // had run.
                if let Some(earlier) = lanes.starts.insert(transaction, pending) {
                    self.open_alone(transaction, earlier, lanes, out).await;
                    if let Some(this) = lanes.starts.remove(&transaction) {
                        self.open_alone(transaction, this, lanes, out).await;
                    }
                }
            }

            SessionOp::Commit {
                transaction,
                operation,
                expect,
                overlap_wait,
            } => {
                let received = std::time::Instant::now();
                // A transaction whose begin no statement carried opens first,
                // as a command of its own in this one's lane, with a claim
                // of its own.
                let opens = lanes.starts.contains_key(&transaction);
                let begin = if opens {
                    let Some(claim) = self.claim(lanes.waits(transaction)) else {
                        send_error(out, request_id, self.engine.busy()).await;
                        return;
                    };
                    Some(claim)
                } else {
                    None
                };
                // Refused before the transaction's order moves: the commit can
                // be sent again, and runs after the same commands.
                let Some(claim) = self.claim(opens || lanes.waits(transaction)) else {
                    drop(begin);
                    send_error(out, request_id, self.engine.busy()).await;
                    return;
                };
                if let Some(begin) = begin
                    && let Some(pending) = lanes.starts.remove(&transaction)
                {
                    self.open(transaction, pending, begin, lanes, out);
                }
                let lane = lanes.step(transaction);
                let session_id = self.session_id;
                let settings = self.settings.lock().clone();
                // A Cancel naming the commit stops it while it waits for a
                // slot or its turn on its keys, before it is submitted.
                let cancel = self.cancels.register(request_id);
                self.spawn(out, move |engine, registry, out| async move {
                    // Its time counts from its receipt, as a statement's, the
                    // wait for the command before it included.
                    let until = engine.statement_deadline(received, &settings);
                    // A Cancel naming it or its time running out ends its
                    // wait for its turn: it was never submitted, passes its
                    // place to the command before it, so the ones after it
                    // keep their order, and gives its claim back.
                    // A turn already there is taken: a Cancel arriving with
                    // it is met by the commit's own checks before submission.
                    let stopped = tokio::select! {
                        biased;
                        () = lane.after_previous() => None,
                        () = cancel.flag.thrown() => Some(Failure::new(
                            ErrorCode::Cancelled,
                            "the commit was cancelled while it waited for its turn; it was not submitted",
                        )),
                        () = time_out_at(until) => Some(Failure::new(
                            ErrorCode::DeadlineExceeded,
                            "the commit ran out of time waiting for its turn; it was not submitted",
                        )),
                    };
                    if let Some(failure) = stopped {
                        lane.pass();
                        drop(cancel);
                        let last = Some(SessionEvent::Error(failure));
                        finish(&out, claim, request_id, last).await;
                        return;
                    }
                    let slot = match seated(&engine, &out, claim, until, &cancel.flag).await {
                        Ok(slot) => slot,
                        Err(Unseated { failure, kept }) => {
                            // Not committed: the transaction stays open,
                            // and the commit can be sent again.
                            lane.pass();
                            let last = Some(SessionEvent::Error(failure));
                            finish(&out, kept, request_id, last).await;
                            return;
                        }
                    };
                    // The wait on its keys is part of the command: it ends
                    // with the command's time and a Cancel naming it. The
                    // stream going away does not stop it: a commit runs to
                    // its end, and its client resolves it by its operation.
                    let flag = cancel.flag.clone();
                    let committed = blocking(move || {
                        engine.commit_transaction(
                            transaction,
                            operation.as_ref(),
                            &expect,
                            crate::engine::CommitWait {
                                overlap: overlap_wait,
                                until,
                                cancel: &flag,
                            },
                        )
                    })
                    .await;
                    drop(cancel);
                    lane.release();
                    registry.detach(session_id, &transaction);
                    let event = match committed {
                        Ok(receipt) => SessionEvent::Committed { receipt },
                        Err(failure) => SessionEvent::Error(failure),
                    };
                    finish(&out, slot, request_id, Some(event)).await;
                });
            }

            // Silent, as a rollback of a transaction already resolved is: the
            // client asked to discard, and nothing it can do depends on the
            // answer.
            SessionOp::Rollback { transaction } => {
                // A begin no command carried yet opened nothing to discard.
                if lanes.starts.remove(&transaction).is_some() {
                    self.registry.detach(self.session_id, &transaction);
                    return;
                }
                // A rollback only ends work: a member busy with other commands
                // still runs it, in one of the session's slots for that.
                let Some(ending) = self.slots.take_ending() else {
                    send_error(out, request_id, self.engine.busy()).await;
                    return;
                };
                let lane = lanes.step(transaction);
                let session_id = self.session_id;
                self.spawn(out, move |engine, registry, _| async move {
                    let _ending = ending;
                    // After every command sent before it has run, an open
                    // that has not finished included: it never leaves a
                    // context it overtook alive.
                    lane.after_previous().await;
                    let _ = blocking(move || engine.rollback_transaction(transaction)).await;
                    lane.release();
                    registry.detach(session_id, &transaction);
                });
            }

            // Stops the statement at its next check, which answers it with
            // a cancellation; one already finished is unaffected.
            SessionOp::Cancel { target_request_id } => self.cancels.cancel(target_request_id),

            // Settings are connection-wide, so this is handled on the session's
            // own task rather than spawned: a change must be in effect before
            // the next statement is dispatched, and the answer reports what is
            // in effect rather than what was asked for.
            SessionOp::Configure(change) => {
                let settings = {
                    let mut current = self.settings.lock();
                    current.apply(&change);
                    current.clone()
                };
                let event = SessionEvent::ConnectionStatus {
                    state: self.connection.borrow().clone(),
                    settings,
                };
                let _ = out.send((request_id, event)).await;
            }
        }
    }

    /// Open `transaction` with `pending` as a command of its own, in a slot of
    /// its own. Refused for want of one, it opens nothing, and the begin's
    /// request says why, from the session's task like any other refusal.
    async fn open_alone(
        &self,
        transaction: TransactionId,
        pending: PendingStart,
        lanes: &mut Lanes,
        out: &mpsc::Sender<OutEvent>,
    ) {
        // A start waits for its causal bound like a read: it runs in a slot.
        let Some(claim) = self.claim(lanes.waits(transaction)) else {
            self.registry.detach(self.session_id, &transaction);
            send_error(out, pending.request_id, self.engine.busy()).await;
            return;
        };
        self.open(transaction, pending, claim, lanes, out);
    }

    /// Open `transaction` with `pending` in its lane, in the slot `claim`
    /// gives: for a transaction whose first command is not a statement. Only
    /// a refusal answers, on the begin's request.
    fn open(
        &self,
        transaction: TransactionId,
        pending: PendingStart,
        claim: Seat,
        lanes: &mut Lanes,
        out: &mpsc::Sender<OutEvent>,
    ) {
        // Its time counts from the command that opens it.
        let received = std::time::Instant::now();
        let lane = lanes.step(transaction);
        // A Cancel naming the begin reaches its start, from the moment it is
        // received.
        let registered = self.cancels.register(pending.request_id);
        self.spawn(out, move |engine, _, out| async move {
            let PendingStart { start, request_id } = pending;
            let cancel = registered.flag.clone();
            // The whole start, its wait for its turn and for its bound
            // included, ends when the stream goes away: nobody waits for its
            // answer.
            // Cancelled while it waits for its turn, it passes its place to
            // the command before it and opens nothing, keeping its claim
            // until its answer has room.
            if !cancel_on_close(&out, &cancel, lane.turn_unless(&cancel)).await {
                drop(registered);
                lane.pass();
                let cancelled = Failure::new(ErrorCode::Cancelled, "the start was cancelled");
                finish(
                    &out,
                    claim,
                    request_id,
                    Some(SessionEvent::Error(cancelled)),
                )
                .await;
                return;
            }
            let until = engine.statement_deadline(received, &start.settings);
            let slot = match seated(&engine, &out, claim, until, &cancel).await {
                Ok(slot) => slot,
                Err(Unseated { failure, kept }) => {
                    drop(registered);
                    lane.pass();
                    finish(&out, kept, request_id, Some(SessionEvent::Error(failure))).await;
                    return;
                }
            };
            // What only waits for others waits on the runtime, holding no
            // thread; what is left opens on the blocking pool.
            // The command's deadline ends the start, its wait included, here
            // and on the member that holds it: a start that does not finish
            // by then opens nothing.
            let beginning = async {
                let step = match engine.prepare_begin(
                    transaction,
                    &start.settings,
                    start.operation.as_ref(),
                    until,
                    &cancel,
                ) {
                    Some(ready) => ready.await,
                    None => Ok(BeginStep::Ready),
                };
                match step {
                    Ok(BeginStep::Begun) => Ok(()),
                    Ok(BeginStep::Ready) => {
                        let flag = cancel.clone();
                        blocking(move || {
                            engine.begin_transaction(
                                transaction,
                                &start.settings,
                                start.operation.as_ref(),
                                until,
                                &flag,
                            )
                        })
                        .await
                    }
                    Err(refused) => Err(refused.0),
                }
            };
            let begun = cancel_on_close(&out, &cancel, beginning).await;
            drop(registered);
            lane.release();
            finish(&out, slot, request_id, begun.err().map(SessionEvent::Error)).await;
        });
    }

    /// A slot for a command, or a place to wait for one; `after_earlier` for
    /// a command that waits for an earlier one of its transaction first, so
    /// it takes its slot only once that one has its place. `None` when the
    /// member's or the session's waiting places are taken too.
    fn claim(&self, after_earlier: bool) -> Option<Seat> {
        if after_earlier {
            return self.slots.turn_place().map(Seat::AfterEarlier);
        }
        self.slots.claim().map(Seat::Claimed)
    }

    /// Run `request` on its own task, counted as in flight for its lifetime.
    /// A command gives its slot back once its last answer has room, before
    /// handing it over: a client that sends its next command on that answer
    /// finds the slot free.
    fn spawn<F, Fut>(&self, out: &mpsc::Sender<OutEvent>, request: F)
    where
        F: FnOnce(Arc<dyn CursorEngine>, Arc<SessionRegistry>, mpsc::Sender<OutEvent>) -> Fut,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        let registry = Arc::clone(&self.registry);
        let session_id = self.session_id;
        registry.request_started(session_id);
        let work = request(
            Arc::clone(&self.engine),
            Arc::clone(&self.registry),
            out.clone(),
        );
        tokio::spawn(async move {
            work.await;
            registry.request_finished(session_id);
        });
    }
}

/// Run a blocking engine call on the blocking pool: a commit drives a Raft
/// proposal, and a wait for a transaction's turn parks its thread.
async fn blocking<T: Send + 'static>(
    call: impl FnOnce() -> Result<T, EngineError> + Send + 'static,
) -> Result<T, Failure> {
    match tokio::task::spawn_blocking(call).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(e)) => Err(e.0),
        Err(join) => Err(lost_call(join)),
    }
}

/// The commands this stream sent for each transaction, each one a step that
/// the next waits on, and the begins its transactions' first commands carry.
#[derive(Default)]
struct Lanes {
    steps: HashMap<TransactionId, Arc<LaneStep>>,
    starts: HashMap<TransactionId, PendingStart>,
}

impl Lanes {
    /// The step of the next command for transaction `id`, after the one sent
    /// before.
    fn step(&mut self, id: TransactionId) -> LanePosition {
        // Steps nobody holds any more hold nobody back.
        self.steps.retain(|_, step| step.holder().is_some());
        // After the step holding the place last, past any given up since.
        let before = self.steps.get(&id).and_then(LaneStep::holder);
        let mine = Arc::new(LaneStep::after(before));
        self.steps.insert(id, Arc::clone(&mine));
        LanePosition { mine }
    }

    /// Whether the next command for transaction `id` would wait for an
    /// earlier one: a command of it still holds its place.
    fn waits(&self, id: TransactionId) -> bool {
        self.steps.get(&id).and_then(LaneStep::holder).is_some()
    }
}

/// A begin this stream received and has not sent yet: the transaction's
/// first command carries it.
struct PendingStart {
    start: TransactionStart,
    /// The begin's request, answered when the start is refused on its own.
    request_id: u64,
}

/// Where a command stands in its stream's order for one transaction.
struct LanePosition {
    mine: Arc<LaneStep>,
}

impl LanePosition {
    /// Wait until the command sent before has its place at the owner.
    async fn after_previous(&self) {
        if let Some(before) = self.mine.before() {
            before.released().await;
        }
    }

    /// Wait for this command's turn unless `cancel` is thrown first: whether
    /// it got its turn.
    async fn turn_unless(&self, cancel: &CancelFlag) -> bool {
        tokio::select! {
            biased;
            () = cancel.thrown() => false,
            () = self.after_previous() => true,
        }
    }

    /// Give up a turn this command will not take: the commands after it
    /// wait for the ones before it instead, and nothing of this one waits.
    fn pass(&self) {
        self.mine.pass();
    }

    /// This command ran: the next one of its transaction may go.
    fn release(&self) {
        self.mine.release();
    }
}

/// One command's place in its lane: released once the command has run at
/// the transaction's owner, whatever becomes of its answer. A command that gives its
/// turn up passes its place to the one before it, so whoever waits for it
/// waits for that one instead, and nothing of it is left waiting.
struct LaneStep {
    place: Mutex<Place>,
    notify: Notify,
}

/// Where a [`LaneStep`] stands.
enum Place {
    /// Holding its place, after `before`, the step sent before it that was
    /// still holding one then.
    Held { before: Option<Arc<LaneStep>> },
    /// Done with: nobody after it waits for it.
    Released,
    /// Given up: waiting for it is waiting for `before`.
    Passed { before: Option<Arc<LaneStep>> },
}

impl LaneStep {
    fn after(before: Option<Arc<LaneStep>>) -> Self {
        Self {
            place: Mutex::new(Place::Held { before }),
            notify: Notify::new(),
        }
    }

    fn release(&self) {
        let mut place = self.place.lock();
        // A step given up stays given up: it passed its place on already.
        if matches!(*place, Place::Held { .. }) {
            *place = Place::Released;
            drop(place);
            self.notify.notify_waiters();
        }
    }

    /// Give this step's place up to the one before it.
    fn pass(&self) {
        let mut place = self.place.lock();
        if let Place::Held { before } = &mut *place {
            *place = Place::Passed {
                before: before.take(),
            };
            drop(place);
            self.notify.notify_waiters();
        }
    }

    /// The step before this one, while it holds its place.
    fn before(&self) -> Option<Arc<LaneStep>> {
        match &*self.place.lock() {
            Place::Held { before } => before.clone(),
            Place::Released | Place::Passed { .. } => None,
        }
    }

    /// The step a command sent after this one waits for: this one, or the
    /// one it passed its place to; `None` when nobody holds one.
    fn holder(self: &Arc<Self>) -> Option<Arc<LaneStep>> {
        let mut at = Arc::clone(self);
        loop {
            let next = match &*at.place.lock() {
                Place::Held { .. } => return Some(Arc::clone(&at)),
                Place::Released | Place::Passed { before: None } => return None,
                Place::Passed {
                    before: Some(before),
                } => Arc::clone(before),
            };
            at = next;
        }
    }

    /// Wait until nobody holds this step's place any more: it is released,
    /// or it was given up and the one it passed its place to is.
    async fn released(self: &Arc<Self>) {
        let mut at = Arc::clone(self);
        loop {
            let next = {
                // Registered before the check, so a release or a pass
                // between the two is not missed.
                let notified = at.notify.notified();
                let next = match &*at.place.lock() {
                    Place::Released | Place::Passed { before: None } => return,
                    Place::Passed {
                        before: Some(before),
                    } => Some(Arc::clone(before)),
                    Place::Held { .. } => None,
                };
                if next.is_none() {
                    notified.await;
                }
                next
            };
            if let Some(before) = next {
                at = before;
            }
        }
    }
}

/// The in-flight statements of one session, by request id, with the switch
/// that cancels each: what a Cancel naming the request throws.
#[derive(Clone, Default)]
struct Cancels(Arc<Mutex<HashMap<u64, CancelFlag>>>);

impl Cancels {
    /// Register `request_id` as in flight; its entry goes when the guard
    /// drops, with the statement.
    fn register(&self, request_id: u64) -> CancelGuard {
        let flag = CancelFlag::new();
        self.0.lock().insert(request_id, flag.clone());
        CancelGuard {
            cancels: self.clone(),
            request_id,
            flag,
        }
    }

    /// Cancel the statement `request_id`, if it is in flight.
    fn cancel(&self, request_id: u64) {
        if let Some(flag) = self.0.lock().get(&request_id) {
            flag.cancel();
        }
    }
}

/// A statement's registration among its session's cancellable requests.
struct CancelGuard {
    cancels: Cancels,
    request_id: u64,
    flag: CancelFlag,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.cancels.0.lock().remove(&self.request_id);
    }
}

/// Await `work` to its end, throwing `flag` if the response stream `out`
/// closes first: the work sees the cancel and stops, and is still awaited,
/// so whatever it holds (its slot among them) stays held until it has left.
/// Watched in place, with no task of its own per statement.
async fn cancel_on_close<F: std::future::Future>(
    out: &mpsc::Sender<OutEvent>,
    flag: &CancelFlag,
    work: F,
) -> F::Output {
    let mut work = std::pin::pin!(work);
    tokio::select! {
        biased;
        done = &mut work => return done,
        () = out.closed() => flag.cancel(),
    }
    work.await
}

/// One statement on its way to the engine.
struct Statement {
    request_id: u64,
    query: String,
    params: HashMap<String, Value>,
    /// The settings it runs under: its own over its session's at the moment
    /// it was received.
    settings: ConnectionSettings,
    /// Where in the client's code it was issued. Boxed: only a client in
    /// debug mode sends one, and inline it would triple the size of every
    /// statement waiting for its turn.
    source: Option<Box<StatementSource>>,
    /// The client operation an autonomous statement carries out.
    operation: Option<OperationDescriptor>,
    /// Its registration as cancellable, from the moment it is received.
    cancel: CancelGuard,
    /// When its time runs out, fixed at its receipt: its wait for a slot, its
    /// run and its answer all end there, whatever the defaults become.
    until: Option<std::time::Instant>,
}

/// Open a server-side cursor for one statement and page it into a
/// `CursorOpen` → `Rows`* → `CursorEnd` sequence (or a single `Error`).
///
/// `open_cursor` and `next_batch` are synchronous and may block for a long time:
/// a write drives a Raft commit (`block_in_place` + `block_on`), a read pages
/// from storage, and a transaction's statement may wait for its turn. Running
/// them directly on the async worker thread starves the runtime: under a burst
/// of concurrent writes every worker blocks inside a commit, leaving no worker
/// to drive the Raft apply loop the commits wait on, which deadlocks the whole
/// runtime. So each blocking call runs on the blocking pool via
/// [`spawn_blocking`](tokio::task::spawn_blocking); the cursor (`Send`) moves in
/// and back out per batch, keeping the stream's per-batch backpressure. A
/// statement that [opens in place](crate::PreparedStatement::opens_in_place)
/// (its cursor already open, or a read whose blocking work steps aside on its
/// own) opens on a task of its own on the runtime instead: no thread is
/// handed over, and this task, waiting on it, still sees the answers' stream
/// close and throws its cancel while it runs.
///
/// A statement of a transaction releases its place in `lane` once it has run
/// (its cursor opened, or its opening failed), not once its answer is read:
/// the next command of the transaction waits for the statement, never for
/// the client.
///
/// Returns the answer's last event, `CursorEnd` or `Error`, for the caller to
/// send once the statement's slot is back; `None` when the stream went away
/// before it.
async fn execute(
    engine: &Arc<dyn CursorEngine>,
    statement: Statement,
    transaction: Option<(&InTransaction, &LanePosition)>,
    out: &mpsc::Sender<OutEvent>,
) -> Option<SessionEvent> {
    let (transaction, lane) = transaction.unzip();
    let Statement {
        request_id,
        query,
        params,
        settings,
        source,
        operation,
        cancel,
        until,
    } = statement;
    // The stream going away stops the statement, a wait for its causal bound
    // included: its answer has nowhere to go.
    let mut call = Some(StatementCall {
        query,
        params,
        transaction: transaction.cloned(),
        settings,
        source,
        operation,
        cancel: cancel.flag.clone(),
        until,
    });
    // Admitted on the runtime first, where waiting holds no thread; then
    // opened on the blocking pool, where a write commits through Raft.
    let preparing = engine.prepare(&mut call);
    let cancel_flag = cancel.flag.clone();
    let opening = async {
        let opened = match (preparing, call) {
            (Some(preparing), _) => match preparing.await {
                Ok(prepared) => {
                    let open = move |prepared: Box<dyn crate::PreparedStatement>| {
                        let cursor = prepared.open()?;
                        let columns = cursor.columns();
                        Ok::<_, EngineError>((cursor, columns))
                    };
                    if prepared.opens_in_place() {
                        // Opened in place on a task of its own; what it
                        // leaves of itself opens on the blocking pool, once,
                        // and the runtime goes on while it waits there.
                        match tokio::spawn(async move { prepared.open_in_place() }).await {
                            Ok(Ok(crate::Opening::Opened(cursor))) => {
                                let columns = cursor.columns();
                                Ok(Ok((cursor, columns)))
                            }
                            Ok(Ok(crate::Opening::Rest(rest))) => {
                                // The rest waits for a thread in its place,
                                // not in the queued task: cancelled before a
                                // thread takes it, it is let go at once with
                                // all it holds, and the task finds nothing.
                                let place = Arc::new(Mutex::new(Some(rest)));
                                let taken = Arc::clone(&place);
                                let mut task = tokio::task::spawn_blocking(move || {
                                    // Taken out before it runs: the place's
                                    // lock is not held while it does, so a
                                    // cancel looking into the place never
                                    // waits for the rest to end.
                                    let rest = taken.lock().take();
                                    rest.map(open)
                                });
                                let joined = tokio::select! {
                                    biased;
                                    joined = &mut task => joined,
                                    () = cancel_flag.thrown() => {
                                        let waiting = place.lock().take();
                                        if waiting.is_some() {
                                            drop(waiting);
                                            return Err(SessionEvent::Error(cancelled()));
                                        }
                                        task.await
                                    }
                                };
                                joined.map(|opened| {
                                    opened.unwrap_or_else(|| Err(EngineError(cancelled())))
                                })
                            }
                            Ok(Err(e)) => Ok(Err(e)),
                            Err(join) => Err(join),
                        }
                    } else {
                        tokio::task::spawn_blocking(move || open(prepared)).await
                    }
                }
                Err(e) => return Err(SessionEvent::Error(e.0)),
            },
            (None, None) => {
                return Err(SessionEvent::Error(Failure::internal(
                    "the engine took the statement and admitted nothing",
                )));
            }
            (None, Some(call)) => {
                let engine = Arc::clone(engine);
                tokio::task::spawn_blocking(move || {
                    let cursor = engine.open_cursor(
                        &call.query,
                        call.params,
                        call.transaction.as_ref(),
                        &call.settings,
                        call.source.as_deref(),
                        call.operation.as_ref(),
                        &call.cancel,
                        call.until,
                    )?;
                    let columns = cursor.columns();
                    Ok::<_, EngineError>((cursor, columns))
                })
                .await
            }
        };
        match opened {
            Ok(Ok(opened)) => Ok(opened),
            Ok(Err(e)) => Err(SessionEvent::Error(e.0)),
            Err(join) => Err(SessionEvent::Error(lost_call(join))),
        }
    };
    let opened = cancel_on_close(out, &cancel.flag, opening).await;
    if let Some(lane) = lane {
        lane.release();
    }
    let (mut cursor, columns) = match opened {
        Ok(opened) => opened,
        Err(event) => return Some(event),
    };
    // Its time and its cancel end an answer still waiting for room when
    // nothing of the statement is lost by it: a read, as its plan said before
    // it ran, and any statement of a transaction, whose client does not
    // continue it after an incomplete answer. An autonomous write keeps its
    // outcome and is answered in full.
    let stop = (transaction.is_some() || cursor.reads()).then_some(Stop {
        until,
        cancel: &cancel.flag,
    });

    match send_within(
        out,
        (request_id, SessionEvent::CursorOpen { columns }),
        stop,
    )
    .await
    {
        Delivery::Delivered => {}
        Delivery::Closed => return None,
        Delivery::Stopped(failure) => return Some(SessionEvent::Error(failure)),
    }

    loop {
        // A cancelled statement, or one past its time, stops paging, whether
        // or not its next rows are already held: the rows already sent are
        // not a complete answer, and the error says so.
        if let Some(stop) = &stop {
            if let Some(failure) = stop.ended() {
                return Some(SessionEvent::Error(failure));
            }
        } else if cancel.flag.is_cancelled() {
            return Some(SessionEvent::Error(cancelled()));
        }
        // Rows the cursor already holds, and an end it already knows, are
        // taken here: a trip to the blocking pool and back costs two thread
        // handoffs, which a one-row read would otherwise pay twice more.
        let batch = match cursor.ready(CURSOR_BATCH) {
            crate::engine::Ready::Rows(rows) => Ok(rows),
            crate::engine::Ready::End => break,
            crate::engine::Ready::Pull => {
                // Page on the blocking pool; hand the cursor in and take it
                // back so the next iteration (and `stats()` below) still own
                // it.
                let pulling = tokio::task::spawn_blocking(move || {
                    let batch = cursor.next_batch(CURSOR_BATCH);
                    (cursor, batch)
                });
                let pulled = cancel_on_close(out, &cancel.flag, pulling).await;
                match pulled {
                    Ok((returned, batch)) => {
                        cursor = returned;
                        batch
                    }
                    Err(join) => return Some(SessionEvent::Error(lost_call(join))),
                }
            }
        };
        match batch {
            // Empty batch = exhausted.
            Ok(rows) if rows.is_empty() => break,
            Ok(rows) => {
                match send_within(out, (request_id, SessionEvent::Rows { rows }), stop).await {
                    Delivery::Delivered => {}
                    Delivery::Closed => return None,
                    Delivery::Stopped(failure) => return Some(SessionEvent::Error(failure)),
                }
            }
            Err(e) => return Some(SessionEvent::Error(e.0)),
        }
    }

    // An answer whose time ran out with its last rows sent did not end in
    // time either.
    if let Some(failure) = stop.as_ref().and_then(Stop::ended) {
        return Some(SessionEvent::Error(failure));
    }
    Some(SessionEvent::CursorEnd {
        stats: cursor.stats(),
    })
}

/// What ends an answer while it waits for the client: its statement's one
/// end and its cancel.
#[derive(Clone, Copy)]
struct Stop<'a> {
    until: Option<std::time::Instant>,
    cancel: &'a CancelFlag,
}

impl Stop<'_> {
    /// The failure of an answer whose statement was cancelled or whose end
    /// has passed; `None` while it goes on.
    fn ended(&self) -> Option<Failure> {
        if self.cancel.is_cancelled() {
            return Some(cancelled());
        }
        self.until
            .is_some_and(|until| std::time::Instant::now() >= until)
            .then(out_of_time)
    }
}

/// The failure of a cancelled statement.
fn cancelled() -> Failure {
    Failure::new(ErrorCode::Cancelled, "the statement was cancelled")
}

/// The failure of an answer cut short by its statement's end: the rows sent
/// before are not the whole answer.
fn out_of_time() -> Failure {
    Failure::new(
        ErrorCode::DeadlineExceeded,
        "the statement ran out of time before its answer was complete",
    )
}

/// How sending one event of an answer ended.
enum Delivery {
    Delivered,
    /// The stream went away.
    Closed,
    /// The statement's end passed or it was cancelled before the event went.
    Stopped(Failure),
}

/// Send `event` once `out` has room. With `stop`, the answer waits no longer
/// than its end and its cancel, and an end already passed stops it even
/// when there is room: the event is not sent.
async fn send_within(
    out: &mpsc::Sender<OutEvent>,
    event: OutEvent,
    stop: Option<Stop<'_>>,
) -> Delivery {
    let Some(stop) = stop else {
        return match out.send(event).await {
            Ok(()) => Delivery::Delivered,
            Err(_) => Delivery::Closed,
        };
    };
    if let Some(failure) = stop.ended() {
        return Delivery::Stopped(failure);
    }
    // Room at once: no timer to arm.
    let event = match out.try_send(event) {
        Ok(()) => return Delivery::Delivered,
        Err(mpsc::error::TrySendError::Closed(_)) => return Delivery::Closed,
        Err(mpsc::error::TrySendError::Full(event)) => event,
    };
    // Room and the end coming due together: the end wins, so an answer
    // resumed after its time sends nothing more.
    tokio::select! {
        biased;
        () = stop.cancel.thrown() => Delivery::Stopped(cancelled()),
        () = time_out_at(stop.until) => Delivery::Stopped(out_of_time()),
        sent = out.send(event) => match sent {
            Ok(()) => Delivery::Delivered,
            Err(_) => Delivery::Closed,
        },
    }
}

/// What a command holds toward its slot from its receipt until it runs.
enum Seat {
    /// A slot, or a place to wait for one.
    Claimed(Claim),
    /// A place among its session's commands waiting for an earlier one of
    /// their transaction: it claims its slot once it has its turn.
    AfterEarlier(TurnPlace),
}

/// Resolves at `until`; never without one.
async fn time_out_at(until: Option<std::time::Instant>) {
    match until {
        Some(until) => tokio::time::sleep_until(tokio::time::Instant::from_std(until)).await,
        None => std::future::pending().await,
    }
}

/// The slot `seat` gives, called once the command has its turn: at once, or
/// waited for on the runtime until `until`, unless `cancel` is thrown or the
/// stream goes away first. The failure that answers the command otherwise;
/// nothing of it ran.
async fn seated(
    engine: &Arc<dyn CursorEngine>,
    out: &mpsc::Sender<OutEvent>,
    seat: Seat,
    until: Option<std::time::Instant>,
    cancel: &CancelFlag,
) -> Result<CommandSlot, Unseated> {
    let claim = match seat {
        Seat::Claimed(claim) => claim,
        Seat::AfterEarlier(place) => match place.claim() {
            Ok(claim) => claim,
            Err(refused) => {
                return Err(Unseated {
                    failure: engine.busy(),
                    kept: Kept::Turn { _refused: refused },
                });
            }
        },
    };
    let waiting = match claim {
        Claim::Ready(slot) => return Ok(slot),
        Claim::Waiting(waiting) => waiting,
    };
    cancel_on_close(out, cancel, waiting.slot_unless(until, cancel.thrown()))
        .await
        .map_err(|failed| Unseated {
            failure: match failed.end() {
                SlotWaitEnd::TimedOut => engine.timed_out(),
                SlotWaitEnd::Closed => engine.busy(),
                SlotWaitEnd::Stopped => Failure::new(
                    ErrorCode::Cancelled,
                    "the statement was cancelled while it waited for a command slot",
                ),
            },
            kept: Kept::Waited { _failed: failed },
        })
}

/// A command that got no slot: the failure that answers it, and what of its
/// claim it keeps until that answer has room, so a client that stops reading
/// stops its session at its bounds.
struct Unseated {
    failure: Failure,
    kept: Kept,
}

/// What a command that got no slot keeps until its answer has room.
enum Kept {
    Turn { _refused: TurnRefused },
    Waited { _failed: SlotWaitFailed },
}

/// End a request: wait for room for `last`, its last event, while still
/// holding `held`, its slot or its waiting place, then give that back and
/// hand the event over at once. A client that stops reading thus stops the
/// session at its bounds: no command that gave its slot or place back is
/// left waiting to send. Returns whether the whole answer was handed to the
/// stream.
async fn finish<H>(
    out: &mpsc::Sender<OutEvent>,
    held: H,
    request_id: u64,
    last: Option<SessionEvent>,
) -> bool {
    let Some(event) = last else {
        return false;
    };
    let Ok(room) = out.reserve().await else {
        return false;
    };
    drop(held);
    room.send((request_id, event));
    true
}

/// Emit a single `Error` event for a failed request. Returns whether it was
/// handed to the stream.
async fn send_error(out: &mpsc::Sender<OutEvent>, request_id: u64, failure: Failure) -> bool {
    out.send((request_id, SessionEvent::Error(failure)))
        .await
        .is_ok()
}

/// A blocking engine call that did not return (it panicked or was cancelled).
fn lost_call(join: tokio::task::JoinError) -> Failure {
    Failure::internal(join.to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
