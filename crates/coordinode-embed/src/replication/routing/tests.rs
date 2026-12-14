use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use super::*;

/// The deadline the tests' commits are sent with.
const COMMIT_DEADLINE: Duration = Duration::from_secs(10);

/// What every statement the scripted executor runs answers.
#[derive(Clone)]
enum Script {
    /// These rows.
    Rows(RoutedAnswer),
    /// The error this builds.
    Refuse(fn() -> DatabaseError),
    /// These rows, then the error this builds.
    RowsThenRefuse(RoutedAnswer, fn() -> DatabaseError),
    /// `rows` rows of one value, [`noise`] `width` bytes long, made as they
    /// are written.
    Many { rows: usize, width: usize },
    /// The same rows as a read's answer, which ends at the statement's end
    /// as the member's paged reads do.
    ManyRead { rows: usize, width: usize },
}

/// `width` bytes that do not compress, the same for the same `seed`: an
/// answer whose size on the wire is its size here.
fn noise(seed: u64, width: usize) -> Value {
    // xorshift64*, never zero for a seed that is not; eight bytes a step, so
    // the megabytes these answers carry are cheap to make in a debug build.
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut bytes = Vec::with_capacity(width.next_multiple_of(8));
    while bytes.len() < width {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        bytes.extend_from_slice(&state.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes());
    }
    bytes.truncate(width);
    Value::Blob(bytes)
}

/// An executor that answers from what the test gave it and records what
/// arrived.
#[derive(Default)]
struct Scripted {
    /// The answer every statement gets; none runs it until cancelled.
    answer: Mutex<Option<Script>>,
    /// Each statement as it arrived.
    statements: Mutex<Vec<RoutedStatement>>,
    /// The end each statement was handed, in order.
    deadlines: Mutex<Vec<Option<std::time::Instant>>>,
    /// Held by a transaction's statement until the test lets it take its
    /// place: (taken, released).
    gate: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    /// Set when a statement ran to its end with its cancel switch thrown.
    cancelled: AtomicBool,
    /// How long a commit waits its turn before it is submitted; a Cancel
    /// ends this wait.
    commit_turn: Mutex<Duration>,
    /// How long a submitted commit takes before it commits.
    commit_delay: Mutex<Duration>,
    /// Commits that took effect.
    commits: AtomicUsize,
    /// Commits a Cancel ended while they waited, before submission.
    cancelled_commits: AtomicUsize,
    /// The overlap waits the commits that arrived carried, in order.
    overlap_waits: Mutex<Vec<Option<Duration>>>,
    /// Rollbacks that arrived, in order.
    rollbacks: Mutex<Vec<RoutedRollback>>,
    /// Rows written to answers so far.
    written: AtomicUsize,
    /// Set when a statement held in its admission ([`HELD_QUERY`]) was let go
    /// by its cancel.
    admission_cancelled: Arc<AtomicBool>,
    /// Whether a begin waits before it runs, holding no thread, until it is
    /// cancelled.
    hold_begin: AtomicBool,
    /// Told when a read's statement returned.
    read_returned: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

/// The statement text the scripted executor holds in its admission, as one
/// waiting for a causal bound is held, until it is cancelled.
const HELD_QUERY: &str = "RETURN 'held' AS h";

impl Scripted {
    /// Write `rows` under `columns` to `answer`, counting each.
    fn write(&self, columns: &[String], rows: &[Vec<Value>], answer: &mut AnswerWriter) {
        if !answer.columns(columns) {
            return;
        }
        for row in rows {
            self.written.fetch_add(1, Ordering::AcqRel);
            if !answer.row(row) {
                return;
            }
        }
    }
}

impl CommandExecutor for Scripted {
    fn execute(
        &self,
        statement: RoutedStatement,
        cancel: &CancelFlag,
        admitted: &AdmissionSignal,
        answer: &mut AnswerWriter,
        deadline: Option<std::time::Instant>,
    ) -> Result<RoutedStats, DatabaseError> {
        let in_transaction = statement.transaction.is_some();
        self.statements.lock().unwrap().push(statement);
        self.deadlines.lock().unwrap().push(deadline);
        if in_transaction {
            if let Some(gate) = self.gate.lock().unwrap().take() {
                gate.recv().expect("the test lets the statement on");
            }
            admitted.admitted();
        }
        // A statement told to stop by its ingress leaving runs until the
        // switch is thrown.
        if self.answer.lock().unwrap().is_none() {
            while !cancel.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
            self.cancelled.store(true, Ordering::Release);
            return Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled,
            ));
        }
        let script = self.answer.lock().unwrap().clone().expect("an answer");
        match script {
            Script::Rows(rows) => {
                self.write(&rows.columns, &rows.rows, answer);
                Ok(rows.stats)
            }
            Script::Refuse(refusal) => Err(refusal()),
            Script::RowsThenRefuse(rows, refusal) => {
                self.write(&rows.columns, &rows.rows, answer);
                Err(refusal())
            }
            Script::Many { rows, width } => {
                if answer.columns(&["b".to_owned()]) {
                    for k in 0..rows {
                        self.written.fetch_add(1, Ordering::AcqRel);
                        if !answer.row(&[noise(k as u64 + 1, width)]) {
                            break;
                        }
                    }
                }
                Ok(RoutedStats::default())
            }
            // As the member's paged reads do: rows until the answer wants no
            // more, then its statistics. Whatever ends the answer is the
            // writer's to tell.
            Script::ManyRead { rows, width } => {
                answer.read_until(deadline);
                if answer.columns(&["b".to_owned()]) {
                    for k in 0..rows {
                        self.written.fetch_add(1, Ordering::AcqRel);
                        if !answer.row(&[noise(k as u64 + 1, width)]) {
                            break;
                        }
                    }
                }
                if let Some(returned) = self.read_returned.lock().unwrap().take() {
                    returned.send(()).expect("the test waits for the read");
                }
                Ok(RoutedStats::default())
            }
        }
    }

    fn begin(&self, begin: RoutedBegin, _cancel: &CancelFlag) -> Result<(), DatabaseError> {
        assert_eq!(begin.transaction, txid());
        assert_eq!(begin.actor, principal());
        // The concerns the ingress chose cross as chosen; one left unset is
        // not filled in on the way.
        assert_eq!(begin.read_concern, Some(ReadConcernLevel::Snapshot));
        assert_eq!(begin.write_concern, None);
        assert_eq!(begin.timeout_outcome, Some(TimeoutOutcome::Commit));
        assert_eq!(begin.operation, Some(operation(1)));
        // The causal bound and its wait cross as well: the leader pins the
        // transaction's snapshot no earlier than the bound.
        assert_eq!(begin.after_ts, Some(77));
        assert_eq!(begin.readiness, Readiness::Immediate);
        Ok(())
    }

    fn commit(
        &self,
        commit: RoutedCommit,
        cancel: &CancelFlag,
        _deadline: Option<std::time::Instant>,
    ) -> Result<CommitReceipt, DatabaseError> {
        assert_eq!(commit.transaction, txid());
        assert_eq!(commit.expect, expectations());
        // The time left is never more than the ingress gave the commit.
        assert!(
            commit
                .deadline
                .is_some_and(|left| left <= COMMIT_DEADLINE && !left.is_zero()),
            "{:?}",
            commit.deadline
        );
        self.overlap_waits.lock().unwrap().push(commit.overlap_wait);
        // A commit waiting its turn before submission: a Cancel naming it
        // ends the wait, and it is never submitted.
        let until = std::time::Instant::now() + *self.commit_turn.lock().unwrap();
        while std::time::Instant::now() < until {
            if cancel.is_cancelled() {
                self.cancelled_commits.fetch_add(1, Ordering::AcqRel);
                return Err(DatabaseError::Budget(
                    coordinode_core::budget::BudgetStop::Cancelled,
                ));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        // Submitted: it takes effect whatever happens to its caller.
        std::thread::sleep(*self.commit_delay.lock().unwrap());
        self.commits.fetch_add(1, Ordering::AcqRel);
        Ok(CommitReceipt {
            commit_ts: Timestamp::from_raw(77),
            applied_index: Some(12),
        })
    }

    fn rollback(&self, rollback: RoutedRollback) -> Result<(), DatabaseError> {
        assert_eq!(rollback.transaction, txid());
        let id = rollback.transaction;
        self.rollbacks.lock().unwrap().push(rollback);
        Err(DatabaseError::UnknownTransaction(id))
    }

    /// Answers each kind of call with something that names what arrived, so
    /// a test sees the call crossed whole.
    fn operation(
        &self,
        actor: ActingContext,
        call: RoutedOperationCall,
    ) -> Result<RoutedOperationAnswer, DatabaseError> {
        assert_eq!(actor, principal());
        Ok(match call {
            RoutedOperationCall::Enroll(issuer) => RoutedOperationAnswer::Enrolled {
                incarnation: u64::from(issuer.0[0]),
                next_sequence: 1,
                deployment: deployment(),
            },
            RoutedOperationCall::Resolve(descriptor, Resolve::Exclude) => {
                RoutedOperationAnswer::Outcome(OperationOutcome::Committed {
                    attempt: descriptor.op.sequence,
                    commit_ts: 99,
                })
            }
            RoutedOperationCall::Resolve(_, Resolve::Lookup) => {
                RoutedOperationAnswer::Outcome(OperationOutcome::Unknown)
            }
            RoutedOperationCall::Acknowledge(descriptors) => {
                assert_eq!(descriptors, vec![operation(3), operation(4)]);
                RoutedOperationAnswer::Done
            }
            RoutedOperationCall::Retire(below) => {
                assert_eq!(below, operation(10));
                RoutedOperationAnswer::Outcome(OperationOutcome::Retired)
            }
        })
    }

    /// A [`HELD_QUERY`] statement waits for its cancel here, as one waiting
    /// for a causal bound would; the others run whole.
    fn prepare(
        &self,
        statement: &mut Option<RoutedStatement>,
        cancel: &CancelFlag,
        _deadline: Option<std::time::Instant>,
    ) -> Option<RoutedPreparing> {
        if statement.as_ref()?.query != HELD_QUERY {
            return None;
        }
        statement.take()?;
        let (cancel, cancelled) = (cancel.clone(), Arc::clone(&self.admission_cancelled));
        Some(Box::pin(async move {
            cancel.thrown().await;
            cancelled.store(true, Ordering::Release);
            Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled,
            ))
        }))
    }

    fn prepare_begin(&self, _begin: &RoutedBegin, cancel: &CancelFlag) -> Option<RoutedWait> {
        if !self.hold_begin.load(Ordering::Acquire) {
            return None;
        }
        let cancel = cancel.clone();
        Some(Box::pin(async move {
            cancel.thrown().await;
            Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled,
            ))
        }))
    }
}

fn deployment() -> DeploymentId {
    DeploymentId([9; 16])
}

fn operation(sequence: u64) -> OperationDescriptor {
    OperationDescriptor {
        op: coordinode_core::txn::operation::OperationId {
            issuer: IssuerId([5; 16]),
            incarnation: 2,
            sequence,
        },
        deployment: deployment(),
    }
}

/// Every kind of call on operation records reaches the executing member as
/// sent, acting for the caller, and every kind of answer comes back.
#[tokio::test]
async fn operation_calls_cross_both_ways() {
    let router = serve(Arc::new(Scripted::default())).await;
    let actor = principal();

    assert_eq!(
        router
            .operation(&actor, RoutedOperationCall::Enroll(IssuerId([7; 16])))
            .await
            .expect("enrolled"),
        RoutedOperationAnswer::Enrolled {
            incarnation: 7,
            next_sequence: 1,
            deployment: deployment(),
        }
    );
    assert_eq!(
        router
            .operation(
                &actor,
                RoutedOperationCall::Resolve(operation(6), Resolve::Exclude)
            )
            .await
            .expect("resolved"),
        RoutedOperationAnswer::Outcome(OperationOutcome::Committed {
            attempt: 6,
            commit_ts: 99,
        })
    );
    assert_eq!(
        router
            .operation(
                &actor,
                RoutedOperationCall::Resolve(operation(6), Resolve::Lookup)
            )
            .await
            .expect("looked up"),
        RoutedOperationAnswer::Outcome(OperationOutcome::Unknown)
    );
    assert_eq!(
        router
            .operation(
                &actor,
                RoutedOperationCall::Acknowledge(vec![operation(3), operation(4)])
            )
            .await
            .expect("released"),
        RoutedOperationAnswer::Done
    );
    assert_eq!(
        router
            .operation(&actor, RoutedOperationCall::Retire(operation(10)))
            .await
            .expect("retired"),
        RoutedOperationAnswer::Outcome(OperationOutcome::Retired)
    );
}

fn txid() -> TransactionId {
    TransactionId::from_raw([0x2a; 16])
}

/// A condition on a version and one requiring a node to be absent.
fn expectations() -> Vec<ExpectedVersion> {
    vec![
        ExpectedVersion {
            node: NodeId::from_raw(4),
            version: Some(19),
        },
        ExpectedVersion {
            node: NodeId::from_raw(5),
            version: None,
        },
    ]
}

fn principal() -> ActingContext {
    ActingContext::Principal(Principal {
        subject: "alice".into(),
        trust_scope: "idp".into(),
        namespace: "ns".into(),
    })
}

/// Serve `executor` on a local port and return a router to it.
async fn serve(executor: Arc<Scripted>) -> CommandRouter {
    serve_handler(CommandRoutingHandler::new(executor)).await
}

/// Serve `handler` on a local port and return a router to it.
async fn serve_handler<E: CommandExecutor>(handler: CommandRoutingHandler<E>) -> CommandRouter {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("address");
    let incoming = tonic::transport::server::TcpIncoming::from(listener);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(handler.into_service(MAX_ROUTED_MESSAGE))
            .serve_with_incoming(incoming)
            .await
            .expect("serve");
    });
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("endpoint")
        .connect()
        .await
        .expect("connect");
    CommandRouter::new(MEMBER, channel)
}

/// Serve `executor` within `limits` on a local port and return a router to
/// it.
async fn serve_limited(executor: Arc<Scripted>, limits: RoutingLimits) -> CommandRouter {
    serve_handler(CommandRoutingHandler::limited(
        executor,
        limits.check().expect("valid limits"),
    ))
    .await
}

fn routed_reply(call: u64) -> Result<wire::RoutedReply, Status> {
    reply(
        call,
        wire::routed_reply::Reply::Refused(wire::RoutedRefusal::default()),
    )
}

/// The reply queue never holds more than its bound, read or not: the reply
/// past it is not queued, every later one is refused, and the session's
/// reader learns the session is over without the stream being polled.
#[tokio::test]
async fn the_reply_queue_holds_no_more_than_its_bound_unread() {
    let (replies, mut stream) = Replies::new(4);
    for call in 1..=4 {
        assert!(replies.send(routed_reply(call)).is_ok(), "{call} fits");
    }
    for call in 5..=1000 {
        assert!(replies.send(routed_reply(call)).is_err(), "{call} does not");
    }
    assert_eq!(
        stream.receiver.len(),
        4,
        "nothing past the bound was queued"
    );
    assert_eq!(replies.queue.queued.load(Ordering::Acquire), 4);
    tokio::time::timeout(Duration::from_secs(10), replies.closed())
        .await
        .expect("the reader learns the session is over");

    use tokio_stream::StreamExt;
    let ended = stream.next().await.expect("an item");
    assert_eq!(
        ended.expect_err("the stream ends with an error").code(),
        Code::ResourceExhausted
    );
    assert!(stream.next().await.is_none(), "and then ends");
}

/// Replies the stream takes give their places back.
#[tokio::test]
async fn a_read_reply_frees_its_place() {
    use tokio_stream::StreamExt;
    let (replies, mut stream) = Replies::new(2);
    for round in 0..100 {
        assert!(replies.send(routed_reply(round)).is_ok());
        assert!(replies.send(routed_reply(round)).is_ok());
        stream.next().await.expect("one").expect("a reply");
        stream.next().await.expect("two").expect("a reply");
    }
    assert_eq!(replies.queue.queued.load(Ordering::Acquire), 0);
}

/// Bounds the member cannot keep are refused, not quietly lifted.
#[test]
fn routing_limits_the_member_cannot_keep_are_refused() {
    assert!(RoutingLimits::default().check().is_ok());
    for bad in [
        RoutingLimits {
            commands: 0,
            ..RoutingLimits::default()
        },
        RoutingLimits {
            session_commands: tokio::sync::Semaphore::MAX_PERMITS + 1,
            ..RoutingLimits::default()
        },
        RoutingLimits {
            frames_ahead: 0,
            ..RoutingLimits::default()
        },
        RoutingLimits {
            row_batch_bytes: 0,
            ..RoutingLimits::default()
        },
        RoutingLimits {
            session_commands: tokio::sync::Semaphore::MAX_PERMITS,
            frames_ahead: u32::MAX,
            ..RoutingLimits::default()
        },
    ] {
        assert!(bad.check().is_err(), "{bad:?}");
    }
    // The checked defaults are the defaults, with the bound they give.
    assert_eq!(
        RoutingLimits::default().check().expect("valid"),
        CheckedRoutingLimits::default()
    );
}

/// Open a session to the member `router` reaches by hand, naming `codec` as
/// the error encoding read: the requests to send on it, and its replies.
async fn open_session(
    router: &CommandRouter,
    codec: u32,
) -> Result<
    (
        tokio::sync::mpsc::UnboundedSender<wire::RoutedRequest>,
        tonic::Streaming<wire::RoutedReply>,
    ),
    Status,
> {
    let (requests, outbound) = tokio::sync::mpsc::unbounded_channel();
    let mut request = Request::new(tokio_stream::wrappers::UnboundedReceiverStream::new(
        outbound,
    ));
    request
        .metadata_mut()
        .insert(CODEC_HEADER, MetadataValue::from(codec));
    let replies = router
        .link
        .client
        .clone()
        .session(request)
        .await?
        .into_inner();
    Ok((requests, replies))
}

/// The member the routers in these tests reach.
const MEMBER: u64 = 3;

/// The namespace every routed command of these tests names.
const NAMESPACE: &str = "tenant";

fn statement(transaction: Option<TransactionId>) -> RoutedStatement {
    RoutedStatement {
        namespace: NAMESPACE.to_owned(),
        actor: principal(),
        query: "MATCH (n) RETURN n.k AS k".into(),
        params: HashMap::from([("limit".to_string(), Value::Int(3))]),
        settings: RoutedSettings {
            read_concern: Some(ReadConcernLevel::Majority),
            after_ts: Some(9_000),
            after_position: Some(coordinode_core::txn::read_concern::HistoryPosition {
                history: coordinode_core::txn::read_concern::HistoryId {
                    deployment: DeploymentId([5; 16]),
                    group: coordinode_core::group::GroupId(2),
                },
                index: 9,
            }),
            readiness: Readiness::Immediate,
            at_timestamp: None,
            write_concern: Some(WriteConcern {
                w: WriteAck::Acks(2),
                journal: Journal::Cache,
                timeout_ms: 250,
            }),
            vector_consistency: Some(VectorConsistencyMode::Exact),
            vector_build_wait: Some(Duration::from_millis(40)),
            query_memory_limit: Some(1 << 20),
            read_preference: Some(coordinode_raft::read_fence::ReadPreference::Secondary),
        },
        transaction,
        operation: None,
        deadline: Some(Duration::from_secs(30)),
        source: Some(SourceContext {
            file: "app.rs".into(),
            line: 12,
            function: "main".into(),
            app: "svc".into(),
            version: "1".into(),
        }),
        start: None,
        for_update: false,
    }
}

/// A transaction's statement that reads for update keeps it across the wire
/// to the member leading the transaction; one that does not stays without.
#[test]
fn read_for_update_crosses_unchanged() {
    for for_update in [true, false] {
        let sent = RoutedStatement {
            for_update,
            ..statement(Some(txid()))
        };
        let arrived = statement_from_wire(
            statement_to_wire(sent).expect("encoded"),
            NAMESPACE.to_owned(),
        )
        .expect("decoded");
        assert_eq!(arrived.for_update, for_update);
    }
}

/// The start a transaction's first statement carries crosses the wire as
/// the ingress set it, every field, an unset one staying unset.
#[test]
fn a_start_crosses_unchanged() {
    for start in [
        TransactionStart::default(),
        TransactionStart {
            read_concern: Some(ReadConcernLevel::Snapshot),
            write_concern: Some(WriteConcern {
                w: WriteAck::Acks(2),
                journal: Journal::Cache,
                timeout_ms: 250,
            }),
            timeout_outcome: Some(TimeoutOutcome::Commit),
            operation: Some(operation(7)),
            after_ts: Some(4_242),
            readiness: Readiness::Immediate,
        },
    ] {
        let sent = RoutedStatement {
            start: Some(start),
            ..statement(Some(txid()))
        };
        let arrived = statement_from_wire(
            statement_to_wire(sent).expect("encoded"),
            NAMESPACE.to_owned(),
        )
        .expect("decoded");
        assert_eq!(arrived.start, Some(start));
    }
    let none = statement_from_wire(
        statement_to_wire(statement(Some(txid()))).expect("encoded"),
        NAMESPACE.to_owned(),
    )
    .expect("decoded");
    assert_eq!(none.start, None);
}

/// A read's readiness crosses the wire as the ingress set it: an ordinary
/// wait never arrives as an immediate refusal, nor the reverse.
#[test]
fn a_reads_readiness_crosses_the_wire_unchanged() {
    for readiness in [Readiness::Await, Readiness::Immediate] {
        let settings = RoutedSettings {
            readiness,
            ..RoutedSettings::default()
        };
        let arrived = settings_from_wire(Some(settings_to_wire(settings))).expect("decoded");
        assert_eq!(arrived.readiness, readiness);
    }
}

/// A routed data command names the namespace its session is bound to, which
/// reaches the member as sent; one naming none is refused, never run in a
/// namespace of the member's choosing.
#[test]
fn a_routed_command_carries_its_namespace() {
    let wire = statement_to_wire(statement(None)).expect("encoded");
    let arrived = statement_from_wire(wire.clone(), NAMESPACE.to_owned()).expect("decoded");
    assert_eq!(arrived.namespace, NAMESPACE);
    let refused = statement_from_wire(wire, String::new()).expect_err("no namespace");
    assert_eq!(refused.code(), tonic::Code::InvalidArgument);
    let begin = RoutedBegin::new(
        NAMESPACE.to_owned(),
        txid(),
        principal(),
        TransactionStart::default(),
    );
    assert!(begin_from_wire(begin_to_wire(begin), String::new()).is_err());
}

/// An answer that fits one batch travels as one message: its columns, rows
/// and end together, with no admission event for a statement that commits
/// on its own. Every message is a frame and a socket write on both members.
#[tokio::test]
async fn a_small_answer_is_one_message() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer {
        columns: vec!["k".into()],
        rows: (0..5).map(|k| vec![Value::Int(k)]).collect(),
        stats: RoutedStats {
            nodes_created: 2,
            ..RoutedStats::default()
        },
    }));
    let router = serve(executor).await;
    let (requests, mut replies) = open_session(&router, ERROR_CODEC_VERSION)
        .await
        .expect("opened");
    requests
        .send(wire::RoutedRequest {
            call: 1,
            request: Some(wire::routed_request::Request::Execute(Box::new(
                statement_to_wire(statement(None)).expect("encoded"),
            ))),
            namespace: NAMESPACE.to_owned(),
        })
        .expect("sent");
    let reply = replies.message().await.expect("reply").expect("a reply");
    assert_eq!(reply.call, 1);
    let Some(wire::routed_reply::Reply::Frame(frame)) = reply.reply else {
        panic!("{reply:?}");
    };
    let kinds: Vec<&str> = frame
        .events
        .iter()
        .map(|event| match event.event {
            Some(Event::Admitted(_)) => "admitted",
            Some(Event::Columns(_)) => "columns",
            Some(Event::Rows(_)) => "rows",
            Some(Event::End(_)) => "end",
            Some(Event::Error(_)) => "error",
            None => "none",
        })
        .collect();
    assert_eq!(kinds, ["columns", "rows", "end"]);
}

/// A statement reaches the executing member as the ingress sent it: who it
/// acts for, its parameters, every setting, its transaction and source; and
/// its answer comes back whole, rows in order.
#[tokio::test]
async fn a_statement_and_its_answer_cross_unchanged() {
    let executor = Arc::new(Scripted::default());
    let rows: Vec<Vec<Value>> = (0..5).map(|k| vec![Value::Int(k)]).collect();
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer {
        columns: vec!["k".into()],
        rows: rows.clone(),
        stats: RoutedStats {
            nodes_created: 1,
            applied_index: 41,
            commit_ts: 9,
            read_index: 40,
            ..RoutedStats::default()
        },
    }));
    let router = serve(Arc::clone(&executor)).await;

    let sent = statement(None);
    let answer = router
        .execute(sent.clone(), &AdmissionSignal::new(|| {}))
        .await
        .expect("answered");
    assert_eq!(answer.columns, vec!["k".to_string()]);
    assert_eq!(answer.rows, rows);
    assert_eq!(answer.stats.applied_index, 41);
    assert_eq!(answer.stats.read_index, 40);

    let arrived = executor.statements.lock().unwrap().pop().expect("arrived");
    assert_eq!(arrived.actor, sent.actor);
    assert_eq!(arrived.query, sent.query);
    assert_eq!(arrived.params, sent.params);
    assert_eq!(arrived.settings, sent.settings);
    // The time left, never more than the ingress had.
    assert!(
        arrived
            .deadline
            .is_some_and(|left| sent.deadline.is_some_and(|sent| left <= sent) && !left.is_zero()),
        "{:?}",
        arrived.deadline
    );
    assert_eq!(arrived.transaction, None);
    assert_eq!(arrived.source.map(|s| s.line), Some(12));
}

/// An answer larger than one batch arrives in several and is put back
/// together in order.
#[tokio::test]
async fn a_large_answer_is_split_and_reassembled_in_order() {
    let executor = Arc::new(Scripted::default());
    // Each row about 64 KiB: well past one batch in all.
    let rows: Vec<Vec<Value>> = (0..48)
        .map(|k| vec![Value::Int(k), Value::String("x".repeat(64 << 10))])
        .collect();
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer {
        columns: vec!["k".into(), "pad".into()],
        rows: rows.clone(),
        stats: RoutedStats::default(),
    }));
    let router = serve(executor).await;
    let answer = router
        .execute(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect("answered");
    assert_eq!(answer.rows, rows);
}

/// The ingress reads a routed answer as its caller asks for rows, not whole
/// before handing any out: the columns come first, each read returns at most
/// what was asked for, and the statistics, sent last, are unknown until the
/// rows run out. The rows still arrive whole and in order.
#[tokio::test]
async fn an_answer_is_read_in_the_pieces_asked_for() {
    let executor = Arc::new(Scripted::default());
    // About 3 MiB in all: several batches on the wire.
    let rows: Vec<Vec<Value>> = (0..48)
        .map(|k| vec![Value::Int(k), Value::String("x".repeat(64 << 10))])
        .collect();
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer {
        columns: vec!["k".into(), "pad".into()],
        rows: rows.clone(),
        stats: RoutedStats {
            nodes_created: 7,
            ..RoutedStats::default()
        },
    }));
    let router = serve(executor).await;
    let mut answer = router
        .execute_rows(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect("answering");
    assert_eq!(answer.columns(), ["k".to_string(), "pad".to_string()]);

    let first = answer.next_rows(1).await.expect("first row");
    assert_eq!(first, rows[..1]);
    assert_eq!(
        answer.stats(),
        None,
        "the rest of the answer is not read yet"
    );

    let mut read = first;
    loop {
        let piece = answer.next_rows(5).await.expect("rows");
        assert!(piece.len() <= 5, "a read returns at most what was asked");
        if piece.is_empty() {
            break;
        }
        read.extend(piece);
    }
    assert_eq!(read, rows);
    assert_eq!(answer.stats().map(|s| s.nodes_created), Some(7));
}

/// An ingress that does not read holds the executing member back: the
/// member writes a few batches ahead and then waits, rather than producing
/// the whole answer into memory, and goes on as the ingress reads. Every row
/// still arrives, in order.
#[tokio::test(flavor = "multi_thread")]
async fn an_ingress_that_does_not_read_holds_the_member_back() {
    // Small batches and little credit, so the answer is many times what the
    // credit lets ahead while staying a megabyte on the wire.
    const FRAMES: u32 = 2;
    const BATCH_BYTES: usize = 16 << 10;
    const WIDTH: usize = 4 << 10;
    const ROWS: usize = 256;
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Many {
        rows: ROWS,
        width: WIDTH,
    });
    let router = serve_limited(
        Arc::clone(&executor),
        RoutingLimits {
            frames_ahead: FRAMES,
            row_batch_bytes: BATCH_BYTES,
            ..RoutingLimits::default()
        },
    )
    .await;
    let mut answer = router
        .execute_rows(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect("answering");

    // Until the member stops writing: it is waiting for the ingress.
    let mut seen = executor.written.load(Ordering::Acquire);
    loop {
        tokio::time::sleep(Duration::from_millis(100)).await;
        let now = executor.written.load(Ordering::Acquire);
        if now == seen {
            break;
        }
        seen = now;
    }
    let per_batch = BATCH_BYTES / WIDTH;
    // The frames the credit lets ahead, and the batch filling while the
    // member waits for more.
    let ahead = (FRAMES as usize + 1) * per_batch + 1;
    assert!(
        seen < ROWS && seen <= ahead,
        "{seen} of {ROWS} rows written with none read, at most {ahead} expected"
    );

    let mut read = 0;
    loop {
        let piece = answer.next_rows(64).await.expect("rows");
        if piece.is_empty() {
            break;
        }
        for row in &piece {
            read += 1;
            assert_eq!(row, &vec![noise(read as u64, WIDTH)], "row {read}");
        }
    }
    assert_eq!(read, ROWS);
    assert!(answer.stats().is_some());
}

/// A read's answer waits for an ingress that does not read no longer than the
/// statement's end: with the session still open and the answer unread, the
/// member's statement returns once its time is out instead of holding its
/// thread until the ingress reads or leaves. It returns its statistics, as a
/// paged read does when its answer wants no more rows; the member's answer
/// still ends with its deadline, so read again it does not end as complete.
#[tokio::test(flavor = "multi_thread")]
async fn a_read_the_ingress_does_not_read_ends_at_its_time_on_the_member() {
    const ROWS: usize = 256;
    const WIDTH: usize = 4 << 10;
    const TIME: Duration = Duration::from_millis(300);
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::ManyRead {
        rows: ROWS,
        width: WIDTH,
    });
    let (returned, read_returned) = tokio::sync::oneshot::channel();
    *executor.read_returned.lock().unwrap() = Some(returned);
    let router = serve_limited(
        Arc::clone(&executor),
        RoutingLimits {
            frames_ahead: 2,
            row_batch_bytes: 16 << 10,
            ..RoutingLimits::default()
        },
    )
    .await;
    let mut read = statement(None);
    read.deadline = Some(TIME);
    let mut answer = router
        .execute_rows(read, &AdmissionSignal::new(|| {}))
        .await
        .expect("answering");

    // Nothing is read: the member's statement must come back by itself
    // once its time is out, well within a few seconds of it.
    tokio::time::timeout(Duration::from_secs(5), read_returned)
        .await
        .expect("the member's read returned while its answer was unread")
        .expect("told");
    let written = executor.written.load(Ordering::Acquire);
    assert!(written < ROWS, "it stopped writing: {written} of {ROWS}");

    let mut rows = 0;
    let ended = loop {
        match answer.next_rows(64).await {
            Ok(piece) if piece.is_empty() => break Ok(()),
            Ok(piece) => rows += piece.len(),
            Err(e) => break Err(e),
        }
    };
    // The member's own deadline, typed as such, not the ingress's: an ingress
    // that gave up waiting would report the outcome as unknown.
    assert!(
        matches!(
            ended,
            Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Deadline
            ))
        ) && rows < ROWS,
        "the answer ends with the member's deadline: {rows} of {ROWS} rows, {ended:?}"
    );
}

/// Room a read's answer finds only once its end has passed is not taken: with
/// credit to spare and the end already behind it, the wait ends out of time,
/// so an answer resumed after its time sends nothing more. Before its end the
/// same credit is taken, and with none left the wait ends at the end.
#[test]
fn credit_past_a_reads_end_is_not_taken() {
    let credit = Credit::new(2);
    let past = std::time::Instant::now();
    assert!(
        matches!(credit.take(Some(past)), Room::OutOfTime),
        "credit there, but the end has passed"
    );
    let ahead = std::time::Instant::now() + Duration::from_secs(60);
    assert!(matches!(credit.take(Some(ahead)), Room::Taken));
    assert!(matches!(credit.take(Some(ahead)), Room::Taken));
    let soon = std::time::Instant::now() + Duration::from_millis(50);
    assert!(
        matches!(credit.take(Some(soon)), Room::OutOfTime),
        "no credit left: the wait ends at the end"
    );
    credit.grant(1);
    assert!(
        matches!(credit.take(Some(soon)), Room::OutOfTime),
        "credit granted after the end is not taken"
    );
    assert!(
        matches!(credit.take(None), Room::Taken),
        "a write's answer takes it"
    );
}

/// A session dropped before it could finish, as its runtime shutting down
/// drops it, still stops the statements it runs: one waiting for credit that
/// will never come returns, so the shutdown, which waits for the blocking
/// threads, ends.
#[test]
fn a_session_dropped_unfinished_stops_its_statements() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Many {
        rows: 64,
        width: 4 << 10,
    });
    // The ingress keeps its answer open and unread, so the session never
    // ends on its own: only the shutdown drops it.
    let (router, answer) = runtime.block_on(async {
        let router = serve_limited(
            Arc::clone(&executor),
            RoutingLimits {
                frames_ahead: 1,
                row_batch_bytes: 16 << 10,
                ..RoutingLimits::default()
            },
        )
        .await;
        let answer = router
            .execute_rows(statement(None), &AdmissionSignal::new(|| {}))
            .await
            .expect("answering");
        let mut seen = executor.written.load(Ordering::Acquire);
        loop {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let now = executor.written.load(Ordering::Acquire);
            if now == seen {
                break;
            }
            seen = now;
        }
        (router, answer)
    });
    assert!(
        executor.written.load(Ordering::Acquire) < 64,
        "the statement waits for credit"
    );

    let (done, shut) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        drop(runtime);
        let _ = done.send(());
    });
    assert!(
        shut.recv_timeout(Duration::from_secs(10)).is_ok(),
        "the shutdown waits on a statement nobody stopped"
    );
    drop((answer, router));
}

/// A statement that fails after part of its answer went out delivers those
/// rows and then its failure: the ingress reads the rows, then the error the
/// member raised, never the end of a complete answer.
#[tokio::test]
async fn a_failure_after_some_rows_follows_them() {
    let executor = Arc::new(Scripted::default());
    let rows: Vec<Vec<Value>> = (0..3).map(|k| vec![Value::Int(k)]).collect();
    *executor.answer.lock().unwrap() = Some(Script::RowsThenRefuse(
        RoutedAnswer {
            columns: vec!["k".into()],
            rows: rows.clone(),
            stats: RoutedStats::default(),
        },
        || DatabaseError::Budget(coordinode_core::budget::BudgetStop::Deadline),
    ));
    let router = serve(executor).await;
    let mut answer = router
        .execute_rows(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect("answering");
    assert_eq!(answer.columns(), ["k".to_string()]);
    assert_eq!(answer.next_rows(10).await.expect("the rows sent"), rows);
    let failed = answer.next_rows(10).await;
    assert!(
        matches!(
            failed,
            Err(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Deadline
            ))
        ),
        "{failed:?}"
    );
    assert_eq!(answer.stats(), None, "the answer never completed");

    // Read whole, the failure is the answer.
    let whole = router
        .execute(statement(None), &AdmissionSignal::new(|| {}))
        .await;
    assert!(matches!(whole, Err(DatabaseError::Budget(_))), "{whole:?}");
}

/// A transaction's statement tells the ingress it has its place before its
/// answer is ready: the ingress passes the next command of the transaction
/// on at that point, not after the whole statement ran.
#[tokio::test]
async fn the_ingress_learns_of_the_admission_before_the_answer() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer::default()));
    let (release, gate) = std::sync::mpsc::channel();
    *executor.gate.lock().unwrap() = Some(gate);
    let router = serve(Arc::clone(&executor)).await;

    let admitted = Arc::new(tokio::sync::Notify::new());
    let signal = {
        let admitted = Arc::clone(&admitted);
        AdmissionSignal::new(move || admitted.notify_one())
    };
    let call = tokio::spawn(async move { router.execute(statement(Some(txid())), &signal).await });
    // Not admitted while the executing member holds the statement.
    assert!(
        tokio::time::timeout(Duration::from_millis(100), admitted.notified())
            .await
            .is_err()
    );
    release.send(()).expect("release");
    tokio::time::timeout(Duration::from_secs(10), admitted.notified())
        .await
        .expect("admitted");
    call.await.expect("joined").expect("answered");
    let arrived = executor.statements.lock().unwrap().pop().expect("arrived");
    assert_eq!(arrived.transaction, Some(txid()));
}

/// An ingress that leaves before a transaction's statement answered aborts
/// the transaction at the executing member: the client cannot know what the
/// statement did, and it never runs twice. An autonomous statement in the
/// same situation leaves nothing to abort.
#[tokio::test]
async fn an_ingress_that_leaves_mid_statement_abandons_its_transaction() {
    for transaction in [Some(txid()), None] {
        let executor = Arc::new(Scripted::default());
        let router = serve(Arc::clone(&executor)).await;
        let call = tokio::spawn(async move {
            router
                .execute(statement(transaction), &AdmissionSignal::new(|| {}))
                .await
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while executor.statements.lock().unwrap().is_empty() {
            assert!(std::time::Instant::now() < deadline, "never arrived");
            tokio::task::yield_now().await;
        }
        call.abort();
        while !executor.cancelled.load(Ordering::Acquire) {
            assert!(std::time::Instant::now() < deadline, "never cancelled");
            tokio::task::yield_now().await;
        }
        // The abandon, if any, follows the cancelled statement on its thread.
        let abandoned = loop {
            let rollbacks = executor.rollbacks.lock().unwrap().clone();
            if transaction.is_none() || !rollbacks.is_empty() {
                break rollbacks;
            }
            assert!(std::time::Instant::now() < deadline, "never abandoned");
            tokio::task::yield_now().await;
        };
        match transaction {
            Some(id) => {
                assert_eq!(abandoned.len(), 1, "{abandoned:?}");
                assert_eq!(abandoned[0].transaction, id);
                assert!(abandoned[0].abandoned, "not one the client asked for");
                assert_eq!(abandoned[0].end(), TransactionEnd::StreamLost);
            }
            None => assert!(abandoned.is_empty(), "{abandoned:?}"),
        }
    }
}

/// A refusal reaches the ingress as the error the executing member raised,
/// with every field: the client of the ingress is told what it would have
/// been told at the executing member.
#[tokio::test]
async fn a_refusal_crosses_as_the_same_error() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Refuse(|| DatabaseError::RevisionMismatch {
        transaction: Some(txid()),
        expected: Some(4),
        current: None,
    }));
    let router = serve(executor).await;
    let err = router
        .execute(statement(Some(txid())), &AdmissionSignal::new(|| {}))
        .await
        .expect_err("refused");
    assert!(
        matches!(
            err,
            DatabaseError::RevisionMismatch {
                transaction: Some(id),
                expected: Some(4),
                current: None,
            } if id == txid()
        ),
        "{err:?}"
    );
}

/// A commit whose answer does not arrive before the deadline is an unknown
/// outcome, never a refusal or an abort: here the member did commit it.
#[tokio::test]
async fn a_commit_whose_answer_is_lost_is_not_an_abort() {
    let executor = Arc::new(Scripted::default());
    *executor.commit_delay.lock().unwrap() = Duration::from_millis(300);
    let router = serve(Arc::clone(&executor)).await;
    let err = router
        .commit(RoutedCommit {
            namespace: NAMESPACE.to_owned(),
            actor: principal(),
            transaction: txid(),
            operation: None,
            deadline: Some(Duration::from_millis(50)),
            expect: expectations(),
            overlap_wait: None,
        })
        .await
        .expect_err("the answer came too late");
    assert!(
        matches!(
            err,
            DatabaseError::PeerOutcomeUnknown {
                member: MEMBER,
                failure: PeerFailure::Deadline,
                ..
            }
        ),
        "{err:?}"
    );
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while executor.commits.load(Ordering::Acquire) == 0 {
        assert!(std::time::Instant::now() < deadline, "never committed");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A session from an ingress that reads another error encoding is refused
/// before any command of it is read, and the ingress learns that nothing ran.
#[tokio::test]
async fn a_session_under_another_codec_is_refused_unread() {
    let executor = Arc::new(Scripted::default());
    let router = serve(Arc::clone(&executor)).await;
    let status = open_session(&router, ERROR_CODEC_VERSION + 1)
        .await
        .expect_err("refused");
    assert!(status.metadata().contains_key(REFUSED_HEADER), "{status:?}");
    assert!(executor.statements.lock().unwrap().is_empty());
}

/// A session that does not open reached no member: every command sent on it
/// is told it did not run, never that its outcome is unknown, so the ingress
/// may send it again.
#[tokio::test]
async fn a_session_that_never_opened_ran_nothing() {
    let channel = tonic::transport::Endpoint::from_static("http://127.0.0.1:1").connect_lazy();
    let router = CommandRouter::new(MEMBER, channel);
    let err = router
        .execute(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect_err("nobody listens");
    assert!(
        matches!(err, DatabaseError::PeerUnreachable { member: MEMBER, .. }),
        "{err:?}"
    );
}

/// An error body the ingress cannot read is a lost answer, not a refusal: the
/// command may have run.
#[tokio::test]
async fn an_unreadable_error_is_an_unknown_outcome() {
    let channel = tonic::transport::Endpoint::from_static("http://127.0.0.1:1").connect_lazy();
    let router = CommandRouter::new(MEMBER, channel);
    let undeliverable = errors::encode(DatabaseError::DuplicateKey {
        table: "Account".into(),
        key: "k".repeat(MAX_ROUTED_ERROR),
        element_id: "0000000000007".into(),
    });
    for bytes in [
        vec![0xff, 0xff, 0xff],
        vec![0; MAX_ROUTED_ERROR + 1],
        undeliverable,
    ] {
        let err = router.failure(&bytes).expect_err("a failure");
        assert!(
            matches!(
                err,
                DatabaseError::PeerOutcomeUnknown {
                    member: MEMBER,
                    failure: PeerFailure::Protocol,
                    ..
                }
            ),
            "{err:?}"
        );
    }
    assert!(router.failure(&[]).is_ok(), "no bytes, no failure");
}

/// An ingress that stops waiting (its client went away) stops the statement
/// at the executing member.
#[tokio::test]
async fn an_ingress_that_leaves_cancels_the_statement() {
    let executor = Arc::new(Scripted::default());
    let router = serve(Arc::clone(&executor)).await;
    let call = tokio::spawn(async move {
        router
            .execute(statement(None), &AdmissionSignal::new(|| {}))
            .await
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    call.abort();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !executor.cancelled.load(Ordering::Acquire) {
        assert!(std::time::Instant::now() < deadline, "never cancelled");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A routed commit still waiting its turn before submission is stopped by
/// its ingress: abandoned there, the member throws the commit's cancel, the
/// wait ends, and the commit never takes effect. Before, a routed commit ran
/// under a cancel nothing could throw.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_commit_waiting_its_turn_is_cancelled_by_its_ingress() {
    let executor = Arc::new(Scripted::default());
    *executor.commit_turn.lock().unwrap() = Duration::from_secs(20);
    let router = serve(Arc::clone(&executor)).await;
    let waiting = router.clone();
    let call = tokio::spawn(async move {
        waiting
            .commit(RoutedCommit {
                namespace: NAMESPACE.to_owned(),
                actor: principal(),
                transaction: txid(),
                operation: None,
                deadline: Some(COMMIT_DEADLINE),
                expect: expectations(),
                overlap_wait: Some(Duration::from_secs(20)),
            })
            .await
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while executor.overlap_waits.lock().unwrap().is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the commit never arrived"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    call.abort();
    while executor.cancelled_commits.load(Ordering::Acquire) == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "the member never stopped the waiting commit"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        executor.commits.load(Ordering::Acquire),
        0,
        "it never took effect"
    );
}

/// Begin, commit and rollback carry their transaction and settings, and the
/// receipt and refusals come back.
#[tokio::test]
async fn transaction_commands_cross_both_ways() {
    let executor = Arc::new(Scripted::default());
    let router = serve(Arc::clone(&executor)).await;
    router
        .begin(RoutedBegin {
            namespace: NAMESPACE.to_owned(),
            transaction: txid(),
            actor: principal(),
            read_concern: Some(ReadConcernLevel::Snapshot),
            write_concern: None,
            timeout_outcome: Some(TimeoutOutcome::Commit),
            operation: Some(operation(1)),
            after_ts: Some(77),
            readiness: Readiness::Immediate,
            deadline: None,
        })
        .await
        .expect("begun");
    let receipt = router
        .commit(RoutedCommit {
            namespace: NAMESPACE.to_owned(),
            actor: principal(),
            transaction: txid(),
            operation: None,
            deadline: Some(COMMIT_DEADLINE),
            expect: expectations(),
            overlap_wait: Some(Duration::from_millis(1500)),
        })
        .await
        .expect("committed");
    assert_eq!(receipt.commit_ts, Timestamp::from_raw(77));
    assert_eq!(receipt.applied_index, Some(12));
    assert_eq!(executor.commits.load(Ordering::Acquire), 1);
    assert_eq!(
        executor.overlap_waits.lock().unwrap().as_slice(),
        [Some(Duration::from_millis(1500))],
        "the commit's overlap wait crosses with it"
    );
    for abandoned in [false, true] {
        let err = router
            .rollback(RoutedRollback {
                namespace: NAMESPACE.to_owned(),
                actor: principal(),
                transaction: txid(),
                abandoned,
            })
            .await
            .expect_err("refused");
        assert!(
            matches!(err, DatabaseError::UnknownTransaction(id) if id == txid()),
            "{err:?}"
        );
    }
    let arrived: Vec<bool> = executor
        .rollbacks
        .lock()
        .unwrap()
        .iter()
        .map(|rollback| rollback.abandoned)
        .collect();
    assert_eq!(
        arrived,
        [false, true],
        "the cause crosses with the rollback"
    );
}

/// A command that names nobody is refused rather than run as anyone.
#[test]
fn a_command_without_an_actor_is_refused() {
    let mut wire = statement_to_wire(statement(None)).expect("encoded");
    wire.actor = None;
    let err = statement_from_wire(wire, NAMESPACE.to_owned()).expect_err("refused");
    assert_eq!(err.code(), tonic::Code::InvalidArgument);
}

/// Settings left unset stay unset across the wire, so the executing member
/// applies its own rather than a default the ingress never chose.
#[test]
fn unset_settings_stay_unset() {
    let settings = RoutedSettings::default();
    assert_eq!(
        settings_from_wire(Some(settings_to_wire(settings.clone()))).expect("decoded"),
        settings
    );
}

/// A deadline under a millisecond still stops the call: it is not sent as
/// "none".
#[test]
fn a_tiny_deadline_is_kept() {
    assert_eq!(deadline_to_wire(Some(Duration::from_micros(10))), 1);
    assert_eq!(deadline_to_wire(None), 0);
}

/// The session a router's commands travel on, while one is open.
fn current_session(router: &CommandRouter) -> Option<Arc<Session>> {
    router.link.session.lock().clone()
}

/// Commands sent at once through one router share one session and each gets
/// its own answer, none another's.
#[tokio::test(flavor = "multi_thread")]
async fn concurrent_commands_share_one_session() {
    let executor = Arc::new(Scripted::default());
    let rows: Vec<Vec<Value>> = (0..3).map(|k| vec![Value::Int(k)]).collect();
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer {
        columns: vec!["k".into()],
        rows: rows.clone(),
        stats: RoutedStats {
            nodes_created: 1,
            ..RoutedStats::default()
        },
    }));
    let router = serve(Arc::clone(&executor)).await;
    router
        .execute(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect("first");
    let session = current_session(&router).expect("a session");

    let calls: Vec<_> = (0..64)
        .map(|_| {
            let router = router.clone();
            tokio::spawn(async move {
                router
                    .execute(statement(None), &AdmissionSignal::new(|| {}))
                    .await
            })
        })
        .collect();
    for call in calls {
        let answer = call.await.expect("joined").expect("answered");
        assert_eq!(answer.rows, rows);
        assert_eq!(answer.stats.nodes_created, 1);
    }
    assert!(
        Arc::ptr_eq(&session, &current_session(&router).expect("a session")),
        "every command went on the first session"
    );
    assert_eq!(executor.statements.lock().unwrap().len(), 65);
}

/// An answer nobody reads holds back its own statement only: another
/// statement on the same session streams its whole answer meanwhile, and the
/// unread one still arrives whole once read.
#[tokio::test(flavor = "multi_thread")]
async fn an_unread_answer_holds_back_no_other_command() {
    const ROWS: usize = 200;
    const WIDTH: usize = 32 << 10;
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Many {
        rows: ROWS,
        width: WIDTH,
    });
    let router = serve(Arc::clone(&executor)).await;
    let mut unread = router
        .execute_rows(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect("answering");
    let other = tokio::time::timeout(
        Duration::from_secs(30),
        router.execute(statement(None), &AdmissionSignal::new(|| {})),
    )
    .await
    .expect("not held back by the unread answer")
    .expect("answered");
    assert_eq!(other.rows.len(), ROWS);

    let mut read = 0;
    loop {
        let piece = unread.next_rows(64).await.expect("rows");
        if piece.is_empty() {
            break;
        }
        read += piece.len();
    }
    assert_eq!(read, ROWS);
}

/// Whether the test's admission lets the connection route commands.
static ADMITTED: AtomicBool = AtomicBool::new(true);

fn scripted_admission(_: Option<&PeerConnectInfo>) -> Result<(), Status> {
    if ADMITTED.load(Ordering::Acquire) {
        Ok(())
    } else {
        Err(Status::unauthenticated("withdrawn"))
    }
}

/// Admission is checked before every command of an open session, not only
/// when it opened: once the connection is no longer admitted, the next
/// command is refused and does not run, though the session stays open.
#[tokio::test]
async fn every_command_of_an_open_session_is_admitted_again() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer::default()));
    let router = serve_handler(
        CommandRoutingHandler::new(Arc::clone(&executor)).admitting(scripted_admission),
    )
    .await;
    router
        .execute(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect("admitted");
    let session = current_session(&router).expect("a session");

    ADMITTED.store(false, Ordering::Release);
    let err = router
        .execute(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect_err("no longer admitted");
    assert!(
        matches!(&err, DatabaseError::PeerUnreachable { member: MEMBER, message } if message.contains("admission")),
        "{err:?}"
    );
    assert_eq!(
        executor.statements.lock().unwrap().len(),
        1,
        "the refused command did not run"
    );
    assert!(Arc::ptr_eq(
        &session,
        &current_session(&router).expect("a session")
    ));
}

/// A second command under a number already running on the session is
/// refused without running, and the first one runs on; a cancel then stops
/// it.
#[tokio::test]
async fn a_number_in_use_is_refused_and_a_cancel_stops_its_command() {
    let executor = Arc::new(Scripted::default());
    let router = serve(Arc::clone(&executor)).await;
    let (requests, mut replies) = open_session(&router, ERROR_CODEC_VERSION)
        .await
        .expect("opened");
    let execute = || wire::RoutedRequest {
        call: 7,
        request: Some(wire::routed_request::Request::Execute(Box::new(
            statement_to_wire(statement(None)).expect("encoded"),
        ))),
        namespace: NAMESPACE.to_owned(),
    };
    requests.send(execute()).expect("sent");
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while executor.statements.lock().unwrap().is_empty() {
        assert!(std::time::Instant::now() < deadline, "never arrived");
        tokio::task::yield_now().await;
    }
    requests.send(execute()).expect("sent again");
    let reply = replies.message().await.expect("reply").expect("a reply");
    assert_eq!(reply.call, 7);
    assert!(
        matches!(&reply.reply, Some(wire::routed_reply::Reply::Refused(r)) if r.reason == "duplicate"),
        "{reply:?}"
    );
    assert_eq!(executor.statements.lock().unwrap().len(), 1);

    requests
        .send(wire::RoutedRequest {
            call: 7,
            request: Some(wire::routed_request::Request::Cancel(wire::RoutedCancel {})),
            namespace: String::new(),
        })
        .expect("cancel sent");
    while !executor.cancelled.load(Ordering::Acquire) {
        assert!(std::time::Instant::now() < deadline, "never cancelled");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A session whose ingress goes away stops what still runs for it and
/// aborts the transactions those statements ran in.
#[tokio::test]
async fn a_lost_session_stops_its_statements() {
    let executor = Arc::new(Scripted::default());
    let router = serve(Arc::clone(&executor)).await;
    let (requests, replies) = open_session(&router, ERROR_CODEC_VERSION)
        .await
        .expect("opened");
    requests
        .send(wire::RoutedRequest {
            call: 1,
            request: Some(wire::routed_request::Request::Execute(Box::new(
                statement_to_wire(statement(Some(txid()))).expect("encoded"),
            ))),
            namespace: NAMESPACE.to_owned(),
        })
        .expect("sent");
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while executor.statements.lock().unwrap().is_empty() {
        assert!(std::time::Instant::now() < deadline, "never arrived");
        tokio::task::yield_now().await;
    }
    drop(requests);
    drop(replies);
    loop {
        let rollbacks = executor.rollbacks.lock().unwrap().clone();
        if let Some(rollback) = rollbacks.first() {
            assert!(rollback.abandoned);
            assert_eq!(rollback.transaction, txid());
            break;
        }
        assert!(std::time::Instant::now() < deadline, "never abandoned");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(executor.cancelled.load(Ordering::Acquire));
}

/// An autonomous statement sent by hand under `call`.
fn execute_request(call: u64) -> wire::RoutedRequest {
    in_transaction(call, None)
}

/// A statement of `transaction` sent by hand under `call`.
fn in_transaction(call: u64, transaction: Option<TransactionId>) -> wire::RoutedRequest {
    wire::RoutedRequest {
        call,
        request: Some(wire::routed_request::Request::Execute(Box::new(
            statement_to_wire(statement(transaction)).expect("encoded"),
        ))),
        namespace: NAMESPACE.to_owned(),
    }
}

/// Whether `reply` is a frame that ends its answer with its statistics.
fn ends(reply: &wire::routed_reply::Reply) -> bool {
    matches!(reply, wire::routed_reply::Reply::Frame(f)
        if f.events.iter().any(|e| matches!(e.event, Some(Event::End(_)))))
}

/// Read `call`'s replies up to the one that ends its answer.
async fn end_of(
    replies: &mut tonic::Streaming<wire::RoutedReply>,
    call: u64,
) -> wire::routed_reply::Reply {
    loop {
        let reply = reply_to(replies, call).await;
        if !matches!(reply, wire::routed_reply::Reply::Frame(ref f)
            if f.events.iter().all(|e| matches!(e.event, Some(Event::Admitted(_)))))
        {
            return reply;
        }
    }
}

/// Wait until `executor` has taken `count` statements.
async fn taken(executor: &Scripted, count: usize) {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while executor.statements.lock().unwrap().len() < count {
        assert!(std::time::Instant::now() < deadline, "never arrived");
        tokio::task::yield_now().await;
    }
}

/// The next reply on `replies` to `call`, skipping the others.
async fn reply_to(
    replies: &mut tonic::Streaming<wire::RoutedReply>,
    call: u64,
) -> wire::routed_reply::Reply {
    loop {
        let reply = replies.message().await.expect("reply").expect("a reply");
        if reply.call == call {
            return reply.reply.expect("a reply body");
        }
    }
}

fn is_busy(reply: &wire::routed_reply::Reply) -> bool {
    matches!(reply, wire::routed_reply::Reply::Refused(r) if r.reason == "busy")
}

/// A command past the bound on one session's running commands, with no room
/// to wait, is refused as busy and does not run. Once the running one has
/// answered, its slot is free: the next command sent on that answer runs,
/// with no busy in between.
#[tokio::test]
async fn a_command_past_the_session_bound_is_refused_until_a_slot_frees() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer::default()));
    // The transaction's statement waits here until the test lets it on.
    let (release, gate) = std::sync::mpsc::channel();
    *executor.gate.lock().unwrap() = Some(gate);
    let router = serve_limited(
        Arc::clone(&executor),
        RoutingLimits {
            session_commands: 1,
            // No room to wait: a command past the slots is refused at once.
            waiting_commands: 0,
            ..RoutingLimits::default()
        },
    )
    .await;
    let (requests, mut replies) = open_session(&router, ERROR_CODEC_VERSION)
        .await
        .expect("opened");
    requests
        .send(in_transaction(1, Some(txid())))
        .expect("sent");
    taken(&executor, 1).await;

    requests.send(execute_request(2)).expect("sent");
    let refused = reply_to(&mut replies, 2).await;
    assert!(is_busy(&refused), "{refused:?}");
    assert_eq!(
        executor.statements.lock().unwrap().len(),
        1,
        "the refused command did not run"
    );

    release.send(()).expect("released");
    let ended = end_of(&mut replies, 1).await;
    assert!(ends(&ended), "{ended:?}");

    requests.send(execute_request(3)).expect("sent");
    let ran = end_of(&mut replies, 3).await;
    assert!(ends(&ran), "{ran:?}");
}

/// An ingress that keeps sending commands and stops reading cannot grow the
/// member's queue of replies without bound, refusals included: once the
/// stream's window is full and the queue past its bound, the session ends
/// with a resource error, and it ends what still runs.
#[tokio::test]
async fn an_ingress_that_sends_and_never_reads_has_its_session_ended() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer::default()));
    let limits = RoutingLimits {
        session_commands: 1,
        frames_ahead: 1,
        ..RoutingLimits::default()
    };
    let router = serve_limited(Arc::clone(&executor), limits).await;
    let (requests, mut replies) = open_session(&router, ERROR_CODEC_VERSION)
        .await
        .expect("opened");
    // Far more answers than the stream's window and the queue hold
    // together; none is read while they are sent.
    for call in 1..=20_000 {
        if requests.send(execute_request(call)).is_err() {
            break;
        }
    }

    let ended = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            match replies.message().await {
                Ok(Some(_)) => {}
                Ok(None) => return None,
                Err(status) => return Some(status),
            }
        }
    })
    .await
    .expect("the session ended");
    let status = ended.expect("ended with an error, not cleanly");
    assert_eq!(status.code(), Code::ResourceExhausted, "{status:?}");
    assert_eq!(limits.session_replies(), Some(5));
}

/// The bound on the member's running commands spans its sessions: with one
/// slot held by one peer's statement and no room to wait, another peer's
/// command is refused as busy without running.
#[tokio::test]
async fn the_member_bound_spans_sessions() {
    let executor = Arc::new(Scripted::default());
    let router = serve_limited(
        Arc::clone(&executor),
        RoutingLimits {
            commands: 1,
            waiting_commands: 0,
            ..RoutingLimits::default()
        },
    )
    .await;
    let (first, _first_replies) = open_session(&router, ERROR_CODEC_VERSION)
        .await
        .expect("opened");
    let (second, mut second_replies) = open_session(&router, ERROR_CODEC_VERSION)
        .await
        .expect("opened");
    first.send(execute_request(1)).expect("sent");
    taken(&executor, 1).await;

    second.send(execute_request(1)).expect("sent");
    let refused = reply_to(&mut second_replies, 1).await;
    assert!(is_busy(&refused), "{refused:?}");
    assert_eq!(executor.statements.lock().unwrap().len(), 1);

    // The held statement ends with its session.
    drop(first);
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !executor.cancelled.load(Ordering::Acquire) {
        assert!(std::time::Instant::now() < deadline, "never stopped");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Routed commands run in the member's slots, the ones its own clients'
/// commands take: while a local command holds the only one and there is no
/// room to wait, a routed command is refused before it runs, and the member
/// that routed it answers its client with the same retryable refusal. Once
/// the slot is free it runs.
#[tokio::test]
async fn a_routed_command_shares_the_members_slots_with_its_own_clients() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer::default()));
    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, one, 0);
    let router =
        serve_handler(CommandRoutingHandler::new(Arc::clone(&executor)).sharing(slots.clone()))
            .await;
    let local = slots
        .take()
        .expect("a local command holds the member's one slot");

    let err = router
        .execute(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect_err("no slot is free");
    assert!(matches!(err, DatabaseError::MemberBusy), "{err:?}");
    assert!(
        executor.statements.lock().unwrap().is_empty(),
        "the refused command did not run"
    );

    drop(local);
    router
        .execute(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect("runs once the slot is free");
}

/// A routed command that finds the member's slots taken waits for one there,
/// within the time its ingress gave it, instead of being refused: it runs
/// once a local command frees the slot. One whose time runs out first ends as
/// a deadline (the ingress's own timer, counted from before it sent, usually
/// ends it first), never runs, and the member stops its wait and gives its
/// place back; one past the waiting places is refused as busy at once.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_command_waits_for_a_slot_within_its_time() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer::default()));
    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, one, 1);
    let router =
        serve_handler(CommandRoutingHandler::new(Arc::clone(&executor)).sharing(slots.clone()))
            .await;
    let local = slots
        .take()
        .expect("a local command holds the member's one slot");

    let short = RoutedStatement {
        deadline: Some(Duration::from_millis(50)),
        ..statement(None)
    };
    let err = router
        .execute(short, &AdmissionSignal::new(|| {}))
        .await
        .expect_err("its time ran out waiting");
    assert!(
        matches!(
            err,
            DatabaseError::Budget(coordinode_core::budget::BudgetStop::Deadline)
                | DatabaseError::PeerOutcomeUnknown {
                    failure: PeerFailure::Deadline,
                    ..
                }
        ),
        "{err:?}"
    );
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    // The member ends its own wait as the time runs out there.
    while !matches!(slots.claim(), Some(Claim::Waiting(_))) {
        assert!(
            std::time::Instant::now() < deadline,
            "the member never gave the place back"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        executor.statements.lock().unwrap().is_empty(),
        "it never ran"
    );

    let waiting = router.clone();
    let pending = tokio::spawn(async move {
        waiting
            .execute(statement(None), &AdmissionSignal::new(|| {}))
            .await
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    // The waiting place is taken once the member has the command.
    while matches!(slots.claim(), Some(Claim::Waiting(_))) {
        assert!(std::time::Instant::now() < deadline, "never waited");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let refused = router
        .execute(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect_err("no slot and no waiting place");
    assert!(matches!(refused, DatabaseError::MemberBusy), "{refused:?}");
    assert!(!pending.is_finished(), "the waiting command still waits");
    assert!(executor.statements.lock().unwrap().is_empty());

    drop(local);
    tokio::time::timeout(Duration::from_secs(10), pending)
        .await
        .expect("it runs once the slot is free")
        .expect("task")
        .expect("ran");
    assert_eq!(executor.statements.lock().unwrap().len(), 1);
    assert_eq!(slots.available(), 1, "every slot came back");
}

/// A routed command with no time limit (its ingress runs without a statement
/// timeout) that finds the member's slots taken takes a waiting place like any
/// other, rather than being refused as busy: no timer is not a probe. It runs
/// once the slot is free. Abandoned by its ingress while it waits, it never
/// runs and its place comes back; only a full queue refuses it as busy.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_command_without_a_time_limit_waits_for_a_slot() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer::default()));
    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, one, 1);
    let router =
        serve_handler(CommandRoutingHandler::new(Arc::clone(&executor)).sharing(slots.clone()))
            .await;
    let local = slots
        .take()
        .expect("a local command holds the member's one slot");
    let unlimited = || RoutedStatement {
        deadline: None,
        ..statement(None)
    };
    let wait_until_queued = |slots: CommandSlots| async move {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while matches!(slots.claim(), Some(Claim::Waiting(_))) {
            assert!(std::time::Instant::now() < deadline, "never waited");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };

    // Abandoned while it waits: it never runs and gives its place back.
    let abandoned = router.clone();
    let first = unlimited();
    let pending =
        tokio::spawn(async move { abandoned.execute(first, &AdmissionSignal::new(|| {})).await });
    wait_until_queued(slots.clone()).await;
    assert!(!pending.is_finished(), "it waits instead of being refused");
    pending.abort();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !matches!(slots.claim(), Some(Claim::Waiting(_))) {
        assert!(
            std::time::Instant::now() < deadline,
            "the member never gave the abandoned place back"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        executor.statements.lock().unwrap().is_empty(),
        "it never ran"
    );

    let waiting = router.clone();
    let second = unlimited();
    let pending =
        tokio::spawn(async move { waiting.execute(second, &AdmissionSignal::new(|| {})).await });
    wait_until_queued(slots.clone()).await;
    let refused = router
        .execute(unlimited(), &AdmissionSignal::new(|| {}))
        .await
        .expect_err("no slot and no waiting place");
    assert!(matches!(refused, DatabaseError::MemberBusy), "{refused:?}");
    assert!(!pending.is_finished(), "the waiting command still waits");

    drop(local);
    tokio::time::timeout(Duration::from_secs(10), pending)
        .await
        .expect("it runs once the slot is free")
        .expect("task")
        .expect("ran");
    assert_eq!(executor.statements.lock().unwrap().len(), 1);
    assert_eq!(slots.available(), 1, "every slot came back");
}

/// A routed statement's one time limit covers its wait for a slot and what
/// follows: the time it spent waiting at the member is not given again to
/// its readiness wait and run. The executor is handed the end fixed when the
/// statement arrived, before its slot wait. Before, it received the time the
/// ingress sent, whole.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_statement_runs_on_what_its_slot_wait_left() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer::default()));
    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, one, 1);
    let router =
        serve_handler(CommandRoutingHandler::new(Arc::clone(&executor)).sharing(slots.clone()))
            .await;
    let local = slots
        .take()
        .expect("a local command holds the member's one slot");
    let limit = Duration::from_secs(1);
    let sent = std::time::Instant::now();
    let waiting = router.clone();
    let pending = tokio::spawn(async move {
        waiting
            .execute(
                RoutedStatement {
                    deadline: Some(limit),
                    ..statement(None)
                },
                &AdmissionSignal::new(|| {}),
            )
            .await
    });
    let queued = std::time::Instant::now() + Duration::from_secs(10);
    while matches!(slots.claim(), Some(Claim::Waiting(_))) {
        assert!(std::time::Instant::now() < queued, "never waited");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let spent = Duration::from_millis(400);
    tokio::time::sleep(spent).await;
    drop(local);
    tokio::time::timeout(Duration::from_secs(10), pending)
        .await
        .expect("it runs once the slot is free")
        .expect("task")
        .expect("ran");
    let handed = executor.deadlines.lock().unwrap()[0].expect("an end");
    // Fixed on arrival, a transit after sending; a restart after the slot
    // wait would put it `spent` later still.
    let transit = Duration::from_millis(150);
    assert!(
        handed <= sent + limit + transit,
        "the slot wait was given again: the end is {:?} after sending, past {limit:?}",
        handed - sent
    );
}

/// The receiving handler with an open stream and no timer on the ingress:
/// a statement of an open transaction (no start to wait for, so it runs
/// whole on the blocking pool) has its end fixed when it arrives, and the
/// wait for the blocking pool, held here past that end, spends from it. The
/// statement then ends with its deadline and writes nothing, so the
/// transaction commits nothing of it; the next request takes the slot it
/// gave back and runs. Before, the executor counted the time sent from when
/// the blocking pool ran it, so the write landed past its deadline.
#[test]
fn a_routed_statement_queued_past_its_deadline_ends_unrun_on_the_member() {
    use crate::replication::admission::Admitter;
    use crate::replication::executor::MemberCommandExecutor;

    // One blocking thread, which the test holds to queue the statement.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let dir = tempfile::tempdir().expect("tempdir");
        let database = Arc::new(parking_lot::RwLock::new(
            crate::Database::open(dir.path()).expect("open"),
        ));
        let executor = Arc::new(MemberCommandExecutor::new(
            Admitter::new(Arc::clone(&database)),
            tokio::runtime::Handle::current(),
        ));
        let two = SlotCount::new(2).expect("two slots");
        let slots = CommandSlots::new(two, two, 0);
        let router =
            serve_handler(CommandRoutingHandler::new(executor).sharing(slots.clone())).await;
        let (requests, mut replies) = open_session(&router, ERROR_CODEC_VERSION)
            .await
            .expect("opened");
        let namespace = coordinode_core::namespace::DEFAULT_NAMESPACE;
        let open = TransactionId::from_raw([0x51; 16]);
        router
            .begin(RoutedBegin::new(
                namespace.to_owned(),
                open,
                ActingContext::Trusted,
                TransactionStart::default(),
            ))
            .await
            .expect("the transaction opens");
        let create = |label: &str, transaction, deadline: Duration| RoutedStatement {
            namespace: namespace.to_owned(),
            actor: ActingContext::Trusted,
            query: format!("CREATE (:{label})"),
            params: HashMap::new(),
            settings: RoutedSettings::default(),
            transaction,
            operation: None,
            deadline: Some(deadline),
            source: None,
            start: None,
            for_update: false,
        };
        let send = |call: u64, statement: RoutedStatement| {
            requests
                .send(wire::RoutedRequest {
                    call,
                    request: Some(wire::routed_request::Request::Execute(Box::new(
                        statement_to_wire(statement).expect("encoded"),
                    ))),
                    namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
                })
                .expect("sent");
        };
        // A call that is never answered never is, so the bound only limits how
        // long the test waits to tell. A loaded host once left a call of this
        // test unanswered for 10 s; which one, and why, is not known yet, so a
        // timeout names the call and how long it waited.
        async fn answer(replies: &mut tonic::Streaming<wire::RoutedReply>, call: u64) -> Event {
            let started = std::time::Instant::now();
            tokio::time::timeout(Duration::from_secs(60), async {
                loop {
                    let reply = replies.message().await.expect("stream").expect("a reply");
                    if reply.call != call {
                        continue;
                    }
                    let Some(wire::routed_reply::Reply::Frame(frame)) = reply.reply else {
                        panic!("an answer frame: {reply:?}");
                    };
                    if let Some(last) = frame
                        .events
                        .into_iter()
                        .filter_map(|e| e.event)
                        .find(|e| matches!(e, Event::End(_) | Event::Error(_)))
                    {
                        return last;
                    }
                }
            })
            .await
            .unwrap_or_else(|_| panic!("call {call} not answered after {:?}", started.elapsed()))
        }

        let (release, held) = std::sync::mpsc::channel::<()>();
        let blocker = tokio::task::spawn_blocking(move || held.recv());
        let limit = Duration::from_millis(200);
        send(1, create("Late", Some(open), limit));
        // Counted from when the member has it: it holds a slot then, its
        // end already fixed.
        let arrived = std::time::Instant::now() + Duration::from_secs(10);
        while slots.available() != 1 {
            assert!(
                std::time::Instant::now() < arrived,
                "never reached the member"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        // Its end passes while it waits for the blocking pool.
        tokio::time::sleep(limit * 2).await;
        release.send(()).expect("release");
        blocker.await.expect("joined").expect("released");
        match answer(&mut replies, 1).await {
            Event::Error(bytes) => {
                let failure = errors::decode(&bytes).expect("decoded");
                assert!(
                    matches!(
                        failure,
                        DatabaseError::Budget(coordinode_core::budget::BudgetStop::Deadline)
                    ),
                    "{failure:?}"
                );
            }
            other => panic!("the statement ran past its deadline: {other:?}"),
        }
        let count = |label: &str| {
            database
                .read()
                .execute_cypher_shared(
                    &format!("MATCH (n:{label}) RETURN count(n) AS c"),
                    None,
                    None,
                    None,
                    None,
                )
                .expect("count")
                .rows[0]
                .get("c")
                .cloned()
        };
        // The failed statement ended its transaction: a commit of it is
        // refused as aborted for that reason, and applies nothing.
        let refused = router
            .commit(RoutedCommit {
                namespace: namespace.to_owned(),
                actor: ActingContext::Trusted,
                transaction: open,
                operation: None,
                deadline: Some(Duration::from_secs(10)),
                expect: Vec::new(),
                overlap_wait: None,
            })
            .await;
        assert!(
            matches!(
                refused,
                Err(DatabaseError::TransactionAborted {
                    id,
                    end: TransactionEnd::StatementFailed,
                }) if id == open
            ),
            "{refused:?}"
        );
        assert_eq!(
            count("Late"),
            Some(Value::Int(0)),
            "nothing of it was written"
        );

        send(2, create("OnTime", None, Duration::from_secs(10)));
        assert!(
            matches!(answer(&mut replies, 2).await, Event::End(_)),
            "the next request runs in the slot given back"
        );
        assert_eq!(count("OnTime"), Some(Value::Int(1)));
        assert_eq!(slots.available(), 2, "every slot came back");
    });
}

/// A routed rollback only ends work, so a member out of slots still runs it:
/// with the member's one slot held by a local command the rollback reaches the
/// executor, and once the slot is free the next command runs.
#[tokio::test]
async fn a_routed_rollback_runs_on_a_member_out_of_slots() {
    let executor = Arc::new(Scripted::default());
    *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer::default()));
    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, one, 0);
    let router =
        serve_handler(CommandRoutingHandler::new(Arc::clone(&executor)).sharing(slots.clone()))
            .await;
    let local = slots
        .take()
        .expect("a local command holds the member's one slot");

    let err = router
        .rollback(RoutedRollback {
            namespace: NAMESPACE.to_owned(),
            actor: principal(),
            transaction: txid(),
            abandoned: false,
        })
        .await
        .expect_err("the scripted executor knows no transaction");
    assert!(
        matches!(err, DatabaseError::UnknownTransaction(id) if id == txid()),
        "the rollback ran rather than being refused as busy: {err:?}"
    );
    assert_eq!(executor.rollbacks.lock().unwrap().len(), 1);

    drop(local);
    router
        .execute(statement(None), &AdmissionSignal::new(|| {}))
        .await
        .expect("runs once the slot is free");
    assert_eq!(slots.available(), 1, "every slot came back");
}

/// A routed command waiting before it runs (for its fence or a causal bound)
/// holds no thread meanwhile: with a single blocking thread, another command
/// of the session runs and answers while it waits. A Cancel ends the wait, a
/// begin's as a statement's, and nothing of either ran.
#[test]
fn a_routed_command_waiting_to_run_holds_no_thread() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let executor = Arc::new(Scripted::default());
        *executor.answer.lock().unwrap() = Some(Script::Rows(RoutedAnswer::default()));
        executor.hold_begin.store(true, Ordering::Release);
        let router = serve(Arc::clone(&executor)).await;
        let (requests, mut replies) = open_session(&router, ERROR_CODEC_VERSION)
            .await
            .expect("opened");

        requests
            .send(wire::RoutedRequest {
                call: 1,
                request: Some(wire::routed_request::Request::Execute(Box::new(
                    statement_to_wire(RoutedStatement {
                        query: HELD_QUERY.to_owned(),
                        ..statement(None)
                    })
                    .expect("encoded"),
                ))),
                namespace: NAMESPACE.to_owned(),
            })
            .expect("sent");
        requests
            .send(wire::RoutedRequest {
                call: 3,
                namespace: NAMESPACE.to_owned(),
                request: Some(wire::routed_request::Request::Begin(begin_to_wire(
                    RoutedBegin {
                        namespace: NAMESPACE.to_owned(),
                        transaction: txid(),
                        actor: principal(),
                        read_concern: None,
                        write_concern: None,
                        timeout_outcome: None,
                        operation: None,
                        after_ts: Some(77),
                        readiness: Readiness::Await,
                        deadline: None,
                    },
                ))),
            })
            .expect("sent");
        requests.send(execute_request(2)).expect("sent");
        let ran = tokio::time::timeout(Duration::from_secs(20), end_of(&mut replies, 2))
            .await
            .expect("the second command answers while the others wait");
        assert!(ends(&ran), "{ran:?}");

        for call in [1, 3] {
            requests
                .send(wire::RoutedRequest {
                    call,
                    request: Some(wire::routed_request::Request::Cancel(wire::RoutedCancel {})),
                    namespace: String::new(),
                })
                .expect("cancel sent");
        }
        // A cancelled statement's answer is not sent, its ingress having
        // given it up; a begin is answered with the refusal.
        let begun = tokio::time::timeout(Duration::from_secs(20), reply_to(&mut replies, 3))
            .await
            .expect("the cancel ends the begin's wait");
        assert!(
            matches!(&begun, wire::routed_reply::Reply::Begun(b) if !b.error.is_empty()),
            "{begun:?}"
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !executor.admission_cancelled.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "the held statement never let go"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(
            executor.statements.lock().unwrap().len(),
            1,
            "only the second command ran"
        );
    });
}

/// The frame that ends an answer goes out without credit, so a statement
/// whose ingress has taken nothing yet still ends and gives its slot back;
/// the batch size and credit are the ones the limits set.
#[tokio::test]
async fn the_last_frame_of_an_answer_waits_for_no_credit() {
    let executor = Arc::new(Scripted::default());
    // Two rows fill a batch; the third goes with the end.
    *executor.answer.lock().unwrap() = Some(Script::Many {
        rows: 3,
        width: 600,
    });
    let router = serve_limited(
        Arc::clone(&executor),
        RoutingLimits {
            frames_ahead: 1,
            row_batch_bytes: 1024,
            ..RoutingLimits::default()
        },
    )
    .await;
    let (requests, mut replies) = open_session(&router, ERROR_CODEC_VERSION)
        .await
        .expect("opened");
    requests.send(execute_request(1)).expect("sent");

    // No credit is ever granted: the one frame ahead, then the last.
    let first = reply_to(&mut replies, 1).await;
    let wire::routed_reply::Reply::Frame(first) = first else {
        panic!("{first:?}");
    };
    assert!(
        first
            .events
            .iter()
            .any(|e| matches!(e.event, Some(Event::Rows(_))))
    );
    assert!(
        !first
            .events
            .iter()
            .any(|e| matches!(e.event, Some(Event::End(_))))
    );
    let last = tokio::time::timeout(Duration::from_secs(10), reply_to(&mut replies, 1))
        .await
        .expect("the answer ended without credit");
    assert!(
        matches!(&last, wire::routed_reply::Reply::Frame(f) if f.events.iter().any(|e| matches!(e.event, Some(Event::End(_))))),
        "{last:?}"
    );
}

/// A routed begin the member's slots leave waiting ends with the deadline it
/// carries, at the member itself: with its stream open and no Cancel sent,
/// the member refuses it as out of time and gives its waiting place back,
/// and it never runs. Before, a begin waited for its slot without a time.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_begin_waiting_for_a_slot_ends_with_its_deadline() {
    let executor = Arc::new(Scripted::default());
    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, one, 1);
    let router =
        serve_handler(CommandRoutingHandler::new(Arc::clone(&executor)).sharing(slots.clone()))
            .await;
    let _local = slots
        .take()
        .expect("a local command holds the member's one slot");
    let (requests, mut replies) = open_session(&router, ERROR_CODEC_VERSION)
        .await
        .expect("opened");
    let begin = RoutedBegin {
        namespace: NAMESPACE.to_owned(),
        transaction: txid(),
        actor: principal(),
        read_concern: None,
        write_concern: None,
        timeout_outcome: None,
        operation: None,
        after_ts: None,
        readiness: Readiness::Await,
        deadline: Some(std::time::Instant::now() + Duration::from_millis(200)),
    };
    requests
        .send(wire::RoutedRequest {
            call: 1,
            namespace: NAMESPACE.to_owned(),
            request: Some(wire::routed_request::Request::Begin(begin_to_wire(begin))),
        })
        .expect("sent");
    // A hang guard only: the member's own deadline answers.
    let refused = tokio::time::timeout(Duration::from_secs(20), reply_to(&mut replies, 1))
        .await
        .expect("the member ends the begin's wait by its deadline");
    assert!(
        matches!(&refused, wire::routed_reply::Reply::Refused(r) if r.reason == REFUSED_DEADLINE),
        "{refused:?}"
    );
    assert!(
        matches!(slots.claim(), Some(Claim::Waiting(_))),
        "the waiting place came back"
    );
    drop(requests);
}

/// A routed begin cancelled at the member while it waits for its causal
/// bound opens nothing, even once the bound is met: the Cancel reaches the
/// start through to the moment its transaction would open, so the same ID
/// stays unknown there and can be begun afresh. Before, a begin that did not
/// first wait on the runtime was unregistered once it had its slot, a Cancel
/// found nothing to stop, and the start opened the transaction as soon as
/// its bound was met.
#[tokio::test(flavor = "multi_thread")]
async fn a_routed_begin_cancelled_before_it_opens_opens_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(parking_lot::RwLock::new(
        crate::db::Database::open(dir.path()).expect("open"),
    ));
    // A commit in flight that the begin's bound covers, held by the test: no
    // background work of the store can land it.
    let pending = Arc::clone(database.read().engine().pending_commits());
    let oracle = Arc::clone(database.read().oracle());
    let (in_flight, held) = pending
        .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit a commit in flight");
    let executor = Arc::new(crate::replication::executor::MemberCommandExecutor::new(
        crate::replication::admission::Admitter::new(Arc::clone(&database)),
        tokio::runtime::Handle::current(),
    ));
    let router = serve_handler(CommandRoutingHandler::new(executor)).await;
    let (requests, mut replies) = open_session(&router, ERROR_CODEC_VERSION)
        .await
        .expect("opened");
    let id = crate::db::draw_transaction_id();
    let begin = |after_ts, readiness| RoutedBegin {
        namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
        transaction: id,
        actor: ActingContext::Trusted,
        read_concern: Some(ReadConcernLevel::Majority),
        write_concern: None,
        timeout_outcome: None,
        operation: None,
        after_ts,
        readiness,
        deadline: Some(std::time::Instant::now() + Duration::from_secs(60)),
    };
    requests
        .send(wire::RoutedRequest {
            call: 1,
            namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
            request: Some(wire::routed_request::Request::Begin(begin_to_wire(begin(
                Some(in_flight),
                Readiness::Await,
            )))),
        })
        .expect("sent");
    // Let the begin reach its wait for the bound before it is cancelled.
    tokio::time::sleep(Duration::from_millis(300)).await;
    requests
        .send(wire::RoutedRequest {
            call: 1,
            request: Some(wire::routed_request::Request::Cancel(wire::RoutedCancel {})),
            namespace: String::new(),
        })
        .expect("cancel sent");
    let begun = tokio::time::timeout(Duration::from_secs(20), reply_to(&mut replies, 1))
        .await
        .expect("the cancel ends the begin");
    assert!(
        matches!(&begun, wire::routed_reply::Reply::Begun(b) if !b.error.is_empty()),
        "the cancelled begin opened its transaction: {begun:?}"
    );

    // The bound is met only now; the ID was never opened.
    drop(held);
    router
        .begin(begin(None, Readiness::Immediate))
        .await
        .expect("the same ID begins afresh: it stayed unknown");
}

/// A transaction's short write routed to the member that holds the
/// transaction, its whole answer (columns, rows and end) sent in one frame:
/// the member has ended the answer, but only the ingress knows whether its
/// caller took it. Left unread, the write was not answered: a commit
/// reaching the member another way is refused and nothing of the write is
/// committed. Read whole, the commit behind it goes through.
async fn a_short_routed_write_counts_only_once_its_ingress_takes_it(taken: bool) {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(parking_lot::RwLock::new(
        crate::db::Database::open(dir.path()).expect("open"),
    ));
    let executor = Arc::new(crate::replication::executor::MemberCommandExecutor::new(
        crate::replication::admission::Admitter::new(Arc::clone(&database)),
        tokio::runtime::Handle::current(),
    ));
    let router = serve_handler(CommandRoutingHandler::new(executor)).await;
    let id = crate::db::draw_transaction_id();
    let namespace = coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned();
    router
        .begin(RoutedBegin {
            namespace: namespace.clone(),
            transaction: id,
            actor: ActingContext::Trusted,
            read_concern: None,
            write_concern: None,
            timeout_outcome: None,
            operation: None,
            after_ts: None,
            readiness: Readiness::Immediate,
            deadline: None,
        })
        .await
        .expect("begun");
    let rows = router
        .execute_rows(
            RoutedStatement {
                namespace,
                actor: ActingContext::Trusted,
                query: "CREATE (n:ShortWrite {k: 1}) RETURN n.k AS k".into(),
                params: HashMap::new(),
                settings: RoutedSettings::default(),
                transaction: Some(id),
                operation: None,
                deadline: None,
                source: None,
                start: None,
                for_update: false,
            },
            &AdmissionSignal::new(|| {}),
        )
        .await
        .expect("answering");
    if taken {
        let answer = rows.collect().await.expect("read whole");
        assert_eq!(answer.rows, vec![vec![Value::Int(1)]]);
    } else {
        // The ingress's caller never takes it.
        drop(rows);
    }

    // The commit reaches the member directly, not through this ingress.
    let committed = tokio::task::spawn_blocking({
        let database = Arc::clone(&database);
        move || database.read().commit_transaction(id)
    })
    .await
    .expect("commit ran");
    let written = database
        .write()
        .execute_cypher("MATCH (n:ShortWrite) RETURN n.k AS k")
        .expect("read")
        .len();
    if taken {
        assert!(committed.is_ok(), "the commit goes through: {committed:?}");
        assert_eq!(written, 1, "the write is committed");
    } else {
        assert!(
            committed.is_err(),
            "the commit behind an answer never taken is refused: {committed:?}"
        );
        assert_eq!(written, 0, "nothing of the write is committed");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_short_routed_write_left_unread_is_never_committed() {
    a_short_routed_write_counts_only_once_its_ingress_takes_it(false).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_short_routed_write_read_whole_is_committed() {
    a_short_routed_write_counts_only_once_its_ingress_takes_it(true).await;
}

/// A short write of transaction `id` routed through `router`, run with
/// `deadline`: its answer, sent whole in one frame, not read yet.
async fn short_write_in(
    router: &CommandRouter,
    id: TransactionId,
    deadline: Option<Duration>,
) -> RoutedRows {
    router
        .execute_rows(
            RoutedStatement {
                namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
                actor: ActingContext::Trusted,
                query: "CREATE (n:ShortWrite {k: 1}) RETURN n.k AS k".into(),
                params: HashMap::new(),
                settings: RoutedSettings::default(),
                transaction: Some(id),
                operation: None,
                deadline,
                source: None,
                start: None,
                for_update: false,
            },
            &AdmissionSignal::new(|| {}),
        )
        .await
        .expect("answering")
}

/// The member holding a transaction loses it after a short write's answer
/// went out and before its ingress settles it: the member's tenure moves
/// on, which drops its open transactions. The settlement cannot put the
/// statement back, so the ingress's caller gets that failure, as a cursor
/// on the member itself does, never the answer as if it stood.
#[tokio::test(flavor = "multi_thread")]
async fn a_settlement_after_the_transaction_was_lost_fails() {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(parking_lot::RwLock::new(
        crate::db::Database::open(dir.path()).expect("open"),
    ));
    let executor = Arc::new(crate::replication::executor::MemberCommandExecutor::new(
        crate::replication::admission::Admitter::new(Arc::clone(&database)),
        tokio::runtime::Handle::current(),
    ));
    let router = serve_handler(CommandRoutingHandler::new(executor)).await;
    let id = crate::db::draw_transaction_id();
    router
        .begin(RoutedBegin {
            namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
            transaction: id,
            actor: ActingContext::Trusted,
            read_concern: None,
            write_concern: None,
            timeout_outcome: None,
            operation: None,
            after_ts: None,
            readiness: Readiness::Immediate,
            deadline: None,
        })
        .await
        .expect("begun");
    let rows = short_write_in(&router, id, None).await;
    // A new tenure of the same member: every open transaction is dropped.
    database.read().set_execution_tenure(0, Some(0), 2);

    let collected = tokio::time::timeout(Duration::from_secs(10), rows.collect())
        .await
        .expect("the settlement is answered");
    assert!(
        matches!(collected, Err(DatabaseError::UnknownTransaction(lost)) if lost == id),
        "the caller learns the statement does not stand: {collected:?}"
    );
}

/// A settlement that failed stays failed: settling again, or collecting the
/// answer, gives the same refusal and asks the member nothing more, never
/// the answer as if it stood. Once after the member refused it (the
/// transaction lost to a new tenure), once after its word never came (the
/// statement's time).
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_settlement_stays_failed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(parking_lot::RwLock::new(
        crate::db::Database::open(dir.path()).expect("open"),
    ));
    let executor = Arc::new(crate::replication::executor::MemberCommandExecutor::new(
        crate::replication::admission::Admitter::new(Arc::clone(&database)),
        tokio::runtime::Handle::current(),
    ));
    let router = serve_handler(CommandRoutingHandler::new(executor)).await;
    let id = crate::db::draw_transaction_id();
    router
        .begin(RoutedBegin {
            namespace: coordinode_core::namespace::DEFAULT_NAMESPACE.to_owned(),
            transaction: id,
            actor: ActingContext::Trusted,
            read_concern: None,
            write_concern: None,
            timeout_outcome: None,
            operation: None,
            after_ts: None,
            readiness: Readiness::Immediate,
            deadline: None,
        })
        .await
        .expect("begun");
    let mut rows = short_write_in(&router, id, None).await;
    while !rows.next_rows(64).await.expect("rows").is_empty() {}
    database.read().set_execution_tenure(0, Some(0), 2);
    let first = rows.settle(None).await;
    assert!(
        matches!(first, Err(DatabaseError::UnknownTransaction(lost)) if lost == id),
        "{first:?}"
    );
    let again = rows.settle(None).await;
    assert!(
        matches!(again, Err(DatabaseError::UnknownTransaction(lost)) if lost == id),
        "settling again keeps the refusal: {again:?}"
    );
    let collected = rows.collect().await;
    assert!(
        matches!(collected, Err(DatabaseError::UnknownTransaction(lost)) if lost == id),
        "collecting keeps it too: {collected:?}"
    );

    let silent = serve_silent().await;
    let mut rows = short_write_in(
        &silent,
        crate::db::draw_transaction_id(),
        Some(Duration::from_millis(200)),
    )
    .await;
    while !rows.next_rows(64).await.expect("rows").is_empty() {}
    let first = rows.settle(None).await;
    assert!(
        matches!(first, Err(DatabaseError::PeerOutcomeUnknown { .. })),
        "{first:?}"
    );
    let collected = tokio::time::timeout(Duration::from_secs(5), rows.collect())
        .await
        .expect("answered at once");
    assert!(
        matches!(collected, Err(DatabaseError::PeerOutcomeUnknown { .. })),
        "the unknown outcome stays: {collected:?}"
    );
}

/// A member that answers a statement whole in one frame and then never
/// says it took the ingress's settlement, its session left open.
struct SilentMember;

#[tonic::async_trait]
impl CommandRoutingService for SilentMember {
    type SessionStream = tokio_stream::wrappers::ReceiverStream<Result<wire::RoutedReply, Status>>;

    async fn session(
        &self,
        request: Request<tonic::Streaming<wire::RoutedRequest>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        let mut requests = request.into_inner();
        let (replies, stream) = tokio::sync::mpsc::channel(16);
        tokio::spawn(async move {
            while let Ok(Some(request)) = requests.message().await {
                if let Some(wire::routed_request::Request::Execute(_)) = request.request {
                    let frame = wire::RoutedStatementFrame {
                        events: vec![
                            wire::RoutedStatementEvent {
                                event: Some(Event::Columns(wire::Columns {
                                    names: vec!["k".into()],
                                })),
                            },
                            wire::RoutedStatementEvent {
                                event: Some(Event::End(stats_to_wire(RoutedStats::default()))),
                            },
                        ],
                    };
                    let reply = wire::RoutedReply {
                        call: request.call,
                        reply: Some(wire::routed_reply::Reply::Frame(frame)),
                    };
                    if replies.send(Ok(reply)).await.is_err() {
                        return;
                    }
                }
                // Anything else, the settlement among it, is never answered.
            }
            // Held open until the ingress goes away.
            replies.closed().await;
        });
        Ok(Response::new(tokio_stream::wrappers::ReceiverStream::new(
            stream,
        )))
    }
}

/// A router to a [`SilentMember`] on a local port.
async fn serve_silent() -> CommandRouter {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("address");
    let incoming = tonic::transport::server::TcpIncoming::from(listener);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(CommandRoutingServiceServer::new(SilentMember))
            .serve_with_incoming(incoming)
            .await
            .expect("serve");
    });
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("endpoint")
        .connect()
        .await
        .expect("connect");
    CommandRouter::new(MEMBER, channel)
}

/// A statement of a transaction with no time of its own, whose member never
/// acknowledges its settlement, the connection staying open: its cancel
/// ends the wait, and its caller gets the statement's outcome as unknown,
/// the settlement having gone out, never a hung wait or a rollback promised.
#[tokio::test(flavor = "multi_thread")]
async fn a_settlement_left_unanswered_ends_with_its_cancel() {
    let router = serve_silent().await;
    let mut rows = short_write_in(&router, crate::db::draw_transaction_id(), None).await;
    while !rows.next_rows(64).await.expect("rows").is_empty() {}
    let cancel = CancelFlag::new();
    let thrower = {
        let cancel = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            cancel.cancel();
        })
    };
    let settled = tokio::time::timeout(Duration::from_secs(5), rows.settle(Some(&cancel)))
        .await
        .expect("the settlement wait ends with the cancel");
    assert!(
        matches!(settled, Err(DatabaseError::PeerOutcomeUnknown { .. })),
        "its outcome is unknown: {settled:?}"
    );
    thrower.await.expect("thrown");
}

/// A statement of a transaction whose member never acknowledges its
/// settlement, the connection staying open, ends with its own time: its
/// caller gets the statement's outcome as unknown within its deadline,
/// never a hung wait or the answer as if it stood.
#[tokio::test(flavor = "multi_thread")]
async fn a_settlement_left_unanswered_ends_with_the_statements_time() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("address");
    let incoming = tonic::transport::server::TcpIncoming::from(listener);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(CommandRoutingServiceServer::new(SilentMember))
            .serve_with_incoming(incoming)
            .await
            .expect("serve");
    });
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .expect("endpoint")
        .connect()
        .await
        .expect("connect");
    let router = CommandRouter::new(MEMBER, channel);
    let rows = short_write_in(
        &router,
        crate::db::draw_transaction_id(),
        Some(Duration::from_millis(300)),
    )
    .await;
    let collected = tokio::time::timeout(Duration::from_secs(5), rows.collect())
        .await
        .expect("the settlement wait ends with the statement's time");
    assert!(
        matches!(
            collected,
            Err(DatabaseError::PeerOutcomeUnknown {
                failure: PeerFailure::Deadline,
                ..
            })
        ),
        "its outcome is unknown: {collected:?}"
    );
}
