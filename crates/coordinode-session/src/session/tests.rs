use std::collections::HashMap;

use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::operations::OperationsView;
use coordinode_core::txn::command::{ExpectedVersion, StatementTimeout, TimeoutOutcome};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_core::txn::transaction::CommitReceipt;
use coordinode_core::txn::write_concern::WriteConcern;
use tokio::sync::mpsc;

use super::*;
use crate::engine::{CursorEngine, EngineError, QueryCursor};
use crate::types::{ConnectionSettings, SessionEvent, SessionOp, SessionStats};

/// A cursor over a fixed in-memory result, paged by `next_batch`.
struct MockCursor {
    columns: Vec<String>,
    rows: Vec<Vec<Value>>,
    pos: usize,
    /// The commit its statement made; zero for a read.
    commit_ts: u64,
}

impl QueryCursor for MockCursor {
    fn columns(&self) -> Vec<String> {
        self.columns.clone()
    }
    fn next_batch(&mut self, max: usize) -> Result<Vec<Vec<Value>>, EngineError> {
        let end = (self.pos + max).min(self.rows.len());
        let batch = self.rows[self.pos..end].to_vec();
        self.pos = end;
        Ok(batch)
    }
    /// Its commit only once its rows ran out: the statistics of a routed
    /// cursor are not known before the end of its answer.
    fn stats(&self) -> SessionStats {
        if self.pos < self.rows.len() {
            return SessionStats::default();
        }
        SessionStats {
            commit_ts: self.commit_ts,
            ..SessionStats::default()
        }
    }
    /// A statement that commits is a write; its plan says so before it runs.
    fn reads(&self) -> bool {
        self.commit_ts == 0
    }
}

fn empty_cursor() -> Box<dyn QueryCursor> {
    Box::new(MockCursor {
        columns: Vec::new(),
        rows: Vec::new(),
        pos: 0,
        commit_ts: 0,
    })
}

/// The receipt the mock engine hands back on commit. Distinctive values so a
/// test can tell a pass-through from a default.
const MOCK_RECEIPT: CommitReceipt = CommitReceipt {
    commit_ts: Timestamp::from_raw(4242),
    applied_index: Some(7),
};

/// Transaction ID number `n` of a test.
fn txid(n: u64) -> TransactionId {
    let mut bytes = [0u8; 16];
    bytes[8..].copy_from_slice(&n.to_be_bytes());
    TransactionId::from_raw(bytes)
}

/// Client operation number `sequence` of a test.
fn op(sequence: u64) -> OperationDescriptor {
    use coordinode_core::group::DeploymentId;
    use coordinode_core::txn::operation::{IssuerId, OperationId};
    OperationDescriptor {
        op: OperationId {
            issuer: IssuerId([4; 16]),
            incarnation: 1,
            sequence,
        },
        deployment: DeploymentId([5; 16]),
    }
}

/// An engine returning a fixed result, or a fixed error.
struct MockEngine {
    columns: Vec<String>,
    rows: Vec<Vec<Value>>,
    /// When set, every `open_cursor` fails with this message.
    fail: Option<String>,
    /// The commit each statement reports making; zero for a read.
    commit_ts: u64,
}

impl CursorEngine for MockEngine {
    fn open_cursor(
        &self,
        _query: &str,
        _params: HashMap<String, Value>,
        transaction: Option<&InTransaction>,
        _settings: &ConnectionSettings,
        _source: Option<&StatementSource>,
        _operation: Option<&OperationDescriptor>,
        _cancel: &coordinode_core::budget::CancelFlag,
        _until: Option<std::time::Instant>,
    ) -> Result<Box<dyn QueryCursor>, EngineError> {
        if let Some(message) = &self.fail {
            return Err(EngineError(Failure {
                code: ErrorCode::Unavailable,
                message: message.clone(),
                details: b"opaque".to_vec(),
            }));
        }
        if let Some(transaction) = transaction {
            transaction.admission.admitted();
        }
        Ok(Box::new(MockCursor {
            columns: self.columns.clone(),
            rows: self.rows.clone(),
            pos: 0,
            commit_ts: self.commit_ts,
        }))
    }

    fn begin_transaction(
        &self,
        _transaction: TransactionId,
        _settings: &ConnectionSettings,
        _operation: Option<&OperationDescriptor>,
        _until: Option<std::time::Instant>,
        _cancel: &CancelFlag,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn commit_transaction(
        &self,
        _transaction: TransactionId,
        _operation: Option<&OperationDescriptor>,
        _expect: &[ExpectedVersion],
        _wait: crate::engine::CommitWait<'_>,
        admission: &AdmissionSignal,
    ) -> Result<CommitReceipt, EngineError> {
        admission.admitted();
        Ok(MOCK_RECEIPT)
    }

    fn rollback_transaction(
        &self,
        _transaction: TransactionId,
        admission: &AdmissionSignal,
    ) -> Result<(), EngineError> {
        admission.admitted();
        Ok(())
    }

    fn abandon_transaction(&self, _transaction: TransactionId) -> Result<(), EngineError> {
        Ok(())
    }
}

fn engine(columns: &[&str], rows: Vec<Vec<Value>>) -> Arc<dyn CursorEngine> {
    Arc::new(MockEngine {
        columns: columns.iter().map(|s| s.to_string()).collect(),
        rows,
        fail: None,
        commit_ts: 0,
    })
}

fn statement(query: &str, transaction: Option<TransactionId>) -> SessionOp {
    SessionOp::Execute {
        query: query.to_string(),
        params: HashMap::new(),
        transaction,
        settings: ConnectionSettings::default(),
        source: None,
        operation: None,
        for_update: false,
    }
}

fn exec() -> SessionOp {
    statement("RETURN 1", None)
}

fn begin(transaction: TransactionId) -> SessionOp {
    SessionOp::Begin {
        transaction,
        operation: None,
    }
}

fn commit(transaction: TransactionId) -> SessionOp {
    SessionOp::Commit {
        transaction,
        operation: None,
        expect: Vec::new(),
        overlap_wait: None,
    }
}

/// What reached a recording engine, in the order it arrived.
#[derive(Debug, Clone, PartialEq)]
enum Call {
    // Boxed fields: a test record, kept small beside the other calls.
    Statement {
        query: String,
        transaction: Option<TransactionId>,
        settings: Box<ConnectionSettings>,
        source: Option<StatementSource>,
        operation: Option<OperationDescriptor>,
        /// The begin the statement carried, when it opened its transaction.
        start: Option<Box<TransactionStart>>,
    },
    Begin(
        TransactionId,
        Box<ConnectionSettings>,
        Option<OperationDescriptor>,
    ),
    Commit(
        TransactionId,
        Option<OperationDescriptor>,
        Vec<ExpectedVersion>,
    ),
    Rollback(TransactionId),
    Abandon(TransactionId),
}

/// An engine that answers every statement with an empty result and records
/// every call it receives.
#[derive(Default)]
struct RecordingEngine {
    calls: parking_lot::Mutex<Vec<Call>>,
    /// The overlap wait each commit reached the engine with.
    overlap_waits: parking_lot::Mutex<Vec<Option<std::time::Duration>>>,
    /// The end of its command's time each commit reached the engine with.
    commit_untils: parking_lot::Mutex<Vec<Option<std::time::Instant>>>,
}

impl RecordingEngine {
    fn calls(&self) -> Vec<Call> {
        self.calls.lock().clone()
    }

    fn statement(&self, query: &str) -> Call {
        self.calls()
            .into_iter()
            .find(|call| matches!(call, Call::Statement { query: q, .. } if q == query))
            .unwrap_or_else(|| panic!("{query} never reached the engine"))
    }
}

impl CursorEngine for RecordingEngine {
    fn session_setting(&self, query: &str) -> Option<Result<ConnectionSettings, EngineError>> {
        match query {
            "SET exact" => Some(Ok(ConnectionSettings {
                vector_consistency: Some(
                    coordinode_core::graph::types::VectorConsistencyMode::Exact,
                ),
                ..ConnectionSettings::default()
            })),
            "SET refused" => Some(Err(EngineError::internal("no such value"))),
            _ => None,
        }
    }

    fn open_cursor(
        &self,
        query: &str,
        _params: HashMap<String, Value>,
        transaction: Option<&InTransaction>,
        settings: &ConnectionSettings,
        source: Option<&StatementSource>,
        operation: Option<&OperationDescriptor>,
        _cancel: &coordinode_core::budget::CancelFlag,
        _until: Option<std::time::Instant>,
    ) -> Result<Box<dyn QueryCursor>, EngineError> {
        self.calls.lock().push(Call::Statement {
            query: query.to_string(),
            transaction: transaction.map(|t| t.id),
            settings: Box::new(settings.clone()),
            source: source.cloned(),
            operation: operation.copied(),
            start: transaction.and_then(|t| t.start.clone()).map(Box::new),
        });
        if let Some(transaction) = transaction {
            transaction.admission.admitted();
        }
        Ok(empty_cursor())
    }

    fn begin_transaction(
        &self,
        transaction: TransactionId,
        settings: &ConnectionSettings,
        operation: Option<&OperationDescriptor>,
        _until: Option<std::time::Instant>,
        _cancel: &CancelFlag,
    ) -> Result<(), EngineError> {
        self.calls.lock().push(Call::Begin(
            transaction,
            Box::new(settings.clone()),
            operation.copied(),
        ));
        Ok(())
    }

    fn commit_transaction(
        &self,
        transaction: TransactionId,
        operation: Option<&OperationDescriptor>,
        expect: &[ExpectedVersion],
        wait: crate::engine::CommitWait<'_>,
        admission: &AdmissionSignal,
    ) -> Result<CommitReceipt, EngineError> {
        admission.admitted();
        self.overlap_waits.lock().push(wait.overlap);
        self.commit_untils.lock().push(wait.until);
        self.calls.lock().push(Call::Commit(
            transaction,
            operation.copied(),
            expect.to_vec(),
        ));
        Ok(MOCK_RECEIPT)
    }

    fn rollback_transaction(
        &self,
        transaction: TransactionId,
        admission: &AdmissionSignal,
    ) -> Result<(), EngineError> {
        admission.admitted();
        self.calls.lock().push(Call::Rollback(transaction));
        Ok(())
    }

    fn abandon_transaction(&self, transaction: TransactionId) -> Result<(), EngineError> {
        self.calls.lock().push(Call::Abandon(transaction));
        Ok(())
    }
}

/// Drive a fresh session with `ops` (request_id = index + 1) and collect every
/// event grouped by request_id. Exercises the real `Session::run` path.
async fn run_session(
    engine: Arc<dyn CursorEngine>,
    ops: Vec<SessionOp>,
) -> HashMap<u64, Vec<SessionEvent>> {
    run_session_on(engine, Arc::new(SessionRegistry::new()), ops).await
}

async fn run_session_on(
    engine: Arc<dyn CursorEngine>,
    registry: Arc<SessionRegistry>,
    ops: Vec<SessionOp>,
) -> HashMap<u64, Vec<SessionEvent>> {
    let manager = SessionManager::new(engine, registry);
    let session = manager.open("test".into());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let handle = tokio::spawn(session.run(op_rx, ev_tx));
    for (i, op) in ops.into_iter().enumerate() {
        op_tx.send((i as u64 + 1, op)).await.unwrap();
    }
    drop(op_tx);
    let mut by_id: HashMap<u64, Vec<SessionEvent>> = HashMap::new();
    while let Some((request_id, event)) = ev_rx.recv().await {
        by_id.entry(request_id).or_default().push(event);
    }
    handle.await.unwrap();
    by_id
}

/// Drive a single op and return its events.
async fn run_one(engine: Arc<dyn CursorEngine>, op: SessionOp) -> Vec<SessionEvent> {
    run_session(engine, vec![op])
        .await
        .remove(&1)
        .unwrap_or_default()
}

/// A statement that fails after some of its rows were sent ends with the
/// error, never with `CursorEnd`: the rows already sent are not a complete
/// answer, and a client reading the stream can tell.
#[tokio::test]
async fn a_statement_failing_after_its_first_rows_ends_with_the_error() {
    /// Gives one row, then fails as a statement past its limit does.
    struct FailsOnSecondPage {
        pages: u8,
    }
    impl QueryCursor for FailsOnSecondPage {
        fn columns(&self) -> Vec<String> {
            vec!["n".to_string()]
        }
        fn next_batch(&mut self, _max: usize) -> Result<Vec<Vec<Value>>, EngineError> {
            self.pages += 1;
            if self.pages == 1 {
                return Ok(vec![vec![Value::Int(1)]]);
            }
            Err(EngineError(Failure::new(
                ErrorCode::DeadlineExceeded,
                "the statement passed its deadline",
            )))
        }
        fn stats(&self) -> SessionStats {
            SessionStats::default()
        }
    }
    struct Engine;
    impl CursorEngine for Engine {
        fn open_cursor(
            &self,
            _query: &str,
            _params: HashMap<String, Value>,
            _transaction: Option<&InTransaction>,
            _settings: &ConnectionSettings,
            _source: Option<&StatementSource>,
            _operation: Option<&OperationDescriptor>,
            _cancel: &coordinode_core::budget::CancelFlag,
            _until: Option<std::time::Instant>,
        ) -> Result<Box<dyn QueryCursor>, EngineError> {
            Ok(Box::new(FailsOnSecondPage { pages: 0 }))
        }
        fn begin_transaction(
            &self,
            _transaction: TransactionId,
            _settings: &ConnectionSettings,
            _operation: Option<&OperationDescriptor>,
            _until: Option<std::time::Instant>,
            _cancel: &coordinode_core::budget::CancelFlag,
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn commit_transaction(
            &self,
            _transaction: TransactionId,
            _operation: Option<&OperationDescriptor>,
            _expect: &[ExpectedVersion],
            _wait: crate::engine::CommitWait<'_>,
            _admission: &AdmissionSignal,
        ) -> Result<CommitReceipt, EngineError> {
            Ok(MOCK_RECEIPT)
        }
        fn rollback_transaction(
            &self,
            _transaction: TransactionId,
            _admission: &AdmissionSignal,
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn abandon_transaction(&self, _transaction: TransactionId) -> Result<(), EngineError> {
            Ok(())
        }
    }

    let by_id = run_session(Arc::new(Engine), vec![exec()]).await;
    match by_id[&1].as_slice() {
        [
            SessionEvent::CursorOpen { .. },
            SessionEvent::Rows { rows },
            SessionEvent::Error(failure),
        ] => {
            assert_eq!(rows.len(), 1);
            assert_eq!(failure.code, ErrorCode::DeadlineExceeded);
        }
        other => panic!("expected rows then the error, got {other:?}"),
    }
}

/// Rows a cursor already holds and an end it already knows are answered
/// without `next_batch`: a one-row read pays no extra trips to the blocking
/// pool, and its answer is still `CursorOpen`, its rows, `CursorEnd`. A cursor
/// that cannot tell (`Ready::Pull`) is paged as before; the other tests
/// cover that path.
#[tokio::test]
async fn rows_held_in_memory_are_answered_without_pulling() {
    /// Holds two batches' worth of rows; `next_batch` must never run.
    struct Held {
        batches: Vec<Vec<Vec<Value>>>,
    }
    impl QueryCursor for Held {
        fn columns(&self) -> Vec<String> {
            vec!["n".to_string()]
        }
        fn next_batch(&mut self, _max: usize) -> Result<Vec<Vec<Value>>, EngineError> {
            panic!("a cursor holding its rows was pulled on the blocking pool");
        }
        fn ready(&mut self, _max: usize) -> crate::engine::Ready {
            if self.batches.is_empty() {
                crate::engine::Ready::End
            } else {
                crate::engine::Ready::Rows(self.batches.remove(0))
            }
        }
        fn stats(&self) -> SessionStats {
            SessionStats::default()
        }
    }
    struct Engine;
    impl CursorEngine for Engine {
        fn open_cursor(
            &self,
            _query: &str,
            _params: HashMap<String, Value>,
            _transaction: Option<&InTransaction>,
            _settings: &ConnectionSettings,
            _source: Option<&StatementSource>,
            _operation: Option<&OperationDescriptor>,
            _cancel: &coordinode_core::budget::CancelFlag,
            _until: Option<std::time::Instant>,
        ) -> Result<Box<dyn QueryCursor>, EngineError> {
            Ok(Box::new(Held {
                batches: vec![vec![vec![Value::Int(1)]], vec![vec![Value::Int(2)]]],
            }))
        }
        fn begin_transaction(
            &self,
            _transaction: TransactionId,
            _settings: &ConnectionSettings,
            _operation: Option<&OperationDescriptor>,
            _until: Option<std::time::Instant>,
            _cancel: &coordinode_core::budget::CancelFlag,
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn commit_transaction(
            &self,
            _transaction: TransactionId,
            _operation: Option<&OperationDescriptor>,
            _expect: &[ExpectedVersion],
            _wait: crate::engine::CommitWait<'_>,
            _admission: &AdmissionSignal,
        ) -> Result<CommitReceipt, EngineError> {
            Ok(MOCK_RECEIPT)
        }
        fn rollback_transaction(
            &self,
            _transaction: TransactionId,
            _admission: &AdmissionSignal,
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn abandon_transaction(&self, _transaction: TransactionId) -> Result<(), EngineError> {
            Ok(())
        }
    }

    let by_id = run_session(Arc::new(Engine), vec![exec()]).await;
    match by_id[&1].as_slice() {
        [
            SessionEvent::CursorOpen { .. },
            SessionEvent::Rows { rows: first },
            SessionEvent::Rows { rows: second },
            SessionEvent::CursorEnd { .. },
        ] => {
            assert_eq!(first, &vec![vec![Value::Int(1)]]);
            assert_eq!(second, &vec![vec![Value::Int(2)]]);
        }
        other => panic!("expected both batches then the end, got {other:?}"),
    }
}

/// A session SET changes that session's settings: it answers with an empty
/// result without reaching the engine, and the statements after it run under
/// the new setting. A second session is untouched, which is the point: before,
/// a SET sent to a server changed the database every client reads.
#[tokio::test]
async fn a_session_set_changes_only_its_session() {
    use coordinode_core::graph::types::VectorConsistencyMode;

    let recording = Arc::new(RecordingEngine::default());
    let engine = || Arc::clone(&recording) as Arc<dyn CursorEngine>;

    let by_id = run_session(
        engine(),
        vec![statement("SET exact", None), statement("after", None)],
    )
    .await;
    assert!(
        matches!(
            by_id[&1].as_slice(),
            [
                SessionEvent::CursorOpen { .. },
                SessionEvent::CursorEnd { .. }
            ]
        ),
        "{:?}",
        by_id[&1]
    );
    run_session(engine(), vec![statement("other session", None)]).await;

    assert!(
        recording
            .calls()
            .iter()
            .all(|call| !matches!(call, Call::Statement { query, .. } if query == "SET exact")),
        "the SET is the session's"
    );
    let Call::Statement { settings, .. } = recording.statement("after") else {
        unreachable!()
    };
    assert_eq!(
        settings.vector_consistency,
        Some(VectorConsistencyMode::Exact)
    );
    let Call::Statement { settings, .. } = recording.statement("other session") else {
        unreachable!()
    };
    assert_eq!(settings.vector_consistency, None);
}

/// A SET the engine refuses answers with that error, never with an empty
/// result, and leaves the session's settings as they were: the statement
/// after it runs under the earlier SET.
#[tokio::test]
async fn a_refused_set_is_an_error_and_changes_nothing() {
    let recording = Arc::new(RecordingEngine::default());
    let by_id = run_session(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        vec![
            statement("SET exact", None),
            statement("SET refused", None),
            statement("after", None),
        ],
    )
    .await;
    assert!(
        matches!(by_id[&2].as_slice(), [SessionEvent::Error(failure)] if failure.message.contains("no such value")),
        "{:?}",
        by_id[&2]
    );
    let Call::Statement { settings, .. } = recording.statement("after") else {
        unreachable!()
    };
    assert_eq!(
        settings.vector_consistency,
        Some(coordinode_core::graph::types::VectorConsistencyMode::Exact)
    );
}

/// A statement reaches the engine with its session's settings, its own in
/// place of any it names, and the session's as they stood when it arrived; a
/// transaction's statement also carries its transaction.
#[tokio::test]
async fn a_statement_runs_under_its_session_settings_and_its_own() {
    let recording = Arc::new(RecordingEngine::default());
    let here = StatementSource {
        file: "app.rs".to_string(),
        line: 7,
        function: "pay".to_string(),
        ..StatementSource::default()
    };
    let session = ConnectionSettings {
        read_concern: Some(2),
        read_preference: Some(4),
        write_concern: Some(WriteConcern::w1()),
        ..ConnectionSettings::default()
    };
    run_session(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        vec![
            SessionOp::Configure(session.clone()),
            statement("plain", None),
            SessionOp::Execute {
                query: "own".to_string(),
                params: HashMap::new(),
                transaction: None,
                settings: ConnectionSettings {
                    read_concern: Some(3),
                    ..ConnectionSettings::default()
                },
                source: None,
                operation: None,
                for_update: false,
            },
            SessionOp::Execute {
                query: "in-txn".to_string(),
                params: HashMap::new(),
                transaction: Some(txid(9)),
                settings: ConnectionSettings::default(),
                source: Some(Box::new(here.clone())),
                operation: None,
                for_update: false,
            },
        ],
    )
    .await;

    let Call::Statement {
        settings, source, ..
    } = recording.statement("plain")
    else {
        unreachable!()
    };
    assert_eq!(*settings, session);
    assert_eq!(source, None);
    let Call::Statement { settings, .. } = recording.statement("own") else {
        unreachable!()
    };
    assert_eq!(
        *settings,
        ConnectionSettings {
            read_concern: Some(3),
            ..session.clone()
        }
    );
    let Call::Statement {
        source,
        transaction,
        ..
    } = recording.statement("in-txn")
    else {
        unreachable!()
    };
    assert_eq!(transaction, Some(txid(9)));
    assert_eq!(source, Some(here), "the source rides along");
}

/// A statement inside a transaction that names a concern or a read
/// preference of its own is refused before the engine sees it: the
/// transaction runs under the settings its begin took from the session, and
/// a statement's own would silently not apply.
#[tokio::test]
async fn a_transaction_statement_naming_its_own_concern_is_refused() {
    let recording = Arc::new(RecordingEngine::default());
    let named = |query: &str, settings: ConnectionSettings| SessionOp::Execute {
        query: query.to_string(),
        params: HashMap::new(),
        transaction: Some(txid(1)),
        settings,
        source: None,
        operation: None,
        for_update: false,
    };
    let by_id = run_session(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        vec![
            named(
                "write concern",
                ConnectionSettings {
                    write_concern: Some(WriteConcern::majority()),
                    ..ConnectionSettings::default()
                },
            ),
            named(
                "read concern",
                ConnectionSettings {
                    read_concern: Some(2),
                    ..ConnectionSettings::default()
                },
            ),
            named(
                "preference",
                ConnectionSettings {
                    read_preference: Some(3),
                    ..ConnectionSettings::default()
                },
            ),
            named("plain", ConnectionSettings::default()),
        ],
    )
    .await;
    for rid in [1u64, 2, 3] {
        assert!(
            matches!(
                by_id[&rid].as_slice(),
                [SessionEvent::Error(Failure {
                    code: ErrorCode::InvalidArgument,
                    ..
                })]
            ),
            "request {rid}: {:?}",
            by_id[&rid]
        );
    }
    let reached: Vec<String> = recording
        .calls()
        .into_iter()
        .filter_map(|call| match call {
            Call::Statement { query, .. } => Some(query),
            _ => None,
        })
        .collect();
    assert_eq!(reached, ["plain"], "only the plain statement ran");
}

/// The client operation of an autonomous statement and of a commit reaches
/// the engine as sent; one named on a statement inside a transaction is
/// refused before the engine sees the statement, since the transaction's
/// operation is named on its begin or its commit. A commit's expectations
/// reach the engine with it.
#[tokio::test]
async fn operations_reach_the_engine_and_a_transaction_statement_names_none() {
    let with_op = |query: &str, transaction, operation| SessionOp::Execute {
        query: query.to_string(),
        params: HashMap::new(),
        transaction,
        settings: ConnectionSettings::default(),
        source: None,
        operation,
        for_update: false,
    };
    let expect = vec![ExpectedVersion {
        node: NodeId::from_raw(11),
        version: Some(3),
    }];
    let recording = Arc::new(RecordingEngine::default());
    let by_id = run_session(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        vec![
            with_op("bound", None, Some(op(1))),
            with_op("unbound", None, None),
            with_op("inside", Some(txid(1)), Some(op(2))),
            SessionOp::Commit {
                transaction: txid(1),
                operation: Some(op(3)),
                expect: expect.clone(),
                overlap_wait: Some(std::time::Duration::from_millis(250)),
            },
        ],
    )
    .await;

    match by_id[&3].as_slice() {
        [SessionEvent::Error(failure)] => {
            assert_eq!(failure.code, ErrorCode::InvalidArgument);
        }
        other => panic!("a transaction statement naming an operation is refused, got {other:?}"),
    }
    let Call::Statement { operation, .. } = recording.statement("bound") else {
        unreachable!()
    };
    assert_eq!(operation, Some(op(1)));
    let Call::Statement { operation, .. } = recording.statement("unbound") else {
        unreachable!()
    };
    assert_eq!(operation, None);
    let calls = recording.calls();
    assert!(
        !calls
            .iter()
            .any(|call| matches!(call, Call::Statement { query, .. } if query == "inside")),
        "the engine never saw it"
    );
    assert!(calls.contains(&Call::Commit(txid(1), Some(op(3)), expect)));
    assert_eq!(
        *recording.overlap_waits.lock(),
        [Some(std::time::Duration::from_millis(250))],
        "the commit's wait on its keys reaches the engine, well within its time"
    );
}

/// An engine whose statement works until it is cancelled, checking the
/// switch as a statement's budget does, then answers with a cancellation.
/// It tells when a statement entered it and when one saw its cancel.
/// With `hold` set, a statement that saw its cancel stays in the engine until
/// `release` is set.
#[derive(Default)]
struct UntilCancelled {
    entered: std::sync::atomic::AtomicBool,
    saw_cancel: std::sync::atomic::AtomicBool,
    hold: std::sync::atomic::AtomicBool,
    release: std::sync::atomic::AtomicBool,
}

impl CursorEngine for UntilCancelled {
    fn open_cursor(
        &self,
        _query: &str,
        _params: HashMap<String, Value>,
        _transaction: Option<&InTransaction>,
        _settings: &ConnectionSettings,
        _source: Option<&StatementSource>,
        _operation: Option<&OperationDescriptor>,
        cancel: &coordinode_core::budget::CancelFlag,
        _until: Option<std::time::Instant>,
    ) -> Result<Box<dyn QueryCursor>, EngineError> {
        use std::sync::atomic::Ordering;
        self.entered.store(true, Ordering::SeqCst);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !cancel.is_cancelled() {
            assert!(
                std::time::Instant::now() < deadline,
                "the Cancel never reached the statement"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        self.saw_cancel.store(true, Ordering::SeqCst);
        while self.hold.load(Ordering::SeqCst) && !self.release.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the held statement was never released"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Err(EngineError(Failure::new(
            ErrorCode::Cancelled,
            "the query was cancelled",
        )))
    }

    fn begin_transaction(
        &self,
        _transaction: TransactionId,
        _settings: &ConnectionSettings,
        _operation: Option<&OperationDescriptor>,
        _until: Option<std::time::Instant>,
        _cancel: &CancelFlag,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn commit_transaction(
        &self,
        _transaction: TransactionId,
        _operation: Option<&OperationDescriptor>,
        _expect: &[ExpectedVersion],
        wait: crate::engine::CommitWait<'_>,
        _admission: &AdmissionSignal,
    ) -> Result<CommitReceipt, EngineError> {
        // A commit waiting its turn on its keys, as the engine's would.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !wait.cancel.is_cancelled() {
            assert!(
                std::time::Instant::now() < deadline,
                "the Cancel never reached the commit"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        Err(EngineError(Failure::new(
            ErrorCode::Cancelled,
            "the commit was cancelled",
        )))
    }

    fn rollback_transaction(
        &self,
        _transaction: TransactionId,
        _admission: &AdmissionSignal,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn abandon_transaction(&self, _transaction: TransactionId) -> Result<(), EngineError> {
        Ok(())
    }
}

/// A Cancel naming a commit still waiting its turn reaches the engine, which
/// stops it before submission; the client gets the cancellation. Before, a
/// commit ran under a cancel nothing could throw.
#[tokio::test]
async fn a_cancel_stops_a_commit_waiting_its_turn() {
    let by_id = run_session(
        Arc::new(UntilCancelled::default()),
        vec![
            SessionOp::Commit {
                transaction: txid(1),
                operation: None,
                expect: Vec::new(),
                overlap_wait: Some(std::time::Duration::from_secs(20)),
            },
            SessionOp::Cancel {
                target_request_id: 1,
            },
        ],
    )
    .await;
    assert!(
        matches!(
            by_id[&1].as_slice(),
            [SessionEvent::Error(Failure {
                code: ErrorCode::Cancelled,
                ..
            })]
        ),
        "{:?}",
        by_id[&1]
    );
}

/// A Cancel naming a running statement reaches the engine, which stops the
/// statement; the client gets the cancellation, not a result. A Cancel
/// naming no statement in flight does nothing.
#[tokio::test]
async fn a_cancel_stops_the_statement_it_names() {
    let by_id = run_session(
        Arc::new(UntilCancelled::default()),
        vec![
            exec(),
            SessionOp::Cancel {
                target_request_id: 99,
            },
            SessionOp::Cancel {
                target_request_id: 1,
            },
        ],
    )
    .await;
    assert!(
        matches!(
            by_id[&1].as_slice(),
            [SessionEvent::Error(Failure {
                code: ErrorCode::Cancelled,
                ..
            })]
        ),
        "{:?}",
        by_id[&1]
    );
    assert!(!by_id.contains_key(&2) && !by_id.contains_key(&3));
}

/// A statement blocked in the engine is cancelled when its answers' stream
/// goes away, with the client's input still open: it has nowhere to answer.
/// Without the cancel the engine would hold its statement for ten seconds.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_statement_blocked_in_the_engine_is_cancelled_when_its_stream_closes() {
    use std::sync::atomic::Ordering;

    let engine = Arc::new(UntilCancelled::default());
    engine.hold.store(true, Ordering::SeqCst);
    let slots = CommandSlots::new(
        SlotCount::new(1).expect("one slot"),
        SlotCount::new(1).expect("one slot"),
        0,
    );
    let manager = SessionManager::new(
        Arc::clone(&engine) as Arc<dyn CursorEngine>,
        Arc::new(SessionRegistry::new()),
    )
    .with_command_slots(slots.clone());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    op_tx.send((1, exec())).await.unwrap();
    // Closed only once the statement is inside the engine.
    eventually("the statement entered the engine", || {
        engine.entered.load(Ordering::SeqCst)
    })
    .await;

    drop(ev_rx);
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while !engine.saw_cancel.load(Ordering::SeqCst) {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the closed stream cancelled the statement in the engine");
    // Cancelled but still inside the engine: its slot is still held.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert_eq!(
        slots.available(),
        0,
        "the slot came back while the statement was still in the engine"
    );
    engine.release.store(true, Ordering::SeqCst);
    eventually("the statement's slot came back once it left", || {
        slots.available() == 1
    })
    .await;

    drop(op_tx);
    tokio::time::timeout(std::time::Duration::from_secs(5), run)
        .await
        .expect("the session ends")
        .unwrap();
}

#[tokio::test]
async fn execute_pages_cursor_open_then_rows_then_end() {
    let engine = engine(&["n"], vec![vec![Value::Int(1)], vec![Value::Int(2)]]);
    let events = run_one(engine, exec()).await;
    match events.as_slice() {
        [
            SessionEvent::CursorOpen { columns },
            SessionEvent::Rows { rows },
            SessionEvent::CursorEnd { .. },
        ] => {
            assert_eq!(columns, &vec!["n".to_string()]);
            assert_eq!(rows, &vec![vec![Value::Int(1)], vec![Value::Int(2)]]);
        }
        other => panic!("expected open/rows/end, got {other:?}"),
    }
}

#[tokio::test]
async fn execute_with_an_empty_result_opens_then_ends_with_no_rows() {
    let engine = engine(&["n"], vec![]);
    let events = run_one(engine, exec()).await;
    assert!(matches!(
        events.as_slice(),
        [
            SessionEvent::CursorOpen { .. },
            SessionEvent::CursorEnd { .. }
        ]
    ));
}

/// An engine failure reaches the client as the engine reported it: class,
/// message and the binding's opaque details, so a retryable failure is not
/// flattened into an internal one.
#[tokio::test]
async fn execute_surfaces_an_engine_error() {
    let engine: Arc<dyn CursorEngine> = Arc::new(MockEngine {
        columns: vec![],
        rows: vec![],
        fail: Some("boom".to_string()),
        commit_ts: 0,
    });
    let events = run_one(engine, exec()).await;
    match events.as_slice() {
        [SessionEvent::Error(failure)] => {
            assert_eq!(failure.code, ErrorCode::Unavailable);
            assert_eq!(failure.message, "boom");
            assert_eq!(failure.details, b"opaque");
        }
        other => panic!("expected a single Error, got {other:?}"),
    }
}

/// Begin takes the client's transaction ID, its operation and the session's
/// settings as they stand when it arrives: those become the transaction's,
/// and a Configure after it does not reach back. Nothing is sent for it and
/// nothing answers it: the transaction's first statement carries it, so
/// opening the transaction costs no call of its own.
#[tokio::test]
async fn begin_takes_the_session_settings_in_effect_and_its_operation() {
    let recording = Arc::new(RecordingEngine::default());
    let configured = ConnectionSettings {
        read_concern: Some(2),
        write_concern: Some(WriteConcern::w1()),
        timeout_outcome: Some(TimeoutOutcome::Commit),
        ..ConnectionSettings::default()
    };
    let by_id = run_session(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        vec![
            begin(txid(1)),
            SessionOp::Configure(configured.clone()),
            SessionOp::Begin {
                transaction: txid(3),
                operation: Some(op(8)),
            },
            SessionOp::Configure(ConnectionSettings {
                timeout_outcome: Some(TimeoutOutcome::Rollback),
                ..ConnectionSettings::default()
            }),
            statement("one", Some(txid(1))),
            statement("three", Some(txid(3))),
        ],
    )
    .await;
    assert!(
        !by_id.contains_key(&1) && !by_id.contains_key(&3),
        "a begin is not answered: {by_id:?}"
    );
    assert!(
        !recording
            .calls()
            .iter()
            .any(|call| matches!(call, Call::Begin(..))),
        "a begin travelled on its own: {:?}",
        recording.calls()
    );
    let start = |query| match recording.statement(query) {
        Call::Statement { start, .. } => start,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        start("one"),
        Some(Box::new(TransactionStart {
            settings: ConnectionSettings::default(),
            operation: None,
        }))
    );
    assert_eq!(
        start("three"),
        Some(Box::new(TransactionStart {
            settings: configured,
            operation: Some(op(8)),
        }))
    );
}

/// The begin travels with the transaction's first statement and only with
/// it: the statements after run in the transaction it opened.
#[tokio::test]
async fn the_first_statement_carries_the_begin() {
    let recording = Arc::new(RecordingEngine::default());
    run_session(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        vec![
            begin(txid(7)),
            statement("first", Some(txid(7))),
            statement("second", Some(txid(7))),
        ],
    )
    .await;
    let start = |query| match recording.statement(query) {
        Call::Statement { start, .. } => start,
        other => panic!("{other:?}"),
    };
    assert!(start("first").is_some(), "{:?}", recording.calls());
    assert_eq!(start("second"), None, "{:?}", recording.calls());
}

/// A transaction whose first command is its commit opens on its own first,
/// then commits; a rollback before any command discards a begin nothing
/// opened, and nothing reaches the engine for it.
#[tokio::test]
async fn a_begin_no_statement_carried_still_opens_or_is_dropped() {
    let recording = Arc::new(RecordingEngine::default());
    run_session(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        vec![
            begin(txid(4)),
            commit(txid(4)),
            begin(txid(5)),
            SessionOp::Rollback {
                transaction: txid(5),
            },
        ],
    )
    .await;
    let calls = recording.calls();
    let begun = calls
        .iter()
        .position(|call| matches!(call, Call::Begin(id, ..) if *id == txid(4)))
        .expect("the empty transaction opened");
    let committed = calls
        .iter()
        .position(|call| matches!(call, Call::Commit(id, ..) if *id == txid(4)))
        .expect("the empty transaction committed");
    assert!(begun < committed, "{calls:?}");
    assert!(
        !calls.iter().any(|call| matches!(
            call,
            Call::Begin(id, ..) | Call::Rollback(id) if *id == txid(5)
        )),
        "{calls:?}"
    );
}

/// A start the engine refuses is answered on the request that sent it: on
/// the begin when it opened on its own, and a second begin under an ID whose
/// first was not sent yet is refused as a start naming an open ID.
#[tokio::test]
async fn a_refused_begin_is_answered() {
    struct Refuses;
    impl CursorEngine for Refuses {
        fn open_cursor(
            &self,
            _query: &str,
            _params: HashMap<String, Value>,
            _transaction: Option<&InTransaction>,
            _settings: &ConnectionSettings,
            _source: Option<&StatementSource>,
            _operation: Option<&OperationDescriptor>,
            _cancel: &coordinode_core::budget::CancelFlag,
            _until: Option<std::time::Instant>,
        ) -> Result<Box<dyn QueryCursor>, EngineError> {
            Ok(empty_cursor())
        }
        fn begin_transaction(
            &self,
            _transaction: TransactionId,
            _settings: &ConnectionSettings,
            _operation: Option<&OperationDescriptor>,
            _until: Option<std::time::Instant>,
            _cancel: &coordinode_core::budget::CancelFlag,
        ) -> Result<(), EngineError> {
            Err(EngineError(Failure::new(
                ErrorCode::AlreadyExists,
                "transaction ID in use",
            )))
        }
        fn commit_transaction(
            &self,
            _transaction: TransactionId,
            _operation: Option<&OperationDescriptor>,
            _expect: &[ExpectedVersion],
            _wait: crate::engine::CommitWait<'_>,
            _admission: &AdmissionSignal,
        ) -> Result<CommitReceipt, EngineError> {
            Ok(MOCK_RECEIPT)
        }
        fn rollback_transaction(
            &self,
            _transaction: TransactionId,
            _admission: &AdmissionSignal,
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn abandon_transaction(&self, _transaction: TransactionId) -> Result<(), EngineError> {
            Ok(())
        }
    }

    // Opened on its own by the commit that follows it.
    let by_id = run_session(Arc::new(Refuses), vec![begin(txid(1)), commit(txid(1))]).await;
    assert!(
        matches!(
            by_id.get(&1).map(Vec::as_slice),
            Some([SessionEvent::Error(Failure {
                code: ErrorCode::AlreadyExists,
                ..
            })])
        ),
        "{by_id:?}"
    );
    // Two begins under one ID: both reach the engine, each answered on its
    // own request.
    let by_id = run_session(Arc::new(Refuses), vec![begin(txid(2)), begin(txid(2))]).await;
    for request in [1, 2] {
        assert!(
            matches!(
                by_id.get(&request).map(Vec::as_slice),
                Some([SessionEvent::Error(_)])
            ),
            "request {request}: {by_id:?}"
        );
    }
}

#[tokio::test]
async fn commit_acknowledges_and_rollback_cancel_are_silent() {
    let by_id = run_session(
        engine(&[], vec![]),
        vec![
            commit(txid(1)),
            SessionOp::Rollback {
                transaction: txid(2),
            },
            SessionOp::Cancel {
                target_request_id: 1,
            },
        ],
    )
    .await;
    // The engine's receipt reaches the binding untouched: commit timestamp and
    // causal token are the engine's, not something the core re-derives.
    assert!(matches!(
        by_id[&1].as_slice(),
        [SessionEvent::Committed { receipt }] if *receipt == MOCK_RECEIPT
    ));
    assert!(!by_id.contains_key(&2));
    assert!(!by_id.contains_key(&3));
}

/// Every commit is answered, a repeat sent before the first one's answer
/// included: a client retrying a commit whose reply it lost must not wait
/// forever.
#[tokio::test]
async fn a_repeated_commit_is_answered() {
    let by_id = run_session(
        engine(&[], vec![]),
        vec![commit(txid(1)), commit(txid(1)), commit(txid(1))],
    )
    .await;
    for rid in [1u64, 2, 3] {
        assert!(
            matches!(
                by_id.get(&rid).map(Vec::as_slice),
                Some([SessionEvent::Committed { .. }])
            ),
            "req {rid}: {:?}",
            by_id.get(&rid)
        );
    }
}

/// The transaction whose commit [`Gated`] holds after admitting it.
const HELD_COMMIT: TransactionId = TransactionId::from_raw([0x9c; 16]);

/// An engine that holds a statement before it admits it, until the test
/// lets it go, and records the order statements and commits got their
/// place in, and the transactions it was told to abandon.
struct Gated {
    gate: Arc<tokio::sync::Semaphore>,
    order: parking_lot::Mutex<Vec<String>>,
    abandoned: mpsc::UnboundedSender<TransactionId>,
}

/// An empty cursor whose transaction's owner learns, as a real one does,
/// that it was let go unsettled: its transaction is then aborted.
struct OwnedCursor {
    transaction: Option<TransactionId>,
    settled: bool,
    told: mpsc::UnboundedSender<TransactionId>,
}

impl QueryCursor for OwnedCursor {
    fn columns(&self) -> Vec<String> {
        Vec::new()
    }
    fn next_batch(&mut self, _max: usize) -> Result<Vec<Vec<Value>>, EngineError> {
        Ok(Vec::new())
    }
    fn stats(&self) -> SessionStats {
        SessionStats::default()
    }
    fn settle(&mut self) -> crate::engine::Settling<'_> {
        self.settled = true;
        crate::engine::Settling::Done(Ok(()))
    }
}

impl Drop for OwnedCursor {
    fn drop(&mut self) {
        if let Some(transaction) = self.transaction.filter(|_| !self.settled) {
            // The test may have stopped listening.
            if self.told.send(transaction).is_err() {
                tracing::trace!("nobody listens for an abandoned transaction");
            }
        }
    }
}

impl Gated {
    fn new() -> (Arc<Self>, mpsc::UnboundedReceiver<TransactionId>) {
        let (abandoned, told) = mpsc::unbounded_channel();
        (
            Arc::new(Self {
                gate: Arc::new(tokio::sync::Semaphore::new(0)),
                order: parking_lot::Mutex::new(Vec::new()),
                abandoned,
            }),
            told,
        )
    }
}

impl CursorEngine for Gated {
    fn open_cursor(
        &self,
        query: &str,
        _params: HashMap<String, Value>,
        transaction: Option<&InTransaction>,
        _settings: &ConnectionSettings,
        _source: Option<&StatementSource>,
        _operation: Option<&OperationDescriptor>,
        _cancel: &coordinode_core::budget::CancelFlag,
        _until: Option<std::time::Instant>,
    ) -> Result<Box<dyn QueryCursor>, EngineError> {
        if query.starts_with("held") {
            // Blocking wait on the blocking pool, as the owner's queue does.
            let permit = tokio::runtime::Handle::current()
                .block_on(Arc::clone(&self.gate).acquire_owned())
                .expect("gate");
            drop(permit);
        }
        self.order.lock().push(query.to_string());
        if let Some(transaction) = transaction {
            transaction.admission.admitted();
        }
        Ok(Box::new(OwnedCursor {
            transaction: transaction.map(|t| t.id),
            settled: false,
            told: self.abandoned.clone(),
        }))
    }

    fn begin_transaction(
        &self,
        _transaction: TransactionId,
        _settings: &ConnectionSettings,
        _operation: Option<&OperationDescriptor>,
        _until: Option<std::time::Instant>,
        _cancel: &CancelFlag,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn commit_transaction(
        &self,
        transaction: TransactionId,
        _operation: Option<&OperationDescriptor>,
        _expect: &[ExpectedVersion],
        _wait: crate::engine::CommitWait<'_>,
        admission: &AdmissionSignal,
    ) -> Result<CommitReceipt, EngineError> {
        self.order.lock().push("commit".to_string());
        admission.admitted();
        if transaction == HELD_COMMIT {
            let permit = tokio::runtime::Handle::current()
                .block_on(Arc::clone(&self.gate).acquire_owned())
                .expect("gate");
            drop(permit);
            self.order.lock().push("committed".to_string());
        }
        Ok(MOCK_RECEIPT)
    }

    fn rollback_transaction(
        &self,
        _transaction: TransactionId,
        _admission: &AdmissionSignal,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn abandon_transaction(&self, transaction: TransactionId) -> Result<(), EngineError> {
        self.abandoned
            .send(transaction)
            .map_err(|_| EngineError::internal("the test stopped listening"))
    }
}

/// A session runs no more commands at once than its slots: while its one
/// slot is held by a running statement, the next, with no room to wait, is
/// refused before it runs as retryable, and the slot is back before the
/// statement's answer reaches the client, so the one it sends after is not
/// refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_command_past_the_sessions_slots_is_refused_before_it_runs() {
    let (gated, _abandoned) = Gated::new();
    let slots = CommandSlots::new(
        SlotCount::new(8).expect("member slots"),
        SlotCount::new(1).expect("session slots"),
        0,
    );
    let manager = SessionManager::new(
        Arc::clone(&gated) as Arc<dyn CursorEngine>,
        Arc::new(SessionRegistry::new()),
    )
    .with_command_slots(slots.clone());
    let session = manager.open("test".into());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(session.run(op_rx, ev_tx));

    op_tx.send((1, statement("held", None))).await.unwrap();
    op_tx.send((2, statement("refused", None))).await.unwrap();
    let (rid, refused) = ev_rx.recv().await.expect("the refusal comes first");
    assert_eq!(rid, 2);
    assert!(
        matches!(&refused, SessionEvent::Error(f) if f.code == ErrorCode::ResourceExhausted),
        "{refused:?}"
    );
    assert_eq!(slots.available(), 7, "the running statement holds one slot");

    gated.gate.add_permits(1);
    while !matches!(
        ev_rx.recv().await,
        Some((1, SessionEvent::CursorEnd { .. }))
    ) {}
    // A client sends its next command on the answer: the slot is back by then.
    assert_eq!(slots.available(), 8, "the answered statement holds no slot");
    op_tx.send((3, statement("after", None))).await.unwrap();
    drop(op_tx);
    while ev_rx.recv().await.is_some() {}
    run.await.unwrap();

    assert_eq!(
        gated.order.lock().as_slice(),
        ["held", "after"],
        "the refused statement never ran; the next took the freed slot"
    );
    assert_eq!(slots.available(), 8, "every slot came back");
}

/// Opens a test engine's gate when dropped, a failed assertion included, so
/// the statement held at it lets the test's runtime end.
struct OpensGate(Arc<Gated>);

impl Drop for OpensGate {
    fn drop(&mut self) {
        self.0.gate.add_permits(16);
    }
}

/// A transaction's three statements, the first held before it takes its place
/// and the other two waiting for their turn: returns the session's stream,
/// the slots and the engine. The slots have room for all three; only the
/// first holds one, as a statement waiting for its turn holds none.
async fn three_in_one_transaction() -> (
    mpsc::Sender<InOp>,
    mpsc::Receiver<OutEvent>,
    CommandSlots,
    Arc<Gated>,
    tokio::task::JoinHandle<()>,
    Arc<SessionRegistry>,
) {
    let (gated, _abandoned) = Gated::new();
    let four = SlotCount::new(4).expect("slots");
    let slots = CommandSlots::new(four, four, 0);
    let registry = Arc::new(SessionRegistry::new());
    let manager = SessionManager::new(
        Arc::clone(&gated) as Arc<dyn CursorEngine>,
        Arc::clone(&registry),
    )
    .with_command_slots(slots.clone());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    op_tx
        .send((1, statement("held first", Some(txid(7)))))
        .await
        .unwrap();
    op_tx
        .send((2, statement("middle", Some(txid(7)))))
        .await
        .unwrap();
    op_tx
        .send((3, statement("third", Some(txid(7)))))
        .await
        .unwrap();
    eventually("the three statements are in flight", || {
        in_flight_of(&registry) == 3
    })
    .await;
    assert_eq!(
        slots.available(),
        3,
        "only the first holds a slot: the two waiting for their turn hold none"
    );
    (op_tx, ev_rx, slots, gated, run, registry)
}

/// A statement waiting for its turn in its transaction ends with its cancel:
/// it is answered cancelled while the statement before it still waits, never
/// runs, and passes its place on, so the one after it runs only once the
/// first has.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_statement_waiting_for_its_turn_ends_with_its_cancel() {
    let (op_tx, mut ev_rx, slots, gated, run, registry) = three_in_one_transaction().await;
    let _opens = OpensGate(Arc::clone(&gated));

    op_tx
        .send((
            4,
            SessionOp::Cancel {
                target_request_id: 2,
            },
        ))
        .await
        .unwrap();
    let cancelled = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if let (2, event) = ev_rx.recv().await.expect("an event") {
                return event;
            }
        }
    })
    .await
    .expect("the waiting statement is answered while the first still waits");
    assert!(
        matches!(&cancelled, SessionEvent::Error(f) if f.code == ErrorCode::Cancelled),
        "{cancelled:?}"
    );
    eventually("the cancelled statement is no longer in flight", || {
        in_flight_of(&registry) == 2
    })
    .await;
    assert_eq!(slots.available(), 3, "only the held first holds a slot");
    assert!(gated.order.lock().is_empty(), "nothing ran yet");

    gated.gate.add_permits(1);
    drop(op_tx);
    while ev_rx.recv().await.is_some() {}
    run.await.unwrap();
    assert_eq!(
        gated.order.lock().as_slice(),
        ["held first", "third"],
        "the cancelled statement never ran, and the third waited for the first"
    );
    assert_eq!(slots.available(), 4);
}

/// A commit waiting for its turn behind a held statement of its transaction,
/// before it is submitted, ends with a Cancel naming it, and with its own
/// time running out under a statement timeout: answered while the statement
/// before it still waits, never submitted, its place passed on, so the
/// statement after it still runs after the first, and every slot comes back.
/// Before, the commit waited for its turn whatever came.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_commit_waiting_for_its_turn_ends_with_its_cancel_or_its_time() {
    for timed in [false, true] {
        let (gated, _abandoned) = Gated::new();
        let _opens = OpensGate(Arc::clone(&gated));
        let four = SlotCount::new(4).expect("slots");
        let slots = CommandSlots::new(four, four, 0);
        let registry = Arc::new(SessionRegistry::new());
        let manager = SessionManager::new(
            Arc::clone(&gated) as Arc<dyn CursorEngine>,
            Arc::clone(&registry),
        )
        .with_command_slots(slots.clone());
        let (op_tx, op_rx) = mpsc::channel(64);
        let (ev_tx, mut ev_rx) = mpsc::channel(64);
        let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
        if timed {
            op_tx
                .send((
                    9,
                    SessionOp::Configure(ConnectionSettings {
                        statement_timeout: Some(StatementTimeout::Limit(
                            std::time::Duration::from_millis(100),
                        )),
                        ..ConnectionSettings::default()
                    }),
                ))
                .await
                .unwrap();
        }
        op_tx
            .send((1, statement("held first", Some(txid(7)))))
            .await
            .unwrap();
        op_tx
            .send((
                2,
                SessionOp::Commit {
                    transaction: txid(7),
                    operation: None,
                    expect: Vec::new(),
                    overlap_wait: None,
                },
            ))
            .await
            .unwrap();
        op_tx
            .send((3, statement("third", Some(txid(7)))))
            .await
            .unwrap();
        if !timed {
            eventually("the three commands are in flight", || {
                in_flight_of(&registry) == 3
            })
            .await;
            op_tx
                .send((
                    4,
                    SessionOp::Cancel {
                        target_request_id: 2,
                    },
                ))
                .await
                .unwrap();
        }
        let answered = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if let (2, event) = ev_rx.recv().await.expect("an event") {
                    return event;
                }
            }
        })
        .await
        .expect("the waiting commit is answered while the first still waits");
        let code = if timed {
            ErrorCode::DeadlineExceeded
        } else {
            ErrorCode::Cancelled
        };
        assert!(
            matches!(&answered, SessionEvent::Error(f) if f.code == code),
            "{answered:?}"
        );
        assert!(gated.order.lock().is_empty(), "nothing ran yet");

        gated.gate.add_permits(16);
        drop(op_tx);
        while ev_rx.recv().await.is_some() {}
        run.await.unwrap();
        let order = gated.order.lock().clone();
        assert!(
            !order.iter().any(|ran| ran == "commit"),
            "the stopped commit was never submitted: {order:?}"
        );
        assert_eq!(
            order.first().map(String::as_str),
            Some("held first"),
            "the first ran first: {order:?}"
        );
        if !timed {
            assert_eq!(
                order,
                ["held first", "third"],
                "the third waited for the first"
            );
        }
        assert_eq!(slots.available(), 4, "every slot came back");
    }
}

/// A statement cancelled while it waits for its turn is done: nothing of it
/// stays behind waiting for the statement before it. With the first held,
/// twenty statements sent and cancelled one after another leave only the
/// first in flight, and a live statement sent last still runs after the
/// first and only it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelled_statements_waiting_for_their_turn_leave_nothing_behind() {
    use coordinode_core::operations::OperationsView;

    let (gated, _abandoned) = Gated::new();
    let _opens = OpensGate(Arc::clone(&gated));
    let two = SlotCount::new(2).expect("slots");
    let slots = CommandSlots::new(two, two, 0);
    let registry = Arc::new(SessionRegistry::new());
    let manager = SessionManager::new(
        Arc::clone(&gated) as Arc<dyn CursorEngine>,
        Arc::clone(&registry),
    )
    .with_command_slots(slots.clone());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    let in_flight = || registry.sessions().first().map_or(0, |s| s.in_flight);
    async fn until(what: &str, done: impl Fn() -> bool) {
        let met = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while !done() {
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            }
        })
        .await;
        assert!(met.is_ok(), "{what}");
    }

    op_tx
        .send((1, statement("held first", Some(txid(7)))))
        .await
        .unwrap();
    until("the first took its slot", || slots.available() == 1).await;
    for round in 0..20u64 {
        let rid = 10 + round * 2;
        op_tx
            .send((rid, statement("cancelled", Some(txid(7)))))
            .await
            .unwrap();
        until("the statement waits for its turn", || in_flight() == 2).await;
        assert_eq!(
            slots.available(),
            1,
            "waiting for its turn, it holds no slot"
        );
        op_tx
            .send((
                rid + 1,
                SessionOp::Cancel {
                    target_request_id: rid,
                },
            ))
            .await
            .unwrap();
        let answered = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if let (id, event) = ev_rx.recv().await.expect("an event")
                    && id == rid
                {
                    return event;
                }
            }
        })
        .await
        .expect("the waiting statement is answered");
        assert!(
            matches!(&answered, SessionEvent::Error(f) if f.code == ErrorCode::Cancelled),
            "{answered:?}"
        );
        until("it is no longer in flight", || in_flight() == 1).await;
    }
    until("only the held statement is in flight", || in_flight() == 1).await;

    op_tx
        .send((100, statement("last", Some(txid(7)))))
        .await
        .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert!(
        gated.order.lock().is_empty(),
        "nothing ran before the first"
    );
    gated.gate.add_permits(1);
    drop(op_tx);
    while ev_rx.recv().await.is_some() {}
    run.await.unwrap();
    assert_eq!(gated.order.lock().as_slice(), ["held first", "last"]);
    assert_eq!(slots.available(), 2);
}

/// Wait up to five seconds for `done`; fail with `what` if it never holds.
async fn eventually(what: &str, done: impl Fn() -> bool) {
    let met = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while !done() {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
    })
    .await;
    assert!(met.is_ok(), "{what}");
}

fn in_flight_of(registry: &SessionRegistry) -> u64 {
    registry.sessions().first().map_or(0, |s| s.in_flight)
}

fn is_error(event: &SessionEvent, code: ErrorCode) -> bool {
    matches!(event, SessionEvent::Error(f) if f.code == code)
}

/// A session whose client stops reading its answers: room for four answers,
/// three slots and three places to wait, the transaction's first statement
/// (request 1) held in the engine. Every step waits for the state it leads
/// to, so what the test then sees is the session at rest, not work that has
/// not started yet:
///
/// - statements 10, 12, 14, 16 each take a place to wait for their turn, are
///   cancelled (by 11, 13, 15, 17) and answer, until the four answers fill
///   the output;
/// - statements 18, 20 and 22 take the three places and are cancelled (by
///   19, 21, 23): their answers have no room, so they keep their places;
/// - statement 24 finds no place: it is refused, and the refusal has no room
///   either.
///
/// So four commands are in flight (the held one and the three waiting for
/// room), every waiting place is taken, only the held one holds a slot and
/// the output is full. The returned guard opens the engine's gate when
/// dropped, so a failure here does not leave the held statement blocking
/// the runtime's end.
async fn unread_session() -> (
    mpsc::Sender<InOp>,
    mpsc::Receiver<OutEvent>,
    CommandSlots,
    OpensGate,
    Arc<SessionRegistry>,
    tokio::task::JoinHandle<()>,
) {
    let (gated, _abandoned) = Gated::new();
    let opens = OpensGate(Arc::clone(&gated));
    let three = SlotCount::new(3).expect("slots");
    let slots = CommandSlots::new(three, three, 0);
    let registry = Arc::new(SessionRegistry::new());
    let manager = SessionManager::new(
        Arc::clone(&gated) as Arc<dyn CursorEngine>,
        Arc::clone(&registry),
    )
    .with_command_slots(slots.clone());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, ev_rx) = mpsc::channel(4);
    let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    let cancel = |rid: u64| {
        (
            rid + 1,
            SessionOp::Cancel {
                target_request_id: rid,
            },
        )
    };

    op_tx
        .send((1, statement("held first", Some(txid(7)))))
        .await
        .unwrap();
    eventually("the first statement took its slot", || {
        slots.available() == 2 && in_flight_of(&registry) == 1
    })
    .await;
    for answered in 1..=4usize {
        let rid = 8 + 2 * answered as u64;
        op_tx
            .send((rid, statement("cancelled", Some(txid(7)))))
            .await
            .unwrap();
        eventually("the statement waits for its turn", || {
            in_flight_of(&registry) == 2
        })
        .await;
        op_tx.send(cancel(rid)).await.unwrap();
        eventually(
            "the cancelled statement answered and gave its place back",
            || ev_rx.len() == answered && in_flight_of(&registry) == 1,
        )
        .await;
    }
    for (rid, in_flight) in [(18u64, 2u64), (20, 3), (22, 4)] {
        op_tx
            .send((rid, statement("cancelled", Some(txid(7)))))
            .await
            .unwrap();
        eventually(
            "the statement took a place: the one cancelled before it kept its own",
            || in_flight_of(&registry) == in_flight,
        )
        .await;
        op_tx.send(cancel(rid)).await.unwrap();
    }
    op_tx
        .send((24, statement("refused", Some(txid(7)))))
        .await
        .unwrap();
    // Statement 24 taken off the input with no place free is refused
    // whatever happens next: nothing frees a place while the output stays
    // full.
    eventually("the session took 24 and holds its four commands", || {
        op_tx.capacity() == op_tx.max_capacity()
            && in_flight_of(&registry) == 4
            && slots.available() == 2
            && ev_rx.len() == 4
    })
    .await;
    (op_tx, ev_rx, slots, opens, registry, run)
}

/// The next event, within five seconds; `seen` describes what came before,
/// for the failure.
async fn next_event(ev_rx: &mut mpsc::Receiver<OutEvent>, seen: impl std::fmt::Debug) -> OutEvent {
    tokio::time::timeout(std::time::Duration::from_secs(5), ev_rx.recv())
        .await
        .unwrap_or_else(|_| panic!("no further event after {seen:?}"))
        .expect("the stream is open")
}

/// A client that stops reading its answers cannot make the session hold
/// more than its bounds: a cancelled command keeps its waiting place until
/// its answer has room, so the session stops at its held command and three
/// waiting ones. Read again, it answers every request it took exactly once
/// (the cancelled ones cancelled, the one past its places refused, a Cancel
/// itself never), runs none of the cancelled ones, and runs a live statement
/// sent meanwhile after the held first one; that statement's slot is free by
/// the time its answer arrives.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unread_session_holds_no_more_than_its_bounds() {
    let (op_tx, mut ev_rx, slots, opens, registry, run) = unread_session().await;
    let gated = Arc::clone(&opens.0);

    // The held statement still holds the transaction: every answer that
    // arrives now comes from a command that waited for room, not its turn.
    let mut finals: HashMap<u64, SessionEvent> = HashMap::new();
    while finals.len() < 8 {
        let (rid, event) = next_event(&mut ev_rx, (&finals, slots.available())).await;
        assert!(
            finals.insert(rid, event).is_none(),
            "request {rid} answered twice"
        );
    }
    for rid in [10, 12, 14, 16, 18, 20, 22] {
        assert!(
            finals
                .get(&rid)
                .is_some_and(|e| is_error(e, ErrorCode::Cancelled)),
            "request {rid}: {finals:?}"
        );
    }
    assert!(
        finals
            .get(&24)
            .is_some_and(|e| is_error(e, ErrorCode::ResourceExhausted)),
        "request 24: {finals:?}"
    );
    eventually("the answered commands gave their places back", || {
        slots.available() == 2 && in_flight_of(&registry) == 1
    })
    .await;
    op_tx
        .send((100, statement("last", Some(txid(7)))))
        .await
        .unwrap();
    eventually("the live statement waits behind the held one", || {
        in_flight_of(&registry) == 2
    })
    .await;
    assert_eq!(
        slots.available(),
        2,
        "waiting for its turn, it holds no slot"
    );
    assert!(
        gated.order.lock().is_empty(),
        "nothing ran before the first"
    );

    // The live statements run in their transaction's order; once the first
    // is admitted the second may run alongside it, so their answers may
    // interleave, each in its own order.
    gated.gate.add_permits(1);
    let mut live: HashMap<u64, Vec<&str>> = HashMap::new();
    let mut unanswered = 2usize;
    while unanswered > 0 {
        let (rid, event) = next_event(&mut ev_rx, (&live, slots.available())).await;
        let kind = match event {
            SessionEvent::CursorOpen { .. } => "open",
            SessionEvent::CursorEnd { .. } => "end",
            other => panic!("request {rid}: {other:?}"),
        };
        live.entry(rid).or_default().push(kind);
        if kind == "end" {
            unanswered -= 1;
            // A client sends its next command on an answer: the answered
            // statement's slot is back by then.
            assert!(
                3 - slots.available() <= unanswered,
                "request {rid} answered while still holding its slot"
            );
        }
    }
    assert_eq!(
        live,
        HashMap::from([(1, vec!["open", "end"]), (100, vec!["open", "end"])]),
        "each live statement answers in order, and nothing else does"
    );
    drop(op_tx);
    assert!(ev_rx.recv().await.is_none(), "no other answer");
    run.await.unwrap();
    assert_eq!(gated.order.lock().as_slice(), ["held first", "last"]);
}

/// A client that stops reading and then drops its answers' stream, with its
/// input still open, leaves nothing behind: the commands waiting for room
/// for their answers end at once, leaving only the statement the engine
/// still holds, and once that one returns no command is in flight. The
/// session is open throughout, so this is the commands ending, not their
/// session's record going away.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unread_session_that_closes_leaves_nothing_behind() {
    let (op_tx, ev_rx, slots, opens, registry, run) = unread_session().await;
    let gated = Arc::clone(&opens.0);

    drop(ev_rx);
    eventually("only the statement held in the engine is in flight", || {
        in_flight_of(&registry) == 1 && slots.available() == 2
    })
    .await;
    assert_eq!(registry.sessions().len(), 1, "the session is still open");
    assert!(gated.order.lock().is_empty(), "nothing else ran");

    gated.gate.add_permits(1);
    eventually("no command is in flight", || {
        in_flight_of(&registry) == 0 && slots.available() == 3
    })
    .await;
    assert_eq!(registry.sessions().len(), 1, "the session is still open");
    assert_eq!(gated.order.lock().as_slice(), ["held first"]);

    drop(op_tx);
    tokio::time::timeout(std::time::Duration::from_secs(5), run)
        .await
        .expect("the session ends")
        .unwrap();
}

/// A step given up in a transaction's lane passes its place to the one before
/// it: the step after waits for that one, is not let through before it, and a
/// step appended later lines up behind it too, not behind the one given up;
/// whichever of the pass and the release comes first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_step_given_up_passes_its_place_to_the_one_before_it() {
    let within = std::time::Duration::from_secs(5);

    // In order: the middle gives up while the first still holds its place.
    let mut lanes = Lanes::default();
    let first = lanes.step(txid(1));
    let middle = lanes.step(txid(1));
    let third = lanes.step(txid(1));
    let third_step = Arc::clone(&third.mine);
    let waiting = tokio::spawn(async move { third.after_previous().await });
    middle.pass();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert!(!waiting.is_finished(), "the third went before the first");
    let fourth = lanes.step(txid(1));
    assert!(
        fourth
            .mine
            .before()
            .is_some_and(|before| Arc::ptr_eq(&before, &third_step)),
        "a step appended later lines up behind the third"
    );
    first.mine.release();
    tokio::time::timeout(within, waiting)
        .await
        .expect("the third goes once the first has")
        .unwrap();
    third_step.release();
    tokio::time::timeout(within, fourth.after_previous())
        .await
        .expect("the fourth goes once the third has");

    // A step given up last is skipped when appending: the next one lines up
    // behind the step before it.
    let mut lanes = Lanes::default();
    let held = lanes.step(txid(2));
    let gone = lanes.step(txid(2));
    gone.pass();
    let next = lanes.step(txid(2));
    assert!(
        next.mine
            .before()
            .is_some_and(|before| Arc::ptr_eq(&before, &held.mine)),
        "a step given up holds nobody back"
    );

    // Racing: the middle gives up as the first is released, either first.
    for round in 0..200u32 {
        let mut lanes = Lanes::default();
        let first = lanes.step(txid(3));
        let middle = lanes.step(txid(3));
        let third = lanes.step(txid(3));
        let waiting = tokio::spawn(async move { third.after_previous().await });
        let (a, b) = (Arc::clone(&first.mine), Arc::clone(&middle.mine));
        let releases = tokio::spawn(async move { a.release() });
        let passes = tokio::spawn(async move { b.pass() });
        releases.await.unwrap();
        passes.await.unwrap();
        tokio::time::timeout(within, waiting)
            .await
            .unwrap_or_else(|_| panic!("round {round}: the third never went"))
            .unwrap();
    }
}

/// The stream going away ends the statements waiting for their turn in a
/// transaction while the statement before them still waits, and none of
/// them runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn statements_waiting_for_their_turn_end_when_the_stream_closes() {
    use coordinode_core::operations::OperationsView;

    let (op_tx, ev_rx, slots, gated, run, registry) = three_in_one_transaction().await;
    let _opens = OpensGate(Arc::clone(&gated));

    drop(ev_rx);
    // Nothing of them stays behind waiting for the first.
    let in_flight = || registry.sessions().first().map_or(0, |s| s.in_flight);
    let ended = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while in_flight() != 1 {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(ended.is_ok(), "{} still in flight", in_flight());

    gated.gate.add_permits(1);
    drop(op_tx);
    run.await.unwrap();
    let all_back = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while slots.available() != 4 {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(all_back.is_ok(), "every slot came back");
    assert_eq!(gated.order.lock().as_slice(), ["held first"]);
}

/// A rollback only ends work: on a member whose every slot is held it still
/// reaches the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_rollback_runs_on_a_member_out_of_slots() {
    let recording = Arc::new(RecordingEngine::default());
    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, one, 0);
    let manager = SessionManager::new(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        Arc::new(SessionRegistry::new()),
    )
    .with_command_slots(slots.clone());
    let held = slots.take().expect("the member's one slot");
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    op_tx
        .send((1, statement("open", Some(txid(6)))))
        .await
        .unwrap();
    op_tx
        .send((
            2,
            SessionOp::Rollback {
                transaction: txid(6),
            },
        ))
        .await
        .unwrap();
    drop(op_tx);
    let mut events = Vec::new();
    while let Some(event) = ev_rx.recv().await {
        events.push(event);
    }
    run.await.unwrap();
    assert!(
        !events.iter().any(|(id, _)| *id == 2),
        "the rollback was answered, so refused: {events:?}"
    );
    // Silent: it reaches the engine on its own task, after the stream ends.
    let reached = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while !recording
            .calls()
            .iter()
            .any(|call| matches!(call, Call::Rollback(id) if *id == txid(6)))
        {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(reached.is_ok(), "{:?}", recording.calls());
    drop(held);
}

/// A commit that opens its own transaction runs in a single slot: with one
/// slot an empty transaction begins and commits, the commit taking the slot
/// once the begin gave it back, and a commit refused for want of a slot and
/// of room to wait keeps its begin, so the commit sent again opens and
/// commits it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_commit_that_opens_its_transaction_runs_in_one_slot() {
    let recording = Arc::new(RecordingEngine::default());
    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, one, 0);
    let manager = SessionManager::new(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        Arc::new(SessionRegistry::new()),
    )
    .with_command_slots(slots.clone());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    async fn answer_to(ev_rx: &mut mpsc::Receiver<OutEvent>, rid: u64) -> SessionEvent {
        loop {
            let (id, event) = ev_rx.recv().await.expect("an answer");
            if id == rid {
                return event;
            }
        }
    }

    op_tx.send((1, begin(txid(4)))).await.unwrap();
    op_tx.send((2, commit(txid(4)))).await.unwrap();
    let committed = answer_to(&mut ev_rx, 2).await;
    assert!(
        matches!(committed, SessionEvent::Committed { .. }),
        "{committed:?}"
    );

    let held = slots.take().expect("the one slot");
    op_tx.send((3, begin(txid(5)))).await.unwrap();
    op_tx.send((4, commit(txid(5)))).await.unwrap();
    let refused = answer_to(&mut ev_rx, 4).await;
    assert!(
        matches!(&refused, SessionEvent::Error(f) if f.code == ErrorCode::ResourceExhausted),
        "{refused:?}"
    );
    drop(held);
    op_tx.send((5, commit(txid(5)))).await.unwrap();
    let retried = answer_to(&mut ev_rx, 5).await;
    assert!(
        matches!(retried, SessionEvent::Committed { .. }),
        "the retried commit opens the begin it kept: {retried:?}"
    );

    drop(op_tx);
    while ev_rx.recv().await.is_some() {}
    run.await.unwrap();
    let calls = recording.calls();
    for id in [txid(4), txid(5)] {
        let begun = calls
            .iter()
            .filter(|call| matches!(call, Call::Begin(t, ..) if *t == id))
            .count();
        assert_eq!(begun, 1, "{id:?} opened once: {calls:?}");
    }
    assert_eq!(slots.available(), 1, "every slot came back");
}

/// The commands one stream sends for one transaction reach its owner in the
/// order sent: one held before it got its place holds back the next, even
/// when they run on separate tasks; a statement of another transaction, or
/// none, is not held back by it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_keeps_its_order_for_each_transaction() {
    let (gated, _abandoned) = Gated::new();
    let manager = SessionManager::new(
        Arc::clone(&gated) as Arc<dyn CursorEngine>,
        Arc::new(SessionRegistry::new()),
    );
    let session = manager.open("test".into());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(session.run(op_rx, ev_tx));

    let ops = [
        statement("held", Some(txid(1))),
        statement("next", Some(txid(1))),
        commit(txid(1)),
        statement("other", Some(txid(2))),
        statement("free", None),
    ];
    for (i, op) in ops.into_iter().enumerate() {
        op_tx.send((i as u64 + 1, op)).await.unwrap();
    }
    // The unrelated statements finish while the first one is still held.
    let mut done = std::collections::HashSet::new();
    while !(done.contains(&4) && done.contains(&5)) {
        let (rid, event) = ev_rx.recv().await.expect("event");
        if matches!(event, SessionEvent::CursorEnd { .. }) {
            done.insert(rid);
        }
    }
    // Taken before the gate opens, checked after the run ends: a failing
    // check must not leave the held statement blocked forever.
    let mut so_far = gated.order.lock().clone();
    so_far.sort();
    gated.gate.add_permits(1);
    drop(op_tx);
    while ev_rx.recv().await.is_some() {}
    run.await.unwrap();

    assert_eq!(
        so_far,
        ["free", "other"],
        "nothing of the held transaction got ahead of its first statement"
    );
    let order = gated.order.lock().clone();
    let at = |q: &str| order.iter().position(|o| o == q).expect(q);
    assert!(
        at("held") < at("next") && at("next") < at("commit"),
        "{order:?}"
    );
    assert!(
        at("other") < at("held") && at("free") < at("held"),
        "{order:?}"
    );
}

/// A statement of a transaction whose stream goes away while it runs cannot
/// tell its client what it did, and a statement never runs twice: the
/// session lets its cursor go unsettled, which tells the transaction's owner
/// to abort the transaction, once, with no separate rollback. An autonomous
/// statement in the same situation abandons nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_statement_whose_stream_goes_away_abandons_its_transaction() {
    let (gated, mut abandoned) = Gated::new();
    let manager = SessionManager::new(
        Arc::clone(&gated) as Arc<dyn CursorEngine>,
        Arc::new(SessionRegistry::new()),
    );
    let session = manager.open("test".into());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(session.run(op_rx, ev_tx));

    op_tx
        .send((1, statement("held in txn", Some(txid(4)))))
        .await
        .unwrap();
    op_tx
        .send((2, statement("held alone", None)))
        .await
        .unwrap();
    // The client goes away while both statements are held, then they finish.
    drop(ev_rx);
    gated.gate.add_permits(2);
    drop(op_tx);
    run.await.unwrap();

    let told = tokio::time::timeout(std::time::Duration::from_secs(10), abandoned.recv())
        .await
        .expect("the transaction was abandoned in time");
    assert_eq!(told, Some(txid(4)));
    // Every task that could abandon has run once the gated engine's order
    // has both statements; nothing else may follow.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while gated.order.lock().len() < 2 {
        assert!(std::time::Instant::now() < deadline, "the statements ran");
        tokio::task::yield_now().await;
    }
    assert!(
        abandoned.try_recv().is_err(),
        "an autonomous statement abandons nothing"
    );
}

/// A COMMIT whose stream goes away while it runs is never abandoned: it may
/// already have escaped, so it runs to its end and its client resolves the
/// outcome by its operation.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_commit_whose_stream_goes_away_runs_to_its_end() {
    let (gated, mut abandoned) = Gated::new();
    let manager = SessionManager::new(
        Arc::clone(&gated) as Arc<dyn CursorEngine>,
        Arc::new(SessionRegistry::new()),
    );
    let session = manager.open("test".into());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(session.run(op_rx, ev_tx));

    op_tx.send((1, commit(HELD_COMMIT))).await.unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !gated.order.lock().iter().any(|o| o == "commit") {
        assert!(std::time::Instant::now() < deadline, "the commit started");
        tokio::task::yield_now().await;
    }
    // The client goes away while the commit is held, then it finishes.
    drop(ev_rx);
    gated.gate.add_permits(1);
    drop(op_tx);
    run.await.unwrap();

    while !gated.order.lock().iter().any(|o| o == "committed") {
        assert!(std::time::Instant::now() < deadline, "the commit finished");
        tokio::task::yield_now().await;
    }
    assert!(
        abandoned.try_recv().is_err(),
        "a commit in flight is not abandoned"
    );
}

/// Closing the stream rolls nothing back: the transactions it used stay
/// open on their owner for another stream to continue, the statements whose
/// answers reached it abandon nothing, and the session's attachments go
/// with it.
#[tokio::test]
async fn closing_the_stream_detaches_its_transactions() {
    let recording = Arc::new(RecordingEngine::default());
    let registry = Arc::new(SessionRegistry::new());
    run_session_on(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        Arc::clone(&registry),
        vec![begin(txid(5)), statement("open", Some(txid(5)))],
    )
    .await;
    assert!(
        !recording.calls().iter().any(|call| matches!(
            call,
            Call::Rollback(_) | Call::Commit(..) | Call::Abandon(_)
        )),
        "{:?}",
        recording.calls()
    );
    assert!(registry.sessions().is_empty(), "the session is gone");
}

/// A session's attachments follow its commands: begun and used transactions
/// are attached, and a commit or rollback through it detaches them.
#[tokio::test]
async fn attachments_follow_the_commands_a_session_sends() {
    let registry = Arc::new(SessionRegistry::new());
    let manager = SessionManager::new(engine(&[], vec![]), Arc::clone(&registry));
    let session = manager.open("test".into());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(session.run(op_rx, ev_tx));
    let mut answer = async |rid: u64, op: SessionOp| {
        op_tx.send((rid, op)).await.unwrap();
        loop {
            let (got, event) = ev_rx.recv().await.expect("event");
            if got == rid
                && matches!(
                    event,
                    SessionEvent::CursorEnd { .. } | SessionEvent::Committed { .. }
                )
            {
                return event;
            }
        }
    };

    // A Begin is not answered; the statement after it in the same lane is,
    // once the transaction is open.
    let begun = txid(1);
    op_tx.send((1, begin(begun))).await.unwrap();
    answer(2, statement("in-begun", Some(begun))).await;
    answer(3, statement("used", Some(txid(42)))).await;
    let attached = |registry: &SessionRegistry| {
        let mut attached = registry.sessions()[0].attached.clone();
        attached.sort();
        attached
    };
    let mut expected = vec![begun.to_string(), txid(42).to_string()];
    expected.sort();
    assert_eq!(attached(&registry), expected);

    answer(4, commit(begun)).await;
    assert_eq!(attached(&registry), vec![txid(42).to_string()]);

    drop(op_tx);
    while ev_rx.recv().await.is_some() {}
    run.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_dispatches_a_burst_concurrently_with_correlated_cursors() {
    let manager = SessionManager::new(
        engine(&["n"], vec![vec![Value::Int(7)]]),
        Arc::new(SessionRegistry::new()),
    );
    let session = manager.open("test".into());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let handle = tokio::spawn(session.run(op_rx, ev_tx));

    for i in 1..=10u64 {
        op_tx.send((i, exec())).await.unwrap();
    }
    drop(op_tx);

    let mut by_id: HashMap<u64, Vec<SessionEvent>> = HashMap::new();
    while let Some((request_id, event)) = ev_rx.recv().await {
        by_id.entry(request_id).or_default().push(event);
    }
    handle.await.unwrap();

    assert_eq!(by_id.len(), 10, "every request id is answered exactly once");
    for i in 1..=10u64 {
        assert!(
            matches!(
                by_id[&i].as_slice(),
                [
                    SessionEvent::CursorOpen { .. },
                    SessionEvent::Rows { .. },
                    SessionEvent::CursorEnd { .. }
                ]
            ),
            "request {i} got {:?}",
            by_id[&i]
        );
    }
}

/// A Configure that sets one setting must leave the others alone, and the
/// answer must report what is in effect rather than what was asked for.
///
/// Restating every setting on each change is what a client does when it cannot
/// trust a partial update, and confirming from its own request is what makes a
/// client believe a change that never took.
#[tokio::test]
async fn configure_changes_one_setting_and_reports_all_of_them() {
    let engine = engine(&["n"], vec![vec![Value::Int(1)]]);
    let events = run_session(
        engine,
        vec![
            SessionOp::Configure(ConnectionSettings {
                read_concern: Some(2),
                write_concern: Some(WriteConcern::w1()),
                ..Default::default()
            }),
            // Changes only the preference; the concerns above must survive.
            SessionOp::Configure(ConnectionSettings {
                read_preference: Some(3),
                ..Default::default()
            }),
            // Asks for nothing: a pure status request.
            SessionOp::Configure(ConnectionSettings::default()),
        ],
    )
    .await;

    let settings_of = |id: u64| match events.get(&id).and_then(|e| e.first()) {
        Some(SessionEvent::ConnectionStatus { settings, .. }) => settings.clone(),
        other => panic!("request {id} answered with {other:?}, expected a ConnectionStatus"),
    };

    let first = settings_of(1);
    assert_eq!(first.read_concern, Some(2));
    assert_eq!(first.write_concern, Some(WriteConcern::w1()));

    let second = settings_of(2);
    assert_eq!(second.read_preference, Some(3));
    assert_eq!(
        (second.read_concern, second.write_concern),
        (Some(2), Some(WriteConcern::w1())),
        "a partial Configure must not reset the settings it did not mention"
    );

    assert_eq!(
        settings_of(3),
        second,
        "an empty Configure asks for the status and changes nothing"
    );
}

/// The status a Configure returns describes the connection, so it carries what
/// the node can do for this client, not just the settings.
#[tokio::test]
async fn configure_answers_with_the_connection_state() {
    let engine = engine(&["n"], vec![vec![Value::Int(1)]]);
    let events = run_one(engine, SessionOp::Configure(ConnectionSettings::default())).await;

    match events.first() {
        Some(SessionEvent::ConnectionStatus { state, .. }) => {
            // A session with no cluster behind it is writable by definition:
            // there is no leadership to lose.
            assert!(state.writable);
            assert!(state.connected);
            assert!(state.served_by_leader);
        }
        other => panic!("expected a ConnectionStatus, got {other:?}"),
    }
}

/// A change in what the connection can do is pushed to the client without
/// being asked for.
///
/// This is the point of the whole frame: a client on a node that lost touch
/// with the cluster holds its session and is told the moment writes can go
/// through again, instead of retrying on a timer whose interval is a guess
/// about how long an election takes. The event carries request id zero
/// because no request produced it.
#[tokio::test]
async fn a_connection_that_regains_a_leader_tells_the_client() {
    let cut_off = ConnectionState {
        writable: false,
        connected: false,
        leader_id: None,
        served_by_leader: false,
        raft_term: 7,
        voters: 3,
        voters_reachable: 1,
    };
    let (state_tx, state_rx) = tokio::sync::watch::channel(cut_off);
    let manager = SessionManager::new(
        engine(&["n"], vec![vec![Value::Int(1)]]),
        Arc::new(SessionRegistry::new()),
    )
    .with_connection(state_rx);
    let session = manager.open("test".into());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let handle = tokio::spawn(session.run(op_rx, ev_tx));

    // The cluster reaches a leader again. Nobody asked about it.
    state_tx
        .send(ConnectionState {
            writable: true,
            connected: true,
            leader_id: Some(2),
            served_by_leader: false,
            raft_term: 8,
            voters: 3,
            voters_reachable: 3,
        })
        .unwrap();

    let (request_id, event) = ev_rx.recv().await.expect("the client must be told");
    assert_eq!(request_id, 0, "an unsolicited event answers no request");
    match event {
        SessionEvent::ConnectionStatus { state, .. } => {
            assert!(
                state.writable,
                "the point of the event is that writes work again"
            );
            assert_eq!(state.leader_id, Some(2));
            assert_eq!(state.voters_reachable, 3);
        }
        other => panic!("expected a ConnectionStatus, got {other:?}"),
    }

    drop(op_tx);
    handle.await.unwrap();
}

/// A session over a recording engine in `slots`: its stream, the engine and
/// the session's task.
fn recorded_session(
    slots: &CommandSlots,
) -> (
    mpsc::Sender<InOp>,
    mpsc::Receiver<OutEvent>,
    Arc<RecordingEngine>,
    tokio::task::JoinHandle<()>,
) {
    let recording = Arc::new(RecordingEngine::default());
    let manager = SessionManager::new(
        Arc::clone(&recording) as Arc<dyn CursorEngine>,
        Arc::new(SessionRegistry::new()),
    )
    .with_command_slots(slots.clone());
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, ev_rx) = mpsc::channel(64);
    let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    (op_tx, ev_rx, recording, run)
}

/// The queries of the statements that reached `recording`, in order.
fn queries(recording: &RecordingEngine) -> Vec<String> {
    recording
        .calls()
        .into_iter()
        .filter_map(|call| match call {
            Call::Statement { query, .. } => Some(query),
            _ => None,
        })
        .collect()
}

/// The last event answering `rid`, within five seconds: its end or its error.
async fn answer_of(ev_rx: &mut mpsc::Receiver<OutEvent>, rid: u64) -> SessionEvent {
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            match ev_rx.recv().await.expect("an answer") {
                (id, event @ (SessionEvent::CursorEnd { .. } | SessionEvent::Error(_)))
                    if id == rid =>
                {
                    return event;
                }
                _ => {}
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("request {rid} was not answered"))
}

/// One member slot, with room for `waiting` commands to wait for it.
fn one_slot(waiting: usize) -> CommandSlots {
    CommandSlots::new(
        SlotCount::new(1).expect("one slot"),
        SlotCount::new(4).expect("session slots"),
        waiting,
    )
}

/// A statement that finds the member's slots taken waits for one instead of
/// being refused: it is not answered and does not run while the slot is
/// held, and runs and is answered once the slot is freed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_statement_with_no_free_slot_waits_for_one() {
    let slots = one_slot(4);
    let held = slots.take().expect("the member's one slot");
    let (op_tx, mut ev_rx, recording, run) = recorded_session(&slots);

    op_tx.send((1, exec())).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert!(
        ev_rx.try_recv().is_err(),
        "a statement waiting for a slot is not answered"
    );
    assert!(queries(&recording).is_empty(), "nor does it run");

    drop(held);
    let answered = answer_of(&mut ev_rx, 1).await;
    assert!(
        matches!(answered, SessionEvent::CursorEnd { .. }),
        "{answered:?}"
    );
    assert_eq!(queries(&recording), ["RETURN 1"]);
    drop(op_tx);
    run.await.unwrap();
    assert_eq!(slots.available(), 1, "the slot came back");
}

/// A statement waits for a slot no longer than its statement timeout: it
/// ends with a deadline failure, never runs, and gives its place back, so
/// the next statement waits in it and runs once the slot is freed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_statement_waiting_for_a_slot_ends_at_its_statement_timeout() {
    let slots = one_slot(1);
    let held = slots.take().expect("the member's one slot");
    let (op_tx, mut ev_rx, recording, run) = recorded_session(&slots);

    let timed = SessionOp::Execute {
        query: "timed".into(),
        params: HashMap::new(),
        transaction: None,
        settings: ConnectionSettings {
            statement_timeout: Some(StatementTimeout::Limit(std::time::Duration::from_millis(
                50,
            ))),
            ..ConnectionSettings::default()
        },
        source: None,
        operation: None,
        for_update: false,
    };
    let sent = std::time::Instant::now();
    op_tx.send((1, timed)).await.unwrap();
    let answered = answer_of(&mut ev_rx, 1).await;
    assert!(
        is_error(&answered, ErrorCode::DeadlineExceeded),
        "{answered:?}"
    );
    assert!(
        sent.elapsed() >= std::time::Duration::from_millis(50),
        "it waited its timeout out"
    );
    assert!(queries(&recording).is_empty(), "it never ran");

    op_tx.send((2, exec())).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    drop(held);
    let answered = answer_of(&mut ev_rx, 2).await;
    assert!(
        matches!(answered, SessionEvent::CursorEnd { .. }),
        "the next statement waited in the place given back: {answered:?}"
    );
    assert_eq!(queries(&recording), ["RETURN 1"]);
    drop(op_tx);
    run.await.unwrap();
}

/// A Cancel ends a statement waiting for a slot: it is answered cancelled
/// and never runs, while the slot stays held.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancel_ends_a_statement_waiting_for_a_slot() {
    let slots = one_slot(4);
    let held = slots.take().expect("the member's one slot");
    let (op_tx, mut ev_rx, recording, run) = recorded_session(&slots);

    op_tx.send((1, exec())).await.unwrap();
    op_tx
        .send((
            2,
            SessionOp::Cancel {
                target_request_id: 1,
            },
        ))
        .await
        .unwrap();
    let answered = answer_of(&mut ev_rx, 1).await;
    assert!(is_error(&answered, ErrorCode::Cancelled), "{answered:?}");
    drop(held);
    drop(op_tx);
    while ev_rx.recv().await.is_some() {}
    run.await.unwrap();
    assert!(queries(&recording).is_empty(), "it never ran");
    assert_eq!(slots.available(), 1);
}

/// With every slot taken and every waiting place too, a statement is refused
/// at once as retryable, before it runs; the one waiting still runs once the
/// slot is freed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_statement_past_the_waiting_places_is_refused() {
    let slots = one_slot(1);
    let held = slots.take().expect("the member's one slot");
    let (op_tx, mut ev_rx, recording, run) = recorded_session(&slots);

    op_tx.send((1, statement("waits", None))).await.unwrap();
    op_tx.send((2, statement("refused", None))).await.unwrap();
    let refused = answer_of(&mut ev_rx, 2).await;
    assert!(
        is_error(&refused, ErrorCode::ResourceExhausted),
        "{refused:?}"
    );
    drop(held);
    let answered = answer_of(&mut ev_rx, 1).await;
    assert!(
        matches!(answered, SessionEvent::CursorEnd { .. }),
        "{answered:?}"
    );
    drop(op_tx);
    run.await.unwrap();
    assert_eq!(queries(&recording), ["waits"]);
}

/// A transaction's statements that find no slot free wait for one and still
/// reach the engine in the order sent, the commit after them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_transactions_statements_waiting_for_slots_keep_their_order() {
    let slots = one_slot(4);
    let held = slots.take().expect("the member's one slot");
    let (op_tx, mut ev_rx, recording, run) = recorded_session(&slots);

    for (rid, query) in [(1, "a"), (2, "b"), (3, "c")] {
        op_tx
            .send((rid, statement(query, Some(txid(9)))))
            .await
            .unwrap();
    }
    op_tx.send((4, commit(txid(9)))).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert!(queries(&recording).is_empty(), "nothing ran yet");
    drop(held);
    let committed = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if let (4, event) = ev_rx.recv().await.expect("an answer") {
                return event;
            }
        }
    })
    .await
    .expect("the commit is answered");
    assert!(
        matches!(committed, SessionEvent::Committed { .. }),
        "{committed:?}"
    );
    assert_eq!(queries(&recording), ["a", "b", "c"]);
    assert!(
        matches!(recording.calls().last(), Some(Call::Commit(t, ..)) if *t == txid(9)),
        "{:?}",
        recording.calls()
    );
    drop(op_tx);
    while ev_rx.recv().await.is_some() {}
    run.await.unwrap();
    assert_eq!(slots.available(), 1);
}

/// A read whose client stops taking its rows ends at its statement time, the
/// wait for room included: its time runs out while it waits with the stream
/// still open, and once the client reads again it gets the rows already sent
/// and then DEADLINE_EXCEEDED, never CursorEnd for a read cut short. A write
/// whose commit is made keeps its outcome: it still ends with CursorEnd and
/// its commit, which, as for a routed write, is known only at its end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_read_waiting_for_its_client_ends_at_its_time() {
    const ROWS: usize = 5 * CURSOR_BATCH;
    const TIMEOUT: std::time::Duration = std::time::Duration::from_millis(200);

    for (commit_ts, ends_with_deadline) in [(0u64, true), (4242, false)] {
        let engine: Arc<dyn CursorEngine> = Arc::new(MockEngine {
            columns: vec!["n".to_string()],
            rows: (0..ROWS).map(|n| vec![Value::Int(n as i64)]).collect(),
            fail: None,
            commit_ts,
        });
        let manager = SessionManager::new(engine, Arc::new(SessionRegistry::new()));
        let (op_tx, op_rx) = mpsc::channel(8);
        // Room for one event: the client that does not read stops the
        // answer at its first rows.
        let (ev_tx, mut ev_rx) = mpsc::channel(1);
        let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
        let sent = std::time::Instant::now();
        op_tx
            .send((
                1,
                SessionOp::Execute {
                    query: "read".into(),
                    params: HashMap::new(),
                    transaction: None,
                    settings: ConnectionSettings {
                        statement_timeout: Some(StatementTimeout::Limit(TIMEOUT)),
                        ..ConnectionSettings::default()
                    },
                    source: None,
                    operation: None,
                    for_update: false,
                },
            ))
            .await
            .unwrap();
        // The statement's time runs out while its answer waits for room.
        tokio::time::sleep_until(tokio::time::Instant::from_std(sent + 2 * TIMEOUT)).await;

        let mut rows = 0;
        let last = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                match ev_rx.recv().await.expect("an event") {
                    (1, SessionEvent::Rows { rows: batch }) => rows += batch.len(),
                    (1, event @ (SessionEvent::CursorEnd { .. } | SessionEvent::Error(_))) => {
                        return event;
                    }
                    _ => {}
                }
            }
        })
        .await
        .expect("answered once read again");
        if ends_with_deadline {
            assert!(
                is_error(&last, ErrorCode::DeadlineExceeded),
                "a read cut short by its time ends with DEADLINE_EXCEEDED after {rows} of {ROWS} rows: {last:?}"
            );
            assert!(rows < ROWS, "the read stopped: {rows} of {ROWS} rows");
        } else {
            assert!(
                matches!(&last, SessionEvent::CursorEnd { stats } if stats.commit_ts == commit_ts),
                "a committed write keeps its outcome, its commit included: {last:?}"
            );
            assert_eq!(rows, ROWS, "and its whole answer");
        }
        drop(op_tx);
        run.await.unwrap();
    }
}

/// What became of a stalled engine's cursors and transactions.
#[derive(Default)]
struct StalledRecord {
    /// Cursors whose answer the session settled.
    settled: std::sync::atomic::AtomicUsize,
    /// Cursors let go unsettled: their transaction's owner aborts it.
    dropped_unsettled: std::sync::atomic::AtomicUsize,
    /// Transactions the session asked to abandon on its own.
    abandoned: std::sync::atomic::AtomicUsize,
}

/// A transaction statement's cursor that tells whether its answer was
/// settled before it was let go, as the owner of its transaction learns.
struct StalledCursor {
    inner: MockCursor,
    settled: bool,
    record: Arc<StalledRecord>,
}

impl QueryCursor for StalledCursor {
    fn columns(&self) -> Vec<String> {
        self.inner.columns()
    }
    fn next_batch(&mut self, max: usize) -> Result<Vec<Vec<Value>>, EngineError> {
        self.inner.next_batch(max)
    }
    fn stats(&self) -> SessionStats {
        self.inner.stats()
    }
    fn settle(&mut self) -> crate::engine::Settling<'_> {
        self.settled = true;
        self.record
            .settled
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        crate::engine::Settling::Done(Ok(()))
    }
}

impl Drop for StalledCursor {
    fn drop(&mut self) {
        if !self.settled {
            self.record
                .dropped_unsettled
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

/// An engine for a transaction's statement whose answer is larger than its
/// client takes: it records the end each statement was handed, how often the
/// session asked for one, and what became of its cursors.
struct StalledEngine {
    rows: Vec<Vec<Value>>,
    timeout: std::time::Duration,
    deadlines_asked: std::sync::atomic::AtomicUsize,
    handed: parking_lot::Mutex<Vec<Option<std::time::Instant>>>,
    record: Arc<StalledRecord>,
}

impl CursorEngine for StalledEngine {
    fn open_cursor(
        &self,
        _query: &str,
        _params: HashMap<String, Value>,
        transaction: Option<&InTransaction>,
        _settings: &ConnectionSettings,
        _source: Option<&StatementSource>,
        _operation: Option<&OperationDescriptor>,
        _cancel: &coordinode_core::budget::CancelFlag,
        until: Option<std::time::Instant>,
    ) -> Result<Box<dyn QueryCursor>, EngineError> {
        self.handed.lock().push(until);
        if let Some(transaction) = transaction {
            transaction.admission.admitted();
        }
        // A write, not a read: only its being in a transaction lets its time
        // cut its answer.
        Ok(Box::new(StalledCursor {
            inner: MockCursor {
                columns: vec!["n".to_string()],
                rows: self.rows.clone(),
                pos: 0,
                commit_ts: 1,
            },
            settled: false,
            record: Arc::clone(&self.record),
        }))
    }

    fn statement_deadline(
        &self,
        received: std::time::Instant,
        _settings: &ConnectionSettings,
    ) -> Option<std::time::Instant> {
        self.deadlines_asked
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Some(received + self.timeout)
    }

    fn begin_transaction(
        &self,
        _transaction: TransactionId,
        _settings: &ConnectionSettings,
        _operation: Option<&OperationDescriptor>,
        _until: Option<std::time::Instant>,
        _cancel: &CancelFlag,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn commit_transaction(
        &self,
        _transaction: TransactionId,
        _operation: Option<&OperationDescriptor>,
        _expect: &[ExpectedVersion],
        _wait: crate::engine::CommitWait<'_>,
        admission: &AdmissionSignal,
    ) -> Result<CommitReceipt, EngineError> {
        admission.admitted();
        Ok(MOCK_RECEIPT)
    }

    fn rollback_transaction(
        &self,
        _transaction: TransactionId,
        admission: &AdmissionSignal,
    ) -> Result<(), EngineError> {
        admission.admitted();
        Ok(())
    }

    fn abandon_transaction(&self, _transaction: TransactionId) -> Result<(), EngineError> {
        self.record
            .abandoned
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

/// A transaction's write whose client stops taking its rows ends at its time
/// as a read does, and its cursor is let go unsettled: the transaction's
/// owner aborts the transaction then, so the change already buffered, whose
/// answer never reached the client whole, is never committed, with no
/// separate rollback for the session to wait on. Its end is fixed once, at
/// its receipt, and is the one the engine runs it under.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_transactions_statement_cut_by_its_time_abandons_its_transaction() {
    const ROWS: usize = 5 * CURSOR_BATCH;
    const TIMEOUT: std::time::Duration = std::time::Duration::from_millis(200);
    let engine = Arc::new(StalledEngine {
        rows: (0..ROWS).map(|n| vec![Value::Int(n as i64)]).collect(),
        timeout: TIMEOUT,
        deadlines_asked: std::sync::atomic::AtomicUsize::new(0),
        handed: parking_lot::Mutex::new(Vec::new()),
        record: Arc::default(),
    });
    let manager = SessionManager::new(
        Arc::clone(&engine) as Arc<dyn CursorEngine>,
        Arc::new(SessionRegistry::new()),
    );
    let (op_tx, op_rx) = mpsc::channel(8);
    // Room for one event: the client that does not read stops the answer at
    // its first rows.
    let (ev_tx, mut ev_rx) = mpsc::channel(1);
    let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    op_tx
        .send((
            1,
            SessionOp::Begin {
                transaction: txid(11),
                operation: None,
            },
        ))
        .await
        .unwrap();
    let sent = std::time::Instant::now();
    op_tx
        .send((
            2,
            SessionOp::Execute {
                query: "CREATE ... RETURN".into(),
                params: HashMap::new(),
                transaction: Some(txid(11)),
                settings: ConnectionSettings::default(),
                source: None,
                operation: None,
                for_update: false,
            },
        ))
        .await
        .unwrap();
    // The statement's time runs out while its answer waits for room.
    tokio::time::sleep_until(tokio::time::Instant::from_std(sent + 2 * TIMEOUT)).await;

    let mut rows = 0;
    let last = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            match ev_rx.recv().await.expect("an event") {
                (2, SessionEvent::Rows { rows: batch }) => rows += batch.len(),
                (2, event @ (SessionEvent::CursorEnd { .. } | SessionEvent::Error(_))) => {
                    return event;
                }
                _ => {}
            }
        }
    })
    .await
    .expect("answered once read again");
    assert!(
        is_error(&last, ErrorCode::DeadlineExceeded) && rows < ROWS,
        "cut by its time after {rows} of {ROWS} rows: {last:?}"
    );
    let count = |n: &std::sync::atomic::AtomicUsize| n.load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        (
            count(&engine.record.settled),
            count(&engine.record.dropped_unsettled)
        ),
        (0, 1),
        "its cursor is let go unsettled, which aborts the transaction at its owner"
    );
    assert_eq!(
        count(&engine.record.abandoned),
        0,
        "and no separate rollback is waited on"
    );
    assert_eq!(
        engine
            .deadlines_asked
            .load(std::sync::atomic::Ordering::SeqCst),
        1,
        "its end is fixed once, at its receipt"
    );
    let handed = engine.handed.lock().clone();
    assert!(
        matches!(handed.as_slice(), [Some(until)]
            if *until >= sent + TIMEOUT && *until < sent + TIMEOUT + std::time::Duration::from_secs(1)),
        "the engine runs it under that end: {handed:?}"
    );
    drop(op_tx);
    while ev_rx.recv().await.is_some() {}
    run.await.unwrap();
}

/// A transaction's cursor whose settlement waits for another member that
/// says nothing, its wait ended only by the statement's cancel.
struct SilentSettleCursor {
    cancel: CancelFlag,
    entered: mpsc::UnboundedSender<()>,
    left: mpsc::UnboundedSender<()>,
}

impl QueryCursor for SilentSettleCursor {
    fn columns(&self) -> Vec<String> {
        vec!["n".to_string()]
    }
    fn next_batch(&mut self, _max: usize) -> Result<Vec<Vec<Value>>, EngineError> {
        Ok(Vec::new())
    }
    fn stats(&self) -> SessionStats {
        SessionStats::default()
    }
    fn settle(&mut self) -> crate::engine::Settling<'_> {
        let (cancel, entered, left) = (&self.cancel, &self.entered, &self.left);
        crate::engine::Settling::Wait(Box::pin(async move {
            entered.send(()).expect("the test watches the wait");
            cancel.thrown().await;
            left.send(()).expect("the test watches the wait");
            Err(EngineError::internal("the member never answered"))
        }))
    }
}

/// An engine whose transaction statements settle with [`SilentSettleCursor`].
struct SilentSettleEngine {
    entered: mpsc::UnboundedSender<()>,
    left: mpsc::UnboundedSender<()>,
}

impl CursorEngine for SilentSettleEngine {
    fn open_cursor(
        &self,
        _query: &str,
        _params: HashMap<String, Value>,
        transaction: Option<&InTransaction>,
        _settings: &ConnectionSettings,
        _source: Option<&StatementSource>,
        _operation: Option<&OperationDescriptor>,
        cancel: &coordinode_core::budget::CancelFlag,
        _until: Option<std::time::Instant>,
    ) -> Result<Box<dyn QueryCursor>, EngineError> {
        if let Some(transaction) = transaction {
            transaction.admission.admitted();
        }
        Ok(Box::new(SilentSettleCursor {
            cancel: cancel.clone(),
            entered: self.entered.clone(),
            left: self.left.clone(),
        }))
    }

    fn begin_transaction(
        &self,
        _transaction: TransactionId,
        _settings: &ConnectionSettings,
        _operation: Option<&OperationDescriptor>,
        _until: Option<std::time::Instant>,
        _cancel: &CancelFlag,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn commit_transaction(
        &self,
        _transaction: TransactionId,
        _operation: Option<&OperationDescriptor>,
        _expect: &[ExpectedVersion],
        _wait: crate::engine::CommitWait<'_>,
        admission: &AdmissionSignal,
    ) -> Result<CommitReceipt, EngineError> {
        admission.admitted();
        Ok(MOCK_RECEIPT)
    }

    fn rollback_transaction(
        &self,
        _transaction: TransactionId,
        admission: &AdmissionSignal,
    ) -> Result<(), EngineError> {
        admission.admitted();
        Ok(())
    }

    fn abandon_transaction(&self, _transaction: TransactionId) -> Result<(), EngineError> {
        Ok(())
    }
}

/// A transaction's statement waiting, with no time limit, for another
/// member's word on its settlement, its client gone with no Cancel: the
/// stream closing ends the wait as a cancel does, and the statement gives
/// its slot back, rather than waiting on a member that says nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_settlement_wait_ends_when_its_stream_goes_away() {
    let (entered, mut entering) = mpsc::unbounded_channel();
    let (left, mut leaving) = mpsc::unbounded_channel();
    let one = SlotCount::new(1).expect("one slot");
    let slots = CommandSlots::new(one, one, 0);
    let manager = SessionManager::new(
        Arc::new(SilentSettleEngine { entered, left }) as Arc<dyn CursorEngine>,
        Arc::new(SessionRegistry::new()),
    )
    .with_command_slots(slots.clone());
    let (op_tx, op_rx) = mpsc::channel(8);
    let (ev_tx, ev_rx) = mpsc::channel(8);
    let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    op_tx
        .send((
            1,
            SessionOp::Begin {
                transaction: txid(12),
                operation: None,
            },
        ))
        .await
        .unwrap();
    op_tx
        .send((2, statement("write", Some(txid(12)))))
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), entering.recv())
        .await
        .expect("the settlement wait began")
        .expect("entered");

    // The client goes away; no Cancel is sent and the statement has no time
    // limit.
    drop(ev_rx);
    tokio::time::timeout(std::time::Duration::from_secs(5), leaving.recv())
        .await
        .expect("the stream going away ends the settlement wait")
        .expect("left");
    // The session ends once its statements have: the slot is back by then.
    drop(op_tx);
    tokio::time::timeout(std::time::Duration::from_secs(5), run)
        .await
        .expect("the session ends")
        .unwrap();
    assert_eq!(slots.available(), 1, "the statement gave its slot back");
}
