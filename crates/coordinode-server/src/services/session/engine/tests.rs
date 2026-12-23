use super::*;
use coordinode_core::budget::CancelFlag;
use coordinode_session::{SessionEvent, SessionManager, SessionOp};

/// Build a tempdir-backed database seeded with `n` `:Page {k}` nodes, returned
/// behind the shared lock the cursor engine expects.
fn seeded_db(n: i64) -> Arc<RwLock<Database>> {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for k in 0..n {
        db.execute_cypher(&format!("CREATE (n:Page {{k: {k}}})"))
            .expect("seed");
    }
    // Leak the tempdir so the path stays alive for the test's duration; the OS
    // reclaims it on process exit (test-only).
    std::mem::forget(dir);
    Arc::new(RwLock::new(db))
}

impl DatabaseCursorEngine {
    /// An engine over `database`, standalone and with the built-in defaults.
    fn new(database: Arc<RwLock<Database>>) -> Self {
        Self::from_executor(StatementExecutor::new(database))
    }
}

/// The settings of a statement that names none, in a session that set none.
fn unset() -> ConnectionSettings {
    ConnectionSettings::default()
}

/// Drain a cursor in `batch`-sized steps until it returns an empty batch,
/// returning every row in order.
fn drain(cursor: &mut dyn QueryCursor, batch: usize) -> Vec<Vec<Value>> {
    let mut all = Vec::new();
    loop {
        let rows = cursor.next_batch(batch).expect("next_batch");
        if rows.is_empty() {
            break;
        }
        all.extend(rows);
    }
    all
}

#[test]
fn keyset_cursor_drains_every_row_across_small_batches() {
    // A plain label scan routes to the keyset cursor; draining it in batches
    // smaller than the result must still visit every node exactly once, with
    // the column header established before the first batch.
    let engine = DatabaseCursorEngine::new(seeded_db(25));
    let mut cursor = engine
        .open_cursor(
            "MATCH (n:Page) RETURN n.k",
            HashMap::new(),
            None,
            &unset(),
            None,
            None,
            &CancelFlag::new(),
            None,
        )
        .expect("open");

    assert_eq!(cursor.columns(), vec!["n.k".to_string()]);

    let rows = drain(cursor.as_mut(), 4);
    let mut seen: Vec<i64> = rows
        .iter()
        .map(|r| match r.first() {
            Some(Value::Int(v)) => *v,
            other => panic!("unexpected cell: {other:?}"),
        })
        .collect();
    seen.sort_unstable();
    assert_eq!(seen, (0..25).collect::<Vec<_>>(), "every node drained once");
}

#[test]
fn keyset_cursor_with_filter_still_drains_all_matches() {
    // A Filter above the scan keeps the plan keyset-eligible; the cursor must
    // refill across pages (filtered pages yield fewer rows) and return exactly
    // the matching nodes.
    let engine = DatabaseCursorEngine::new(seeded_db(40));
    let mut cursor = engine
        .open_cursor(
            "MATCH (n:Page) WHERE n.k >= 30 RETURN n.k",
            HashMap::new(),
            None,
            &unset(),
            None,
            None,
            &CancelFlag::new(),
            None,
        )
        .expect("open");

    let rows = drain(cursor.as_mut(), 3);
    let mut seen: Vec<i64> = rows
        .iter()
        .map(|r| match r.first() {
            Some(Value::Int(v)) => *v,
            other => panic!("unexpected cell: {other:?}"),
        })
        .collect();
    seen.sort_unstable();
    assert_eq!(
        seen,
        (30..40).collect::<Vec<_>>(),
        "only matches, all of them"
    );
}

#[test]
fn blocking_plan_routes_to_materialize_and_still_returns_all_rows() {
    // ORDER BY blocks keyset paging, so the engine materializes. The cursor
    // protocol is identical from the caller's side: drain still yields every
    // row, here in sorted order.
    let engine = DatabaseCursorEngine::new(seeded_db(10));
    let mut cursor = engine
        .open_cursor(
            "MATCH (n:Page) RETURN n.k ORDER BY n.k",
            HashMap::new(),
            None,
            &unset(),
            None,
            None,
            &CancelFlag::new(),
            None,
        )
        .expect("open");

    let rows = drain(cursor.as_mut(), 4);
    let ordered: Vec<i64> = rows
        .iter()
        .map(|r| match r.first() {
            Some(Value::Int(v)) => *v,
            other => panic!("unexpected cell: {other:?}"),
        })
        .collect();
    assert_eq!(ordered, (0..10).collect::<Vec<_>>(), "sorted, complete");
}

/// A statement whose cancel switch is thrown does not run: the session's
/// Cancel answers it with CANCELLED, in an interactive transaction too.
#[test]
fn a_cancelled_statement_answers_with_a_cancellation() {
    let engine = DatabaseCursorEngine::new(seeded_db(3));
    let cancelled = CancelFlag::new();
    cancelled.cancel();
    let refused = engine
        .open_cursor(
            "MATCH (n:Page) RETURN n.k ORDER BY n.k",
            HashMap::new(),
            None,
            &unset(),
            None,
            None,
            &cancelled,
            None,
        )
        .err()
        .expect("cancelled");
    assert_eq!(refused.0.code, coordinode_session::ErrorCode::Cancelled);

    let id = coordinode_embed::db::draw_transaction_id();
    engine
        .begin_transaction(
            id,
            &unset(),
            None,
            None,
            &coordinode_core::budget::CancelFlag::new(),
        )
        .expect("begin");
    let transaction = coordinode_session::InTransaction {
        id,
        start: None,
        for_update: false,
    };
    let refused = engine
        .open_cursor(
            "CREATE (:Page {k: 99})",
            HashMap::new(),
            Some(&transaction),
            &unset(),
            None,
            None,
            &cancelled,
            None,
        )
        .err()
        .expect("cancelled in a transaction");
    assert_eq!(refused.0.code, coordinode_session::ErrorCode::Cancelled);
}

/// A cursor over a vector ranking, opened in a transaction, keeps the ranking
/// of the moment it opened: the transaction's later changes put in a new
/// winner, move a row the cursor has not returned yet and delete another, and
/// the cursor still returns both where they were. The transaction's next
/// statement ranks the changes; after a rollback nothing of them is left.
#[test]
fn a_cursor_keeps_its_ranking_past_later_changes_of_its_transaction() {
    let database = seeded_db(0);
    {
        let mut db = database.write();
        db.execute_cypher(r#"CREATE VECTOR INDEX near ON :Spot(vec) OPTIONS {metric: "l2"}"#)
            .expect("create l2 index");
        // `[1, y, 0]` lies at distance y from the query.
        for (name, y) in [("a", "1.0"), ("b", "2.0"), ("c", "3.0"), ("d", "4.0")] {
            db.execute_cypher(&format!(
                "CREATE (:Spot {{name: '{name}', vec: [1.0, {y}, 0.0]}})"
            ))
            .expect("seed");
        }
    }
    let engine = DatabaseCursorEngine::new(database);
    let id = coordinode_embed::db::draw_transaction_id();
    engine
        .begin_transaction(id, &unset(), None, None, &CancelFlag::new())
        .expect("begin");
    let transaction = coordinode_session::InTransaction {
        id,
        start: None,
        for_update: false,
    };
    let open = |query: &str, transaction: Option<&coordinode_session::InTransaction>| {
        engine
            .open_cursor(
                query,
                HashMap::new(),
                transaction,
                &unset(),
                None,
                None,
                &CancelFlag::new(),
                None,
            )
            .expect("open")
    };
    // Each write returns the name of the one row it wrote.
    let change = |query: &str, name: &str| {
        assert_eq!(
            drain(open(query, Some(&transaction)).as_mut(), 8),
            [[Value::String(name.into())]],
            "{query}"
        );
    };
    let nearest = "MATCH (n:Spot) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
                   ORDER BY d LIMIT 4 RETURN n.name AS name, d";
    let in_columns = |rows: &[(&str, f64)]| -> Vec<Vec<Value>> {
        rows.iter()
            .map(|(name, d)| vec![Value::Float(*d), Value::String((*name).into())])
            .collect()
    };

    change(
        "CREATE (n:Spot {name: 'own', vec: [1.0, 0.5, 0.0]}) RETURN n.name AS name",
        "own",
    );
    let mut cursor = open(nearest, Some(&transaction));
    assert_eq!(cursor.columns(), ["d", "name"]);
    assert_eq!(
        cursor.next_batch(1).expect("the first row"),
        in_columns(&[("own", 0.5)])
    );

    change(
        "CREATE (n:Spot {name: 'later', vec: [1.0, 0.25, 0.0]}) RETURN n.name AS name",
        "later",
    );
    change(
        "MATCH (n:Spot {name: 'a'}) SET n.vec = [1.0, 5.0, 0.0] RETURN n.name AS name",
        "a",
    );
    // The name is taken before the node is gone.
    change(
        "MATCH (n:Spot {name: 'b'}) WITH n, n.name AS name DELETE n RETURN name",
        "b",
    );

    assert_eq!(
        drain(cursor.as_mut(), 1),
        in_columns(&[("a", 1.0), ("b", 2.0), ("c", 3.0)]),
        "the rest of the open cursor"
    );
    assert_eq!(
        drain(open(nearest, Some(&transaction)).as_mut(), 1),
        in_columns(&[("later", 0.25), ("own", 0.5), ("c", 3.0), ("d", 4.0)]),
        "the next statement"
    );
    engine.rollback_transaction(id).expect("rollback");
    assert_eq!(
        drain(open(nearest, None).as_mut(), 1),
        in_columns(&[("a", 1.0), ("b", 2.0), ("c", 3.0), ("d", 4.0)]),
        "after the rollback"
    );
}

#[test]
fn keyset_cursor_empty_label_yields_no_rows() {
    let engine = DatabaseCursorEngine::new(seeded_db(0));
    let mut cursor = engine
        .open_cursor(
            "MATCH (n:Page) RETURN n.k",
            HashMap::new(),
            None,
            &unset(),
            None,
            None,
            &CancelFlag::new(),
            None,
        )
        .expect("open");
    assert!(cursor.next_batch(8).expect("batch").is_empty());
}

// ----- integration: real engine driven through the session core -----

/// Run one `Execute` op through the full session core (`SessionManager::run` →
/// `dispatch` → real `DatabaseCursorEngine` → keyset cursor paging) and collect
/// the events it streams back. This exercises the production composition the
/// gRPC binding wires up, minus the transport.
async fn run_execute(engine: DatabaseCursorEngine, query: &str) -> Vec<SessionEvent> {
    run_execute_with(engine, query, unset()).await
}

/// [`run_execute`] for a statement under `settings`.
async fn run_execute_with(
    engine: DatabaseCursorEngine,
    query: &str,
    settings: ConnectionSettings,
) -> Vec<SessionEvent> {
    use tokio::sync::mpsc;

    let registry = Arc::new(coordinode_session::SessionRegistry::new());
    let manager = SessionManager::new(Arc::new(engine), registry);
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let handle = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));

    op_tx
        .send((
            1,
            SessionOp::Execute {
                query: query.to_string(),
                params: HashMap::new(),
                transaction: None,
                settings,
                source: None,
                operation: None,
                for_update: false,
            },
        ))
        .await
        .expect("send");
    drop(op_tx);

    let mut events = Vec::new();
    while let Some((_request_id, event)) = ev_rx.recv().await {
        events.push(event);
    }
    handle.await.expect("session task");
    events
}

/// The boundary between running a statement and delivering its answer. A
/// transaction's write ran to its end on this member, its rows held in
/// memory; its client stops reading them past the statement's time. The
/// answer ends with the original cause, DEADLINE_EXCEEDED, after part of its
/// rows, and the stream then goes away. Neither abandons the transaction:
/// the statement ran, and only its answer was lost. The client that lost it
/// does not continue; a command that reaches the transaction another way,
/// here a commit on another stream, is not undone by that loss, and the
/// write is committed once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_write_whose_answer_is_lost_after_it_ran_stays_in_its_transaction() {
    use tokio::sync::mpsc;

    const ROWS: usize = 8 * 1024;
    // The statement's time covers running the write as well as answering, so
    // it must outlast the run on the slowest host; the answer, held back by a
    // client that stops reading, outlasts it whatever the host.
    const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);
    let database = seeded_db(0);
    let registry = Arc::new(coordinode_session::SessionRegistry::new());
    let manager = SessionManager::new(
        Arc::new(DatabaseCursorEngine::new(Arc::clone(&database))),
        registry,
    );
    let (op_tx, op_rx) = mpsc::channel(8);
    // Room for two events, the cursor's opening and its first rows: a
    // client that does not read holds the answer back there.
    let (ev_tx, mut ev_rx) = mpsc::channel(2);
    let handle = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    let transaction = coordinode_embed::db::draw_transaction_id();

    op_tx
        .send((
            1,
            SessionOp::Begin {
                transaction,
                operation: None,
            },
        ))
        .await
        .expect("send");
    let sent = std::time::Instant::now();
    op_tx
        .send((
            2,
            SessionOp::Execute {
                query: format!(
                    "CREATE (n:CutTx {{k: 1}}) WITH n UNWIND range(1, {ROWS}) AS i RETURN i"
                ),
                params: HashMap::new(),
                transaction: Some(transaction),
                settings: ConnectionSettings {
                    statement_timeout: Some(
                        coordinode_core::txn::command::StatementTimeout::Limit(TIMEOUT),
                    ),
                    ..ConnectionSettings::default()
                },
                source: None,
                operation: None,
                for_update: false,
            },
        ))
        .await
        .expect("send");
    // Its first rows show the write ran to its end within its time and its
    // answer began.
    let mut rows = tokio::time::timeout(2 * TIMEOUT, async {
        loop {
            match ev_rx.recv().await.expect("an event") {
                (2, SessionEvent::Rows { rows: batch }) => return batch.len(),
                (2, event @ (SessionEvent::CursorEnd { .. } | SessionEvent::Error(_))) => {
                    panic!("the write never answered within its time: {event:?}")
                }
                _ => {}
            }
        }
    })
    .await
    .expect("its first rows");
    // The client stops reading; the statement's time runs out while the rest
    // of its answer waits for room.
    tokio::time::sleep_until(tokio::time::Instant::from_std(
        sent + TIMEOUT + std::time::Duration::from_millis(200),
    ))
    .await;

    let last = tokio::time::timeout(std::time::Duration::from_secs(10), async {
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
        matches!(&last, SessionEvent::Error(failure)
            if failure.code == coordinode_session::ErrorCode::DeadlineExceeded),
        "cut by its time after {rows} of {ROWS} rows: {last:?}"
    );
    assert!(
        rows > 0 && rows < ROWS,
        "it ran, and its answer was cut: {rows} of {ROWS}"
    );
    // The stream that lost the answer goes away.
    drop(op_tx);
    while ev_rx.recv().await.is_some() {}
    handle.await.expect("session task");

    let mut other = TestStream::open(&manager, 8);
    other.send(3, commit(transaction)).await;
    let (_, committed) = other.terminals(&[3]).await.remove(&3).expect("the commit");
    assert!(
        matches!(committed, SessionEvent::Committed { .. }),
        "the transaction is still open, so its commit goes through: {committed:?}"
    );
    let written = database
        .write()
        .execute_cypher("MATCH (n:CutTx) RETURN n.k AS k")
        .expect("read")
        .len();
    assert_eq!(written, 1, "the write is committed once");
    other.close().await;
}

/// One session stream driven by a test: its commands in, its events out.
struct TestStream {
    ops: tokio::sync::mpsc::Sender<(u64, SessionOp)>,
    events: tokio::sync::mpsc::Receiver<(u64, SessionEvent)>,
    run: tokio::task::JoinHandle<()>,
}

impl TestStream {
    /// A stream of `manager` whose client has room for `room` events.
    fn open(manager: &SessionManager, room: usize) -> Self {
        let (ops, op_rx) = tokio::sync::mpsc::channel(8);
        let (ev_tx, events) = tokio::sync::mpsc::channel(room);
        let run = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
        Self { ops, events, run }
    }

    async fn send(&self, request_id: u64, op: SessionOp) {
        self.ops.send((request_id, op)).await.expect("send");
    }

    /// Read until each of `requests` has its terminal event, in whatever
    /// order they come; rows of each are counted on the way.
    async fn terminals(&mut self, requests: &[u64]) -> HashMap<u64, (usize, SessionEvent)> {
        let mut rows: HashMap<u64, usize> = HashMap::new();
        let mut ended = HashMap::new();
        tokio::time::timeout(std::time::Duration::from_secs(20), async {
            while ended.len() < requests.len() {
                let (request, event) = self.events.recv().await.expect("an event");
                if !requests.contains(&request) {
                    continue;
                }
                match event {
                    SessionEvent::Rows { rows: batch } => {
                        *rows.entry(request).or_default() += batch.len();
                    }
                    SessionEvent::CursorOpen { .. } => {}
                    terminal => {
                        let seen = rows.get(&request).copied().unwrap_or(0);
                        ended.insert(request, (seen, terminal));
                    }
                }
            }
        })
        .await
        .expect("every request answered");
        ended
    }

    async fn close(mut self) {
        drop(self.ops);
        while self.events.recv().await.is_some() {}
        self.run.await.expect("session task");
    }
}

#[tokio::test]
async fn session_core_streams_keyset_cursor_open_rows_end() {
    // The real keyset cursor, driven through the session core, must stream a
    // CursorOpen (with the column header), one or more Rows batches covering
    // every node, then CursorEnd. The result spans many internal pages
    // (KEYSET_PAGE) but the protocol is identical to a small one.
    let events = run_execute(
        DatabaseCursorEngine::new(seeded_db(50)),
        "MATCH (n:Page) RETURN n.k",
    )
    .await;

    let mut iter = events.iter();
    match iter.next() {
        Some(SessionEvent::CursorOpen { columns }) => {
            assert_eq!(columns.as_slice(), ["n.k".to_string()]);
        }
        other => panic!("expected CursorOpen first, got {other:?}"),
    }

    let mut seen: Vec<i64> = Vec::new();
    let mut ended = false;
    for event in iter {
        match event {
            SessionEvent::Rows { rows } => {
                for row in rows {
                    match row.first() {
                        Some(Value::Int(v)) => seen.push(*v),
                        other => panic!("unexpected cell: {other:?}"),
                    }
                }
            }
            SessionEvent::CursorEnd { .. } => {
                ended = true;
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert!(ended, "stream must terminate with CursorEnd");
    seen.sort_unstable();
    assert_eq!(
        seen,
        (0..50).collect::<Vec<_>>(),
        "every node streamed once"
    );
}

/// Two relationships of one pair, told apart by their identifiers alone, come
/// whole where a portion of the answer ends between them: neither is lost,
/// repeated or given the other's identifier.
#[tokio::test]
async fn relationships_of_one_pair_come_whole_across_a_portion_boundary() {
    // The session's portion, after which the next one starts.
    const PORTION: usize = 1024;
    let ids: [&[u8]; 2] = [&[0, 0xff, 1], &[0, 0xff, 2]];
    let database = seeded_db(0);
    {
        let mut db = database.write();
        for statement in [
            "CREATE EDGE TYPE CITES WITH (fact_id: BINARY NOT NULL, weight: INT) \
             DISCRIMINATED BY (fact_id)",
            "CREATE (:S), (:T)",
        ] {
            db.execute_cypher(statement).expect("seed");
        }
        for (weight, id) in ids.iter().enumerate() {
            let params = HashMap::from([
                ("id".to_string(), Value::Binary(id.to_vec())),
                ("weight".to_string(), Value::Int(weight as i64)),
            ]);
            db.execute_cypher_with_params(
                "MATCH (s:S), (t:T) CREATE (s)-[:CITES {fact_id: $id, weight: $weight}]->(t)",
                params,
            )
            .expect("cite");
        }
    }
    // Both relationships for every `i`, but for the very first row: an odd
    // place in the answer is the second one's, and the portion ends before it.
    let repeats = PORTION / 2 + 1;
    let expected: Vec<Vec<Value>> = (1..=repeats)
        .flat_map(|i| ids.map(|id| vec![Value::Int(i as i64), Value::Binary(id.to_vec())]))
        .skip(1)
        .collect();
    let events = run_execute(
        DatabaseCursorEngine::new(database),
        &format!(
            "UNWIND range(1, {repeats}) AS i MATCH (:S)-[r:CITES]->(:T) \
             WITH i, r.fact_id AS id, r.weight AS weight ORDER BY i, weight SKIP 1 \
             RETURN i, id"
        ),
    )
    .await;

    let mut portions = Vec::new();
    for event in events {
        match event {
            SessionEvent::Rows { rows } => portions.push(rows),
            SessionEvent::CursorOpen { columns } => assert_eq!(columns, ["i", "id"]),
            SessionEvent::CursorEnd { .. } => {}
            other => panic!("unexpected event: {other:?}"),
        }
    }
    let sizes: Vec<usize> = portions.iter().map(Vec::len).collect();
    assert_eq!(sizes, [PORTION, 1], "the last pair is parted");
    assert_eq!(portions.concat(), expected);
}

#[tokio::test]
async fn session_core_streams_empty_keyset_result_without_rows() {
    let events = run_execute(
        DatabaseCursorEngine::new(seeded_db(0)),
        "MATCH (n:Page) RETURN n.k",
    )
    .await;
    assert!(
        matches!(
            events.as_slice(),
            [
                SessionEvent::CursorOpen { .. },
                SessionEvent::CursorEnd { .. }
            ]
        ),
        "empty result is open-then-end, no Rows: {events:?}"
    );
}

#[tokio::test]
async fn session_core_surfaces_a_query_error() {
    // A semantically invalid query fails at open_cursor; the session core must
    // surface a single Error event rather than a partial cursor stream.

    let events = run_execute(
        DatabaseCursorEngine::new(seeded_db(1)),
        "MATCH (n) RETURN undefined_var",
    )
    .await;
    // The class is the one the unary path answers with for the same query: a
    // fault in the request, not in the server.
    let expected = crate::services::cypher::db_error_to_status(
        seeded_db(1)
            .read()
            .execute_cypher_shared("MATCH (n) RETURN undefined_var", None, None, None, None)
            .expect_err("the query is invalid"),
    );
    match events.as_slice() {
        [SessionEvent::Error(failure)] => {
            assert_ne!(failure.code, coordinode_session::ErrorCode::Internal);
            assert_eq!(failure.code, super::super::failure(&expected).code);
            assert_eq!(failure.details, expected.details());
        }
        other => panic!("expected a single Error, got {other:?}"),
    }
}

/// A session statement's source reaches the advisor as a unary statement's
/// metadata does: counted at its file, line and function, with the
/// application its session named, and a Windows path read as the same file
/// written with `/`. Before, the session recorded nothing for the advisor.
#[test]
fn a_session_statement_is_counted_where_it_was_issued() {
    let database = seeded_db(1);
    let engine = DatabaseCursorEngine::new(Arc::clone(&database));
    let source = StatementSource {
        file: "src\\pay.rs".to_string(),
        line: 12,
        function: "charge".to_string(),
        app: "billing".to_string(),
        version: "1.2".to_string(),
    };
    for query in ["MATCH (n:Page) RETURN n.k", "RETURN 1 AS one"] {
        let mut cursor = engine
            .open_cursor(
                query,
                HashMap::new(),
                None,
                &unset(),
                Some(&source),
                None,
                &CancelFlag::new(),
                None,
            )
            .expect("open");
        drain(cursor.as_mut(), 8);
    }

    // The seeding statements are recorded too, without a call site.
    let top: Vec<_> = database
        .read()
        .query_registry()
        .top_by_count(10)
        .into_iter()
        .filter(|e| !e.sources.is_empty())
        .collect();
    assert_eq!(
        top.len(),
        2,
        "the keyset and the materialized path both count"
    );
    for entry in &top {
        assert_eq!(
            entry.count, 1,
            "{}: one run, recorded once",
            entry.canonical_query
        );
        let src = &entry.sources[0];
        assert_eq!(src.file, "src/pay.rs");
        assert_eq!(src.line, 12);
        assert_eq!(src.function, "charge");
        assert_eq!(src.app, "billing");
    }
}

/// A cursor read over several pages is one execution for the advisor: it is
/// recorded once, when read to its end, at the client's call site, with the
/// engine time of all its pages and not the client's pauses between them. A
/// cursor dropped before its end is not recorded, nor any cursor opened
/// while the database records nothing.
#[test]
fn a_cursor_over_pages_is_recorded_once_when_read_to_its_end() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("UNWIND range(0, 2999) AS k CREATE (:Page {k: k})")
        .expect("seed");
    let database = Arc::new(RwLock::new(db));
    let engine = DatabaseCursorEngine::new(Arc::clone(&database));
    let source = StatementSource {
        file: "src/report.rs".to_string(),
        line: 7,
        function: "export".to_string(),
        app: "reports".to_string(),
        version: "1".to_string(),
    };
    let open = |query: &str| {
        engine
            .open_cursor(
                query,
                HashMap::new(),
                None,
                &unset(),
                Some(&source),
                None,
                &CancelFlag::new(),
                None,
            )
            .expect("open")
    };
    let recorded = |canonical_has: &str| {
        database
            .read()
            .query_registry()
            .top_by_count(10)
            .into_iter()
            .find(|e| e.canonical_query.contains(canonical_has))
    };

    // Dropped after its first batch: not an execution.
    let mut cursor = open("MATCH (n:Page) WHERE n.k >= 0 RETURN n.k");
    assert!(!cursor.next_batch(10).expect("batch").is_empty());
    drop(cursor);
    assert!(
        recorded(">=").is_none(),
        "a cursor abandoned before its end was recorded"
    );

    // Three pages, with a pause between batches the client takes.
    // Timed from before the open, which reads the first page.
    let started = std::time::Instant::now();
    let mut cursor = open("MATCH (n:Page) RETURN n.k");
    let mut rows = 0;
    let mut paused = std::time::Duration::ZERO;
    loop {
        let batch = cursor.next_batch(1000).expect("batch");
        if batch.is_empty() {
            break;
        }
        rows += batch.len();
        let pause = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(20));
        paused += pause.elapsed();
    }
    let elapsed = started.elapsed();
    assert_eq!(rows, 3000);
    let entry = recorded("RETURN n.k").expect("the cursor was recorded");
    assert_eq!(entry.count, 1, "three pages are one execution");
    assert_eq!(entry.sources.len(), 1);
    assert_eq!(entry.sources[0].file, "src/report.rs");
    assert!(entry.max_time_us > 0, "the pages' engine time");
    // The engine time fits in what the client did not spend pausing.
    assert!(
        u128::from(entry.max_time_us) <= (elapsed - paused).as_micros(),
        "the client's pauses were counted: {} us recorded, {} us outside {} us of pauses",
        entry.max_time_us,
        (elapsed - paused).as_micros(),
        paused.as_micros()
    );

    // Off: a cursor read to its end is not recorded either.
    database.read().set_auto_advisory(false);
    drain(open("MATCH (n:Page) RETURN n.k").as_mut(), 1000);
    let entry = recorded("RETURN n.k").expect("kept");
    assert_eq!(
        entry.count, 1,
        "recorded while the database records nothing"
    );
}

/// A Cypher SET on a session changes that session's settings: the session
/// reports the new setting, and the database's own, which every other client
/// reads, stays as it was. Before, it changed the database for all clients.
#[tokio::test]
async fn a_cypher_set_changes_its_session_not_the_database() {
    use coordinode_core::graph::types::VectorConsistencyMode;
    use tokio::sync::mpsc;

    let database = seeded_db(0);
    let registry = Arc::new(coordinode_session::SessionRegistry::new());
    let manager = SessionManager::new(
        Arc::new(DatabaseCursorEngine::new(Arc::clone(&database))),
        registry,
    );
    let (op_tx, op_rx) = mpsc::channel(8);
    let (ev_tx, mut ev_rx) = mpsc::channel(8);
    let handle = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    op_tx
        .send((
            1,
            SessionOp::Execute {
                query: "SET vector_consistency = 'exact'".to_string(),
                params: HashMap::new(),
                transaction: None,
                settings: unset(),
                source: None,
                operation: None,
                for_update: false,
            },
        ))
        .await
        .expect("send");
    op_tx
        .send((2, SessionOp::Configure(unset())))
        .await
        .expect("send");
    drop(op_tx);

    let mut status = None;
    while let Some((request_id, event)) = ev_rx.recv().await {
        if let (2, SessionEvent::ConnectionStatus { settings, .. }) = (request_id, event) {
            status = Some(settings);
        }
    }
    handle.await.expect("session task");
    assert_eq!(
        status.expect("a status").vector_consistency,
        Some(VectorConsistencyMode::Exact),
        "the session holds the setting"
    );
    assert_eq!(
        database.read().vector_consistency(),
        VectorConsistencyMode::default(),
        "the database's own setting is untouched"
    );
}

/// A session statement is checked with the settings it runs under, as a unary
/// one is: a causal write under a concern that can be lost is refused before
/// anything is written, and the same write under the majority default runs.
/// Before, the session ran every statement on the defaults and never looked.
#[tokio::test]
async fn a_session_write_is_checked_with_its_settings() {
    use coordinode_core::txn::write_concern::WriteConcern;

    let database = seeded_db(0);
    let causal = |write_concern| ConnectionSettings {
        read_concern: Some(2), // MAJORITY
        after_ts: Some(1),
        write_concern,
        ..unset()
    };

    let events = run_execute_with(
        DatabaseCursorEngine::new(Arc::clone(&database)),
        "CREATE (:Causal)",
        causal(Some(WriteConcern::w1())),
    )
    .await;
    match events.as_slice() {
        [SessionEvent::Error(failure)] => {
            assert_eq!(
                failure.code,
                coordinode_session::ErrorCode::FailedPrecondition
            );
            assert!(failure.message.contains("writeConcern"), "{failure:?}");
        }
        other => panic!("expected the write refused, got {other:?}"),
    }
    let count = |db: &Arc<RwLock<Database>>| {
        db.write()
            .execute_cypher("MATCH (n:Causal) RETURN count(n) AS c")
            .expect("count")[0]
            .get("c")
            .cloned()
    };
    assert_eq!(count(&database), Some(Value::Int(0)), "nothing was written");

    let events = run_execute_with(
        DatabaseCursorEngine::new(Arc::clone(&database)),
        "CREATE (:Causal)",
        causal(None),
    )
    .await;
    assert!(
        matches!(events.last(), Some(SessionEvent::CursorEnd { .. })),
        "{events:?}"
    );
    assert_eq!(count(&database), Some(Value::Int(1)));
}

/// A session statement passed to the leader stops waiting when its Cancel is
/// thrown: the call to the leader is dropped, which cancels the leader's
/// statement, and the session answers CANCELLED. Before, the session waited
/// for the leader's whole answer whatever the client asked. The leader here
/// accepts the connection and never answers, so only the Cancel ends it.
#[tokio::test(flavor = "multi_thread")]
async fn a_cancel_stops_a_statement_waiting_on_the_leader() {
    use coordinode_raft::cluster::RaftNode;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };

    let silent = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let silent_addr = silent.local_addr().expect("addr");
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((stream, _)) = silent.accept().await {
            held.push(stream);
        }
    });

    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let storage = Arc::new(
        coordinode_storage::engine::core::StorageEngine::open_with_oracle(
            &config,
            Arc::clone(&oracle),
        )
        .expect("engine"),
    );
    let (node, _handler) = RaftNode::open_cluster_embedded(
        1,
        Arc::clone(&storage),
        silent_addr.to_string(),
        coordinode_test_fixtures::TestPki::new().connections(1),
    )
    .await
    .expect("raft");
    let node = Arc::new(node);
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    let pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline> = Arc::new(
        coordinode_raft::proposal::RaftProposalPipeline::new(Arc::clone(node.raft())),
    );
    let database = Database::from_engine(dir.path(), storage, oracle, pipeline).expect("db");
    let engine = Arc::new(DatabaseCursorEngine::from_executor(
        StatementExecutor::new(Arc::new(RwLock::new(database))).with_raft_node(Arc::clone(&node)),
    ));

    let cancel = CancelFlag::new();
    let waiting = {
        let engine = Arc::clone(&engine);
        let cancel = cancel.clone();
        tokio::task::spawn_blocking(move || {
            let statement = engine.autonomous(
                "RETURN 1 AS one",
                None,
                &crate::services::statement::Requested::default(),
                None,
            );
            engine.routed(1, statement, &cancel, true).err()
        })
    };
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(!waiting.is_finished(), "the leader has not answered");
    cancel.cancel();
    let refused = tokio::time::timeout(std::time::Duration::from_secs(10), waiting)
        .await
        .expect("answered once cancelled")
        .expect("task")
        .expect("refused");
    assert_eq!(refused.0.code, coordinode_session::ErrorCode::Cancelled);

    node.shutdown().await.expect("shutdown");
}

/// In a cluster a session statement goes through the read fence with the
/// preference it runs under, and its statistics say where it was served: a
/// SECONDARY read is refused on the leader, a default one is served there,
/// with the applied index a causal client continues from.
#[tokio::test(flavor = "multi_thread")]
async fn a_session_read_is_fenced_and_says_where_it_was_served() {
    let (executor, node, _dir) = crate::services::statement::tests::raft().await;

    let events = run_execute_with(
        DatabaseCursorEngine::from_executor(executor.clone()),
        "RETURN 1 AS one",
        ConnectionSettings {
            read_preference: Some(3), // SECONDARY
            ..unset()
        },
    )
    .await;
    match events.as_slice() {
        [SessionEvent::Error(failure)] => assert_eq!(
            failure.code,
            coordinode_session::ErrorCode::FailedPrecondition
        ),
        other => panic!("expected the secondary read refused, got {other:?}"),
    }

    let events = run_execute_with(
        DatabaseCursorEngine::from_executor(executor),
        "RETURN 1 AS one",
        unset(),
    )
    .await;
    match events.last() {
        Some(SessionEvent::CursorEnd { stats }) => {
            assert!(stats.served_by_leader, "{stats:?}");
            // A read reports the time it read at, and no log position.
            assert!(stats.receipt.operation_time > 0, "{stats:?}");
            assert!(stats.receipt.position.is_none(), "{stats:?}");
        }
        other => panic!("expected the read served, got {other:?}"),
    }

    node.shutdown().await.expect("shutdown");
}

/// A session is driven one request at a time: each op is sent and every event
/// up to the one that ends it is collected before the next.
struct Driver {
    ops: tokio::sync::mpsc::Sender<(u64, SessionOp)>,
    events: tokio::sync::mpsc::Receiver<(u64, SessionEvent)>,
    next_id: u64,
}

impl Driver {
    fn open(engine: DatabaseCursorEngine) -> Self {
        Self::open_shared(Arc::new(engine))
    }

    /// A session over `engine`, which other sessions may share: the streams
    /// of one client reaching the same server.
    fn open_shared(engine: Arc<DatabaseCursorEngine>) -> Self {
        let registry = Arc::new(coordinode_session::SessionRegistry::new());
        let manager = SessionManager::new(engine, registry);
        let (ops, op_rx) = tokio::sync::mpsc::channel(8);
        let (ev_tx, events) = tokio::sync::mpsc::channel(64);
        tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
        Self {
            ops,
            events,
            next_id: 1,
        }
    }

    /// Begin a transaction under a newly drawn ID, as a client does: the
    /// Begin is not answered when it opens, and the transaction's next
    /// command waits for it on the session.
    async fn begin(&mut self) -> TransactionId {
        let transaction = coordinode_embed::db::draw_transaction_id();
        self.begin_with(transaction, None).await;
        transaction
    }

    /// Begin `transaction` carrying out `operation`; nothing answers it.
    async fn begin_with(
        &mut self,
        transaction: TransactionId,
        operation: Option<coordinode_embed::operation::OperationDescriptor>,
    ) {
        let id = self.next_id;
        self.next_id += 1;
        self.ops
            .send((
                id,
                SessionOp::Begin {
                    transaction,
                    operation,
                },
            ))
            .await
            .expect("send");
    }

    /// Change the session's settings and wait for the status confirming it.
    async fn send_configure(&mut self, change: ConnectionSettings) {
        let id = self.next_id;
        self.next_id += 1;
        self.ops
            .send((id, SessionOp::Configure(change)))
            .await
            .expect("send");
        loop {
            let received =
                tokio::time::timeout(std::time::Duration::from_secs(30), self.events.recv()).await;
            match received {
                Ok(Some((got, SessionEvent::ConnectionStatus { .. }))) if got == id => return,
                Ok(Some(_)) => {}
                other => panic!("the Configure was not confirmed: {other:?}"),
            }
        }
    }

    /// Send `op` and collect its answer; a request left unanswered fails the
    /// test naming it rather than hanging the run.
    async fn send(&mut self, op: SessionOp) -> Vec<SessionEvent> {
        let id = self.next_id;
        self.next_id += 1;
        let asked = format!("{op:?}");
        self.ops.send((id, op)).await.expect("send");
        let mut out = Vec::new();
        loop {
            let received =
                tokio::time::timeout(std::time::Duration::from_secs(30), self.events.recv()).await;
            let Ok(next) = received else {
                panic!("request {id} unanswered after 30 s: {asked}; got so far {out:?}");
            };
            let Some((request_id, event)) = next else {
                break;
            };
            if request_id != id {
                continue;
            }
            let last = matches!(
                event,
                SessionEvent::CursorEnd { .. }
                    | SessionEvent::Error(_)
                    | SessionEvent::Committed { .. }
            );
            out.push(event);
            if last {
                return out;
            }
        }
        panic!("the session ended before request {id} was answered: {out:?}");
    }

    /// Send every op of `ops` without waiting between them, as a pipelining
    /// client does, and collect each one's answer.
    async fn send_all(&mut self, ops: Vec<SessionOp>) -> Vec<Vec<SessionEvent>> {
        let first = self.next_id;
        for op in ops {
            let id = self.next_id;
            self.next_id += 1;
            self.ops.send((id, op)).await.expect("send");
        }
        let count = (self.next_id - first) as usize;
        let mut answers: Vec<Vec<SessionEvent>> = vec![Vec::new(); count];
        let mut open = count;
        while open > 0 {
            let received =
                tokio::time::timeout(std::time::Duration::from_secs(30), self.events.recv()).await;
            let Ok(Some((request_id, event))) = received else {
                panic!("requests unanswered after 30 s: {answers:?}");
            };
            let Some(slot) = request_id
                .checked_sub(first)
                .and_then(|i| answers.get_mut(i as usize))
            else {
                continue;
            };
            let last = matches!(
                event,
                SessionEvent::CursorEnd { .. }
                    | SessionEvent::Error(_)
                    | SessionEvent::Committed { .. }
            );
            slot.push(event);
            if last {
                open -= 1;
            }
        }
        answers
    }

    async fn execute(
        &mut self,
        query: &str,
        transaction: Option<TransactionId>,
        operation: Option<coordinode_embed::operation::OperationDescriptor>,
    ) -> Vec<SessionEvent> {
        self.send(statement(query, transaction, operation)).await
    }
}

/// A statement as a session sends it, naming no settings of its own.
fn statement(
    query: &str,
    transaction: Option<TransactionId>,
    operation: Option<coordinode_embed::operation::OperationDescriptor>,
) -> SessionOp {
    SessionOp::Execute {
        query: query.to_string(),
        params: HashMap::new(),
        transaction,
        settings: unset(),
        source: None,
        operation,
        for_update: false,
    }
}

/// A commit as a session sends it.
fn commit(transaction: TransactionId) -> SessionOp {
    SessionOp::Commit {
        transaction,
        operation: None,
        expect: Vec::new(),
        overlap_wait: None,
    }
}

/// The single row's single value a statement answered with.
fn only_value(events: &[SessionEvent]) -> Value {
    let rows: Vec<&Vec<Value>> = events
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Rows { rows } => Some(rows),
            _ => None,
        })
        .flatten()
        .collect();
    match rows.as_slice() {
        [row] => row[0].clone(),
        other => panic!("expected one row, got {other:?} from {events:?}"),
    }
}

/// A transaction outlives the stream that began it: closing that stream
/// between commands rolls nothing back, and another stream continues it by
/// its ID, with the same pinned view and its own writes, then commits it.
#[tokio::test(flavor = "multi_thread")]
async fn a_transaction_continues_on_another_stream_after_the_first_closes() {
    let database = seeded_db(0);
    let engine = Arc::new(DatabaseCursorEngine::new(Arc::clone(&database)));

    let mut first = Driver::open_shared(Arc::clone(&engine));
    let transaction = first.begin().await;
    let wrote = first
        .execute("CREATE (:Moved {k: 1})", Some(transaction), None)
        .await;
    assert!(
        matches!(wrote.last(), Some(SessionEvent::CursorEnd { .. })),
        "{wrote:?}"
    );
    // A write committed elsewhere after BEGIN is outside the pinned view.
    database
        .write()
        .execute_cypher("CREATE (:Moved {k: 2})")
        .expect("a later write");
    drop(first);

    let mut second = Driver::open_shared(engine);
    let seen = second
        .execute(
            "MATCH (n:Moved) RETURN count(n) AS c",
            Some(transaction),
            None,
        )
        .await;
    assert_eq!(
        only_value(&seen),
        Value::Int(1),
        "its own write, and not the one committed after it began"
    );
    let committed = second.send(commit(transaction)).await;
    assert!(
        matches!(committed.as_slice(), [SessionEvent::Committed { .. }]),
        "{committed:?}"
    );
    drop(second);

    let rows = database
        .write()
        .execute_cypher("MATCH (n:Moved) RETURN n.k AS k")
        .expect("read");
    assert_eq!(rows.len(), 2, "the transaction's write and the later one");
}

/// `database` with one `:Page` node, and a session on it acting as `subject`,
/// which holds `role` on its namespace, or no right at all.
fn session_of(
    subject: &str,
    role: Option<coordinode_embed::db::NamespaceRole>,
) -> (Arc<RwLock<Database>>, Driver) {
    use coordinode_core::txn::command::Principal;
    use coordinode_embed::db::{AccessChange, GranteeName, PrincipalId};

    let database = seeded_db(1);
    if let Some(role) = role {
        let grantee = PrincipalId::new(subject, "idp").expect("a valid principal");
        database
            .read()
            .change_access(
                &ActingContext::Trusted,
                AccessChange::Grant {
                    namespace: "default".into(),
                    grantee: GranteeName::Principal(grantee),
                    role,
                },
            )
            .expect("grant");
    }
    let engine = DatabaseCursorEngine {
        executor: StatementExecutor::new(Arc::clone(&database)),
        actor: ActingContext::Principal(Principal {
            subject: Arc::from(subject),
            trust_scope: Arc::from("idp"),
            namespace: Arc::from("default"),
        }),
    };
    (database, Driver::open(engine))
}

/// Require `events` to be one access refusal.
fn assert_access_refused(what: &str, events: &[SessionEvent]) {
    use tonic_types::StatusExt;
    let [SessionEvent::Error(failure)] = events else {
        panic!("{what}: expected one refusal, got {events:?}");
    };
    assert_eq!(
        failure.code,
        coordinode_session::ErrorCode::PermissionDenied,
        "{what}: {failure:?}"
    );
    let status = tonic::Status::with_details(
        tonic::Code::PermissionDenied,
        failure.message.clone(),
        failure.details.clone().into(),
    );
    let info = status
        .get_details_error_info()
        .expect("a refusal carries ErrorInfo");
    assert_eq!(info.reason, "ACCESS_REFUSED", "{what}");
}

/// The `k` of every `:Page` node, as the host reads it.
fn pages(database: &RwLock<Database>) -> Vec<Option<Value>> {
    database
        .write()
        .execute_cypher("MATCH (n:Page) RETURN n.k AS k ORDER BY k")
        .expect("read")
        .iter()
        .map(|row| row.get("k").cloned())
        .collect()
}

/// A transaction held where its session runs acts for the session's
/// principal: with no right on the namespace, neither a read nor a write in
/// it is served. Bug prevented: it ran with the host's full trust, so any
/// authenticated principal read and wrote any namespace it named.
#[tokio::test(flavor = "multi_thread")]
async fn a_transaction_of_a_principal_without_a_right_serves_nothing() {
    let (database, mut session) = session_of("eve", None);
    for query in [
        "MATCH (n:Page) RETURN n.k",
        "CREATE (n:Page {k: 7}) RETURN id(n) AS id",
    ] {
        let transaction = session.begin().await;
        let answer = session.execute(query, Some(transaction), None).await;
        assert_access_refused(query, &answer);
        let committed = session.send(commit(transaction)).await;
        assert!(
            matches!(committed.as_slice(), [SessionEvent::Error(_)]),
            "{query}: {committed:?}"
        );
    }
    assert_eq!(pages(&database), [Some(Value::Int(0))]);
}

/// A reader's transaction reads, and its commit of a write is refused: the
/// commit names the principal the transaction was begun for.
#[tokio::test(flavor = "multi_thread")]
async fn a_readers_transaction_reads_and_commits_no_write() {
    let (database, mut session) =
        session_of("rita", Some(coordinode_embed::db::NamespaceRole::Reader));
    let transaction = session.begin().await;
    let read = session
        .execute("MATCH (n:Page) RETURN n.k", Some(transaction), None)
        .await;
    assert_eq!(only_value(&read), Value::Int(0));
    let wrote = session
        .execute("CREATE (:Page {k: 7})", Some(transaction), None)
        .await;
    assert!(
        matches!(wrote.last(), Some(SessionEvent::CursorEnd { .. })),
        "{wrote:?}"
    );
    let committed = session.send(commit(transaction)).await;
    assert_access_refused("the reader's commit", &committed);
    assert_eq!(pages(&database), [Some(Value::Int(0))]);
}

/// A writer's transaction commits, and one rolled back has ended: every
/// command of a transaction acts for the principal that began it. Bug
/// prevented: a command acting for another found no such transaction, so a
/// rollback left it open.
#[tokio::test(flavor = "multi_thread")]
async fn a_writers_transactions_commit_and_roll_back() {
    let (database, mut session) =
        session_of("wanda", Some(coordinode_embed::db::NamespaceRole::Writer));
    let kept = session.begin().await;
    let wrote = session
        .execute("CREATE (:Page {k: 7})", Some(kept), None)
        .await;
    assert!(
        matches!(wrote.last(), Some(SessionEvent::CursorEnd { .. })),
        "{wrote:?}"
    );
    let committed = session.send(commit(kept)).await;
    assert!(
        matches!(committed.as_slice(), [SessionEvent::Committed { .. }]),
        "{committed:?}"
    );

    let dropped = session.begin().await;
    let wrote = session
        .execute("CREATE (:Page {k: 9})", Some(dropped), None)
        .await;
    assert!(
        matches!(wrote.last(), Some(SessionEvent::CursorEnd { .. })),
        "{wrote:?}"
    );
    let id = session.next_id;
    session.next_id += 1;
    session
        .ops
        .send((
            id,
            SessionOp::Rollback {
                transaction: dropped,
            },
        ))
        .await
        .expect("send");
    // A rollback is not answered: a commit after it finds the transaction
    // ended.
    let late = session.send(commit(dropped)).await;
    assert!(
        matches!(late.as_slice(), [SessionEvent::Error(_)]),
        "{late:?}"
    );
    assert_eq!(pages(&database), [Some(Value::Int(0)), Some(Value::Int(7))]);
}

/// A transaction's statements pipelined on one stream, without waiting for
/// answers, run in the order they were sent, and a commit sent with them
/// commits after all of them.
#[tokio::test(flavor = "multi_thread")]
async fn a_pipelined_chain_runs_in_the_order_it_was_sent() {
    let database = seeded_db(0);
    let mut session = Driver::open(DatabaseCursorEngine::new(Arc::clone(&database)));
    let transaction = session.begin().await;
    let answers = session
        .send_all(vec![
            statement("CREATE (:Chain {step: 1})", Some(transaction), None),
            statement(
                "MATCH (n:Chain) SET n.step = n.step * 10",
                Some(transaction),
                None,
            ),
            commit(transaction),
        ])
        .await;
    for (i, answer) in answers.iter().enumerate().take(2) {
        assert!(
            matches!(answer.last(), Some(SessionEvent::CursorEnd { .. })),
            "statement {i}: {answer:?}"
        );
    }
    assert!(
        matches!(answers[2].as_slice(), [SessionEvent::Committed { .. }]),
        "{:?}",
        answers[2]
    );
    drop(session);

    let rows = database
        .write()
        .execute_cypher("MATCH (n:Chain) RETURN n.step AS step")
        .expect("read");
    assert_eq!(
        rows[0].get("step"),
        Some(&Value::Int(10)),
        "the first statement ran before the second"
    );
}

/// A transaction runs under the session's settings in effect at its Begin:
/// one that commits at idle expiry, begun on a session configured so, is
/// committed by the idle sweep under the operation its Begin named.
#[tokio::test(flavor = "multi_thread")]
async fn a_begin_takes_its_timeout_outcome_from_the_session() {
    use coordinode_core::txn::command::TimeoutOutcome;
    use coordinode_embed::operation::IssuerId;

    let database = seeded_db(0);
    let operation = database
        .read()
        .enroll_issuer(IssuerId([0x18; 16]))
        .expect("enroll")
        .next()
        .expect("number");
    let mut session = Driver::open(DatabaseCursorEngine::new(Arc::clone(&database)));
    session
        .send_configure(ConnectionSettings {
            timeout_outcome: Some(TimeoutOutcome::Commit),
            ..unset()
        })
        .await;
    let transaction = coordinode_embed::db::draw_transaction_id();
    session.begin_with(transaction, Some(operation)).await;
    let wrote = session
        .execute("CREATE (:Expired {k: 1})", Some(transaction), None)
        .await;
    assert!(
        matches!(wrote.last(), Some(SessionEvent::CursorEnd { .. })),
        "{wrote:?}"
    );
    drop(session);

    database
        .read()
        .reap_idle_transactions(std::time::Duration::ZERO);
    let rows = database
        .write()
        .execute_cypher("MATCH (n:Expired) RETURN n")
        .expect("read");
    assert_eq!(rows.len(), 1, "committed at expiry, as the session said");
}

/// A session commit naming zero as the version of a node whose commit is not
/// known is refused with REVISION_UNAVAILABLE, nothing of its transaction
/// applied: zero is not a version a client can hold, so it cannot write past
/// a lost revision.
#[tokio::test(flavor = "multi_thread")]
async fn a_session_commit_naming_zero_on_a_lost_revision_is_refused() {
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_core::txn::command::ExpectedVersion;
    use coordinode_storage::engine::partition::Partition;

    let database = seeded_db(0);
    let node = {
        let mut db = database.write();
        let rows = db
            .execute_cypher("CREATE (n:Probe {v: 1}) RETURN id(n) AS id")
            .expect("create");
        let Some(Value::Int(id)) = rows.first().and_then(|r| r.get("id")) else {
            panic!("an id, got {rows:?}");
        };
        let node = NodeId::from_raw(u64::try_from(*id).expect("id"));
        assert!(
            db.engine()
                // A store of its own is shard 1.
                .forget_revision(Partition::Node, &encode_node_key(1, node))
                .expect("forget"),
            "the node's record"
        );
        assert!(matches!(
            db.node_version(node),
            Err(coordinode_embed::DatabaseError::RevisionUnavailable { .. })
        ));
        node
    };
    let mut session = Driver::open(DatabaseCursorEngine::new(Arc::clone(&database)));
    let transaction = session.begin().await;
    for statement in ["MATCH (n:Probe) SET n.v = 2", "CREATE (:SideEffect)"] {
        let ran = session.execute(statement, Some(transaction), None).await;
        assert!(
            matches!(ran.last(), Some(SessionEvent::CursorEnd { .. })),
            "{ran:?}"
        );
    }
    let refused = session
        .send(SessionOp::Commit {
            transaction,
            operation: None,
            expect: vec![ExpectedVersion {
                node,
                version: Some(0),
            }],
            overlap_wait: None,
        })
        .await;
    let (why, _) = settled_reason(&refused);
    assert_eq!(why, "REVISION_UNAVAILABLE");

    drop(session);
    let mut db = database
        .try_write_for(std::time::Duration::from_secs(30))
        .expect("nothing holds the database once the session is idle");
    assert!(
        db.execute_cypher("MATCH (s:SideEffect) RETURN s")
            .expect("read")
            .is_empty(),
        "no side effect"
    );
    let rows = db
        .execute_cypher("MATCH (n:Probe) RETURN n.v AS v")
        .expect("read");
    assert_eq!(
        rows.first().and_then(|r| r.get("v")),
        Some(&Value::Int(1)),
        "the node as it was"
    );
}

/// The reason and metadata a session failure carries in its details.
fn settled_reason(events: &[SessionEvent]) -> (String, std::collections::HashMap<String, String>) {
    use tonic_types::StatusExt;
    let [SessionEvent::Error(failure)] = events else {
        panic!("expected one refusal, got {events:?}");
    };
    assert_eq!(
        failure.code,
        coordinode_session::ErrorCode::FailedPrecondition
    );
    let status = tonic::Status::with_details(
        tonic::Code::FailedPrecondition,
        failure.message.clone(),
        failure.details.clone().into(),
    );
    let info = status
        .get_details_error_info()
        .expect("a refusal carries ErrorInfo");
    (info.reason, info.metadata)
}

/// A session write carrying its operation runs once: a statement sent again
/// and a commit repeated after its transaction is gone are both answered
/// with the outcome of the first attempt, and nothing is written twice. This
/// is the path a client on a session takes after a lost reply.
#[tokio::test(flavor = "multi_thread")]
async fn a_session_write_retried_with_its_operation_runs_once() {
    use coordinode_embed::operation::IssuerId;

    let database = seeded_db(0);
    let issuer = database
        .read()
        .enroll_issuer(IssuerId([0x17; 16]))
        .expect("enroll");
    let statement_op = issuer.next().expect("number");
    let commit_op = issuer.next().expect("number");
    let mut session = Driver::open(DatabaseCursorEngine::new(Arc::clone(&database)));

    let first = session
        .execute("CREATE (:Paid {k: 1})", None, Some(statement_op))
        .await;
    let Some(SessionEvent::CursorEnd { stats }) = first.last() else {
        panic!("expected the write to run, got {first:?}");
    };
    let statement_ts = stats.commit_ts;
    let again = session
        .execute("CREATE (:Paid {k: 1})", None, Some(statement_op))
        .await;
    let (why, metadata) = settled_reason(&again);
    assert_eq!(why, "OPERATION_SETTLED");
    assert_eq!(metadata["outcome"], "COMMITTED");
    assert_eq!(metadata["commit_ts"], statement_ts.to_string());

    let transaction = session.begin().await;
    let inside = session
        .execute("CREATE (:Basket {k: 1})", Some(transaction), None)
        .await;
    assert!(
        matches!(inside.last(), Some(SessionEvent::CursorEnd { .. })),
        "{inside:?}"
    );
    let commit = SessionOp::Commit {
        transaction,
        operation: Some(commit_op),
        expect: Vec::new(),
        overlap_wait: None,
    };
    let committed = session.send(commit.clone()).await;
    let [SessionEvent::Committed { receipt }] = committed.as_slice() else {
        panic!("expected the commit, got {committed:?}");
    };
    let commit_ts = receipt.commit_ts.as_raw();
    let repeated = session.send(commit).await;
    let (why, metadata) = settled_reason(&repeated);
    assert_eq!(why, "OPERATION_SETTLED");
    assert_eq!(metadata["outcome"], "COMMITTED");
    assert_eq!(metadata["commit_ts"], commit_ts.to_string());

    drop(session);
    for (label, expected) in [("Paid", 1), ("Basket", 1)] {
        let rows = database
            .try_write_for(std::time::Duration::from_secs(30))
            .expect("nothing holds the database once the session is idle")
            .execute_cypher(&format!("MATCH (n:{label}) RETURN n"))
            .expect("count");
        assert_eq!(rows.len(), expected, "{label}");
    }
}

/// A `Setting` node in `database`, and a commit admitted on its key held on
/// another thread until `release` is dropped: a guarded writer still being
/// written. The receiver says when the hold is in place.
fn hold_a_commit_on_a_setting(
    database: &Arc<RwLock<Database>>,
) -> (std::sync::mpsc::Sender<()>, std::thread::JoinHandle<()>) {
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    use coordinode_storage::engine::partition::Partition;

    let (engine, node) = {
        let mut db = database.write();
        let rows = db
            .execute_cypher("CREATE (n:Setting {level: 0}) RETURN id(n) AS id")
            .expect("seed");
        let Some(Value::Int(id)) = rows.first().and_then(|r| r.get("id")) else {
            panic!("an id, got {rows:?}");
        };
        let node = NodeId::from_raw(u64::try_from(*id).expect("id"));
        (db.engine_handle(), node)
    };
    let (held, holding) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        let oracle = engine.oracle().expect("an oracle");
        // A store of its own is shard 1.
        let (_, admission) = engine
            .pending_commits()
            .admit_allocated(
                || oracle.next().as_raw(),
                Vec::new(),
                vec![(engine.tree_id(Partition::Node), encode_node_key(1, node))],
                None,
            )
            .expect("admit a guarded commit");
        held.send(()).expect("say it holds");
        // Until the test lets go, or drops its end.
        let _ = released.recv();
        drop(admission);
    });
    holding.recv().expect("the hold is in place");
    (release, holder)
}

/// A session transaction that changes the `Setting` with an overlap wait.
async fn change_the_setting(
    session: &mut Driver,
    overlap_wait: Option<std::time::Duration>,
) -> Vec<SessionEvent> {
    let transaction = session.begin().await;
    let ran = session
        .execute("MATCH (n:Setting) SET n.level = 1", Some(transaction), None)
        .await;
    assert!(
        matches!(ran.last(), Some(SessionEvent::CursorEnd { .. })),
        "{ran:?}"
    );
    session
        .send(SessionOp::Commit {
            transaction,
            operation: None,
            expect: Vec::new(),
            overlap_wait,
        })
        .await
}

/// The level the `Setting` holds.
fn setting_level(database: &Arc<RwLock<Database>>) -> Option<Value> {
    database
        .try_write_for(std::time::Duration::from_secs(30))
        .expect("nothing holds the database once the session is idle")
        .execute_cypher("MATCH (n:Setting) RETURN n.level AS level")
        .expect("read")
        .first()
        .and_then(|r| r.get("level").cloned())
}

/// Over a session, with a commit still being written on the setting's key:
/// an ordinary commit of a change to it is refused as a conflict, and one
/// carrying an overlap wait waits until that commit lands, then commits.
#[tokio::test(flavor = "multi_thread")]
async fn a_session_commit_with_an_overlap_wait_takes_its_turn() {
    let database = seeded_db(0);
    let (release, holder) = hold_a_commit_on_a_setting(&database);
    let mut session = Driver::open(DatabaseCursorEngine::new(Arc::clone(&database)));

    let refused = change_the_setting(&mut session, None).await;
    let [SessionEvent::Error(failure)] = refused.as_slice() else {
        panic!("the ordinary commit is refused, got {refused:?}");
    };
    assert_eq!(
        failure.code,
        coordinode_session::ErrorCode::Aborted,
        "{failure:?}"
    );

    let landed = tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        release.send(()).expect("let go");
    });
    let started = std::time::Instant::now();
    let committed =
        change_the_setting(&mut session, Some(std::time::Duration::from_secs(20))).await;
    assert!(
        matches!(committed.as_slice(), [SessionEvent::Committed { .. }]),
        "the waiting commit takes its turn, got {committed:?}"
    );
    assert!(
        started.elapsed() >= std::time::Duration::from_millis(250),
        "it waited for the earlier commit"
    );
    landed.await.expect("released");
    holder.join().expect("holder");
    drop(session);
    assert_eq!(setting_level(&database), Some(Value::Int(1)));
}

/// The wait on its keys is part of the commit command: under a statement
/// time shorter than the wait asked for, a commit behind one that never lands
/// is refused once its time is up rather than after the whole wait, with the
/// command's own reason (its deadline), and applies nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_session_commit_waits_on_its_keys_no_longer_than_its_statement_time() {
    use coordinode_core::txn::command::StatementTimeout;

    let database = seeded_db(0);
    let (release, holder) = hold_a_commit_on_a_setting(&database);
    let mut session = Driver::open(DatabaseCursorEngine::new(Arc::clone(&database)));
    session
        .send_configure(ConnectionSettings {
            statement_timeout: Some(StatementTimeout::Limit(std::time::Duration::from_millis(
                200,
            ))),
            ..ConnectionSettings::default()
        })
        .await;

    let started = std::time::Instant::now();
    let refused = change_the_setting(&mut session, Some(std::time::Duration::from_secs(20))).await;
    let waited = started.elapsed();
    let [SessionEvent::Error(failure)] = refused.as_slice() else {
        panic!("the commit is refused once its time is up, got {refused:?}");
    };
    assert_eq!(
        failure.code,
        coordinode_session::ErrorCode::DeadlineExceeded,
        "{failure:?}"
    );
    assert!(
        waited < std::time::Duration::from_secs(10),
        "it waited {waited:?}, past its statement time"
    );
    release.send(()).expect("let go");
    holder.join().expect("holder");
    drop(session);
    assert_eq!(
        setting_level(&database),
        Some(Value::Int(0)),
        "nothing applied"
    );
}

/// A read pinned to one node id answers the same through the Session as
/// through a single call, and reads that node rather than its whole label:
/// the last node of a label several keyset pages long and an id no node has
/// both end in one page. Before, the Session's keyset cursor paged the label
/// to its end, since the point read is skipped under paging.
#[tokio::test]
async fn a_session_read_by_node_id_reads_the_node_not_its_label() {
    const NODES: usize = 5 * KEYSET_PAGE;
    const QUERY: &str = "MATCH (n:Page) WHERE id(n) = $id RETURN n.k";
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher(&format!(
        "UNWIND range(0, {}) AS k CREATE (:Page {{k: k}})",
        NODES - 1
    ))
    .expect("seed");
    let mut nodes: Vec<(i64, i64)> = db
        .execute_cypher("MATCH (n:Page) RETURN id(n) AS id, n.k AS k")
        .expect("ids")
        .iter()
        .map(|row| match (row.get("id"), row.get("k")) {
            (Some(Value::Int(id)), Some(Value::Int(k))) => (*id, *k),
            other => panic!("unexpected row: {other:?}"),
        })
        .collect();
    nodes.sort_unstable();
    let (last, last_k) = *nodes.last().expect("seeded");
    let absent = last + 1_000_000;
    let database = Arc::new(RwLock::new(db));

    // The node's labels and the rest of the predicate still decide: the
    // last node under another label, or failing the other conjunct, gives
    // nothing.
    let other_label = "MATCH (n:Other) WHERE id(n) = $id RETURN n.k";
    let failing_rest = "MATCH (n:Page) WHERE id(n) = $id AND n.k < 0 RETURN n.k";
    let mut taken = Vec::new();
    for (query, id, want) in [
        (QUERY, last, vec![vec![Value::Int(last_k)]]),
        (QUERY, absent, Vec::new()),
        (other_label, last, Vec::new()),
        (failing_rest, last, Vec::new()),
    ] {
        let (rows, pages) = session_read(&database, query, "id", Value::Int(id)).await;
        assert_eq!(rows, want, "{query} with id {id} through the Session");
        taken.push((query, id, pages));
    }
    assert!(
        taken.iter().all(|&(_, _, pages)| pages <= 1),
        "keyset pages of {KEYSET_PAGE} the Session cursor fetched over {NODES} nodes: {taken:?}"
    );
}

/// One read through the Session (`Execute` with one parameter, read to
/// CursorEnd), with the keyset pages its own cursor fetched meanwhile.
async fn session_read(
    database: &Arc<RwLock<Database>>,
    query: &str,
    name: &str,
    value: Value,
) -> (Vec<Vec<Value>>, usize) {
    use tokio::sync::mpsc;

    let before = KEYSET_PAGES_FETCHED.load(std::sync::atomic::Ordering::Relaxed);
    let manager = SessionManager::new(
        Arc::new(DatabaseCursorEngine::new(Arc::clone(database))),
        Arc::new(coordinode_session::SessionRegistry::new()),
    );
    let (op_tx, op_rx) = mpsc::channel(64);
    let (ev_tx, mut ev_rx) = mpsc::channel(64);
    let handle = tokio::spawn(manager.open("test".into()).run(op_rx, ev_tx));
    op_tx
        .send((
            1,
            SessionOp::Execute {
                query: query.to_string(),
                params: HashMap::from([(name.to_string(), value)]),
                transaction: None,
                settings: unset(),
                source: None,
                operation: None,
                for_update: false,
            },
        ))
        .await
        .expect("send");
    drop(op_tx);
    let (mut rows, mut ended) = (Vec::new(), false);
    while let Some((_, event)) = ev_rx.recv().await {
        match event {
            SessionEvent::Rows { rows: batch } => rows.extend(batch),
            SessionEvent::CursorEnd { .. } => ended = true,
            _ => {}
        }
    }
    handle.await.expect("session task");
    assert!(ended, "{query}: the read ends with CursorEnd");
    let pages = KEYSET_PAGES_FETCHED.load(std::sync::atomic::Ordering::Relaxed) - before;
    (rows, pages)
}

/// A read pinned to a table row by its whole key, inline or in WHERE, reads
/// that row through the Session rather than the table, as a single call does:
/// the last key of a table several keyset pages long and a key no row has
/// each end in one page, and the rest of the statement still applies. A key
/// of another type than its column, or a composite key named in part, is no
/// lookup and is paged as a scan, its matches past the first page included.
/// Before, the Session's keyset cursor paged the table to its end for one
/// row, since the key lookup is skipped under paging.
#[tokio::test]
async fn a_session_read_by_table_key_reads_the_row_not_the_table() {
    const ROWS: i64 = 5 * KEYSET_PAGE as i64;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create");
    db.execute_cypher(&format!(
        "UNWIND range(1, {ROWS}) AS i CREATE (:Account {{id: i, name: 'n' + toString(i)}})"
    ))
    .expect("seed");
    db.execute_cypher("CREATE TABLE Pair (a BIGINT PRIMARY KEY, b BIGINT PRIMARY KEY, v INT)")
        .expect("create a composite key");
    db.execute_cypher(&format!(
        "UNWIND range(1, {ROWS}) AS i CREATE (:Pair {{a: i % 2, b: i, v: i}})"
    ))
    .expect("seed the composite key");
    let database = Arc::new(RwLock::new(db));

    let name = |id: i64| vec![vec![Value::String(format!("n{id}"))]];
    let inline = "MATCH (a:Account {id: $id}) RETURN a.name";
    let in_where = "MATCH (a:Account) WHERE a.id = $id RETURN a.name";
    let failing_rest = "MATCH (a:Account) WHERE a.id = $id AND a.name = 'other' RETURN a.name";
    let mut taken = Vec::new();
    for (query, id, want) in [
        (inline, ROWS, name(ROWS)),
        (in_where, ROWS, name(ROWS)),
        (inline, ROWS + 1, Vec::new()),
        (in_where, ROWS + 1, Vec::new()),
        (failing_rest, ROWS, Vec::new()),
    ] {
        let single = database
            .write()
            .execute_cypher_with_params(query, HashMap::from([("id".to_string(), Value::Int(id))]))
            .expect("single call")
            .len();
        assert_eq!(
            single,
            want.len(),
            "{query} with id {id} through a single call"
        );
        let (rows, pages) = session_read(&database, query, "id", Value::Int(id)).await;
        assert_eq!(rows, want, "{query} with id {id} through the Session");
        taken.push((query, id, pages));
    }
    assert!(
        taken.iter().all(|&(_, _, pages)| pages <= 1),
        "keyset pages of {KEYSET_PAGE} the Session cursor fetched over {ROWS} rows: {taken:?}"
    );

    // A key of another type answers as the scan does, paged as one.
    let (rows, pages) = session_read(&database, in_where, "id", Value::Float(ROWS as f64)).await;
    let scanned = database
        .write()
        .execute_cypher_with_params(
            "MATCH (a:Account) WITH a MATCH (a) WHERE a.id = $id RETURN a.name",
            HashMap::from([("id".to_string(), Value::Float(ROWS as f64))]),
        )
        .expect("scan")
        .len();
    assert_eq!(
        rows.len(),
        scanned,
        "a key of another type answers as the scan"
    );
    assert!(
        pages > 1,
        "a key of another type is paged as a scan: {pages}"
    );

    // Half of a composite key names many rows, past the first page too.
    let (rows, pages) = session_read(
        &database,
        "MATCH (p:Pair {a: $a}) RETURN p.b",
        "a",
        Value::Int(1),
    )
    .await;
    let mut seen: Vec<i64> = rows
        .iter()
        .map(|row| match row.first() {
            Some(Value::Int(b)) => *b,
            other => panic!("unexpected cell: {other:?}"),
        })
        .collect();
    seen.sort_unstable();
    assert_eq!(
        seen,
        (1..=ROWS).filter(|b| b % 2 == 1).collect::<Vec<_>>(),
        "every row half the key names"
    );
    assert!(pages > 1, "a partial key is paged as a scan: {pages}");
}

/// A database holding `:Big` nodes two keyset pages wide, each page well
/// past one MiB, behind the shared lock the cursor engine expects, with the
/// directory it lives in: the caller holds that until the database is
/// dropped, and dropping it removes the directory.
fn big_pages_db() -> (tempfile::TempDir, Arc<RwLock<Database>>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher_with_params(
        &format!(
            "UNWIND range(1, {}) AS i CREATE (:Big {{i: i, p: $p}})",
            2 * KEYSET_PAGE
        ),
        HashMap::from([("p".to_string(), Value::String("x".repeat(2048)))]),
    )
    .expect("seed");
    (dir, Arc::new(RwLock::new(db)))
}

/// A Session read paged by a keyset cursor runs under its statement's own
/// memory limit, as the same read in one unary call does: with a limit one
/// page cannot fit in, both are refused for memory. Before, the cursor's
/// pages ran under the database's default limit and the read was answered.
#[test]
fn a_paged_session_read_keeps_its_own_memory_limit() {
    use coordinode_core::budget::BudgetStop;

    const LIMIT: u64 = 1 << 20;
    const QUERY: &str = "MATCH (n:Big) RETURN n.p AS p";
    // Declared first, dropped last: the directory outlives the database.
    let (_dir, database) = big_pages_db();
    assert!(database.read().keyset_pageable(QUERY), "a paged read");

    let single = database.read().execute_cypher_shared_with(
        QUERY,
        None,
        None,
        &coordinode_embed::db::StatementOptions {
            query_memory_limit: Some(LIMIT),
            ..coordinode_embed::db::StatementOptions::default()
        },
    );
    assert!(
        matches!(
            single,
            Err(DatabaseError::Budget(BudgetStop::Memory {
                limit: LIMIT,
                ..
            }))
        ),
        "the read in one call is refused for memory: {single:?}"
    );

    let settings = ConnectionSettings {
        query_memory_limit: Some(LIMIT),
        ..ConnectionSettings::default()
    };
    let opened = DatabaseCursorEngine::new(Arc::clone(&database)).open_cursor(
        QUERY,
        HashMap::new(),
        None,
        &settings,
        None,
        None,
        &CancelFlag::new(),
        None,
    );
    let refused = match opened {
        Err(e) => Some(e),
        Ok(mut cursor) => cursor.next_batch(4 * KEYSET_PAGE).err(),
    };
    let refused = refused.expect("the paged read is refused under its own limit");
    assert!(
        refused.0.message.contains("memory"),
        "refused for memory: {refused:?}"
    );
}

/// A Session read paged by a keyset cursor stops on its statement's cancel
/// inside the pages that follow its admission: cancelled once its first page
/// is read, the next page is refused as cancelled, not read on.
#[test]
fn a_paged_session_read_stops_on_its_cancel_after_its_first_page() {
    const QUERY: &str = "MATCH (n:Big) RETURN n.p AS p";
    // Declared first, dropped last: the directory outlives the database.
    let (_dir, database) = big_pages_db();
    let cancel = CancelFlag::new();
    let mut cursor = DatabaseCursorEngine::new(Arc::clone(&database))
        .open_cursor(
            QUERY,
            HashMap::new(),
            None,
            &unset(),
            None,
            None,
            &cancel,
            None,
        )
        .expect("open, its first page read");
    cancel.cancel();
    let refused = cursor
        .next_batch(4 * KEYSET_PAGE)
        .expect_err("the page after the cancel is refused");
    assert!(
        refused.0.message.to_lowercase().contains("cancel"),
        "refused as cancelled: {refused:?}"
    );
}
