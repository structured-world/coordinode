use super::*;
use crate::services::cypher::db_error_to_status;
use coordinode_core::txn::read_concern::ReadConcernLevel as ExecutorReadConcernLevel;
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_raft::read_fence::{ReadConcern, ReadFenceError, ReadPreference};
use std::time::Duration;

/// Where a statement stops as it starts to execute: it waits there, as a read
/// waits for a device or for state another thread publishes, until the test
/// lets it on, its cancel is thrown or its deadline passes. The wait is
/// marked as one that may block, and reports when it begins.
#[derive(Default)]
pub(crate) struct Stop {
    open: parking_lot::Mutex<bool>,
    opened: parking_lot::Condvar,
    /// Statements that reached the stop.
    pub(crate) reached: std::sync::atomic::AtomicUsize,
    /// Statements that saw their cancel while stopped.
    pub(crate) saw_cancel: std::sync::atomic::AtomicUsize,
    /// Whether a statement that saw its cancel stays until the stop opens, as
    /// one still inside a wait it cannot leave at once.
    pub(crate) linger: std::sync::atomic::AtomicBool,
}

impl Stop {
    /// Let every statement waiting here on, and every later one through.
    pub(crate) fn open(&self) {
        *self.open.lock() = true;
        self.opened.notify_all();
    }

    pub(super) fn wait(
        &self,
        options: &coordinode_embed::db::StatementOptions,
    ) -> Result<(), DatabaseError> {
        use coordinode_core::budget::BudgetStop;
        self.reached
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        coordinode_core::blocking::may_block(|| {
            let mut open = self.open.lock();
            let mut cancelled = false;
            loop {
                if *open {
                    return if cancelled {
                        Err(DatabaseError::Budget(BudgetStop::Cancelled))
                    } else {
                        Ok(())
                    };
                }
                if !cancelled && options.cancel.as_ref().is_some_and(|c| c.is_cancelled()) {
                    cancelled = true;
                    self.saw_cancel
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
                if cancelled && !self.linger.load(std::sync::atomic::Ordering::SeqCst) {
                    return Err(DatabaseError::Budget(BudgetStop::Cancelled));
                }
                let now = Instant::now();
                if options.deadline.is_some_and(|at| now >= at) {
                    return Err(DatabaseError::Budget(BudgetStop::Deadline));
                }
                // A cancel has no way to wake this wait: it is looked at
                // every few milliseconds.
                self.opened.wait_for(&mut open, Duration::from_millis(5));
            }
        })
    }
}

/// A standalone executor over a fresh database.
pub(crate) fn standalone() -> (StatementExecutor, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Database::open(dir.path()).expect("open database");
    (StatementExecutor::new(Arc::new(RwLock::new(database))), dir)
}

/// An executor fenced by a real single-node Raft group, wired the way the
/// server wires it: one engine and clock shared by the consensus node and the
/// database, writes proposed through the node.
pub(crate) async fn raft() -> (StatementExecutor, Arc<RaftNode>, tempfile::TempDir) {
    use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, Tier};

    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let config = coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
        EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        ),
    ]);
    let engine = Arc::new(
        coordinode_storage::engine::core::StorageEngine::open_with_oracle(
            &config,
            Arc::clone(&oracle),
        )
        .expect("open engine"),
    );
    let node = Arc::new(
        RaftNode::open_with_oracle(1, Arc::clone(&engine), Some(Arc::clone(&oracle)))
            .await
            .expect("raft node"),
    );
    // A single-node group needs a moment to elect itself.
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    let pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline> = Arc::new(
        coordinode_raft::proposal::RaftProposalPipeline::new(Arc::clone(node.raft())),
    );
    let database = Database::from_engine(dir.path(), engine, oracle, pipeline).expect("database");
    let executor =
        StatementExecutor::new(Arc::new(RwLock::new(database))).with_raft_node(Arc::clone(&node));
    (executor, node, dir)
}

/// A committed entry held before apply must not turn LOCAL routing (or its
/// response metadata) into a linearizable wait. A LINEARIZABLE read with its
/// authority proven waits for that entry as it asks: an immediate read is
/// refused as not ready, a fence wait cut short ends as not ready, and a long
/// wait or an ordinary command stays pending until the entry applies and then
/// holds it.
#[tokio::test(flavor = "multi_thread")]
async fn a_linearizable_read_waits_for_apply_only_as_it_asks() {
    let (executor, node, _dir) = raft().await;
    let engine = executor.database().read().engine_shared();
    let gate = engine.raft_fence().expect("Raft apply gate");
    let (held_tx, held_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let holder = tokio::task::spawn_blocking(move || {
        let mut held_tx = Some(held_tx);
        gate.with_applies_paused(&mut |_, _| {
            held_tx.take().expect("one callback").send(()).unwrap();
            release_rx.recv().expect("release apply");
            Ok(())
        })
        .expect("hold apply");
    });
    held_rx.await.expect("apply is held");
    let before = node.applied_index();
    let raft = Arc::clone(node.raft());
    let proposal = tokio::spawn(async move {
        raft.client_write(coordinode_raft::storage::Request::closing(0))
            .await
    });
    let committed = node
        .raft()
        .wait(Some(Duration::from_secs(5)))
        .metrics(
            |m| {
                m.local_committed
                    .as_ref()
                    .is_some_and(|id| id.index > before)
            },
            "the held entry committed",
        )
        .await;
    let mut fence = node.read_fence();
    let local = tokio::time::timeout(
        Duration::from_secs(1),
        fence.apply(
            ReadPreference::Nearest,
            ReadConcern::Local,
            Duration::from_millis(100),
            None,
        ),
    )
    .await;
    let mut fence = node.read_fence();
    let unwaited = tokio::time::timeout(
        Duration::from_secs(1),
        fence.apply(
            ReadPreference::Nearest,
            ReadConcern::Linearizable,
            Duration::from_secs(5),
            None,
        ),
    )
    .await;
    let short = tokio::time::timeout(
        Duration::from_secs(1),
        fence.apply(
            ReadPreference::Nearest,
            ReadConcern::Linearizable,
            Duration::from_secs(5),
            Some(std::time::Instant::now() + Duration::from_millis(100)),
        ),
    )
    .await;
    let admitted_unwaited = tokio::time::timeout(
        Duration::from_secs(1),
        executor.admit(
            "RETURN 1",
            &Requested {
                read_preference: Some(ReadPreference::Nearest),
                read_concern: Some(ExecutorReadConcernLevel::Linearizable),
                readiness: coordinode_core::txn::read_concern::Readiness::Immediate,
                ..Default::default()
            },
            false,
        ),
    )
    .await;
    // An ordinary command asks nothing of readiness: it waits for the held
    // entry within its own lifetime.
    let ordinary_executor = executor.clone();
    let ordinary = tokio::spawn(async move {
        ordinary_executor
            .admit(
                "RETURN 1",
                &Requested {
                    read_preference: Some(ReadPreference::Nearest),
                    read_concern: Some(ExecutorReadConcernLevel::Linearizable),
                    deadline: Some(std::time::Instant::now() + Duration::from_secs(20)),
                    ..Default::default()
                },
                false,
            )
            .await
    });
    // Asked to wait long, it is still pending while the entry is held.
    let mut waiting_fence = node.read_fence();
    let waiting = tokio::spawn(async move {
        waiting_fence
            .apply(
                ReadPreference::Nearest,
                ReadConcern::Linearizable,
                Duration::from_secs(5),
                Some(std::time::Instant::now() + Duration::from_secs(20)),
            )
            .await
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    let pending = !waiting.is_finished();
    let ordinary_pending = !ordinary.is_finished();
    let admitted = tokio::time::timeout(
        Duration::from_secs(1),
        executor.admit(
            "RETURN 1",
            &Requested {
                read_preference: Some(ReadPreference::Nearest),
                read_concern: Some(ExecutorReadConcernLevel::Local),
                ..Default::default()
            },
            false,
        ),
    )
    .await;
    // Release before asserting: even a red test leaves no blocked worker.
    release_tx.send(()).expect("release");
    holder.await.expect("holder");
    proposal
        .await
        .expect("proposal task")
        .expect("apply proposal");
    let waited = tokio::time::timeout(Duration::from_secs(10), waiting)
        .await
        .expect("the waiting read ends once the entry applies")
        .expect("waiting task");
    let ordinary = tokio::time::timeout(Duration::from_secs(10), ordinary)
        .await
        .expect("the ordinary command is admitted once the entry applies")
        .expect("ordinary task");
    assert!(committed.is_ok(), "entry never committed: {committed:?}");
    assert!(matches!(local, Ok(Ok(()))), "LOCAL waited: {local:?}");
    assert!(
        matches!(
            unwaited,
            Ok(Err(ReadFenceError::NotReady { waited: false, .. }))
        ),
        "a LINEARIZABLE read without a wait waited for apply: {unwaited:?}"
    );
    assert!(
        matches!(
            short,
            Ok(Err(ReadFenceError::NotReady { waited: true, .. }))
        ),
        "a short wait ends as not ready: {short:?}"
    );
    assert!(
        matches!(
            &admitted_unwaited,
            Ok(Err(DatabaseError::ReadFence {
                kind: coordinode_embed::db::ReadFenceFailure::NotReady,
                ..
            }))
        ),
        "an immediate read refuses as not ready: {admitted_unwaited:?}"
    );
    assert!(pending, "a read asking to wait answered before the apply");
    assert!(
        ordinary_pending,
        "an ordinary command answered before the apply"
    );
    assert!(
        matches!(ordinary, Ok(Admission::Run(_))),
        "an ordinary command runs once the entry applies: {ordinary:?}"
    );
    assert!(
        matches!(waited, Ok(())),
        "the waiting read holds the entry once applied: {waited:?}"
    );
    assert!(node.applied_index() > before);
    let Ok(Ok(Admission::Run(admitted))) = admitted else {
        panic!("response metadata waited: {admitted:?}");
    };
    assert!(admitted.served_by_leader);
    assert_eq!(admitted.applied_index, before);
    node.shutdown().await.expect("shutdown");
}

/// Every executed statement is counted under what it did: a write that
/// committed, a read, or a failure, which also counts as an error.
#[test]
fn statements_are_counted_by_what_they_did() {
    let (executor, _dir) = standalone();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            for query in [
                "CREATE (:T {v: 1})",
                "MATCH (t:T) RETURN t.v",
                "MATCH (t:T) RETURN no_such_function(t.v)",
            ] {
                let Ok(Admission::Run(admitted)) =
                    executor.admit(query, &Requested::default(), false).await
                else {
                    panic!("{query} was not admitted to run here");
                };
                let _ = executor.execute(query, None, None, &admitted);
            }
        });
    });
    let text = handle.render();
    for kind in ["write", "read", "failed"] {
        assert!(
            text.contains(&format!(r#"coordinode_query_total{{type="{kind}"}} 1"#)),
            "{kind}: {text}"
        );
    }
    assert!(text.contains("coordinode_query_errors_total 1"), "{text}");
    assert!(text.contains("coordinode_query_active 0"), "{text}");
}

/// The lines logged under the slow-statement target while `f` runs.
fn slow_lines(f: impl FnOnce()) -> String {
    #[derive(Clone, Default)]
    struct Buf(Arc<parking_lot::Mutex<Vec<u8>>>);
    impl std::io::Write for Buf {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let buf = Buf::default();
    let sink = buf.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter("coordinode::slow_query=info")
        .with_writer(move || sink.clone())
        .with_ansi(false)
        .finish();
    tracing::subscriber::with_default(subscriber, f);
    let bytes = buf.0.lock().clone();
    String::from_utf8(bytes).expect("utf-8 log")
}

/// A statement at or past the bound is logged with its kind, rows and
/// text; one under it is not, nor is any with logging off. Text past the
/// limit is cut at a character boundary and marked truncated.
#[test]
fn a_slow_statement_is_logged_and_a_fast_one_is_not() {
    let bound = Some(Duration::from_millis(100));
    let lines = slow_lines(|| {
        log_if_slow(
            bound,
            "MATCH (n:Fast) RETURN n",
            QueryKind::Read,
            Duration::from_millis(99),
            Some(1),
        );
        log_if_slow(
            None,
            "MATCH (n:Off) RETURN n",
            QueryKind::Read,
            Duration::from_secs(9),
            Some(1),
        );
        log_if_slow(
            bound,
            "MATCH (n:Slow) RETURN n",
            QueryKind::Read,
            Duration::from_millis(100),
            Some(7),
        );
    });
    assert!(!lines.contains("Fast") && !lines.contains("Off"), "{lines}");
    assert!(lines.contains("MATCH (n:Slow) RETURN n"), "{lines}");
    assert!(
        lines.contains("rows=7") && lines.contains("duration_ms=100"),
        "{lines}"
    );
    assert!(
        lines.contains("kind=\"read\"") && lines.contains("truncated=false"),
        "{lines}"
    );

    // 'é' is two bytes, so the limit falls inside a character.
    let long = format!("RETURN '{}'", "é".repeat(2048));
    let lines = slow_lines(|| {
        log_if_slow(
            bound,
            &long,
            QueryKind::Failed,
            Duration::from_secs(1),
            None,
        );
    });
    assert!(lines.contains("truncated=true"), "{lines}");
    assert!(
        !lines.contains("rows="),
        "a failure returns no rows: {lines}"
    );
}

/// A statement's deadline counts from its receipt: its own timeout, else the
/// server's; zero names no limit, and a transport deadline that comes earlier
/// ends it first. The server's timeout changes for every later statement of
/// every clone of the executor.
#[test]
fn a_statement_deadline_counts_from_receipt_and_takes_the_earlier_end() {
    let (executor, _dir) = standalone();
    let received = Instant::now();
    let minute = Duration::from_secs(60);

    // The built-in server timeout: finite.
    assert_eq!(
        executor.statement_deadline(received, None, None),
        Some(received + minute),
        "an unnamed timeout takes the server's minute"
    );
    // Its own timeout wins over the server's.
    let own = StatementTimeout::Limit(Duration::from_millis(250));
    assert_eq!(
        executor.statement_deadline(received, Some(own), None),
        Some(received + Duration::from_millis(250))
    );
    // No limit of its own: only the transport limits it, if anything.
    assert_eq!(
        executor.statement_deadline(received, Some(StatementTimeout::Unlimited), None),
        None
    );
    let transport = received + Duration::from_secs(5);
    assert_eq!(
        executor.statement_deadline(received, Some(StatementTimeout::Unlimited), Some(transport)),
        Some(transport)
    );
    // The earlier of the two ends it.
    assert_eq!(
        executor.statement_deadline(received, Some(own), Some(transport)),
        Some(received + Duration::from_millis(250))
    );
    assert_eq!(
        executor.statement_deadline(received, None, Some(transport)),
        Some(transport),
        "a transport deadline earlier than the server's minute"
    );

    // A change of the server's timeout reaches every clone.
    let clone = executor.clone();
    executor.set_statement_timeout(StatementTimeout::Limit(Duration::from_millis(40)));
    assert_eq!(
        clone.statement_deadline(received, None, None),
        Some(received + Duration::from_millis(40))
    );
    executor.set_statement_timeout(StatementTimeout::Unlimited);
    assert_eq!(clone.statement_timeout(), StatementTimeout::Unlimited);
    assert_eq!(clone.statement_deadline(received, None, None), None);
}

/// The server's configured defaults reach the checks: a statement that names
/// no read preference is fenced with the configured one, so a SECONDARY
/// default is refused on the leader where PRIMARY would be served.
#[tokio::test(flavor = "multi_thread")]
async fn the_configured_defaults_reach_the_checks() {
    let (executor, node, _dir) = raft().await;
    let executor = executor.with_statement_defaults(StatementDefaults {
        read_concern: ExecutorReadConcernLevel::Majority,
        read_preference: ReadPreference::Secondary,
        write_concern: WriteConcern::w1(),
        ..StatementDefaults::default()
    });
    let refused = executor
        .admit("RETURN 1", &Requested::default(), false)
        .await
        .expect_err("the configured SECONDARY default is not the leader");
    assert!(
        matches!(
            refused,
            DatabaseError::ReadFence {
                kind: coordinode_embed::ReadFenceFailure::Role,
                ..
            }
        ),
        "{refused:?}"
    );
    node.shutdown().await.expect("shutdown");
}

/// A combination that cannot be served is refused before anything waits or
/// runs: a causal read at LOCAL or LINEARIZABLE, a causal write under a
/// concern that can be lost, a pinned timestamp outside SNAPSHOT.
#[test]
fn an_unservable_combination_is_refused_before_it_runs() {
    let (executor, _dir) = standalone();
    let causal = |level| Requested {
        read_concern: Some(level),
        after_ts: 1,
        ..Requested::default()
    };
    for level in [
        ExecutorReadConcernLevel::Local,
        ExecutorReadConcernLevel::Linearizable,
    ] {
        let refused = executor
            .check("RETURN 1", &causal(level))
            .expect_err("a causal read needs MAJORITY or SNAPSHOT");
        assert!(
            matches!(refused, DatabaseError::SettingsRefused(_)),
            "{refused:?}"
        );
        assert_eq!(
            db_error_to_status(refused).code(),
            tonic::Code::FailedPrecondition
        );
    }

    let lossy_write = Requested {
        write_concern: Some(WriteConcern::w1()),
        ..causal(ExecutorReadConcernLevel::Majority)
    };
    let refused = executor
        .check("CREATE (:Causal)", &lossy_write)
        .expect_err("a causal write must be majority-journaled");
    assert!(
        matches!(&refused, DatabaseError::SettingsRefused(m) if m.contains("writeConcern")),
        "{refused:?}"
    );
    // The same concern on a read is no concern of the causal check.
    executor
        .check("RETURN 1", &lossy_write)
        .expect("a read under a weak write concern");

    let pinned = Requested {
        read_concern: Some(ExecutorReadConcernLevel::Majority),
        at_timestamp: 7,
        ..Requested::default()
    };
    let refused = executor
        .check("RETURN 1", &pinned)
        .expect_err("a pinned timestamp needs SNAPSHOT");
    assert_eq!(
        db_error_to_status(refused).code(),
        tonic::Code::FailedPrecondition
    );
}

/// On the leader of a real group, a statement is fenced with its preference:
/// a SECONDARY read is refused there, a PRIMARY one is served and reports the
/// applied index and that the leader served it.
#[tokio::test(flavor = "multi_thread")]
async fn the_fence_applies_the_resolved_preference() {
    let (executor, node, _dir) = raft().await;

    let secondary = Requested {
        read_preference: Some(ReadPreference::Secondary),
        ..Requested::default()
    };
    let refused = executor
        .admit("RETURN 1", &secondary, false)
        .await
        .expect_err("the leader is not a secondary");
    assert!(
        matches!(
            refused,
            DatabaseError::ReadFence {
                kind: coordinode_embed::ReadFenceFailure::Role,
                ..
            }
        ),
        "{refused:?}"
    );
    assert_eq!(
        db_error_to_status(refused).code(),
        tonic::Code::FailedPrecondition
    );

    match executor
        .admit("RETURN 1", &Requested::default(), false)
        .await
        .expect("a primary read on the leader")
    {
        Admission::Run(admitted) => {
            assert!(admitted.served_by_leader);
            assert!(admitted.applied_index > 0, "the group applied its election");
        }
        Admission::Forward(to) | Admission::ForwardRead(ReadForward { to, .. }) => {
            panic!("the leader forwarded to {to}")
        }
    }

    node.shutdown().await.expect("shutdown");
}
