use super::*;
use crate::proto::session::{Begin, Cancel, Commit, Execute, Rollback, SourceLocation};

/// A session whose metadata names no application.
fn anonymous() -> ClientApp {
    ClientApp::default()
}

/// A transaction ID a client drew, and its wire form.
fn drawn() -> (coordinode_embed::TransactionId, Vec<u8>) {
    let id = coordinode_embed::db::draw_transaction_id();
    (id, id.to_bytes().to_vec())
}

#[test]
fn to_op_maps_execute_with_its_transaction() {
    let (id, wire) = drawn();
    let frame = ClientFrame {
        request_id: 1,
        op: Some(client_frame::Op::Execute(Execute {
            query: "RETURN 1".to_string(),
            parameters: Default::default(),
            txid: wire,
            ..Default::default()
        })),
    };
    match to_op(frame.op, &anonymous()) {
        Ok(SessionOp::Execute {
            query, transaction, ..
        }) => {
            assert_eq!(query, "RETURN 1");
            assert_eq!(transaction, Some(id));
        }
        other => panic!("expected Execute op, got {other:?}"),
    }
}

/// Bytes that are not a transaction ID are refused at the frame, naming the
/// field, before anything reaches the engine; no bytes is a statement of its
/// own.
#[test]
fn to_op_refuses_bytes_that_are_not_a_transaction_id() {
    let execute = |txid: Vec<u8>| {
        Some(client_frame::Op::Execute(Execute {
            query: "RETURN 1".to_string(),
            txid,
            ..Default::default()
        }))
    };
    for (op, field) in [
        (execute(vec![9; 5]), "execute.txid"),
        (
            Some(client_frame::Op::Begin(Begin {
                txid: vec![4; 17],
                ..Default::default()
            })),
            "begin.txid",
        ),
        (
            Some(client_frame::Op::Commit(Commit {
                txid: vec![1, 2, 3],
                ..Default::default()
            })),
            "commit.txid",
        ),
        (
            Some(client_frame::Op::Rollback(Rollback { txid: Vec::new() })),
            "rollback.txid",
        ),
    ] {
        let refused = to_op(op, &anonymous()).expect_err("not a transaction ID");
        assert_eq!(refused.code(), Code::InvalidArgument);
        let details = tonic_types::StatusExt::get_error_details(&refused);
        assert_eq!(
            details.bad_request().expect("BadRequest").field_violations[0].field,
            field
        );
    }
    assert!(matches!(
        to_op(execute(Vec::new()), &anonymous()),
        Ok(SessionOp::Execute {
            transaction: None,
            ..
        })
    ));
}

/// Reading for update is a transaction statement's: one sent without a txid
/// is refused as an invalid `execute.for_update`, and one inside a
/// transaction reaches the session with it.
#[test]
fn to_op_reads_for_update_only_inside_a_transaction() {
    let execute = |txid: Vec<u8>| {
        Some(client_frame::Op::Execute(Execute {
            query: "MATCH (n) RETURN n".to_string(),
            txid,
            for_update: true,
            ..Default::default()
        }))
    };
    let refused = to_op(execute(Vec::new()), &anonymous()).expect_err("autonomous");
    assert_eq!(refused.code(), Code::InvalidArgument);
    let details = tonic_types::StatusExt::get_error_details(&refused);
    assert_eq!(
        details.bad_request().expect("BadRequest").field_violations[0].field,
        "execute.for_update"
    );
    assert!(matches!(
        to_op(execute(vec![7; 16]), &anonymous()),
        Ok(SessionOp::Execute {
            transaction: Some(_),
            for_update: true,
            ..
        })
    ));
}

fn reference() -> crate::proto::operation::OperationRef {
    crate::proto::operation::OperationRef {
        issuer: vec![7; 16],
        incarnation: 2,
        sequence: 5,
        deployment: vec![8; 16],
    }
}

/// A Begin carries its ID and the operation its commit binds; without one it
/// names none.
#[test]
fn to_op_maps_begin_id_and_operation() {
    let (id, wire) = drawn();
    let named = ClientFrame {
        request_id: 1,
        op: Some(client_frame::Op::Begin(Begin {
            txid: wire.clone(),
            operation: Some(reference()),
        })),
    };
    match to_op(named.op, &anonymous()) {
        Ok(SessionOp::Begin {
            transaction,
            operation: Some(descriptor),
        }) if transaction == id => assert_eq!(
            crate::services::operation::descriptor_to_proto(&descriptor),
            reference()
        ),
        other => panic!("expected Begin with its operation, got {other:?}"),
    }
    let bare = ClientFrame {
        request_id: 1,
        op: Some(client_frame::Op::Begin(Begin {
            txid: wire,
            operation: None,
        })),
    };
    assert!(matches!(
        to_op(bare.op, &anonymous()),
        Ok(SessionOp::Begin {
            operation: None,
            ..
        })
    ));
}

/// A Configure names the timeout outcome a session's transactions take;
/// UNSPECIFIED leaves it as it is, and a value the server does not know is
/// refused.
#[test]
fn configure_maps_the_timeout_outcome() {
    use coordinode_core::txn::command::TimeoutOutcome;

    let configured = |outcome: i32| {
        settings_from_proto(&Configure {
            timeout_outcome: Some(outcome),
            ..Default::default()
        })
    };
    assert_eq!(
        configured(ProtoTimeoutOutcome::Commit as i32)
            .expect("known")
            .timeout_outcome,
        Some(TimeoutOutcome::Commit)
    );
    assert_eq!(
        configured(ProtoTimeoutOutcome::Rollback as i32)
            .expect("known")
            .timeout_outcome,
        Some(TimeoutOutcome::Rollback)
    );
    assert_eq!(
        configured(ProtoTimeoutOutcome::Unspecified as i32)
            .expect("known")
            .timeout_outcome,
        None
    );
    assert_eq!(
        configured(99).expect_err("unknown").code(),
        Code::InvalidArgument
    );
    // Reported back as it is in effect.
    assert_eq!(
        settings_to_proto(&ConnectionSettings {
            timeout_outcome: Some(TimeoutOutcome::Commit),
            ..Default::default()
        })
        .timeout_outcome,
        Some(ProtoTimeoutOutcome::Commit as i32)
    );
}

#[test]
fn to_op_maps_commit_rollback_cancel() {
    let (id, wire) = drawn();
    let commit = ClientFrame {
        request_id: 1,
        op: Some(client_frame::Op::Commit(Commit {
            txid: wire.clone(),
            operation: Some(reference()),
            expect: vec![
                crate::proto::session::ExpectedNodeVersion {
                    node_id: 4,
                    version: Some(19),
                },
                crate::proto::session::ExpectedNodeVersion {
                    node_id: 5,
                    version: None,
                },
            ],
            overlap_wait_ms: 1500,
        })),
    };
    match to_op(commit.op, &anonymous()) {
        Ok(SessionOp::Commit {
            transaction,
            operation: Some(descriptor),
            expect,
            overlap_wait,
        }) if transaction == id => {
            assert_eq!(
                overlap_wait,
                Some(std::time::Duration::from_millis(1500)),
                "the wait on its keys crosses in milliseconds"
            );
            assert_eq!(
                crate::services::operation::descriptor_to_proto(&descriptor),
                reference()
            );
            assert_eq!(
                expect,
                vec![
                    ExpectedVersion {
                        node: NodeId::from_raw(4),
                        version: Some(19),
                    },
                    ExpectedVersion {
                        node: NodeId::from_raw(5),
                        version: None,
                    },
                ],
                "the conditions cross whole, absence included"
            );
        }
        other => panic!("a commit keeps its operation and conditions, got {other:?}"),
    }
    // A reference without its domain is refused, never committed unbound.
    let stripped = ClientFrame {
        request_id: 1,
        op: Some(client_frame::Op::Commit(Commit {
            txid: wire.clone(),
            operation: Some(crate::proto::operation::OperationRef {
                deployment: Vec::new(),
                ..reference()
            }),
            expect: Vec::new(),
            overlap_wait_ms: 0,
        })),
    };
    assert_eq!(
        to_op(stripped.op, &anonymous()).unwrap_err().code(),
        tonic::Code::InvalidArgument
    );
    // Zero is the ordinary commit, refused at once on an overlap.
    let ordinary = ClientFrame {
        request_id: 1,
        op: Some(client_frame::Op::Commit(Commit {
            txid: wire.clone(),
            operation: None,
            expect: Vec::new(),
            overlap_wait_ms: 0,
        })),
    };
    assert!(matches!(
        to_op(ordinary.op, &anonymous()),
        Ok(SessionOp::Commit {
            overlap_wait: None,
            ..
        })
    ));
    let rollback = ClientFrame {
        request_id: 1,
        op: Some(client_frame::Op::Rollback(Rollback { txid: wire })),
    };
    assert!(matches!(
        to_op(rollback.op, &anonymous()),
        Ok(SessionOp::Rollback { transaction }) if transaction == id
    ));
    let cancel = ClientFrame {
        request_id: 1,
        op: Some(client_frame::Op::Cancel(Cancel {
            target_request_id: 8,
        })),
    };
    assert!(matches!(
        to_op(cancel.op, &anonymous()),
        Ok(SessionOp::Cancel {
            target_request_id: 8
        })
    ));
}

#[test]
fn to_op_refuses_a_frame_with_no_op() {
    assert!(to_op(None, &anonymous()).is_err());
}

/// A Configure carrying a write concern the server cannot honour is refused
/// at the frame boundary, with the message naming the offending combination;
/// one it can honour lands typed in the settings.
#[test]
fn to_op_configure_maps_or_refuses_the_write_concern() {
    use coordinode_core::txn::write_concern::WriteConcern;

    let configure = |wc: replication::WriteConcern| {
        Some(client_frame::Op::Configure(Configure {
            write_concern: Some(wc),
            ..Default::default()
        }))
    };

    match to_op(
        configure(replication::WriteConcern {
            w: Some(replication::write_concern::W::Acks(1)),
            journal: replication::Journal::Cache as i32,
            timeout_ms: 0,
        }),
        &anonymous(),
    ) {
        Ok(SessionOp::Configure(settings)) => {
            assert_eq!(settings.write_concern, Some(WriteConcern::cache()));
        }
        other => panic!("expected Configure op, got {other:?}"),
    }

    let refused = to_op(
        configure(replication::WriteConcern {
            w: Some(replication::write_concern::W::Acks(2)),
            journal: replication::Journal::Memory as i32,
            timeout_ms: 0,
        }),
        &anonymous(),
    )
    .expect_err("w:2 with j:memory must be refused");
    assert_eq!(refused.code(), Code::InvalidArgument);
    assert!(refused.message().contains("w:2,j:memory"), "got: {refused}");
}

/// A refusal carried through the session core comes out as the status that
/// went in: same code, message and reason. Before, the session answered every
/// engine failure as INTERNAL with the message alone, so a client could not
/// tell a request to send elsewhere from a server fault.
#[test]
fn a_failure_keeps_its_code_and_reason_through_the_session() {
    use tonic_types::StatusExt;

    let original = crate::services::error_details::status_with_reason(
        Code::FailedPrecondition,
        "not the leader".to_string(),
        crate::services::error_details::Reason::NotLeader,
        [("leader_id", "3".to_string())],
    );
    let frame = event_to_frame(9, SessionEvent::Error(failure(&original)), None);
    let Some(Event::Error(e)) = frame.event else {
        panic!("expected Error, got {:?}", frame.event);
    };
    assert_eq!(e.code, Code::FailedPrecondition as u32);
    assert_eq!(e.message, "not the leader");

    let back = status(failure(&original));
    assert_eq!(back.code(), Code::FailedPrecondition);
    let info = back
        .get_details_error_info()
        .expect("the reason survives the session core");
    assert_eq!(
        info.reason,
        crate::services::error_details::Reason::NotLeader.as_str()
    );
    assert_eq!(
        info.metadata.get("leader_id").map(String::as_str),
        Some("3")
    );
    let canonical = e.status.expect("canonical status");
    assert!(
        canonical
            .details
            .iter()
            .any(|d| d.type_url.ends_with("google.rpc.ErrorInfo")),
        "ErrorInfo rides along on the frame: {:?}",
        canonical.details
    );
}

#[test]
fn event_to_frame_tags_the_request_id_and_maps_each_event() {
    let open = event_to_frame(
        6,
        SessionEvent::CursorOpen {
            columns: vec!["c".to_string()],
        },
        None,
    );
    match open.event {
        Some(Event::CursorOpen(CursorOpen { columns })) => {
            assert_eq!(columns, vec!["c".to_string()]);
        }
        other => panic!("expected CursorOpen, got {other:?}"),
    }

    let error = event_to_frame(
        7,
        SessionEvent::Error(Failure::new(ErrorCode::InvalidArgument, "bad")),
        None,
    );
    match error.event {
        Some(Event::Error(e)) => assert_eq!(e.code, Code::InvalidArgument as u32),
        other => panic!("expected Error, got {other:?}"),
    }
}

/// A commit's frame carries its commit time always, and its log position
/// only where there is a log, qualified by the member's history.
#[test]
fn a_committed_frame_qualifies_its_position_by_the_history() {
    use coordinode_core::txn::read_concern::HistoryId;
    use coordinode_core::txn::timestamp::Timestamp;
    use coordinode_core::txn::transaction::CommitReceipt;

    let receipt = CommitReceipt {
        commit_ts: Timestamp::from_raw(900),
        applied_index: Some(31),
    };
    let history = HistoryId {
        deployment: coordinode_core::group::DeploymentId([4; 16]),
        group: coordinode_core::group::GroupId(0),
    };
    let frame = event_to_frame(1, SessionEvent::Committed { receipt }, Some(history));
    let Some(Event::Committed(committed)) = frame.event else {
        panic!("expected Committed, got {:?}", frame.event);
    };
    assert_eq!(committed.commit_ts, 900);
    let position = committed.position.expect("a position");
    assert_eq!(position.index, 31);
    assert_eq!(position.history.map(|h| h.deployment), Some(vec![4; 16]));

    // Standalone: no history, so no position, and still the commit time.
    let frame = event_to_frame(
        2,
        SessionEvent::Committed {
            receipt: CommitReceipt {
                commit_ts: Timestamp::from_raw(901),
                applied_index: None,
            },
        },
        None,
    );
    let Some(Event::Committed(committed)) = frame.event else {
        panic!("expected Committed, got {:?}", frame.event);
    };
    assert_eq!(committed.commit_ts, 901);
    assert!(committed.position.is_none());
}

#[test]
fn to_op_converts_execute_parameters_to_engine_values() {
    use crate::proto::common::{PropertyValue, property_value};
    use coordinode_core::graph::types::Value;

    let mut parameters = std::collections::HashMap::new();
    parameters.insert(
        "n".to_string(),
        PropertyValue {
            value: Some(property_value::Value::IntValue(5)),
        },
    );
    let frame = ClientFrame {
        request_id: 1,
        op: Some(client_frame::Op::Execute(Execute {
            query: "RETURN $n".to_string(),
            parameters,
            ..Default::default()
        })),
    };
    match to_op(frame.op, &anonymous()) {
        Ok(SessionOp::Execute { params, .. }) => {
            assert_eq!(params.get("n"), Some(&Value::Int(5)));
        }
        other => panic!("expected Execute op, got {other:?}"),
    }
}

/// The settings an Execute names reach the statement, and the parts it leaves
/// unspecified stay unset so the session's apply; its source carries the
/// application the session's metadata named.
#[test]
fn to_op_reads_a_statements_own_settings_and_source() {
    use coordinode_core::txn::write_concern::WriteConcern;

    let client = ClientApp {
        app: "billing".to_string(),
        version: "1.2".to_string(),
    };
    let op = Some(client_frame::Op::Execute(Execute {
        query: "RETURN 1".to_string(),
        read_concern: Some(replication::ReadConcern {
            level: replication::ReadConcernLevel::Majority as i32,
            ..Default::default()
        }),
        write_concern: Some(replication::WriteConcern {
            w: Some(replication::write_concern::W::Acks(1)),
            journal: replication::Journal::Journal as i32,
            timeout_ms: 0,
        }),
        read_preference: Some(replication::ReadPreference::Unspecified as i32),
        source: Some(SourceLocation {
            file: "pay.rs".to_string(),
            line: 12,
            function: "charge".to_string(),
        }),
        ..Default::default()
    }));
    match to_op(op, &client) {
        Ok(SessionOp::Execute {
            settings, source, ..
        }) => {
            assert_eq!(
                settings,
                ConnectionSettings {
                    read_concern: Some(replication::ReadConcernLevel::Majority as u8),
                    write_concern: Some(WriteConcern::w1()),
                    ..ConnectionSettings::default()
                },
                "an unspecified preference and zero positions leave those to the session"
            );
            assert_eq!(
                source.as_deref(),
                Some(&StatementSource {
                    file: "pay.rs".to_string(),
                    line: 12,
                    function: "charge".to_string(),
                    app: "billing".to_string(),
                    version: "1.2".to_string(),
                })
            );
        }
        other => panic!("expected Execute op, got {other:?}"),
    }
}

/// A level or preference the server does not know is refused, naming the
/// field, rather than read as LOCAL or PRIMARY: a client asking for a stronger
/// guarantee than the server knows must not be served a weaker one. Applies
/// to a statement and to a Configure alike.
#[test]
fn an_unknown_level_or_preference_is_refused_not_downgraded() {
    let execute = |read_concern, read_preference| {
        Some(client_frame::Op::Execute(Execute {
            query: "RETURN 1".to_string(),
            read_concern,
            read_preference,
            ..Default::default()
        }))
    };
    let unknown_level = || {
        Some(replication::ReadConcern {
            level: 99,
            ..Default::default()
        })
    };
    for (op, field) in [
        (execute(unknown_level(), None), "read_concern.level"),
        (execute(None, Some(42)), "read_preference"),
        (
            Some(client_frame::Op::Configure(Configure {
                read_concern: unknown_level(),
                ..Default::default()
            })),
            "read_concern.level",
        ),
        (
            Some(client_frame::Op::Configure(Configure {
                read_preference: Some(42),
                ..Default::default()
            })),
            "read_preference",
        ),
    ] {
        let refused = to_op(op, &anonymous()).expect_err("an unknown value");
        assert_eq!(refused.code(), Code::InvalidArgument);
        assert!(refused.message().contains("not one this server knows"));
        let details = tonic_types::StatusExt::get_error_details(&refused);
        let violations = details
            .bad_request()
            .expect("BadRequest")
            .field_violations
            .clone();
        assert_eq!(violations[0].field, field);
    }
}

#[test]
fn event_to_frame_maps_rows_through_value_conversion() {
    use coordinode_core::graph::types::Value;

    let frame = event_to_frame(
        3,
        SessionEvent::Rows {
            rows: vec![vec![Value::Int(7), Value::String("x".to_string())]],
        },
        None,
    );
    match frame.event {
        Some(Event::Rows(RowBatch { rows })) => {
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].values.len(), 2);
            // The engine values round-trip back through the inverse converter.
            let value =
                |i: usize| proto_to_value_pub("value", &rows[0].values[i]).expect("a value");
            assert_eq!(value(0), Value::Int(7));
            assert_eq!(value(1), Value::String("x".to_string()));
        }
        other => panic!("expected Rows, got {other:?}"),
    }
}

/// A Configure's readiness: unspecified leaves the session's as it is, AWAIT
/// sets it back to waiting after IMMEDIATE, and a value this server does not
/// know is refused. A statement's own readiness is read the same way.
#[test]
fn a_configure_sets_readiness_back_to_waiting() {
    use crate::proto::replication::{ReadConcern, Readiness};
    use coordinode_core::txn::read_concern::Readiness as Engine;

    let configure = |readiness: i32| Configure {
        read_concern: Some(ReadConcern {
            readiness,
            ..ReadConcern::default()
        }),
        ..Configure::default()
    };
    let read = |readiness: i32| settings_from_proto(&configure(readiness)).map(|s| s.readiness);
    assert_eq!(read(Readiness::Unspecified as i32).expect("known"), None);
    assert_eq!(
        read(Readiness::Immediate as i32).expect("known"),
        Some(Engine::Immediate)
    );
    assert_eq!(
        read(Readiness::Await as i32).expect("known"),
        Some(Engine::Await)
    );
    let err = read(42).expect_err("unknown");
    assert_eq!(err.code(), Code::InvalidArgument);

    let statement = Execute {
        read_concern: Some(ReadConcern {
            readiness: Readiness::Immediate as i32,
            ..ReadConcern::default()
        }),
        ..Execute::default()
    };
    assert_eq!(
        statement_settings(&statement).expect("known").readiness,
        Some(Engine::Immediate)
    );
}

/// A session stream to a standalone server over a store whose journal syncs
/// only when asked, holding one volatile `:Tick` write still unsynced.
struct HeldSync {
    database: Arc<parking_lot::RwLock<coordinode_embed::Database>>,
    addr: std::net::SocketAddr,
    /// The unsynced write's commit timestamp.
    written: u64,
    /// `Tick` nodes the setup wrote: the unsynced one and every one before
    /// it, synced or not.
    ticks: i64,
    _dir: tempfile::TempDir,
}

impl HeldSync {
    async fn open() -> Self {
        use coordinode_core::txn::write_concern::WriteConcern;
        use coordinode_storage::engine::config::{
            Durability, EndpointConfig, Media, StorageConfig, Tier,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path().join("data"),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        // The journal syncs only when something asks it to.
        config.volatile_flush_interval_ms = 600_000;
        let database = Arc::new(parking_lot::RwLock::new(
            coordinode_embed::Database::open_with_config(config).expect("open database"),
        ));
        database.write().set_write_concern(WriteConcern::memory());
        let engine = database.read().engine_shared();
        let mut ticks = 0i64;
        let mut tick = || {
            ticks += 1;
            database
                .write()
                .execute_cypher_full("CREATE (n:Tick {k: 1})", None, None, None, None)
                .expect("volatile write")
                .commit_ts()
                .expect("committed")
        };
        // A write synced before the one the reads are bounded at: what a
        // background sync between the setup's writes leaves.
        tick();
        engine.sync_applied().expect("sync the first write");
        // Anything else syncing the journal in between (a background writer
        // may) leaves the write synced, which the store is free to do; the
        // setup then writes another.
        let written = (0..20)
            .find_map(|_| {
                let ts = tick();
                (engine.pending_commits().durable_ceiling() <= ts).then_some(ts)
            })
            .expect("a write stays unsynced");

        let executor = crate::services::statement::StatementExecutor::new(Arc::clone(&database));
        let sessions = SessionSvc::new(
            executor,
            Arc::new(coordinode_session::SessionRegistry::new()),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(
                    crate::proto::session::session_service_server::SessionServiceServer::new(
                        sessions,
                    ),
                )
                .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
                .await
                .expect("serve");
        });
        Self {
            database,
            addr,
            written,
            ticks,
            _dir: dir,
        }
    }

    fn synced(&self) -> bool {
        self.database
            .read()
            .engine()
            .pending_commits()
            .durable_ceiling()
            > self.written
    }

    fn sync(&self) {
        self.database
            .read()
            .engine()
            .sync_applied()
            .expect("sync the journal");
    }

    /// Run `query` as one statement of a fresh session, as a majority read
    /// bounded at the unsynced write, with `readiness` (unspecified: the
    /// session's, which waits). Returns its rows or its error.
    async fn read(
        &self,
        query: &str,
        readiness: crate::proto::replication::Readiness,
    ) -> Result<Vec<crate::proto::query::Row>, crate::proto::session::SessionError> {
        use crate::proto::replication::{ReadConcern, ReadConcernLevel};
        use crate::proto::session::{
            ClientFrame, client_frame, server_frame::Event,
            session_service_client::SessionServiceClient,
        };

        let mut client = SessionServiceClient::connect(format!("http://{}", self.addr))
            .await
            .expect("connect");
        let (send, outgoing) = tokio::sync::mpsc::channel(4);
        let mut frames = client
            .session(coordinode_test_fixtures::client::named(
                tokio_stream::wrappers::ReceiverStream::new(outgoing),
            ))
            .await
            .expect("session")
            .into_inner();
        let read_concern = ReadConcern {
            level: ReadConcernLevel::Majority as i32,
            after_ts: self.written,
            readiness: readiness as i32,
            ..ReadConcern::default()
        };
        send.send(ClientFrame {
            request_id: 1,
            op: Some(client_frame::Op::Execute(Execute {
                query: query.to_owned(),
                read_concern: Some(read_concern),
                ..Execute::default()
            })),
        })
        .await
        .expect("send");
        let mut rows = Vec::new();
        loop {
            let frame = frames
                .message()
                .await
                .expect("a frame")
                .expect("the stream stays open");
            if frame.request_id != 1 {
                continue;
            }
            match frame.event {
                Some(Event::CursorOpen(_)) => {}
                Some(Event::Rows(batch)) => rows.extend(batch.rows),
                Some(Event::CursorEnd(_)) => return Ok(rows),
                Some(Event::Error(error)) => return Err(error),
                other => panic!("an unexpected answer: {other:?}"),
            }
        }
    }
}

/// Whether a session error is the not-ready refusal, by its code and reason.
fn is_not_ready(error: &crate::proto::session::SessionError) -> bool {
    let reason = crate::services::error_details::Reason::ReadNotReady.as_str();
    error.code == Code::Unavailable as u32
        && error.status.as_ref().is_some_and(|status| {
            status.details.iter().any(|detail| {
                detail.type_url.ends_with("google.rpc.ErrorInfo")
                    && detail
                        .value
                        .windows(reason.len())
                        .any(|bytes| bytes == reason.as_bytes())
            })
        })
}

/// A session's majority read bounded at a write the journal has applied but
/// not synced waits for the sync and is then answered with the write, on the
/// paged path (a label scan) and on the ordinary one (an aggregate). Before,
/// the session's admission waited only for commits in flight, so the paged
/// read opened its cursor on the durable view below the bound and was
/// refused as not ready at once. An immediate read is refused as not ready
/// before the sync.
#[tokio::test(flavor = "multi_thread")]
async fn a_session_read_bounded_at_an_unsynced_write_waits_for_its_sync() {
    use crate::proto::replication::Readiness;
    use std::time::Duration;

    for query in [
        "MATCH (n:Tick) RETURN n.k",
        "MATCH (n:Tick) RETURN count(n) AS c",
    ] {
        // The store may sync the journal before it is asked (a journaled
        // commit or a table flush of its own does), which takes away the
        // unsynced write this checks: the case then runs again on a fresh
        // store.
        let held = 'unsynced: {
            for _ in 0..10 {
                let held = HeldSync::open().await;
                let no_wait = held.read(query, Readiness::Immediate).await;
                if held.synced() {
                    continue;
                }
                match no_wait {
                    Err(error) => assert!(is_not_ready(&error), "{query}: {error:?}"),
                    Ok(rows) => panic!("{query}: answered over an unsynced write: {rows:?}"),
                }
                break 'unsynced held;
            }
            panic!("{query}: the journal synced on its own in every attempt");
        };

        // Hang guard only: the read ends on the sync.
        let waiting = held.read(query, Readiness::Unspecified);
        let sync_later = async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            held.sync();
        };
        let (answer, ()) = tokio::time::timeout(Duration::from_secs(60), async {
            tokio::join!(waiting, sync_later)
        })
        .await
        .expect("the read ends once the journal syncs");
        let rows = answer.unwrap_or_else(|error| panic!("{query}: refused {error:?}"));
        // Every node the setup wrote, the unsynced one included; a read below
        // the bound sees one fewer. `n.k` gives a row of the written 1 per
        // node, `count(n)` one row of their number.
        let values: Vec<Vec<coordinode_core::graph::types::Value>> = rows
            .iter()
            .map(|row| {
                row.values
                    .iter()
                    .map(|v| proto_to_value_pub("value", v).expect("a value"))
                    .collect()
            })
            .collect();
        let expected: Vec<Vec<coordinode_core::graph::types::Value>> = if query.contains("count") {
            vec![vec![coordinode_core::graph::types::Value::Int(held.ticks)]]
        } else {
            let count = usize::try_from(held.ticks).expect("a small count");
            vec![vec![coordinode_core::graph::types::Value::Int(1)]; count]
        };
        assert_eq!(values, expected, "{query}");
        assert!(held.synced(), "{query}: answered before the sync");
    }
}

/// A BEGIN whose causal bound is not met ends with its command's deadline:
/// on a session with a finite statement time, a BEGIN bounded at a write the
/// journal has not synced, followed at once by a COMMIT and nothing else,
/// is answered DEADLINE_EXCEEDED once that time passes, with the stream
/// still open. The bound met later does not open the transaction behind
/// the client's back: its ID stays unknown, and the session's next command
/// runs. Before, the start waited without its deadline, here and at a
/// leader, and could open the transaction long after its client had been
/// answered.
#[tokio::test(flavor = "multi_thread")]
async fn a_begin_waiting_for_its_bound_ends_with_its_deadline() {
    // The store may sync the journal before it is asked (a journaled commit
    // or a table flush of its own does), which meets the bound this checks
    // before the deadline: the case then runs again on a fresh store.
    for _ in 0..10 {
        if begin_past_its_deadline(HeldSync::open().await).await {
            return;
        }
    }
    panic!("the journal synced on its own in every attempt");
}

/// A journal that synced before the begin was answered meets its bound: the
/// begin opens, which no frame of its own answers, and the commit after it
/// answers instead. The case says it checked nothing, so the test runs it
/// again on a fresh store, rather than waiting for an answer to the begin
/// that never comes.
#[tokio::test(flavor = "multi_thread")]
async fn a_begin_whose_bound_is_already_met_leaves_the_case_unchecked() {
    let held = HeldSync::open().await;
    held.sync();
    assert!(!begin_past_its_deadline(held).await);
}

/// The case of [`a_begin_waiting_for_its_bound_ends_with_its_deadline`] on
/// `held`; false when the journal synced on its own before the begin was
/// answered, which leaves nothing checked.
async fn begin_past_its_deadline(held: HeldSync) -> bool {
    use crate::proto::replication::{ReadConcern, ReadConcernLevel};
    use crate::proto::session::{
        ClientFrame, Configure, client_frame, server_frame::Event,
        session_service_client::SessionServiceClient,
    };
    use std::time::Duration;

    let mut client = SessionServiceClient::connect(format!("http://{}", held.addr))
        .await
        .expect("connect");
    let (send, outgoing) = tokio::sync::mpsc::channel(8);
    let mut frames = client
        .session(coordinode_test_fixtures::client::named(
            tokio_stream::wrappers::ReceiverStream::new(outgoing),
        ))
        .await
        .expect("session")
        .into_inner();
    let frame = |request_id, op| ClientFrame {
        request_id,
        op: Some(op),
    };
    let (_, txid) = drawn();
    send.send(frame(
        1,
        client_frame::Op::Configure(Configure {
            read_concern: Some(ReadConcern {
                level: ReadConcernLevel::Majority as i32,
                after_ts: held.written,
                ..ReadConcern::default()
            }),
            statement_timeout_ms: Some(300),
            ..Configure::default()
        }),
    ))
    .await
    .expect("send");
    send.send(frame(
        2,
        client_frame::Op::Begin(Begin {
            txid: txid.clone(),
            ..Begin::default()
        }),
    ))
    .await
    .expect("send");
    send.send(frame(
        3,
        client_frame::Op::Commit(Commit {
            txid: txid.clone(),
            ..Commit::default()
        }),
    ))
    .await
    .expect("send");

    // Answers, each the request's final event, until `done` holds of them;
    // a hang guard only, the deadline ends the begin.
    type Answers = std::collections::HashMap<u64, Result<(), crate::proto::session::SessionError>>;
    async fn wait_until(
        frames: &mut tonic::Streaming<crate::proto::session::ServerFrame>,
        answers: &mut Answers,
        done: impl Fn(&Answers) -> bool,
    ) {
        tokio::time::timeout(Duration::from_secs(60), async {
            while !done(answers) {
                let frame = frames
                    .message()
                    .await
                    .expect("a frame")
                    .expect("the stream stays open");
                match frame.event {
                    Some(Event::Error(error)) => {
                        answers.insert(frame.request_id, Err(error));
                    }
                    Some(Event::CursorEnd(_) | Event::Committed(_)) => {
                        answers.insert(frame.request_id, Ok(()));
                    }
                    _ => {}
                }
            }
        })
        .await
        .expect("each answer arrives");
    }
    // The answers to `ids`, in any order.
    async fn wait_for(
        frames: &mut tonic::Streaming<crate::proto::session::ServerFrame>,
        answers: &mut Answers,
        ids: &[u64],
    ) {
        wait_until(frames, answers, |answers| {
            ids.iter().all(|id| answers.contains_key(id))
        })
        .await;
    }
    let mut answers = Answers::new();
    // A refused begin answers on its own request, and the commit after it
    // may be refused first; one that opened is answered by nothing of its
    // own, and only the commit's success tells it.
    wait_until(&mut frames, &mut answers, |answers| {
        answers.contains_key(&2) || matches!(answers.get(&3), Some(Ok(())))
    })
    .await;
    if held.synced() {
        return false;
    }
    match answers.get(&2) {
        Some(Err(error)) => assert_eq!(
            error.code,
            Code::DeadlineExceeded as u32,
            "the begin ends with its deadline: {error:?}"
        ),
        other => panic!("the begin was not refused: {other:?}"),
    }

    // The bound is met only now: the transaction must not open.
    held.sync();
    wait_for(&mut frames, &mut answers, &[3]).await;
    assert!(
        matches!(answers.get(&3), Some(Err(_))),
        "the commit of a transaction that never opened: {:?}",
        answers.get(&3)
    );
    send.send(frame(
        4,
        client_frame::Op::Commit(Commit {
            txid,
            ..Commit::default()
        }),
    ))
    .await
    .expect("send");
    send.send(frame(
        5,
        client_frame::Op::Execute(Execute {
            query: "RETURN 1 AS one".to_owned(),
            ..Execute::default()
        }),
    ))
    .await
    .expect("send");
    wait_for(&mut frames, &mut answers, &[4, 5]).await;
    match answers.get(&4) {
        Some(Err(error)) => assert_eq!(
            error.code,
            Code::NotFound as u32,
            "the transaction stays unknown after its bound is met: {error:?}"
        ),
        other => panic!("a transaction opened after its begin was refused: {other:?}"),
    }
    assert!(
        matches!(answers.get(&5), Some(Ok(()))),
        "the session's next command runs: {:?}",
        answers.get(&5)
    );
    true
}
