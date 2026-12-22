use super::*;
use crate::proto::graph::graph_service_server::GraphService;
// Every call here names the namespace it works in, as every client does.
use crate::services::namespace::NamedRequest as Request;

fn test_service() -> (GraphServiceImpl, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    (GraphServiceImpl::new(database), dir)
}

/// Typed writes sent to a member just elected wait for what the leader before
/// it committed without keeping its database. One with a deadline ends with
/// it, one without with the server's statement timeout; once the member leads
/// no more, the others are refused naming the leader. None of them wrote
/// anything.
/// Bug prevented: the write waited with the database locked for an apply that
/// a member without the lead never reaches, and without a deadline of its own
/// for as long as the member led.
#[tokio::test(flavor = "multi_thread")]
async fn typed_writes_on_a_leader_yet_to_apply_its_term_keep_no_database() {
    use crate::proto::v2::graph as catalog;
    use crate::proto::v2::graph::schema_service_server::SchemaService as _;
    use std::time::Duration;

    let group = crate::services::just_elected::JustElected::open().await;
    let graph = GraphServiceImpl::serving(group.databases());
    let schema = crate::services::schema::SchemaServiceImpl::serving(group.databases());
    let node = || {
        Request::new(graph::CreateNodeRequest {
            labels: vec!["Late".to_string()],
            properties: Default::default(),
            operation: None,
        })
    };

    let mut timed = node();
    timed.set_timeout(Duration::from_millis(500));
    let ended = graph.create_node(timed).await.expect_err("no apply comes");
    assert_eq!(ended.code(), tonic::Code::DeadlineExceeded, "{ended:?}");

    // One whose client named no deadline ends by the server's.
    let executor = group.executor();
    executor
        .set_statement_timeout(coordinode_core::txn::command::StatementTimeout::from_millis(500));
    let ended = GraphServiceImpl::serving(group.databases())
        .timed_by(executor)
        .create_node(node())
        .await
        .expect_err("no apply comes");
    assert_eq!(ended.code(), tonic::Code::DeadlineExceeded, "{ended:?}");

    let writes = async {
        tokio::join!(
            graph.create_node(node()),
            schema.drop_constraint(Request::new(catalog::DropConstraintRequest {
                name: "none".to_string(),
                if_exists: true,
            })),
        )
    };
    let mut writes = std::pin::pin!(writes);
    let early = tokio::time::timeout(Duration::from_millis(500), writes.as_mut()).await;
    assert!(early.is_err(), "nothing they wait for has come: {early:?}");
    group.database_is_free().await;

    let ((), (created, dropped)) = tokio::join!(group.lose_the_lead(), writes);
    for refused in [
        created.expect_err("the node is not written here"),
        dropped.expect_err("the constraint is not dropped here"),
    ] {
        assert_eq!(refused.code(), tonic::Code::FailedPrecondition);
        let info = tonic_types::StatusExt::get_details_error_info(&refused).expect("error info");
        assert_eq!(info.reason, "NOT_LEADER");
    }
    group.close("Late", 0).await;
}

/// create_nodes_batch ingests N nodes in one request, returns them in
/// input order with well-formed identifiers. Verifies the single-RPC
/// batch path (UNWIND $rows AS r CREATE …) round-trips end-to-end.
#[tokio::test]
async fn create_nodes_batch_returns_all_nodes_in_order() {
    let (svc, _dir) = test_service();

    let mk = |i: u32| {
        let mut props = std::collections::HashMap::new();
        props.insert(
            "i".to_string(),
            common::PropertyValue {
                value: Some(common::property_value::Value::IntValue(i as i64)),
            },
        );
        graph::CreateNodeRequest {
            labels: vec!["BatchItem".to_string()],
            properties: props,
            operation: None,
        }
    };
    let batch: Vec<_> = (0..5).map(mk).collect();

    let resp = svc
        .create_nodes_batch(Request::new(graph::CreateNodesBatchRequest {
            nodes: batch,
            operation: None,
        }))
        .await
        .expect("create_nodes_batch should succeed");
    let nodes = resp.into_inner().nodes;

    assert_eq!(nodes.len(), 5, "must return one node per input");
    // All ids non-zero, all distinct, labels propagated.
    let mut seen = std::collections::HashSet::new();
    for (i, n) in nodes.iter().enumerate() {
        assert!(n.node_id > 0, "node[{i}] has zero id");
        assert!(seen.insert(n.node_id), "duplicate id on node[{i}]");
        assert_eq!(n.labels, vec!["BatchItem".to_string()]);
        assert_eq!(n.element_id.len(), 13, "node[{i}] missing element_id");
    }
}

/// Mixed-label batches are rejected with InvalidArgument because
/// Cypher can't add labels dynamically per UNWIND row.
#[tokio::test]
async fn create_nodes_batch_mixed_labels_rejected() {
    let (svc, _dir) = test_service();
    let resp = svc
        .create_nodes_batch(Request::new(graph::CreateNodesBatchRequest {
            nodes: vec![
                graph::CreateNodeRequest {
                    labels: vec!["A".to_string()],
                    properties: Default::default(),
                    operation: None,
                },
                graph::CreateNodeRequest {
                    labels: vec!["B".to_string()],
                    properties: Default::default(),
                    operation: None,
                },
            ],
            operation: None,
        }))
        .await;
    let err = resp.expect_err("mixed labels must error");
    assert_eq!(err.code(), tonic::Code::InvalidArgument);
}

/// Empty batch is a valid no-op — returns empty list, no error.
#[tokio::test]
async fn create_nodes_batch_empty_is_noop() {
    let (svc, _dir) = test_service();
    let resp = svc
        .create_nodes_batch(Request::new(graph::CreateNodesBatchRequest {
            nodes: vec![],
            operation: None,
        }))
        .await
        .expect("empty batch must succeed");
    assert!(resp.into_inner().nodes.is_empty());
}

/// create_node returns a non-zero node_id.
#[tokio::test]
async fn create_node_returns_nonzero_id() {
    let (svc, _dir) = test_service();

    let resp = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Person".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create_node should succeed");

    assert!(resp.into_inner().node_id > 0, "node_id must be > 0");
}

/// create_node populates element_id with a valid Crockford base32 encoding
/// that roundtrips back to the same node_id. Regression: previously the
/// field did not exist on proto Node, so clients had no canonical
/// identifier to pass back.
#[tokio::test]
async fn create_node_returns_well_formed_element_id() {
    let (svc, _dir) = test_service();

    let resp = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Member".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create_node");
    let node = resp.into_inner();

    assert_eq!(
        node.element_id.len(),
        13,
        "element_id must be a 13-char Crockford base32 token, got {:?}",
        node.element_id
    );

    let decoded = coordinode_core::graph::node::NodeId::from_element_id(&node.element_id)
        .expect("element_id must decode");
    assert_eq!(
        decoded.as_raw(),
        node.node_id,
        "element_id must roundtrip to the same node_id"
    );
}

/// create_edge populates element_id with the source:target form (two
/// Crockford tokens joined by ":"). The ordering is canonical (always
/// src:tgt) so callers can compare endpoint identity.
#[tokio::test]
async fn create_edge_returns_well_formed_element_id() {
    let (svc, _dir) = test_service();

    let src = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Person".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("src")
        .into_inner();
    let dst = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Person".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("dst")
        .into_inner();

    let edge = svc
        .create_edge(Request::new(graph::CreateEdgeRequest {
            edge_type: "KNOWS".to_string(),
            source_node_id: src.node_id,
            target_node_id: dst.node_id,
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("edge")
        .into_inner();

    let parts: Vec<&str> = edge.element_id.split(':').collect();
    assert_eq!(
        parts.len(),
        2,
        "element_id must be src:tgt, got {:?}",
        edge.element_id
    );
    assert_eq!(parts[0], src.element_id);
    assert_eq!(parts[1], dst.element_id);
}

/// create_node persists the node so it is findable via Cypher.
#[tokio::test]
async fn create_node_persists() {
    let (svc, _dir) = test_service();

    svc.create_node(Request::new(graph::CreateNodeRequest {
        labels: vec!["Thing".to_string()],
        properties: {
            let mut m = std::collections::HashMap::new();
            m.insert(
                "tag".to_string(),
                common::PropertyValue {
                    value: Some(crate::proto::common::property_value::Value::StringValue(
                        "persist-test".to_string(),
                    )),
                },
            );
            m
        },
        operation: None,
    }))
    .await
    .expect("create should succeed");

    let rows = {
        let mut db = svc.databases.served_primary().write();
        db.execute_cypher("MATCH (n:Thing {tag: 'persist-test'}) RETURN n.tag")
            .expect("cypher should succeed")
    };
    assert_eq!(rows.len(), 1, "node should be findable via Cypher");
}

/// get_node returns the created node with matching id.
#[tokio::test]
async fn get_node_returns_created_node() {
    let (svc, _dir) = test_service();

    let created = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Item".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create should succeed")
        .into_inner();

    let fetched = svc
        .get_node(Request::new(graph::GetNodeRequest {
            node_id: created.node_id,
        }))
        .await
        .expect("get_node should succeed")
        .into_inner();

    assert_eq!(fetched.node_id, created.node_id);
}

/// A node's version over gRPC is the commit that wrote it: create reports
/// the creating commit, a read after a later write and a compaction past the
/// retention horizon reports that write's commit (never zero, never the
/// physical position the compaction settled), and a node whose commit is not
/// known fails the read with FAILED_PRECONDITION / REVISION_UNAVAILABLE
/// rather than report a version.
#[tokio::test(flavor = "multi_thread")]
async fn get_node_reports_the_commit_version_through_compaction() {
    use coordinode_core::graph::node::encode_node_key;
    use coordinode_storage::engine::partition::Partition;
    use tonic_types::StatusExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    database
        .write()
        .set_retention_window(std::time::Duration::ZERO);
    let svc = GraphServiceImpl::new(Arc::clone(&database));

    let created = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Probe".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create")
        .into_inner();
    let node = NodeId::from_raw(created.node_id);
    assert!(created.version > 0, "a version is never zero");
    assert_eq!(
        database.write().node_version(node).expect("version"),
        Some(created.version),
        "create reports the creating commit"
    );

    let rewritten = {
        let mut db = database.write();
        let written = db
            .execute_cypher_full("MATCH (n:Probe) SET n.v = 2", None, None, None, None)
            .expect("rewrite")
            .commit_ts()
            .expect("committed");
        db.engine()
            .persist_partition(Partition::Node)
            .expect("flush");
        db.execute_cypher("CREATE (:Traffic)").expect("traffic");
        db.engine()
            .persist_partition(Partition::Node)
            .expect("flush");
        db.engine()
            .force_compaction(Partition::Node)
            .expect("compact");
        written
    };
    assert_ne!(rewritten, created.version);
    let fetched = svc
        .get_node(Request::new(graph::GetNodeRequest {
            node_id: created.node_id,
        }))
        .await
        .expect("get_node")
        .into_inner();
    assert_eq!(
        fetched.version, rewritten,
        "the rewrite's commit, after compaction"
    );

    assert!(
        database
            .write()
            .engine()
            // A store of its own is shard 1.
            .forget_revision(Partition::Node, &encode_node_key(1, node))
            .expect("forget"),
        "the node's record"
    );
    let refused = svc
        .get_node(Request::new(graph::GetNodeRequest {
            node_id: created.node_id,
        }))
        .await
        .expect_err("a node whose commit is not known has no version to report");
    assert_eq!(
        refused.code(),
        tonic::Code::FailedPrecondition,
        "{refused:?}"
    );
    assert_eq!(
        refused
            .get_details_error_info()
            .map(|info| info.reason)
            .as_deref(),
        Some("REVISION_UNAVAILABLE"),
        "{refused:?}"
    );
}

/// A durable read on a journaled store reads below an unsynced commit, so
/// its snapshot is under the present; when the journal syncs while the read
/// runs, nothing but the read's own pin keeps the watermark from passing
/// that snapshot once the read returns, under a zero retention window. The
/// version is read there all the same: get_node answers with the version of
/// the state it returned, never a retention refusal for history it had just
/// read.
#[tokio::test(flavor = "multi_thread")]
async fn get_node_reads_its_version_where_a_durable_read_chose_its_snapshot() {
    use coordinode_core::txn::read_concern::ReadConcernLevel;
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
    let database = Arc::new(RwLock::new(
        Database::open_with_config(config).expect("open database"),
    ));
    {
        let mut db = database.write();
        db.set_retention_window(std::time::Duration::ZERO);
        db.set_read_concern(ReadConcernLevel::Majority);
    }
    let svc = GraphServiceImpl::new(Arc::clone(&database));

    let created = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Probe".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create")
        .into_inner();

    // An unsynced commit after it: a durable read now chooses a snapshot
    // below the present. Anything else syncing the journal in between (a
    // background writer may) leaves the commit synced, which the store is
    // free to do; the setup then writes another.
    let engine = database.read().engine_shared();
    database.write().set_write_concern(WriteConcern::memory());
    let unsynced = (0..20).find_map(|_| {
        let ts = database
            .write()
            .execute_cypher_full("CREATE (:Traffic)", None, None, None, None)
            .expect("unsynced write")
            .commit_ts()
            .expect("committed");
        (engine.pending_commits().durable_ceiling() <= ts).then_some(ts)
    });
    assert!(unsynced.is_some(), "a traffic commit stays unsynced");

    // The journal syncs once the read has pinned its snapshot.
    let synced = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let hook_synced = Arc::clone(&synced);
    let hook_engine = Arc::clone(&engine);
    engine.set_snapshot_pinned_hook(Some(Box::new(move || {
        hook_engine.sync_applied().expect("sync the journal");
        hook_synced.store(true, std::sync::atomic::Ordering::SeqCst);
    })));

    let fetched = svc
        .get_node(Request::new(graph::GetNodeRequest {
            node_id: created.node_id,
        }))
        .await
        .expect("the version of the state the read returned")
        .into_inner();
    assert!(
        synced.load(std::sync::atomic::Ordering::SeqCst),
        "the journal synced inside the read"
    );
    assert_eq!(fetched.node_id, created.node_id);
    assert_eq!(fetched.version, created.version, "the creating commit");
}

/// A Raft fence that never pauses anything: marks the store as one whose
/// commits arrive through a consensus log, as a replicated member's is.
struct LogApplied;

impl coordinode_storage::engine::core::RaftApplyFence for LogApplied {
    fn with_applies_paused(
        &self,
        _work: &mut dyn FnMut(
            &mut coordinode_storage::engine::core::RaftApplyState,
            &[u8],
        ) -> coordinode_storage::error::StorageResult<()>,
    ) -> coordinode_storage::error::StorageResult<()> {
        Ok(())
    }
}

/// On a replicated member a read's receipt stops at what the closed bound
/// and the applied commits cover, which can be well below the snapshot the
/// read chose; the history under the receipt may be collected while the
/// read's own snapshot is held. get_node reads the version on that
/// snapshot: the commit of the state it returned, not a refusal at the
/// receipt, and not a later write landing after the snapshot.
#[tokio::test(flavor = "multi_thread")]
async fn get_node_reads_its_version_on_its_snapshot_not_at_its_receipt() {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    database
        .write()
        .set_retention_window(std::time::Duration::ZERO);
    let svc = GraphServiceImpl::new(Arc::clone(&database));

    let created = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Probe".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create")
        .into_inner();

    // Once the read has pinned its snapshot: a write to the node lands after
    // it, and the store becomes one whose commits arrive through a log with
    // no closed bound yet, so the read's receipt names a point far below
    // its snapshot, already under the watermark.
    let later = Arc::new(std::sync::Mutex::new(None));
    let hook_later = Arc::clone(&later);
    let hook_database = Arc::clone(&database);
    let engine = database.read().engine_shared();
    let hook_engine = Arc::clone(&engine);
    engine.set_snapshot_pinned_hook(Some(Box::new(move || {
        // The read's own shared lock is held; no writer waits behind it.
        let written = hook_database
            .read()
            .execute_cypher_shared("MATCH (n:Probe) SET n.v = 2", None, None, None, None)
            .expect("a write after the read's snapshot")
            .commit_ts();
        *hook_later.lock().expect("later") = written;
        hook_engine.register_raft_fence(Arc::new(LogApplied));
    })));

    let fetched = svc
        .get_node(Request::new(graph::GetNodeRequest {
            node_id: created.node_id,
        }))
        .await
        .expect("the version of the state the read returned")
        .into_inner();
    let later = later
        .lock()
        .expect("later")
        .expect("the later write committed");
    assert!(
        !fetched.properties.contains_key("v"),
        "the read's snapshot is before the later write"
    );
    assert_ne!(fetched.version, later, "not the version of the later write");
    assert_eq!(fetched.version, created.version, "the creating commit");
}

/// get_node returns labels and properties for the created node.
///
/// Regression: `RETURN n, n.__label__` strips `n.*` in Project; `RETURN *` is required.
#[tokio::test]
async fn get_node_returns_labels_and_properties() {
    let (svc, _dir) = test_service();

    let created = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Widget".to_string()],
            properties: {
                let mut m = std::collections::HashMap::new();
                m.insert(
                    "size".to_string(),
                    common::PropertyValue {
                        value: Some(crate::proto::common::property_value::Value::StringValue(
                            "large".to_string(),
                        )),
                    },
                );
                m
            },
            operation: None,
        }))
        .await
        .expect("create should succeed")
        .into_inner();

    let fetched = svc
        .get_node(Request::new(graph::GetNodeRequest {
            node_id: created.node_id,
        }))
        .await
        .expect("get_node should succeed")
        .into_inner();

    assert_eq!(fetched.node_id, created.node_id);
    assert!(
        !fetched.labels.is_empty(),
        "get_node must populate labels, got empty vec"
    );
    assert!(
        fetched.labels.contains(&"Widget".to_string()),
        "labels must contain 'Widget', got {:?}",
        fetched.labels
    );
    assert!(
        fetched.properties.contains_key("size"),
        "get_node must populate properties, got {:?}",
        fetched.properties.keys().collect::<Vec<_>>()
    );
}

/// get_node returns not_found for a non-existent node.
#[tokio::test]
async fn get_node_not_found() {
    let (svc, _dir) = test_service();

    let result = svc
        .get_node(Request::new(graph::GetNodeRequest { node_id: 99999 }))
        .await;

    assert!(result.is_err());
    assert_eq!(result.unwrap_err().code(), tonic::Code::NotFound);
}

/// create_edge connects two nodes and returns edge_id > 0.
#[tokio::test]
async fn create_edge_returns_nonzero_id() {
    let (svc, _dir) = test_service();

    let a = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["A".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create A")
        .into_inner();

    let b = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["B".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create B")
        .into_inner();

    let edge = svc
        .create_edge(Request::new(graph::CreateEdgeRequest {
            edge_type: "KNOWS".to_string(),
            source_node_id: a.node_id,
            target_node_id: b.node_id,
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create_edge should succeed")
        .into_inner();

    assert!(edge.edge_id > 0, "edge_id must be > 0");
    assert_eq!(edge.source_node_id, a.node_id);
    assert_eq!(edge.target_node_id, b.node_id);
}

/// Regression: node created via create_node RPC must be visible via CypherService
/// sharing the same Database instance.
///
/// On the live server, `create_node` was observed to return `node_id = 0` and
/// the node was not findable via `MATCH`. This test verifies cross-service
/// persistence: GraphService write → CypherService read must observe the mutation.
///
/// If this test fails, the two services are using different Database instances
/// (broken wiring in `main.rs`).
#[tokio::test]
async fn create_node_visible_via_cypher_service() {
    use crate::proto::query;
    use crate::services::cypher::CypherServiceImpl;
    use query::cypher_service_server::CypherService as _;

    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));

    // Both services share the same Arc — exactly as main.rs wires them.
    let graph_svc = GraphServiceImpl::new(Arc::clone(&database));
    let cypher_svc = CypherServiceImpl::new(Arc::clone(&database));

    // Create node via GraphService RPC.
    let created = graph_svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["RegTest".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create_node should succeed")
        .into_inner();

    assert!(
        created.node_id > 0,
        "node_id must be > 0, got {}",
        created.node_id
    );

    // Verify via CypherService that the node exists.
    let resp = cypher_svc
        .execute_cypher(crate::services::namespace::named(
            query::ExecuteCypherRequest {
                query: "MATCH (n:RegTest) RETURN n".to_string(),
                parameters: std::collections::HashMap::new(),
                read_preference: 0, // unspecified → the server default
                read_concern: None, // omitted → the server default
                write_concern: None,
                ..Default::default()
            },
        ))
        .await
        .expect("execute_cypher should succeed")
        .into_inner();

    assert_eq!(
        resp.rows.len(),
        1,
        "node created via GraphService must be visible via CypherService, got {} rows",
        resp.rows.len()
    );
}

/// cypher_ident escapes backticks.
#[test]
fn cypher_ident_escapes() {
    assert_eq!(cypher_ident("Person"), "`Person`");
    assert_eq!(cypher_ident("my`type"), "`my``type`");
}

/// Helper: create A -[LINK]-> B and return (svc, a_id, b_id).
async fn setup_two_nodes_with_edge() -> (GraphServiceImpl, tempfile::TempDir, u64, u64) {
    let (svc, dir) = test_service();

    let a = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["X".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create A")
        .into_inner();

    let b = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Y".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create B")
        .into_inner();

    svc.create_edge(Request::new(graph::CreateEdgeRequest {
        edge_type: "LINK".to_string(),
        source_node_id: a.node_id,
        target_node_id: b.node_id,
        properties: std::collections::HashMap::new(),
        operation: None,
    }))
    .await
    .expect("create edge")
    .into_inner();

    (svc, dir, a.node_id, b.node_id)
}

/// Regression: traverse OUTBOUND from A must reach B (default behaviour).
#[tokio::test]
async fn traverse_outbound_reaches_target() {
    let (svc, _dir, a_id, b_id) = setup_two_nodes_with_edge().await;

    let resp = svc
        .traverse(Request::new(graph::TraverseRequest {
            start_node_id: a_id,
            max_depth: 1,
            edge_type: "LINK".to_string(),
            direction: graph::TraversalDirection::Outbound as i32,
            pagination: None,
        }))
        .await
        .expect("traverse outbound should succeed")
        .into_inner();

    let ids: Vec<u64> = resp.nodes.iter().map(|n| n.node_id).collect();
    assert!(
        ids.contains(&b_id),
        "outbound traverse from A must reach B; got ids={ids:?}"
    );
}

/// Regression: traverse INBOUND from B must reach A.
///
/// Previously the service ignored req.direction and always emitted `->`,
/// so INBOUND from B would return nothing. This test verifies the fix.
#[tokio::test]
async fn traverse_inbound_reaches_source() {
    let (svc, _dir, a_id, b_id) = setup_two_nodes_with_edge().await;

    let resp = svc
        .traverse(Request::new(graph::TraverseRequest {
            start_node_id: b_id,
            max_depth: 1,
            edge_type: "LINK".to_string(),
            direction: graph::TraversalDirection::Inbound as i32,
            pagination: None,
        }))
        .await
        .expect("traverse inbound should succeed")
        .into_inner();

    let ids: Vec<u64> = resp.nodes.iter().map(|n| n.node_id).collect();
    assert!(
        ids.contains(&a_id),
        "inbound traverse from B must reach A; got ids={ids:?}"
    );
}

/// Regression: traverse BOTH from B must also reach A via the reverse edge.
#[tokio::test]
async fn traverse_both_reaches_source_from_target() {
    let (svc, _dir, a_id, b_id) = setup_two_nodes_with_edge().await;

    let resp = svc
        .traverse(Request::new(graph::TraverseRequest {
            start_node_id: b_id,
            max_depth: 1,
            edge_type: "LINK".to_string(),
            direction: graph::TraversalDirection::Both as i32,
            pagination: None,
        }))
        .await
        .expect("traverse both should succeed")
        .into_inner();

    let ids: Vec<u64> = resp.nodes.iter().map(|n| n.node_id).collect();
    assert!(
        ids.contains(&a_id),
        "BOTH traverse from B must reach A; got ids={ids:?}"
    );
}

/// Regression: OUTBOUND from B must NOT reach A (edge is A→B, not B→A).
#[tokio::test]
async fn traverse_outbound_does_not_traverse_reverse() {
    let (svc, _dir, _a_id, b_id) = setup_two_nodes_with_edge().await;

    let resp = svc
        .traverse(Request::new(graph::TraverseRequest {
            start_node_id: b_id,
            max_depth: 1,
            edge_type: "LINK".to_string(),
            direction: graph::TraversalDirection::Outbound as i32,
            pagination: None,
        }))
        .await
        .expect("traverse outbound from B should succeed")
        .into_inner();

    // B has no outbound LINK edges — result must be empty.
    assert!(
        resp.nodes.is_empty(),
        "outbound traverse from B must return nothing (edge is A→B); got {:?}",
        resp.nodes.len()
    );
}

/// Traverse gives nodes, each once: two ways round a diamond and two
/// relationships of one pair lead to one node, and the page size counts nodes.
#[tokio::test]
async fn traverse_gives_a_node_of_several_paths_once() {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    let ids: Vec<u64> = {
        let mut db = database.write();
        for statement in [
            "CREATE EDGE TYPE CITES WITH (context: STRING NOT NULL) DISCRIMINATED BY (context)",
            "CREATE (s:D {n: 0}), (l:D {n: 1}), (r:D {n: 2}), (m:D {n: 3}), \
             (s)-[:LINK]->(l), (s)-[:LINK]->(r), (l)-[:LINK]->(m), (r)-[:LINK]->(m), \
             (s)-[:CITES {context: 'x'}]->(l), (s)-[:CITES {context: 'y'}]->(l)",
        ] {
            db.execute_cypher(statement).expect("seed");
        }
        db.execute_cypher("MATCH (d:D) RETURN id(d) AS id ORDER BY d.n")
            .expect("the ids")
            .iter()
            .map(|row| match row.get("id") {
                Some(coordinode_core::graph::types::Value::Int(id)) => *id as u64,
                other => panic!("an id: {other:?}"),
            })
            .collect()
    };
    let svc = GraphServiceImpl::new(database);

    // An empty type walks every type, so the pair of `s` and `l` has three
    // relationships there.
    for (edge_type, page_size, expected) in [
        ("LINK", 0, vec![ids[1], ids[2], ids[3]]),
        ("LINK", 3, vec![ids[1], ids[2], ids[3]]),
        ("CITES", 0, vec![ids[1]]),
        ("CITES", 2, vec![ids[1]]),
        ("", 3, vec![ids[1], ids[2], ids[3]]),
    ] {
        let resp = svc
            .traverse(Request::new(graph::TraverseRequest {
                start_node_id: ids[0],
                max_depth: 2,
                edge_type: edge_type.to_string(),
                direction: graph::TraversalDirection::Outbound as i32,
                pagination: (page_size > 0).then(|| crate::proto::common::PaginationRequest {
                    page_size,
                    page_token: String::new(),
                }),
            }))
            .await
            .expect("traverse")
            .into_inner();
        let mut reached: Vec<u64> = resp.nodes.iter().map(|n| n.node_id).collect();
        reached.sort_unstable();
        let mut expected = expected;
        expected.sort_unstable();
        assert_eq!(reached, expected, "'{edge_type}', page of {page_size}");
    }
}

/// Regression: traverse must populate labels and properties in returned nodes.
///
/// Before fix: `labels: vec![]`, `properties: HashMap::new()` always.
/// After fix: labels contain the primary label, properties contain the node's properties.
#[tokio::test]
async fn traverse_returns_labels_and_properties() {
    let (svc, _dir) = test_service();

    // Create a source node.
    let src = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Source".to_string()],
            properties: std::collections::HashMap::new(),
            operation: None,
        }))
        .await
        .expect("create source")
        .into_inner();

    // Create a target node with a label and a property.
    let dst = svc
        .create_node(Request::new(graph::CreateNodeRequest {
            labels: vec!["Target".to_string()],
            properties: {
                let mut m = std::collections::HashMap::new();
                m.insert(
                    "color".to_string(),
                    common::PropertyValue {
                        value: Some(crate::proto::common::property_value::Value::StringValue(
                            "blue".to_string(),
                        )),
                    },
                );
                m
            },
            operation: None,
        }))
        .await
        .expect("create target")
        .into_inner();

    svc.create_edge(Request::new(graph::CreateEdgeRequest {
        edge_type: "POINTS_TO".to_string(),
        source_node_id: src.node_id,
        target_node_id: dst.node_id,
        properties: std::collections::HashMap::new(),
        operation: None,
    }))
    .await
    .expect("create edge");

    let resp = svc
        .traverse(Request::new(graph::TraverseRequest {
            start_node_id: src.node_id,
            max_depth: 1,
            edge_type: "POINTS_TO".to_string(),
            direction: graph::TraversalDirection::Outbound as i32,
            pagination: None,
        }))
        .await
        .expect("traverse should succeed")
        .into_inner();

    assert_eq!(resp.nodes.len(), 1, "should return exactly the target node");
    let node = &resp.nodes[0];

    assert_eq!(node.node_id, dst.node_id, "node_id must match");

    // Labels must not be empty.
    assert!(
        !node.labels.is_empty(),
        "traverse must populate labels, got empty vec"
    );
    assert!(
        node.labels.contains(&"Target".to_string()),
        "labels must contain 'Target', got {:?}",
        node.labels
    );

    // Properties must not be empty.
    assert!(
        node.properties.contains_key("color"),
        "traverse must populate properties, got {:?}",
        node.properties.keys().collect::<Vec<_>>()
    );
}
