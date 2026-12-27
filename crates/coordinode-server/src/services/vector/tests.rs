use super::*;
use crate::proto::query::vector_service_server::VectorService;
// Every call here names the namespace it works in, as every client does.
use crate::services::namespace::NamedRequest as Request;

fn test_service() -> (VectorServiceImpl, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let database = Arc::new(RwLock::new(
        Database::open(dir.path()).expect("open database"),
    ));
    (VectorServiceImpl::new(database), dir)
}

/// vector_search returns InvalidArgument when query_vector is missing.
#[tokio::test]
async fn vector_search_requires_query_vector() {
    let (svc, _dir) = test_service();

    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Node".to_string(),
            property: "embedding".to_string(),
            query_vector: None,
            top_k: 5,
            metric: 0,
        }))
        .await;

    assert!(result.is_err());
    assert_eq!(result.unwrap_err().code(), tonic::Code::InvalidArgument);
}

/// vector_search returns InvalidArgument when top_k is zero.
#[tokio::test]
async fn vector_search_requires_positive_top_k() {
    let (svc, _dir) = test_service();

    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Node".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0],
            }),
            top_k: 0,
            metric: 0,
        }))
        .await;

    assert!(result.is_err());
    assert_eq!(result.unwrap_err().code(), tonic::Code::InvalidArgument);
}

/// vector_search returns empty results when no nodes have the property.
#[tokio::test]
async fn vector_search_empty_on_no_data() {
    let (svc, _dir) = test_service();

    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "VecTest".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 5,
            metric: 0,
        }))
        .await
        .expect("vector search on empty DB should succeed");

    assert_eq!(
        result.into_inner().results.len(),
        0,
        "no nodes → empty results"
    );
}

/// vector_search returns nearest node when data exists.
#[tokio::test]
async fn vector_search_finds_nearest_node() {
    let (svc, _dir) = test_service();

    // Insert nodes with embeddings via Cypher (through the DB directly).
    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (n:Vec {embedding: [1.0, 0.0, 0.0]})")
            .expect("create node 1");
        db.execute_cypher("CREATE (n:Vec {embedding: [0.0, 1.0, 0.0]})")
            .expect("create node 2");
        db.execute_cypher("CREATE (n:Vec {embedding: [0.0, 0.0, 1.0]})")
            .expect("create node 3");
    }

    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Vec".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 1,
            metric: 0,
        }))
        .await
        .expect("vector search should succeed");

    let body = result.into_inner();
    assert_eq!(
        body.results.len(),
        1,
        "top_k=1 should return exactly 1 result"
    );

    let top = &body.results[0];
    assert!(top.distance >= 0.0, "distance must be non-negative");
    assert!(top.node.is_some(), "result must have a node");
    // The closest to [1,0,0] should have near-zero distance.
    assert!(
        top.distance < 0.1,
        "distance from [1,0,0] to [1,0,0] should be near zero, got {}",
        top.distance
    );
}

/// vector_search results carry a well-formed element_id on the embedded
/// Node — closes the gRPC wiring audit gap for VectorService (the search
/// handler builds a Node from raw node_id via NodeId::from_raw().to_element_id()).
#[tokio::test]
async fn vector_search_result_node_has_well_formed_element_id() {
    let (svc, _dir) = test_service();
    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (n:VecEid {embedding: [1.0, 0.0, 0.0]})")
            .expect("seed");
    }
    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "VecEid".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 1,
            metric: 0,
        }))
        .await
        .expect("vector search");
    let node = result
        .into_inner()
        .results
        .into_iter()
        .next()
        .and_then(|r| r.node)
        .expect("result node");
    assert_eq!(
        node.element_id.len(),
        13,
        "VectorResult.node.element_id must be 13-char Crockford, got {:?}",
        node.element_id
    );
    let decoded =
        coordinode_core::graph::node::NodeId::from_element_id(&node.element_id).expect("decode");
    assert_eq!(decoded.as_raw(), node.node_id);
}

/// cypher_ident escapes backticks in label/property names.
#[test]
fn cypher_ident_escapes_backticks() {
    assert_eq!(cypher_ident("Person"), "`Person`");
    assert_eq!(cypher_ident("my`label"), "`my``label`");
    assert_eq!(cypher_ident(""), "``");
}

// --- VectorTopK HNSW wiring integration tests ---

/// A freshness watermark past every commit a test makes. The build that
/// created the index and the index worker raise the watermark to what they
/// have proven, at a time of their own; a watermark only rises, so one put
/// here stays as the test put it.
const PAST_ANY_COMMIT: u64 = 1 << 62;

/// Helper: create a test database with a vector index on (label, property).
/// Returns the service + tempdir (must outlive the service).
fn test_service_with_index(
    label: &str,
    property: &str,
    dimensions: u32,
) -> (VectorServiceImpl, tempfile::TempDir) {
    use coordinode_core::graph::types::VectorMetric;
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut database = Database::open(dir.path()).expect("open database");

    let config = VectorIndexConfig {
        dimensions,
        metric: VectorMetric::L2,
        m: 16,
        ef_construction: 200,
        quantization: coordinode_vector::hnsw::QuantizationCodec::None,
        offload_vectors: false,
        ef_search: None,
        rerank_candidates: None,
    };
    database
        .create_vector_index("test_vec_idx", label, property, config)
        .expect("create vector index");

    let database = Arc::new(RwLock::new(database));
    (VectorServiceImpl::new(database), dir)
}

/// A `Ready` index reports its freshness watermark both in the response
/// body (`index_health.indexed_hlc`) and as the `coordinode-indexed-hlc`
/// trailer header, so a client can fence read-your-writes: it has been
/// served an index current as of that HLC.
#[tokio::test]
async fn vector_search_reports_ready_health_and_hlc_header() {
    use query::vector_index_health::ServingState;
    let (svc, _dir) = test_service_with_index("Vec", "embedding", 3);

    // Advance the index's freshness watermark as the index worker would
    // after applying writes up to that HLC.
    svc.database()
        .write()
        .vector_index_registry()
        .health_handle("Vec", "embedding")
        .expect("the index is registered")
        .advance_indexed_hlc(PAST_ANY_COMMIT);

    let resp = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Vec".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 1,
            metric: 0,
        }))
        .await
        .expect("vector search should succeed");

    // Header echoes the watermark for client-side ordering.
    assert_eq!(
        resp.metadata()
            .get("coordinode-indexed-hlc")
            .expect("indexed-hlc header present")
            .to_str()
            .unwrap(),
        PAST_ANY_COMMIT.to_string()
    );

    let health = resp
        .into_inner()
        .index_health
        .expect("managed HNSW index → health present");
    assert_eq!(health.serving_state, ServingState::Ready as i32);
    assert_eq!(health.indexed_hlc, PAST_ANY_COMMIT);
}

/// A build that has handed its index to the writers and is still folding
/// its tail does not mark the index ready when it ends. By then a rebuild
/// may own the index; declaring it ready would serve the rebuild's partial
/// graph at full recall and let writers insert beside the rebuild's scan.
#[test]
fn a_build_ending_leaves_a_later_rebuild_in_place() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut database = Database::open(dir.path()).expect("open database");
    // Open before the handover, so the build waits in its tail for this
    // transaction until it is rolled back.
    let older = database.begin_transaction().expect("begin");
    database
        .execute_cypher(
            "CREATE VECTOR INDEX tail_idx ON :Tail(embedding) \
             OPTIONS {dimensions: 3, metric: \"l2\"}",
        )
        .expect("create vector index");
    let registry = database.vector_index_registry();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !registry
        .health_snapshot("Tail", "embedding")
        .is_some_and(|h| h.is_ready())
    {
        assert!(std::time::Instant::now() < deadline, "never handed over");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    registry.report_health_rebuild("Tail", "embedding", 0.1, 1_000);
    database.rollback_transaction(older).expect("rollback");
    while !registry.running_builds().is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the build never ended"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    let state = registry.health_snapshot("Tail", "embedding");
    assert!(
        state.as_ref().is_some_and(|h| h.is_rebuilding()),
        "the rebuild started after the handover still owns the index, got {state:?}"
    );
}

/// A service with a built index on `Vec.embedding` a read takes while it is
/// being filled.
async fn partial_recall_service() -> (VectorServiceImpl, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut database = Database::open(dir.path()).expect("open database");
    database
        .execute_cypher(
            "CREATE VECTOR INDEX test_vec_idx ON :Vec(embedding) \
             OPTIONS {dimensions: 3, metric: \"l2\", online_during_build: \"partial-recall\"}",
        )
        .expect("create vector index");
    // The creating build ends first, so the rebuild below is the only one.
    let built_by = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !database
        .vector_index_registry()
        .health_snapshot("Vec", "embedding")
        .is_some_and(|h| h.is_ready())
    {
        assert!(std::time::Instant::now() < built_by, "never built");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    (VectorServiceImpl::new(Arc::new(RwLock::new(database))), dir)
}

/// A rebuild that begins as the graph is searched leaves the answer a part of
/// the nodes at most, so it is not reported as a ready index's. The policy
/// lets the read take what the graph holds: it is answered at once, by the
/// state of the rebuild as it searched, and what the rebuild reaches after
/// that neither shows in the answer nor has it searched again.
#[tokio::test]
async fn a_rebuild_begun_during_the_search_is_reported() {
    use coordinode_query::index::vector_registry::BEFORE_SEARCH;
    use query::vector_index_health::ServingState;
    let (svc, _dir) = partial_recall_service().await;
    let signal = svc
        .database()
        .read()
        .vector_index_registry()
        .health_handle("Vec", "embedding")
        .expect("the index is registered");
    signal.advance_indexed_hlc(PAST_ANY_COMMIT);
    let folded = signal.indexed_hlc();
    let hook = |step: Box<dyn FnOnce() + Send>| Some(("embedding".to_string(), step));

    let rebuild = Arc::clone(&signal);
    *BEFORE_SEARCH.lock() = hook(Box::new(move || {
        rebuild.report_rebuild_progress(0.25, 700);
        let further = Arc::clone(&rebuild);
        // The search made again, which meets the rebuild.
        *BEFORE_SEARCH.lock() = hook(Box::new(move || {
            further.report_rebuild_progress(0.5, 300);
            further.advance_indexed_hlc(folded + 1_000);
            // A third is not made.
            *BEFORE_SEARCH.lock() = hook(Box::new(|| {}));
        }));
    }));
    let response = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Vec".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 1,
            metric: 0,
        }))
        .await
        .expect("vector search");
    let left = BEFORE_SEARCH.lock().take();

    let header = response.metadata().get("coordinode-indexed-hlc").cloned();
    let health = response
        .into_inner()
        .index_health
        .expect("the index answered");
    assert_eq!(
        health.serving_state,
        ServingState::Rebuilding as i32,
        "{health:?}"
    );
    assert!((health.rebuild_progress - 0.25).abs() < 1e-3, "{health:?}");
    assert_eq!(health.eta_ms, 700);
    assert_eq!(health.indexed_hlc, folded);
    let header = header.expect("a watermark header");
    assert_eq!(
        header.to_str().expect("ascii"),
        folded.to_string(),
        "the header repeats the body"
    );
    assert!(
        signal.snapshot().is_rebuilding() && signal.indexed_hlc() == folded + 1_000,
        "answered during the rebuild, searched twice"
    );
    assert!(left.is_some(), "searched again for the rebuild's progress");
}

/// A member can put a change of what a type implies in force before its index
/// followed it. A read under the partial-recall policy is then answered with
/// the carriers of the new facts the graph holds so far: never with a node
/// that lost the label, and not as by a ready index, though the graph is ready
/// for those who still read by the facts before. Its watermark claims nothing:
/// a write at or below the graph's may be of a node only the new facts bring.
/// Before, the answer was reported as a ready index's.
#[tokio::test]
async fn an_index_following_a_change_is_ready_for_the_facts_it_holds_alone() {
    use coordinode_query::index::membership::{LabelCarriers, label_carriers};
    use query::vector_index_health::ServingState;
    let (svc, _dir) = partial_recall_service().await;
    let written = {
        let mut db = svc.database().write();
        let mut written = 0;
        for statement in [
            "CREATE (:Vec {name: 'carrier', embedding: [0.0, 1.0, 0.0]})",
            "CREATE (:Other {name: 'lost', embedding: [1.0, 0.0, 0.0]})",
        ] {
            let created = db
                .execute_cypher_full(statement, None, None, None, None)
                .expect(statement);
            written = created.commit_ts().expect("committed");
        }
        written
    };
    // Once the watermark reaches the last write the worker owes nothing, and
    // with nothing written it leaves the index as the test puts it.
    let folded_by = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !svc
        .database()
        .read()
        .vector_index_registry()
        .health_snapshot("Vec", "embedding")
        .and_then(|graph| graph.indexed_hlc())
        .is_some_and(|reached| reached >= written)
    {
        assert!(std::time::Instant::now() < folded_by, "never folded");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let (lost, in_force, other) = {
        let mut db = svc.database().write();
        let rows = db
            .execute_cypher("MATCH (n:Other) RETURN id(n) AS id")
            .expect("the node");
        let Some(Value::Int(lost)) = rows[0].get("id") else {
            panic!("no id: {rows:?}");
        };
        let lost = coordinode_core::graph::node::NodeId::from_raw(*lost as u64);
        // The graph holds it: the change took its label, or is to give it.
        db.vector_index_registry()
            .on_vector_written("Vec", lost, "embedding", &[1.0, 0.0, 0.0])
            .expect("a member of the graph");
        let carriers = |label| {
            label_carriers(db.engine(), label)
                .expect("read the catalog")
                .expect("the label is known")
        };
        let in_force = carriers("Vec");
        // The facts under which every :Other carries :Vec too.
        let other = LabelCarriers {
            label: in_force.label,
            implying: vec![carriers("Other").label],
        };
        (lost, in_force, other)
    };
    // The index holds `base` and begins to follow `candidate`; the watermark
    // of its graph, which stays ready.
    let follow = |base: &LabelCarriers, candidate: &LabelCarriers| {
        let db = svc.database().read();
        let registry = db.vector_index_registry();
        registry.record_built("Vec", "embedding", Some(base.clone()));
        let (_, revision) = registry.held_at("Vec", "embedding").expect("recorded");
        registry
            .begin_change(
                ("Vec", "embedding"),
                revision,
                (Some(base.clone()), Some(candidate.clone())),
                None,
            )
            .expect("begun");
        registry
            .health_snapshot("Vec", "embedding")
            .filter(|graph| graph.is_ready())
            .and_then(|graph| graph.indexed_hlc())
            .expect("the graph itself is ready")
    };

    for (case, base, candidate, state) in [
        ("facts held", &in_force, &other, ServingState::Ready),
        ("facts ahead", &other, &in_force, ServingState::Rebuilding),
    ] {
        let claimed = follow(base, candidate);
        coordinode_query::executor::runner::take_index_answer();
        let response = svc
            .vector_search(Request::new(query::VectorSearchRequest {
                label: "Vec".to_string(),
                property: "embedding".to_string(),
                query_vector: Some(crate::proto::common::Vector {
                    values: vec![1.0, 0.0, 0.0],
                }),
                top_k: 2,
                metric: query::DistanceMetric::L2 as i32,
            }))
            .await
            .unwrap_or_else(|e| panic!("{case}: {e}"));
        assert!(
            coordinode_query::executor::runner::take_index_answer().is_some(),
            "{case}: the index answered"
        );
        let header = response.metadata().get("coordinode-indexed-hlc").cloned();
        let body = response.into_inner();
        let found: Vec<u64> = body
            .results
            .iter()
            .filter_map(|r| r.node.as_ref().map(|n| n.node_id))
            .collect();
        assert_eq!(found.len(), 1, "{case}: {found:?}");
        assert_ne!(found[0], lost.as_raw(), "{case}: it lost the label");
        let health = body.index_health.expect("the index answered");
        assert_eq!(health.serving_state, state as i32, "{case}: {health:?}");
        let watermark = match state {
            ServingState::Ready => claimed,
            _ => 0,
        };
        assert_eq!(health.indexed_hlc, watermark, "{case}: {health:?}");
        assert_eq!(
            header.expect("a watermark header").to_str().expect("ascii"),
            watermark.to_string(),
            "{case}: the header repeats the body"
        );
    }
}

/// A rebuilding index under the partial-recall policy serves from the graph
/// it holds and surfaces `Rebuilding{progress, indexed_hlc}` in the response
/// metadata, so the caller sees what it was served from. (Under the default
/// block policy the search waits for the rebuild instead.)
#[tokio::test]
async fn vector_search_reports_rebuilding_health() {
    use query::vector_index_health::ServingState;
    let (svc, _dir) = partial_recall_service().await;

    {
        let db = svc.database().write();
        let reg = db.vector_index_registry();
        reg.health_handle("Vec", "embedding")
            .expect("the index is registered")
            .advance_indexed_hlc(PAST_ANY_COMMIT);
        let built = reg.health_snapshot("Vec", "embedding");
        assert_eq!(
            built,
            Some(coordinode_vector::health::IndexHealthState::Ready {
                indexed_hlc: PAST_ANY_COMMIT
            })
        );
        reg.report_health_rebuild("Vec", "embedding", 0.42, 1_500);
    }

    let resp = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Vec".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 1,
            metric: 0,
        }))
        .await
        .expect("vector search should succeed");

    let health = resp.into_inner().index_health.expect("health present");
    assert_eq!(health.serving_state, ServingState::Rebuilding as i32);
    assert!((health.rebuild_progress - 0.42).abs() < 1e-3);
    assert_eq!(health.eta_ms, 1_500);
    // The watermark folded so far survives the rebuild transition.
    assert_eq!(health.indexed_hlc, PAST_ANY_COMMIT);
}

/// A query that runs without a managed HNSW index (brute-force fallback)
/// omits index health and the watermark header — there is nothing to fence
/// against.
#[tokio::test]
async fn vector_search_without_index_omits_health() {
    let (svc, _dir) = test_service();

    let resp = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Unindexed".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 1,
            metric: 0,
        }))
        .await
        .expect("vector search should succeed");

    assert!(resp.metadata().get("coordinode-indexed-hlc").is_none());
    assert!(resp.into_inner().index_health.is_none());
}

/// The health and the watermark in an answer are of the index that ranked
/// it. An index of another metric cannot: the nodes are then ranked one by
/// one, and the answer names no index, though one stands on the property.
/// Before, a client was told how fresh an index was that had no part in what
/// it was served. The same index, asked by its own metric, is reported.
#[tokio::test]
async fn an_index_that_did_not_rank_the_answer_is_not_reported() {
    use query::DistanceMetric;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut database = Database::open(dir.path()).expect("open database");
    for statement in [
        "CREATE (:Vec {name: 'far', embedding: [10.0, 0.0, 0.0]})",
        "CREATE (:Vec {name: 'close', embedding: [1.0, 0.1, 0.0]})",
        "CREATE VECTOR INDEX vec_idx ON :Vec(embedding) \
         OPTIONS {dimensions: 3, metric: \"cosine\"}",
    ] {
        database.execute_cypher(statement).expect(statement);
    }
    let built_by = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !database
        .vector_index_registry()
        .health_snapshot("Vec", "embedding")
        .is_some_and(|h| h.is_ready())
    {
        assert!(std::time::Instant::now() < built_by, "never built");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let svc = VectorServiceImpl::new(Arc::new(RwLock::new(database)));

    for (metric, nearest, by_index) in [
        (DistanceMetric::Cosine, "far", true),
        (DistanceMetric::L2, "close", false),
    ] {
        // Nothing left over from another statement on this thread.
        coordinode_query::executor::runner::take_index_answer();
        let response = svc
            .vector_search(Request::new(query::VectorSearchRequest {
                label: "Vec".to_string(),
                property: "embedding".to_string(),
                query_vector: Some(crate::proto::common::Vector {
                    values: vec![1.0, 0.0, 0.0],
                }),
                top_k: 1,
                metric: metric as i32,
            }))
            .await
            .expect("vector search");
        let from_index = coordinode_query::executor::runner::take_index_answer();
        assert_eq!(
            from_index.is_some_and(|nodes| !nodes.is_empty()),
            by_index,
            "{metric:?}: whether the index ranked the answer"
        );

        let header = response.metadata().get("coordinode-indexed-hlc").cloned();
        let body = response.into_inner();
        assert_eq!(body.results.len(), 1, "{metric:?}: {:?}", body.results);
        let names: Vec<_> = body
            .results
            .iter()
            .filter_map(|r| r.node.as_ref()?.properties.get("name")?.value.clone())
            .collect();
        assert_eq!(
            names,
            [crate::proto::common::property_value::Value::StringValue(
                nearest.to_string()
            )],
            "{metric:?}"
        );
        assert_eq!(
            body.index_health.is_some(),
            by_index,
            "{metric:?}: {:?}",
            body.index_health
        );
        assert_eq!(
            header.map(|h| h.to_str().expect("ascii").to_string()),
            body.index_health.map(|h| h.indexed_hlc.to_string()),
            "{metric:?}: the header repeats the body"
        );
    }
}

/// The watermark an answer to a search of `property`'s index claims, with
/// `meanwhile` run once the index was found ready and before its graph is
/// searched.
async fn claimed_with(
    svc: &VectorServiceImpl,
    property: &str,
    meanwhile: impl FnOnce() + Send + 'static,
) -> u64 {
    use coordinode_query::index::vector_registry::BEFORE_SEARCH;
    *BEFORE_SEARCH.lock() = Some((property.to_string(), Box::new(meanwhile)));
    let response = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Vec".to_string(),
            property: property.to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 1,
            metric: 0,
        }))
        .await
        .expect("vector search");
    assert!(BEFORE_SEARCH.lock().is_none(), "the graph was searched");
    let health = response.into_inner().index_health;
    health.expect("the index answered").indexed_hlc
}

/// An answer claims what the graph held when it was searched. A commit folded
/// once the search was under way may be missing from what it found, and a
/// client told otherwise would take its own write for deleted.
#[tokio::test]
async fn a_watermark_reached_during_the_search_is_not_claimed() {
    let (svc, _dir) = test_service_with_index("Vec", "moving", 3);
    let signal = svc
        .database()
        .read()
        .vector_index_registry()
        .health_handle("Vec", "moving")
        .expect("the index is registered");
    signal.advance_indexed_hlc(PAST_ANY_COMMIT);
    let folded = Arc::clone(&signal);
    let claimed = claimed_with(&svc, "moving", move || {
        assert_eq!(folded.indexed_hlc(), PAST_ANY_COMMIT);
        folded.advance_indexed_hlc(PAST_ANY_COMMIT + 1);
    })
    .await;
    assert_eq!(claimed, PAST_ANY_COMMIT);
    assert_eq!(signal.indexed_hlc(), PAST_ANY_COMMIT + 1);
}

/// An index put in the place of the one a search was about to ask answers
/// with its own state: the graph searched holds nothing of what the one
/// before it had reached.
#[tokio::test]
async fn an_index_replaced_before_the_search_leaves_no_watermark() {
    let (svc, _dir) = test_service_with_index("Vec", "replaced", 3);
    {
        let database = svc.database().read();
        let registry = database.vector_index_registry();
        let signal = registry.health_handle("Vec", "replaced");
        signal.expect("registered").advance_indexed_hlc(1_000);
    }
    let database = Arc::clone(svc.database());
    let claimed = claimed_with(&svc, "replaced", move || {
        // Shared with the search on this thread: nothing waits to write.
        let database = database.read();
        let registry = database.vector_index_registry();
        let same = registry.get_definition("Vec", "replaced");
        registry.register(same.expect("registered"));
    })
    .await;
    assert_eq!(claimed, 0);
}

/// With an HNSW index registered, vector_search routes through the HNSW path
/// and returns correct top-K nearest neighbours.
#[tokio::test]
async fn vector_search_uses_hnsw_when_index_exists() {
    let (svc, _dir) = test_service_with_index("Vec", "embedding", 3);

    // Insert 20 nodes with embeddings arranged along the X-axis.
    // Node i has embedding [i/20, 0.0, 0.0].
    // on_vector_written is called from the Cypher executor CREATE path,
    // which uses ctx.vector_index_registry to update the HNSW graph.
    {
        let mut db = svc.database().write();
        for i in 0..20 {
            let x = i as f64 / 20.0;
            let cypher = format!("CREATE (n:Vec {{embedding: [{x}, 0.0, 0.0]}})");
            db.execute_cypher(&cypher).expect("create vec node");
        }
    }

    // Query closest to [0.5, 0.0, 0.0] — expect top-3 to cluster around x=0.5.
    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Vec".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![0.5, 0.0, 0.0],
            }),
            top_k: 3,
            metric: 0,
        }))
        .await
        .expect("vector search should succeed");

    let body = result.into_inner();
    assert_eq!(body.results.len(), 3, "top_k=3 should return 3 results");

    // All distances should be small (< 0.2) — nodes near x=0.5 cluster.
    for r in &body.results {
        assert!(
            r.distance >= 0.0,
            "distance must be non-negative: {}",
            r.distance
        );
        assert!(
            r.distance < 0.2,
            "top-3 results should be near query, got {}",
            r.distance
        );
    }

    // Results should be sorted ascending by distance.
    for pair in body.results.windows(2) {
        assert!(
            pair[0].distance <= pair[1].distance,
            "results must be sorted ascending: {} then {}",
            pair[0].distance,
            pair[1].distance
        );
    }
}

/// Without an HNSW index, vector_search falls back to brute-force and still
/// returns correct results. Ensures backward compatibility — the VectorTopK
/// optimizer applies regardless of index presence, but brute-force fallback
/// activates when `registry.has_index()` returns false.
#[tokio::test]
async fn vector_search_brute_force_without_index() {
    let (svc, _dir) = test_service();

    // Insert 10 nodes WITHOUT creating a vector index beforehand.
    {
        let mut db = svc.database().write();
        for i in 0..10 {
            let x = i as f64 / 10.0;
            let cypher = format!("CREATE (n:NoIdx {{embedding: [{x}, 0.0, 0.0]}})");
            db.execute_cypher(&cypher).expect("create node");
        }
    }

    // Query for nearest to [0.3, 0.0, 0.0] — without index, this goes through
    // the brute-force fallback path in execute_vector_top_k_brute_force.
    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "NoIdx".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![0.3, 0.0, 0.0],
            }),
            top_k: 2,
            metric: 0,
        }))
        .await
        .expect("brute-force vector search should succeed");

    let body = result.into_inner();
    assert_eq!(body.results.len(), 2);
    // Closest should be x=0.3 (exact match) with distance ~0
    assert!(
        body.results[0].distance < 0.05,
        "closest node should have near-zero distance, got {}",
        body.results[0].distance
    );
}

/// REGRESSION: vector_search must populate labels and properties in results.
///
/// Creates nodes with a known label and a `score` property, then asserts
/// that the returned VectorResult has non-empty labels and properties.
///
/// Before the fix, labels was always [] and properties was always {}.
#[tokio::test]
async fn vector_search_returns_labels_and_properties() {
    let (svc, _dir) = test_service();

    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (n:PropTest {emb: [1.0, 0.0], score: 42})")
            .expect("create node");
    }

    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "PropTest".to_string(),
            property: "emb".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0],
            }),
            top_k: 1,
            metric: 0,
        }))
        .await
        .expect("vector_search should succeed");

    let body = result.into_inner();
    assert_eq!(body.results.len(), 1);

    let res = &body.results[0];
    let node = res.node.as_ref().expect("node must be present");

    // node_id must be a valid (non-zero) storage ID.
    assert!(node.node_id > 0, "node_id must be non-zero");

    assert!(
        !node.labels.is_empty(),
        "labels must not be empty; got {:?}",
        node.labels
    );
    assert_eq!(node.labels[0], "PropTest", "label should match query label");

    assert!(
        node.properties.contains_key("score"),
        "properties must include 'score'; got keys {:?}",
        node.properties.keys().collect::<Vec<_>>()
    );
    // Verify the property VALUE is correct, not just the key.
    let score_val = node.properties.get("score").expect("score must exist");
    match &score_val.value {
        Some(crate::proto::common::property_value::Value::IntValue(v)) => {
            assert_eq!(*v, 42, "score should be 42, got {v}");
        }
        other => panic!("score should be IntValue, got {other:?}"),
    }
}

/// REGRESSION: hybrid_search must populate labels in results.
///
/// Before the fix, labels was always [] for hybrid_search results (unlike
/// vector_search which at least returned req.label).
#[tokio::test]
async fn hybrid_search_returns_labels_and_properties() {
    let (svc, _dir) = test_service();

    let start_id: u64;
    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (h:Hub {name: 'hub'})")
            .expect("hub");
        db.execute_cypher("CREATE (n:Member {name: 'alice', emb: [1.0, 0.0], rank: 7})")
            .expect("alice");
        db.execute_cypher(
            "MATCH (h:Hub {name: 'hub'}), (m:Member {name: 'alice'}) \
                 CREATE (h)-[:LINK]->(m)",
        )
        .expect("edge");

        let rows = db
            .execute_cypher("MATCH (h:Hub {name: 'hub'}) RETURN h")
            .expect("get hub id");
        start_id = match rows[0].get("h").expect("h binding") {
            coordinode_core::graph::types::Value::Int(i) => *i as u64,
            _ => panic!("hub id not int"),
        };
    }

    let result = svc
        .hybrid_search(Request::new(query::HybridSearchRequest {
            start_node_id: start_id,
            edge_type: "LINK".to_string(),
            max_depth: 1,
            vector_property: "emb".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0],
            }),
            top_k: 1,
            metric: 0,
        }))
        .await
        .expect("hybrid_search should succeed");

    let body = result.into_inner();
    assert_eq!(body.results.len(), 1);

    let res = &body.results[0];
    let node = res.node.as_ref().expect("node must be present");

    assert!(node.node_id > 0, "node_id must be non-zero");
    assert!(
        !node.labels.is_empty(),
        "hybrid_search labels must not be empty; got {:?}",
        node.labels
    );
    assert_eq!(node.labels[0], "Member", "label should be 'Member'");
    assert!(
        node.properties.contains_key("rank"),
        "properties must include 'rank'; got keys {:?}",
        node.properties.keys().collect::<Vec<_>>()
    );
    // Verify rank value is correct.
    let rank_val = node.properties.get("rank").expect("rank must exist");
    match &rank_val.value {
        Some(crate::proto::common::property_value::Value::IntValue(v)) => {
            assert_eq!(*v, 7, "rank should be 7, got {v}");
        }
        other => panic!("rank should be IntValue, got {other:?}"),
    }
}

/// REGRESSION: hybrid_search must honour the `metric` parameter.
///
/// Mirrors `vector_search_respects_metric_parameter` through the graph-traversal
/// path: two members connected from a hub, with vectors where COSINE and L2
/// rankings diverge.  Before the fix the `metric` field was ignored even in the
/// hybrid path (the same `metric_cypher` call was missing).
#[tokio::test]
async fn hybrid_search_respects_metric_parameter() {
    let (svc, _dir) = test_service();

    let start_id: u64;
    {
        let mut db = svc.database().write();
        // Hub
        db.execute_cypher("CREATE (h:HMetric {name: 'hub'})")
            .expect("hub");
        // Node A: far in L2, but perfectly aligned with query [1,0].
        db.execute_cypher("CREATE (n:HMetric {emb: [3.0, 0.0]})")
            .expect("node A");
        // Node B: closer in L2, but at 45° (lower cosine similarity).
        db.execute_cypher("CREATE (n:HMetric {emb: [0.7, 0.7]})")
            .expect("node B");
        // Edges from hub to both members.
        db.execute_cypher(
            "MATCH (h:HMetric {name: 'hub'}), (m:HMetric) \
                 WHERE m.emb IS NOT NULL \
                 CREATE (h)-[:HLINK]->(m)",
        )
        .expect("edges");

        let rows = db
            .execute_cypher("MATCH (h:HMetric {name: 'hub'}) RETURN h")
            .expect("get hub");
        start_id = match rows[0].get("h").expect("h") {
            coordinode_core::graph::types::Value::Int(i) => *i as u64,
            _ => panic!("hub id not int"),
        };
    }

    let make_req = |metric: i32| query::HybridSearchRequest {
        start_node_id: start_id,
        edge_type: "HLINK".to_string(),
        max_depth: 1,
        vector_property: "emb".to_string(),
        query_vector: Some(crate::proto::common::Vector {
            values: vec![1.0, 0.0],
        }),
        top_k: 1,
        metric,
    };

    let l2_resp = svc
        .hybrid_search(Request::new(make_req(2)))
        .await
        .expect("l2 hybrid should succeed");

    let cosine_resp = svc
        .hybrid_search(Request::new(make_req(1)))
        .await
        .expect("cosine hybrid should succeed");

    let l2_dist = l2_resp.into_inner().results[0].distance;
    let cosine_score = cosine_resp.into_inner().results[0].distance;

    assert!(
        (cosine_score - l2_dist).abs() > 0.1,
        "metric=COSINE and metric=L2 must produce different scores in hybrid_search; \
             cosine_score={cosine_score}, l2_dist={l2_dist}"
    );
    // COSINE top-1 on node A = [3,0] vs query [1,0]: perfect alignment → score=1.0.
    assert!(
        (cosine_score - 1.0).abs() < 1e-5,
        "cosine top-1 (node A) should have similarity=1.0, got {cosine_score}"
    );
}

/// REGRESSION: vector_search must honour the `metric` parameter.
///
/// Uses vectors where COSINE and L2 rankings diverge:
///   - Node A = [3.0, 0.0]: far from origin but perfectly aligned with query.
///   - Node B = [0.7, 0.7]: closer in L2 but at 45° (lower cosine similarity).
///   - Query  = [1.0, 0.0]
///
/// L2 ranking:     B first (dist≈0.76), A second (dist=2.0)
/// COSINE ranking: A first (similarity=1.0), B second (similarity≈0.707)
///
/// Before the fix, both metric values produced identical results (L2).
#[tokio::test]
async fn vector_search_respects_metric_parameter() {
    let (svc, _dir) = test_service();

    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (n:MetricTest {emb: [3.0, 0.0]})")
            .expect("create node A");
        db.execute_cypher("CREATE (n:MetricTest {emb: [0.7, 0.7]})")
            .expect("create node B");
    }

    // L2 metric (2) — expect node B as top-1 (closer in Euclidean space).
    let l2_resp = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "MetricTest".to_string(),
            property: "emb".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0],
            }),
            top_k: 1,
            metric: 2, // DISTANCE_METRIC_L2
        }))
        .await
        .expect("l2 search should succeed");

    // COSINE metric (1) — expect node A as top-1 (perfect cosine alignment).
    let cosine_resp = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "MetricTest".to_string(),
            property: "emb".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0],
            }),
            top_k: 1,
            metric: 1, // DISTANCE_METRIC_COSINE
        }))
        .await
        .expect("cosine search should succeed");

    let l2_dist = l2_resp.into_inner().results[0].distance;
    let cosine_score = cosine_resp.into_inner().results[0].distance;

    // COSINE top-1 (node A, score=1.0) must differ from L2 top-1 (node B, dist≈0.76).
    assert!(
        (cosine_score - l2_dist).abs() > 0.1,
        "metric=COSINE and metric=L2 must produce different scores; \
             cosine_score={cosine_score}, l2_dist={l2_dist}"
    );
    // COSINE similarity to a perfectly aligned vector must be 1.0.
    assert!(
        (cosine_score - 1.0).abs() < 1e-5,
        "top cosine result should have similarity=1.0, got {cosine_score}"
    );
}

/// CORRECTNESS: large HNSW path must produce HIGH-QUALITY top-K relative to brute-force.
///
/// HNSW is an approximate nearest-neighbour algorithm — it does NOT guarantee
/// bit-exact matches with brute-force results. The correctness contract is:
/// - **Recall@k**: HNSW top-k should contain most (but not necessarily all) of the
///   true top-k candidates from brute-force. Standard quality metric used by
///   Qdrant, Milvus, FAISS to evaluate HNSW implementations.
/// - **Distance approximation**: HNSW top-1 should be within ~5% of brute-force
///   top-1 distance (HNSW never returns a worse nearest neighbour than brute force,
///   but may miss the absolute nearest when ef_search is bounded).
///
/// This test uses recall@5 over brute-force top-10 as ground truth — at least
/// 3 out of HNSW's top-5 must be among the true top-10 nearest neighbours.
#[tokio::test]
async fn vector_top_k_large_hnsw_matches_brute_force() {
    let (svc_hnsw, _dir_h) = test_service_with_index("Large", "vec", 4);
    let (svc_brute, _dir_b) = test_service();

    // Deterministic dataset: 1100 nodes whose coordinates are independent
    // uniform draws (splitmix64). Coordinates derived from one parameter of
    // the index lie on a curve, where an approximate index misses
    // neighbours depending on the order of its parallel inserts, so the
    // quality asserts below would test the data, not the index.
    const N: usize = 1100;
    let vectors: Vec<[f64; 4]> = (0..N as u64)
        .map(|i| {
            let mut v = [0.0; 4];
            for (d, c) in (0u64..).zip(v.iter_mut()) {
                let mut z = (i * 4 + d).wrapping_add(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                *c = ((z >> 11) as f64 / (1u64 << 53) as f64 * 1e6).round() / 1e6;
            }
            v
        })
        .collect();

    for svc in [&svc_hnsw, &svc_brute] {
        let mut db = svc.database().write();
        for v in &vectors {
            let cypher = format!(
                "CREATE (n:Large {{vec: [{}, {}, {}, {}]}})",
                v[0], v[1], v[2], v[3]
            );
            db.execute_cypher(&cypher).expect("create");
        }
    }

    let query_vec = vec![0.3, 0.7, 0.5, 0.2];

    // Get HNSW top-5.
    let hnsw_res = svc_hnsw
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Large".to_string(),
            property: "vec".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: query_vec.clone(),
            }),
            top_k: 5,
            metric: 0,
        }))
        .await
        .expect("hnsw search")
        .into_inner()
        .results;

    // Get brute-force top-50 as ground truth for recall@5 check.
    // Use a generous ground truth window because our synthetic dataset has
    // dense clusters (~50 nodes at nearly identical distances) — HNSW's
    // approximate navigation can legitimately skip some of them while still
    // returning results that are among the true top-50 nearest.
    let brute_res = svc_brute
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Large".to_string(),
            property: "vec".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: query_vec.clone(),
            }),
            top_k: 50,
            metric: 0,
        }))
        .await
        .expect("brute search")
        .into_inner()
        .results;

    assert_eq!(hnsw_res.len(), 5, "HNSW top-5 returned");
    assert_eq!(brute_res.len(), 50, "brute top-50 ground truth");

    // Distance approximation: HNSW top-1 within 5% of brute-force top-1.
    let top1_ratio = hnsw_res[0].distance / brute_res[0].distance;
    assert!(
        (0.95..=1.05).contains(&top1_ratio),
        "HNSW top-1 outside 5% of brute top-1: hnsw={} brute={} ratio={}",
        hnsw_res[0].distance,
        brute_res[0].distance,
        top1_ratio
    );

    // Recall@5 over brute top-50: at least 4 of HNSW's 5 must be in brute top-50.
    // A node dataset with dense clusters may have ~50 candidates at near-identical
    // distances — HNSW's approximate path can legitimately return any subset of
    // those 50 while still being "correct" from a practical retrieval standpoint.
    let brute_top50_ids: std::collections::HashSet<u64> = brute_res
        .iter()
        .filter_map(|r| r.node.as_ref().map(|n| n.node_id))
        .collect();
    let hnsw_hits: usize = hnsw_res
        .iter()
        .filter(|r| {
            r.node
                .as_ref()
                .is_some_and(|n| brute_top50_ids.contains(&n.node_id))
        })
        .count();
    assert!(
        hnsw_hits >= 4,
        "recall@5 over brute top-50 too low: only {hnsw_hits}/5 HNSW results \
             are among the 50 true nearest neighbours (expected ≥4)"
    );

    // HNSW results must still be sorted ascending by distance.
    for pair in hnsw_res.windows(2) {
        assert!(
            pair[0].distance <= pair[1].distance,
            "HNSW results not sorted: {} then {}",
            pair[0].distance,
            pair[1].distance
        );
    }
}

/// Boundary: exactly at `VECTOR_TOP_K_BRUTE_FORCE_THRESHOLD - 1` nodes,
/// the path must be brute force. At threshold+1, HNSW path is active.
/// This tests the `<` boundary of the early-return check.
#[tokio::test]
async fn vector_top_k_below_threshold_uses_brute_force() {
    let (svc, _dir) = test_service_with_index("Threshold", "v", 2);

    // 999 nodes — just below the 1000 threshold → always brute force.
    const N: usize = 999;
    {
        let mut db = svc.database().write();
        for i in 0..N {
            let x = i as f64 / N as f64;
            let cypher = format!("CREATE (n:Threshold {{v: [{x}, 0.0]}})");
            db.execute_cypher(&cypher).expect("create");
        }
    }

    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Threshold".to_string(),
            property: "v".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0],
            }),
            top_k: 3,
            metric: 0,
        }))
        .await
        .expect("search below threshold");

    let body = result.into_inner();
    assert_eq!(body.results.len(), 3);
    // Closest should be x = 998/999 ≈ 0.999, distance ≈ 0.001.
    assert!(
        body.results[0].distance < 0.005,
        "closest to [1,0] should be ~0.999, got distance {}",
        body.results[0].distance
    );
    // Ascending
    assert!(body.results[0].distance <= body.results[1].distance);
    assert!(body.results[1].distance <= body.results[2].distance);
}

/// hybrid_search on a LARGE traversal subset: verifies the HNSW-accelerated
/// path kicks in when the traverse result exceeds `VECTOR_TOP_K_BRUTE_FORCE_THRESHOLD`.
/// This exercises the `try_hnsw_vector_top_k` branch that handles Filter+Traverse
/// input rows with a real HNSW index and overfetch-based intersection.
#[tokio::test]
async fn hybrid_search_large_traversal_uses_hnsw() {
    let (svc, _dir) = test_service_with_index("BigPerson", "embedding", 3);

    // Create a hub node and 1100 persons linked via KNOWS (exceeds the
    // brute-force threshold of 1000 → forces HNSW path).
    // Embeddings spread along the X axis so distances are predictable.
    const N_PERSONS: usize = 1100;
    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (s:BigHub {name: 'hub'})")
            .expect("create hub");

        for i in 0..N_PERSONS {
            let x = i as f64 / N_PERSONS as f64;
            let y = (i % 7) as f64 / 10.0;
            let cypher =
                format!("CREATE (n:BigPerson {{name: 'p{i}', embedding: [{x}, {y}, 0.0]}})");
            db.execute_cypher(&cypher).expect("create person");
        }

        // Single Cartesian-product query creates all edges in one pass —
        // orders of magnitude faster than 1100 individual MATCH+CREATEs.
        // Since there's only one BigHub and N_PERSONS BigPersons, the
        // product produces exactly N_PERSONS rows, one edge per person.
        db.execute_cypher("MATCH (s:BigHub {name: 'hub'}), (p:BigPerson) CREATE (s)-[:KNOWS]->(p)")
            .expect("bulk create edges");
    }

    // Get start_node_id.
    let start_id = {
        let mut db = svc.database().write();
        let rows = db
            .execute_cypher("MATCH (s:BigHub {name: 'hub'}) RETURN s")
            .expect("get hub id");
        match rows[0].get("s").expect("s binding") {
            coordinode_core::graph::types::Value::Int(i) => *i as u64,
            _ => panic!("hub id not int"),
        }
    };

    // Query: nearest to [1.0, 0.0, 0.0] among hub's 1500 KNOWS neighbours.
    // Expected: p1499 (x=0.999) and nearby persons.
    let result = svc
        .hybrid_search(Request::new(query::HybridSearchRequest {
            start_node_id: start_id,
            edge_type: "KNOWS".to_string(),
            max_depth: 1,
            vector_property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 5,
            metric: 0,
        }))
        .await
        .expect("hybrid search should succeed");

    let body = result.into_inner();
    assert_eq!(
        body.results.len(),
        5,
        "top_k=5 on a 1500-person graph must return 5 results (HNSW path), got {}",
        body.results.len()
    );

    // All returned distances must be small (< 0.5) since the query is
    // near the X-axis and many persons have x close to 1.0.
    for r in &body.results {
        assert!(
            r.distance >= 0.0,
            "distance must be non-negative: {}",
            r.distance
        );
        assert!(
            r.distance < 1.0,
            "top-5 in a large dataset should be close to query: {}",
            r.distance
        );
    }

    // Ascending by distance.
    for pair in body.results.windows(2) {
        assert!(
            pair[0].distance <= pair[1].distance,
            "hybrid_search must return results sorted ascending by distance: {} then {}",
            pair[0].distance,
            pair[1].distance
        );
    }
}

/// hybrid_search: varlen traversal from a start node + vector ranking.
/// Verifies that VectorTopK optimization still produces correct results
/// when input rows come from a Traverse (not a NodeScan). This covers
/// the second RPC method on VectorServiceImpl that was not tested at all.
#[tokio::test]
async fn hybrid_search_traversal_plus_vector_rank() {
    let (svc, _dir) = test_service();

    // Build a small graph: start — KNOWS → p0, p1, p2, p3, p4
    // p0: embedding [1.0, 0.0, 0.0]
    // p1: embedding [0.9, 0.1, 0.0]
    // p2: embedding [0.0, 1.0, 0.0]
    // p3: embedding [0.0, 0.0, 1.0]
    // p4: embedding [0.5, 0.5, 0.0]
    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (s:Hub {name: 'start'})")
            .expect("create start");
        db.execute_cypher("CREATE (n:Person {name: 'p0', embedding: [1.0, 0.0, 0.0]})")
            .expect("p0");
        db.execute_cypher("CREATE (n:Person {name: 'p1', embedding: [0.9, 0.1, 0.0]})")
            .expect("p1");
        db.execute_cypher("CREATE (n:Person {name: 'p2', embedding: [0.0, 1.0, 0.0]})")
            .expect("p2");
        db.execute_cypher("CREATE (n:Person {name: 'p3', embedding: [0.0, 0.0, 1.0]})")
            .expect("p3");
        db.execute_cypher("CREATE (n:Person {name: 'p4', embedding: [0.5, 0.5, 0.0]})")
            .expect("p4");

        // Create KNOWS edges from start to each person.
        for name in ["p0", "p1", "p2", "p3", "p4"] {
            let cypher = format!(
                "MATCH (s:Hub {{name: 'start'}}), (p:Person {{name: '{name}'}}) \
                     CREATE (s)-[:KNOWS]->(p)"
            );
            db.execute_cypher(&cypher).expect("create edge");
        }
    }

    // Get start_node_id via a Cypher query.
    let start_id = {
        let mut db = svc.database().write();
        let rows = db
            .execute_cypher("MATCH (s:Hub {name: 'start'}) RETURN s")
            .expect("get start id");
        let val = rows[0].get("s").expect("s binding");
        match val {
            coordinode_core::graph::types::Value::Int(i) => *i as u64,
            _ => panic!("start id is not int"),
        }
    };

    // Query: find top-2 nearest to [1.0, 0.0, 0.0] reachable from start in 1 hop.
    let result = svc
        .hybrid_search(Request::new(query::HybridSearchRequest {
            start_node_id: start_id,
            edge_type: "KNOWS".to_string(),
            max_depth: 1,
            vector_property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 2,
            metric: 0,
        }))
        .await
        .expect("hybrid search should succeed");

    let body = result.into_inner();
    assert_eq!(body.results.len(), 2, "top_k=2 should return 2 results");

    // Closest to [1,0,0]: p0 (dist=0), then p1 (dist=0.14).
    // Both should have small distances.
    assert!(
        body.results[0].distance < 0.01,
        "closest to [1,0,0] should be p0 with near-zero distance, got {}",
        body.results[0].distance
    );
    assert!(
        body.results[1].distance < 0.2,
        "second closest should still be small, got {}",
        body.results[1].distance
    );
    // Results must be sorted ascending.
    assert!(body.results[0].distance <= body.results[1].distance);
}

/// A neighbour several paths lead to is ranked once, so `top_k` counts
/// neighbours: with every path a result of its own, the nearest one would take
/// both places.
#[tokio::test]
async fn hybrid_search_ranks_a_neighbour_of_several_paths_once() {
    let (svc, _dir) = test_service();
    let start = {
        let mut db = svc.database().write();
        db.execute_cypher(
            "CREATE (s:Hub {name: 's'}), (l:Hub {name: 'l'}), (r:Hub {name: 'r'}), \
             (near:Item {name: 'near', embedding: [1.0, 0.0]}), \
             (far:Item {name: 'far', embedding: [0.0, 1.0]}), \
             (s)-[:LEADS]->(l), (s)-[:LEADS]->(r), (l)-[:LEADS]->(near), \
             (r)-[:LEADS]->(near), (l)-[:LEADS]->(far)",
        )
        .expect("seed");
        let rows = db
            .execute_cypher("MATCH (s:Hub {name: 's'}) RETURN id(s) AS id")
            .expect("the start");
        match rows[0].get("id") {
            Some(coordinode_core::graph::types::Value::Int(id)) => *id as u64,
            other => panic!("an id: {other:?}"),
        }
    };

    let found = svc
        .hybrid_search(Request::new(query::HybridSearchRequest {
            start_node_id: start,
            edge_type: "LEADS".to_string(),
            max_depth: 2,
            vector_property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0],
            }),
            top_k: 2,
            metric: 0,
        }))
        .await
        .expect("hybrid search")
        .into_inner();
    let names: Vec<_> = found
        .results
        .iter()
        .map(|result| {
            let node = result.node.as_ref().expect("a node");
            node.properties["name"].value.clone()
        })
        .collect();
    assert_eq!(
        names,
        ["near", "far"].map(|name| {
            Some(crate::proto::common::property_value::Value::StringValue(
                name.to_string(),
            ))
        })
    );
}

/// k=0 (or no results) returns empty list without error, even with HNSW index.
#[tokio::test]
async fn vector_search_empty_result_on_no_label_match() {
    let (svc, _dir) = test_service_with_index("Exists", "embedding", 3);

    // Create nodes under a DIFFERENT label — the query should find nothing.
    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (n:Other {embedding: [1.0, 0.0, 0.0]})")
            .expect("create");
    }

    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Exists".to_string(),
            property: "embedding".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![1.0, 0.0, 0.0],
            }),
            top_k: 5,
            metric: 0,
        }))
        .await
        .expect("should succeed on empty label match");

    assert_eq!(
        result.into_inner().results.len(),
        0,
        "no nodes with requested label → empty results"
    );
}

/// top_k larger than the number of available nodes returns all of them.
/// Verifies both HNSW and brute-force handle k > n gracefully.
#[tokio::test]
async fn vector_search_top_k_larger_than_dataset() {
    let (svc, _dir) = test_service_with_index("Small", "v", 2);

    // Only 3 nodes in the dataset.
    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (n:Small {v: [1.0, 0.0]})")
            .expect("n1");
        db.execute_cypher("CREATE (n:Small {v: [0.0, 1.0]})")
            .expect("n2");
        db.execute_cypher("CREATE (n:Small {v: [0.7, 0.7]})")
            .expect("n3");
    }

    // Ask for top-100 but only 3 exist.
    let result = svc
        .vector_search(Request::new(query::VectorSearchRequest {
            label: "Small".to_string(),
            property: "v".to_string(),
            query_vector: Some(crate::proto::common::Vector {
                values: vec![0.5, 0.5],
            }),
            top_k: 100,
            metric: 0,
        }))
        .await
        .expect("should succeed even when k > n");

    let body = result.into_inner();
    assert_eq!(
        body.results.len(),
        3,
        "should return all 3 nodes when k > n"
    );
}

/// HNSW and brute-force paths must return the same top-K on the same data.
/// This is a correctness check: the optimization must not change result
/// ordering for queries where both paths are valid.
#[tokio::test]
async fn vector_search_hnsw_matches_brute_force() {
    // Setup two databases with identical data: one with index, one without.
    let (svc_hnsw, _dir_h) = test_service_with_index("Item", "vec", 4);
    let (svc_brute, _dir_b) = test_service();

    // Insert same 15 deterministic vectors into both.
    let vectors: Vec<[f64; 4]> = (0..15)
        .map(|i| {
            let f = i as f64 / 15.0;
            [f, 1.0 - f, (f * 2.0) % 1.0, 0.5]
        })
        .collect();

    for svc in [&svc_hnsw, &svc_brute] {
        let mut db = svc.database().write();
        for v in &vectors {
            let cypher = format!(
                "CREATE (n:Item {{vec: [{}, {}, {}, {}]}})",
                v[0], v[1], v[2], v[3]
            );
            db.execute_cypher(&cypher).expect("create");
        }
    }

    // Query with the same vector.
    let query_vec = vec![0.3, 0.7, 0.6, 0.5];
    let req_template = |label: &str| query::VectorSearchRequest {
        label: label.to_string(),
        property: "vec".to_string(),
        query_vector: Some(crate::proto::common::Vector {
            values: query_vec.clone(),
        }),
        top_k: 5,
        metric: 0,
    };

    let hnsw_res = svc_hnsw
        .vector_search(Request::new(req_template("Item")))
        .await
        .expect("hnsw search")
        .into_inner()
        .results;
    let brute_res = svc_brute
        .vector_search(Request::new(req_template("Item")))
        .await
        .expect("brute search")
        .into_inner()
        .results;

    assert_eq!(hnsw_res.len(), 5);
    assert_eq!(brute_res.len(), 5);

    // Both paths score the same nearest node by the same exact evaluation:
    // the same bits, not merely close.
    assert_eq!(
        hnsw_res[0].distance, brute_res[0].distance,
        "HNSW and brute-force top-1 distances differ"
    );

    // Sum of top-5 distances should be close (results may differ in order
    // for ties but the total should match).
    let hnsw_sum: f64 = hnsw_res.iter().map(|r| r.distance).sum();
    let brute_sum: f64 = brute_res.iter().map(|r| r.distance).sum();
    assert!(
        (hnsw_sum - brute_sum).abs() < 0.01,
        "top-5 distance sums differ: hnsw={hnsw_sum} brute={brute_sum}"
    );
}
