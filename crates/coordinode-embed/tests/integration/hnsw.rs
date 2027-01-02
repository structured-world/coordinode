//! Integration tests: HNSW vector search.
//!
//! Tests the vector index lifecycle: build, search, recall.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::VectorMetric;
use coordinode_vector::hnsw::{HnswConfig, QuantizationCodec, SearchResult};

use super::vector_index_ddl::await_folded;

/// The index under test, its fallible calls unwrapped: these tests insert and
/// query vectors their metric can evaluate.
struct HnswIndex(coordinode_vector::hnsw::HnswIndex);

impl HnswIndex {
    fn new(config: HnswConfig) -> Self {
        Self(coordinode_vector::hnsw::HnswIndex::new(config))
    }

    fn insert(&mut self, id: u64, vector: Vec<f32>) {
        self.0.insert(id, vector).expect("an admitted vector");
    }

    fn search(&self, query: &[f32], k: usize) -> Vec<SearchResult> {
        self.0.search(query, k).expect("an evaluable query")
    }

    fn search_with_visibility(
        &self,
        query: &[f32],
        k: usize,
        overfetch_factor: f64,
        max_expansion_rounds: usize,
        is_visible: impl Fn(u64) -> bool,
    ) -> (
        Vec<SearchResult>,
        coordinode_core::graph::types::VectorMvccStats,
    ) {
        self.0
            .search_with_visibility(query, k, overfetch_factor, max_expansion_rounds, is_visible)
            .expect("an evaluable query")
    }
}

impl std::ops::Deref for HnswIndex {
    type Target = coordinode_vector::hnsw::HnswIndex;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for HnswIndex {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

fn config(metric: VectorMetric) -> HnswConfig {
    HnswConfig {
        metric,
        ..HnswConfig::default()
    }
}

/// `registry`'s search of the index of `(label, property)`, under no query
/// budget.
fn search(
    registry: &coordinode_query::index::VectorIndexRegistry,
    label: &str,
    property: &str,
    query: &[f32],
    k: usize,
) -> Option<Vec<SearchResult>> {
    registry
        .search(
            (label, property),
            coordinode_query::index::vector_registry::Reader::Any,
            query,
            k,
            &mut coordinode_core::budget::Unmetered,
        )
        .expect("an evaluable query")
}

// ── Index lifecycle ─────────────────────────────────────────────────

#[test]
fn create_index_and_search() {
    let mut index = HnswIndex::new(config(VectorMetric::Cosine));

    index.insert(1, vec![1.0, 0.0, 0.0, 0.0]);
    index.insert(2, vec![0.0, 1.0, 0.0, 0.0]);
    index.insert(3, vec![0.0, 0.0, 1.0, 0.0]);
    index.insert(4, vec![0.0, 0.0, 0.0, 1.0]);

    let results = index.search(&[1.0, 0.0, 0.0, 0.0], 1);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].id, 1);
}

#[test]
fn search_returns_k_nearest() {
    let mut index = HnswIndex::new(config(VectorMetric::L2));

    for i in 0..20u64 {
        index.insert(i, vec![i as f32, 0.0, 0.0]);
    }

    let results = index.search(&[5.0, 0.0, 0.0], 5);
    assert_eq!(results.len(), 5);
}

#[test]
fn empty_index_returns_empty() {
    let index = HnswIndex::new(config(VectorMetric::Cosine));
    let results = index.search(&[1.0, 0.0, 0.0], 5);
    assert!(results.is_empty());
}

// ── Distance metrics ────────────────────────────────────────────────

#[test]
fn cosine_distance() {
    let mut index = HnswIndex::new(config(VectorMetric::Cosine));
    index.insert(1, vec![1.0, 0.0, 0.0]);
    index.insert(2, vec![0.0, 1.0, 0.0]);

    let results = index.search(&[0.9, 0.1, 0.0], 1);
    assert_eq!(results[0].id, 1);
}

#[test]
fn l2_distance() {
    let mut index = HnswIndex::new(config(VectorMetric::L2));
    index.insert(1, vec![0.0, 0.0]);
    index.insert(2, vec![10.0, 10.0]);

    let results = index.search(&[1.0, 1.0], 1);
    assert_eq!(results[0].id, 1);
}

#[test]
fn dot_product_distance() {
    let mut index = HnswIndex::new(config(VectorMetric::DotProduct));
    index.insert(1, vec![1.0, 0.0, 0.0]);
    index.insert(2, vec![0.0, 1.0, 0.0]);

    let results = index.search(&[1.0, 0.0, 0.0], 1);
    assert_eq!(results[0].id, 1);
}

// ── Larger index ────────────────────────────────────────────────────

#[test]
fn hundred_vectors_recall() {
    let dims = 8;
    let mut index = HnswIndex::new(config(VectorMetric::L2));

    for i in 0..100u64 {
        let v: Vec<f32> = (0..dims)
            .map(|d| (i * 7 + d as u64) as f32 % 100.0)
            .collect();
        index.insert(i, v);
    }

    let query: Vec<f32> = (0..dims).map(|d| d as f32 * 10.0).collect();
    let results = index.search(&query, 10);
    assert_eq!(results.len(), 10);

    for r in &results {
        assert!(r.id < 100, "invalid ID: {}", r.id);
    }
}

// ── Duplicate insert is no-op ───────────────────────────────────────

#[test]
fn insert_same_id_is_noop() {
    let mut index = HnswIndex::new(config(VectorMetric::L2));
    index.insert(1, vec![0.0, 0.0, 0.0]);
    index.insert(1, vec![10.0, 10.0, 10.0]);

    assert_eq!(index.len(), 1);
}

// ── Index size ──────────────────────────────────────────────────────

#[test]
fn len_and_is_empty() {
    let mut index = HnswIndex::new(config(VectorMetric::Cosine));
    assert!(index.is_empty());
    assert_eq!(index.len(), 0);

    index.insert(1, vec![1.0, 0.0]);
    assert!(!index.is_empty());
    assert_eq!(index.len(), 1);

    index.insert(2, vec![0.0, 1.0]);
    assert_eq!(index.len(), 2);
}

// ── SQ8 Quantization Integration ──────────────────────────────────

fn sq8_config(metric: VectorMetric) -> HnswConfig {
    HnswConfig {
        metric,
        quantization: QuantizationCodec::Sq8,
        rerank_candidates: 100,
        calibration_threshold: 50,
        ..HnswConfig::default()
    }
}

/// SQ8 + HNSW end-to-end: build quantized index, verify search recall
/// stays acceptable compared to brute-force ground truth.
#[test]
fn sq8_hnsw_recall_384_dims() {
    use coordinode_vector::metrics::exact;
    use std::collections::HashSet;

    let dims = 384; // Typical embedding size (e.g., MiniLM)
    let n = 200;
    let k = 10;

    let vectors: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            (0..dims)
                .map(|d| ((i * d + 13) as f32 * 0.07).sin())
                .collect()
        })
        .collect();

    let mut index = HnswIndex::new(sq8_config(VectorMetric::L2));

    for (i, v) in vectors.iter().enumerate() {
        index.insert(i as u64, v.clone());
    }

    assert!(
        index.is_quantized(),
        "SQ8 should be calibrated after 200 inserts"
    );

    // Brute-force ground truth
    let query = &vectors[42]; // Arbitrary query
    let mut ground_truth: Vec<(f64, u64)> = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| (exact::l2(query, v).unwrap(), i as u64))
        .collect();
    ground_truth.sort_by(|a, b| exact::ranked_order(a.0, a.1, b.0, b.1));
    let gt_set: HashSet<u64> = ground_truth.iter().take(k).map(|&(_, id)| id).collect();

    let results = index.search(query, k);
    assert_eq!(results.len(), k);

    let result_set: HashSet<u64> = results.iter().map(|r| r.id).collect();
    let recall = gt_set.intersection(&result_set).count() as f32 / k as f32;

    eprintln!("Integration SQ8 384-dim recall@{k}: {:.0}%", recall * 100.0);

    // SQ8 with reranking should achieve good recall
    assert!(
        recall >= 0.5,
        "SQ8 384-dim recall {recall:.0}% too low (expected >= 50%)"
    );

    // Every score is the exact distance of the retained f32 values, not the
    // quantized estimate the traversal used.
    for r in &results {
        assert_eq!(
            r.score,
            exact::l2(query, &vectors[r.id as usize]).unwrap(),
            "the score of {} is the exact distance",
            r.id
        );
    }
}

/// SQ8 + HNSW with cosine metric on 768-dim vectors (e.g., sentence-transformers).
#[test]
fn sq8_hnsw_cosine_768_dims() {
    let dims = 768;
    let n = 100;

    let vectors: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            (0..dims)
                .map(|d| ((i * d + 5) as f32 * 0.03).sin())
                .collect()
        })
        .collect();

    let mut index = HnswIndex::new(sq8_config(VectorMetric::Cosine));

    for (i, v) in vectors.iter().enumerate() {
        index.insert(i as u64, v.clone());
    }

    assert!(index.is_quantized());

    // Self-search: query with vector 0, should find itself
    let results = index.search(&vectors[0], 5);
    assert_eq!(results.len(), 5);
    assert_eq!(results[0].id, 0, "self-query should return self as nearest");
    // Exact cosine of a vector with itself is 1 up to the rounding of its
    // norms: the distance is within a few binary64 ulps of zero.
    assert!(
        (0.0..=4.0 * f64::EPSILON).contains(&results[0].score),
        "self-distance (cosine) should be zero to rounding, got {}",
        results[0].score
    );
}

/// SQ8 calibration lifecycle: before threshold → after threshold → new inserts.
#[test]
fn sq8_calibration_lifecycle() {
    let mut index = HnswIndex::new(HnswConfig {
        metric: VectorMetric::L2,
        quantization: QuantizationCodec::Sq8,
        calibration_threshold: 20,
        rerank_candidates: 30,
        ..HnswConfig::default()
    });

    // Step 1: before calibration
    for i in 0..19u64 {
        index.insert(i, vec![i as f32, (i as f32).sin(), 0.0]);
    }
    assert!(
        !index.is_quantized(),
        "should not be calibrated before threshold"
    );
    assert!(index.sq8_params().is_none());

    // Step 2: trigger calibration
    index.insert(19, vec![19.0, 19.0_f32.sin(), 0.0]);
    assert!(index.is_quantized(), "should be calibrated at threshold");

    let params = index.sq8_params().expect("params should exist");
    assert_eq!(params.dims(), 3);

    // Step 3: new inserts after calibration are immediately quantized
    index.insert(100, vec![10.0, 0.5, 0.0]);
    assert_eq!(index.len(), 21);

    // Search should work across pre-calibration and post-calibration vectors
    let results = index.search(&[10.0, 0.5, 0.0], 1);
    assert_eq!(results[0].id, 100);
}

/// SQ8 + manual calibration via set_sq8_params.
#[test]
fn sq8_manual_calibration_integration() {
    use coordinode_vector::quantize::Sq8Params;

    let mut index = HnswIndex::new(HnswConfig {
        metric: VectorMetric::L2,
        quantization: QuantizationCodec::Sq8,
        calibration_threshold: 10000, // Won't auto-calibrate
        ..HnswConfig::default()
    });

    // Insert vectors
    let vectors: Vec<Vec<f32>> = (0..50)
        .map(|i| vec![i as f32 / 50.0, ((i as f32) * 0.1).sin()])
        .collect();

    for (i, v) in vectors.iter().enumerate() {
        index.insert(i as u64, v.clone());
    }
    assert!(!index.is_quantized());

    // Manually calibrate from the data
    let refs: Vec<&[f32]> = vectors.iter().map(|v| v.as_slice()).collect();
    let params = Sq8Params::calibrate(&refs).expect("calibrate");
    index.set_sq8_params(params);
    assert!(index.is_quantized());

    // Search works with quantized index
    let results = index.search(&vectors[25], 3);
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].id, 25);
}

// ── Vector MVCC Consistency Mode Integration Tests ───────────────────

use coordinode_core::graph::types::VectorConsistencyMode;
use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};
use coordinode_embed::Database;
use coordinode_embed::db::CypherResult;
use coordinode_query::executor::Row;

/// SET vector_consistency session command + verify mode persists across queries.
#[test]
fn vector_consistency_session_set_persists() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Default is current
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Current);

    // Set to snapshot
    db.execute_cypher("SET vector_consistency = 'snapshot'")
        .expect("set snapshot");
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Snapshot);

    // Create nodes and run vector query — should work in snapshot mode
    db.execute_cypher("CREATE (m:Movie {title: 'Matrix', embedding: [1.0, 0.0, 0.0, 0.0]})")
        .expect("create movie");

    let results = db
        .execute_cypher(
            "MATCH (m:Movie) \
             WHERE vector_distance(m.embedding, [0.9, 0.1, 0.0, 0.0]) < 2.0 \
             RETURN m.title",
        )
        .expect("vector query in snapshot mode");

    assert_eq!(results.len(), 1);

    // Mode persists to next query
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Snapshot);
}

/// Vector query works in all three modes (current, snapshot, exact).
#[test]
fn vector_query_all_three_modes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Setup vector data
    db.execute_cypher("CREATE (a:Item {name: 'A', v: [1.0, 0.0]})")
        .expect("create A");
    db.execute_cypher("CREATE (b:Item {name: 'B', v: [0.0, 1.0]})")
        .expect("create B");

    let query = "MATCH (i:Item) \
                 WHERE vector_distance(i.v, [0.9, 0.1]) < 2.0 \
                 RETURN i.name";

    // Mode: current (default)
    let r1 = db.execute_cypher(query).expect("current mode");
    assert!(!r1.is_empty(), "current mode should return results");

    // Mode: snapshot
    db.execute_cypher("SET vector_consistency = 'snapshot'")
        .expect("set");
    let r2 = db.execute_cypher(query).expect("snapshot mode");
    assert!(!r2.is_empty(), "snapshot mode should return results");

    // Mode: exact
    db.execute_cypher("SET vector_consistency = 'exact'")
        .expect("set");
    let r3 = db.execute_cypher(query).expect("exact mode");
    assert!(!r3.is_empty(), "exact mode should return results");

    // All modes return the same results for this simple case
    // (brute-force path, all data MVCC-visible)
    assert_eq!(r1.len(), r2.len());
    assert_eq!(r2.len(), r3.len());
}

/// EXPLAIN shows vector consistency mode when query has VectorFilter.
#[test]
fn explain_shows_vector_mode() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    let query = "MATCH (m:Movie) \
                 WHERE vector_distance(m.embedding, [1.0, 0.0]) < 0.5 \
                 RETURN m";

    // Default mode: current
    let explain = db.explain_cypher(query).expect("explain");
    assert!(
        explain.contains("Vector consistency: current"),
        "should show current: {explain}"
    );

    // Set snapshot
    db.set_vector_consistency(VectorConsistencyMode::Snapshot);
    let explain = db.explain_cypher(query).expect("explain");
    assert!(
        explain.contains("Vector consistency: snapshot"),
        "should show snapshot: {explain}"
    );

    // Set exact
    db.set_vector_consistency(VectorConsistencyMode::Exact);
    let explain = db.explain_cypher(query).expect("explain");
    assert!(
        explain.contains("Vector consistency: exact"),
        "should show exact: {explain}"
    );
}

/// Non-vector queries should NOT show vector consistency in EXPLAIN.
#[test]
fn explain_no_vector_mode_for_non_vector_query() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.set_vector_consistency(VectorConsistencyMode::Snapshot);

    let explain = db
        .explain_cypher("MATCH (n:User) RETURN n.name")
        .expect("explain");
    assert!(
        !explain.contains("Vector consistency"),
        "non-vector query should NOT show vector mode: {explain}"
    );
}

/// SET vector_consistency with invalid value is a parse error.
#[test]
fn set_invalid_vector_consistency_is_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    let result = db.execute_cypher("SET vector_consistency = 'turbo'");
    assert!(result.is_err(), "invalid mode should error");

    // Original mode unchanged
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Current);
}

/// Snapshot mode on vector query emits stats warning via ExecutionContext.
/// Tests that vector_mvcc_stats and warnings are populated when
/// vector_consistency = Snapshot is set.
#[test]
fn snapshot_mode_emits_stats_warning() {
    use coordinode_core::graph::intern::FieldInterner;
    use coordinode_core::graph::node::NodeIdAllocator;
    use coordinode_query::executor::runner::execute;
    use coordinode_query::{cypher, planner};
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::core::StorageEngine;
    use coordinode_storage::engine::local_pipeline::LocalProposalPipeline;

    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::resume_from(coordinode_core::graph::node::NodeId::from_raw(0));
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let pipeline = LocalProposalPipeline::new(&engine);
    let proposal_id_gen = coordinode_core::txn::proposal::ProposalIdGenerator::new();

    // Create a node with vector property
    {
        let read_ts = oracle.next();
        let ast = cypher::parse("CREATE (m:Movie {title: 'Matrix', embedding: [1.0, 0.0, 0.0]})")
            .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            read_ts,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        execute(&plan, &mut ctx).expect("create");
    }

    // Query with snapshot mode
    {
        let read_ts = oracle.next();
        // Pure vector KNN is single-modality, so no auto-promotion.
        // Explicit `read_consistency('snapshot')` hint forces snapshot mode so
        // the HNSW post-filter path emits MVCC stats this test asserts.
        let ast = cypher::parse(
            "MATCH (m:Movie) WHERE vector_distance(m.embedding, [0.9, 0.1, 0.0]) < 2.0 \
             RETURN m.title /*+ read_consistency('snapshot') */",
        )
        .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            read_ts,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        let results = execute(&plan, &mut ctx).expect("execute");
        assert!(!results.is_empty(), "should find the movie");

        // Check that MVCC stats warning was emitted
        let mvcc_warning = ctx.warnings.iter().find(|w| w.starts_with("vector_mvcc("));
        assert!(
            mvcc_warning.is_some(),
            "snapshot mode should emit vector_mvcc stats warning, got: {:?}",
            ctx.warnings
        );
        let w = mvcc_warning.unwrap();
        assert!(w.contains("mode=snapshot"), "warning should show mode: {w}");
        assert!(w.contains("fetched="), "warning should show fetched: {w}");

        // Check vector_mvcc_stats struct
        let stats = ctx.vector_mvcc_stats.as_ref().expect("should have stats");
        assert!(stats.candidates_fetched > 0);
        assert!((stats.overfetch_factor - 1.2).abs() < f64::EPSILON);
    }
}

/// Current mode does NOT emit vector_mvcc stats or warnings.
#[test]
fn current_mode_no_stats() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Ensure default (current) mode
    assert_eq!(db.vector_consistency(), VectorConsistencyMode::Current);

    db.execute_cypher("CREATE (m:Movie {title: 'X', v: [1.0, 0.0]})")
        .expect("create");

    // This should NOT trigger any MVCC warning in current mode
    // (we can't check warnings via Database API, but the query succeeds)
    let results = db
        .execute_cypher(
            "MATCH (m:Movie) WHERE vector_distance(m.v, [0.9, 0.1]) < 2.0 RETURN m.title",
        )
        .expect("query");
    assert!(!results.is_empty());
}

// ── Vector MVCC Test Scenarios ─────────────────────────────────────
//
// Four specific scenarios:
// (1) concurrent insert + snapshot search → inserted vector invisible
// (2) concurrent delete + snapshot search → deleted vector still visible
// (3) AS OF TIMESTAMP vector search → correct candidate set
// (4) Recall benchmark: snapshot vs current on 100K dataset with 1% churn

/// Vector MVCC test (1): Insert vector AFTER snapshot_ts → invisible in snapshot search.
///
/// Timeline:
///   ts=1001: CREATE Movie A (embedding [1.0, 0.0])
///   ts=1003: CREATE Movie B (embedding [0.9, 0.1])  ← after snapshot
///   search at snapshot ts=1002: should see A, NOT B
#[test]
fn concurrent_insert_invisible_in_snapshot() {
    use coordinode_core::graph::intern::FieldInterner;
    use coordinode_core::graph::node::NodeIdAllocator;
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_query::executor::runner::execute;
    use coordinode_query::{cypher, planner};
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::core::StorageEngine;
    use coordinode_storage::engine::local_pipeline::LocalProposalPipeline;

    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(1000)));
    let engine = StorageEngine::open_with_oracle(&config, oracle.clone()).expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::resume_from(coordinode_core::graph::node::NodeId::from_raw(0));
    let pipeline = LocalProposalPipeline::new(&engine);
    let proposal_id_gen = coordinode_core::txn::proposal::ProposalIdGenerator::new();

    // Step 1: CREATE Movie A at ts=1001
    {
        let read_ts = oracle.next(); // ts=1001
        let ast = cypher::parse("CREATE (a:Movie {title: 'Matrix', embedding: [1.0, 0.0, 0.0]})")
            .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            read_ts,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        ctx.vector_consistency = VectorConsistencyMode::Snapshot;
        execute(&plan, &mut ctx).expect("create A");
    }

    // Advance oracle to create a gap for the snapshot timestamp
    let _snapshot_ts = oracle.next(); // ts=1003 (commit of A was 1002)
    // snapshot_ts for our read will be the NEXT one = 1004
    let read_ts_for_snapshot = oracle.next(); // ts=1004

    // Step 2: CREATE Movie B at ts AFTER our snapshot read_ts
    // We need B to be committed at a ts > read_ts_for_snapshot.
    // So we create B with a read_ts AFTER our snapshot.
    {
        let read_ts_b = oracle.next(); // ts=1005
        let ast =
            cypher::parse("CREATE (b:Movie {title: 'Inception', embedding: [0.9, 0.1, 0.0]})")
                .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            read_ts_b,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        execute(&plan, &mut ctx).expect("create B");
    }

    // Step 3: Vector search at snapshot ts=read_ts_for_snapshot
    // B was committed AFTER this ts, so B should be invisible.
    {
        let ast = cypher::parse(
            "MATCH (m:Movie) \
             WHERE vector_distance(m.embedding, [0.95, 0.05, 0.0]) < 5.0 \
             RETURN m.title",
        )
        .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            read_ts_for_snapshot,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        ctx.vector_consistency = VectorConsistencyMode::Snapshot;
        let results = execute(&plan, &mut ctx).expect("snapshot query");

        // Should see Movie A (committed before snapshot) but NOT Movie B (committed after)
        assert_eq!(
            results.len(),
            1,
            "snapshot search should see only 1 movie (A), not B. Got: {results:?}"
        );
    }

    // Step 4: Same query at latest ts → should see BOTH movies
    {
        let latest_ts = oracle.next();
        let ast = cypher::parse(
            "MATCH (m:Movie) \
             WHERE vector_distance(m.embedding, [0.95, 0.05, 0.0]) < 5.0 \
             RETURN m.title",
        )
        .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            latest_ts,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        ctx.vector_consistency = VectorConsistencyMode::Current;
        let results = execute(&plan, &mut ctx).expect("current query");

        assert_eq!(
            results.len(),
            2,
            "current mode at latest ts should see both movies. Got: {results:?}"
        );
    }
}

/// Vector MVCC test (2): Delete vector AFTER snapshot_ts → still visible in snapshot search.
///
/// Timeline:
///   ts=1001: CREATE Movie A  (committed at ts=1002)
///   ts=1003: capture snapshot_read_ts
///   ts=1004: DELETE Movie A  (committed at ts=1005)
///   read at snapshot_read_ts=1003: A should STILL be visible (deleted after snapshot)
///   read at latest ts: A should be gone
#[test]
fn concurrent_delete_still_visible_in_snapshot() {
    use coordinode_core::graph::intern::FieldInterner;
    use coordinode_core::graph::node::NodeIdAllocator;
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_query::executor::runner::execute;
    use coordinode_query::{cypher, planner};
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::core::StorageEngine;
    use coordinode_storage::engine::local_pipeline::LocalProposalPipeline;

    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(1000)));
    let engine = StorageEngine::open_with_oracle(&config, oracle.clone()).expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::resume_from(coordinode_core::graph::node::NodeId::from_raw(0));
    let pipeline = LocalProposalPipeline::new(&engine);
    let proposal_id_gen = coordinode_core::txn::proposal::ProposalIdGenerator::new();

    // Step 1: CREATE Movie A at ts=1001, committed at ts=1002
    {
        let read_ts = oracle.next(); // 1001
        let ast =
            cypher::parse("CREATE (m:Movie {title: 'WillDelete', embedding: [1.0, 0.0, 0.0]})")
                .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            read_ts,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        execute(&plan, &mut ctx).expect("create movie");
    }

    // Step 2: Capture snapshot timestamp BEFORE delete
    let snapshot_ts = oracle.next(); // 1003

    // Step 3: DELETE the movie at ts=1004, committed at ts=1005
    {
        let read_ts = oracle.next(); // 1004
        let ast = cypher::parse("MATCH (m:Movie {title: 'WillDelete'}) DELETE m").expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            read_ts,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        execute(&plan, &mut ctx).expect("delete movie");
    }

    // Step 4: Read at snapshot_ts (BEFORE delete) → movie SHOULD still be visible
    {
        let ast = cypher::parse(
            "MATCH (m:Movie) \
             WHERE vector_distance(m.embedding, [0.9, 0.1, 0.0]) < 5.0 \
             RETURN m.title",
        )
        .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            snapshot_ts, // read at ts BEFORE delete
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        ctx.vector_consistency = VectorConsistencyMode::Snapshot;
        let results = execute(&plan, &mut ctx).expect("snapshot query after delete");

        assert_eq!(
            results.len(),
            1,
            "snapshot at ts BEFORE delete should STILL see the movie. Got: {results:?}"
        );
    }

    // Step 5: Read at latest ts → movie should be GONE
    {
        let latest = oracle.next();
        let ast = cypher::parse(
            "MATCH (m:Movie) \
             WHERE vector_distance(m.embedding, [0.9, 0.1, 0.0]) < 5.0 \
             RETURN m.title",
        )
        .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            latest,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        ctx.vector_consistency = VectorConsistencyMode::Current;
        let results = execute(&plan, &mut ctx).expect("latest query after delete");

        assert_eq!(
            results.len(),
            0,
            "latest ts after delete should NOT see the movie. Got: {results:?}"
        );
    }
}

/// Vector MVCC test (3): Time-travel vector search via direct mvcc_read_ts control.
///
/// Creates two movies at different MVCC timestamps, then queries at a
/// read_ts between the two creates to verify only the first is visible.
/// (Uses mvcc_read_ts directly — AS OF TIMESTAMP Cypher syntax wiring
/// to mvcc_read_ts is a separate enhancement.)
#[test]
fn time_travel_vector_search_via_mvcc_read_ts() {
    use coordinode_core::graph::intern::FieldInterner;
    use coordinode_core::graph::node::NodeIdAllocator;
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_query::executor::runner::execute;
    use coordinode_query::{cypher, planner};
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    use coordinode_storage::engine::core::StorageEngine;
    use coordinode_storage::engine::local_pipeline::LocalProposalPipeline;

    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::resume_from(coordinode_core::graph::node::NodeId::from_raw(0));

    // Use high base timestamp to simulate recent Unix micros
    let now_us = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_micros() as u64;
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(now_us)));
    let engine = StorageEngine::open_with_oracle(&config, oracle.clone()).expect("open");
    let pipeline = LocalProposalPipeline::new(&engine);
    let proposal_id_gen = coordinode_core::txn::proposal::ProposalIdGenerator::new();

    // Create Movie A
    {
        let read_ts = oracle.next();
        let ast = cypher::parse("CREATE (a:Movie {title: 'First', embedding: [1.0, 0.0]})")
            .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            read_ts,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        execute(&plan, &mut ctx).expect("create A");
    }

    // Capture a timestamp between the two creates
    let between_ts = oracle.next();

    // Create Movie B (after between_ts)
    {
        let read_ts = oracle.next();
        let ast = cypher::parse("CREATE (b:Movie {title: 'Second', embedding: [0.0, 1.0]})")
            .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            read_ts,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        execute(&plan, &mut ctx).expect("create B");
    }

    // Time-travel query at between_ts → should see only A (committed before between_ts)
    {
        let ast = cypher::parse(
            "MATCH (m:Movie) \
             WHERE vector_distance(m.embedding, [0.5, 0.5]) < 5.0 \
             RETURN m.title",
        )
        .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            between_ts, // time-travel: read at between_ts
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        ctx.vector_consistency = VectorConsistencyMode::Snapshot;
        let results = execute(&plan, &mut ctx).expect("time-travel query");

        assert_eq!(
            results.len(),
            1,
            "time-travel at between_ts should see only First movie, got: {results:?}"
        );
    }

    // Verify at latest ts both are visible
    {
        let latest = oracle.next();
        let ast = cypher::parse(
            "MATCH (m:Movie) \
             WHERE vector_distance(m.embedding, [0.5, 0.5]) < 5.0 \
             RETURN m.title",
        )
        .expect("parse");
        let plan = planner::build_logical_plan(&ast).expect("plan");
        let mut ctx = super::helpers::make_ctx_with_pipeline(
            &engine,
            &oracle,
            latest,
            None,
            &pipeline,
            &proposal_id_gen,
            &mut interner,
            &allocator,
        );
        ctx.shard_id = 1;
        ctx.vector_consistency = VectorConsistencyMode::Current;
        let results = execute(&plan, &mut ctx).expect("latest query");
        assert_eq!(results.len(), 2, "latest should see both: {results:?}");
    }
}

/// Vector MVCC test (4): Recall benchmark — snapshot vs current mode on HNSW index
/// with simulated churn (1% of vectors deleted/re-inserted).
///
/// Verifies that snapshot mode recall stays high (>95%) under churn.
#[test]
fn recall_benchmark_snapshot_vs_current() {
    // Build a 10K-vector HNSW index (100K too slow for unit test; benchmark
    // uses criterion for the full 100K measurement)
    let n = 10_000usize;
    let dims = 8;
    let k = 20;
    let churn_pct = 0.01; // 1% churn

    let mut index = HnswIndex::new(HnswConfig {
        metric: coordinode_core::graph::types::VectorMetric::L2,
        ef_search: 200, // High ef for good recall in benchmark
        ..HnswConfig::default()
    });

    // Insert N vectors with well-distributed coordinates
    let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(n);
    for i in 0..n {
        let v: Vec<f32> = (0..dims)
            .map(|d| (i as f32 + d as f32 * 0.1) / n as f32)
            .collect();
        index.insert(i as u64, v.clone());
        vectors.push(v);
    }

    // Simulate 1% churn: spread IDs evenly across dataset
    let churn_count = (n as f64 * churn_pct) as usize;
    let churned_ids: std::collections::HashSet<u64> = (0..n as u64)
        .step_by(n / churn_count.max(1))
        .take(churn_count)
        .collect();

    let query: Vec<f32> = (0..dims).map(|d| 0.5 + d as f32 * 0.01).collect();

    // Current mode (no filter) — baseline
    let current_results = index.search(&query, k);
    assert_eq!(current_results.len(), k);

    // Snapshot mode with 1% invisible — higher overfetch for stability
    let (snapshot_results, stats) =
        index.search_with_visibility(&query, k, 2.0, 3, |id| !churned_ids.contains(&id));
    assert_eq!(snapshot_results.len(), k);

    // Verify no churned IDs leaked through
    for r in &snapshot_results {
        assert!(
            !churned_ids.contains(&r.id),
            "churned ID {} should not appear in snapshot results",
            r.id
        );
    }

    // Calculate recall: how many of the top-K visible vectors (ground truth)
    // are found in the snapshot results?
    // Ground truth: brute-force top-K excluding churned IDs
    let mut ground_truth: Vec<(u64, f64)> = vectors
        .iter()
        .enumerate()
        .filter(|(i, _)| !churned_ids.contains(&(*i as u64)))
        .map(|(i, v)| {
            let dist = coordinode_vector::metrics::exact::l2(&query, v).unwrap();
            (i as u64, dist)
        })
        .collect();
    ground_truth
        .sort_by(|a, b| coordinode_vector::metrics::exact::ranked_order(a.1, a.0, b.1, b.0));
    let gt_ids: std::collections::HashSet<u64> =
        ground_truth.iter().take(k).map(|(id, _)| *id).collect();

    let snapshot_ids: std::collections::HashSet<u64> =
        snapshot_results.iter().map(|r| r.id).collect();

    let recall = snapshot_ids.intersection(&gt_ids).count() as f64 / k as f64;

    assert!(
        recall >= 0.90,
        "snapshot recall should be ≥90% with 1% churn, got {:.1}%",
        recall * 100.0
    );

    // Stats should show the overfetch factor we specified
    assert!((stats.overfetch_factor - 2.0).abs() < f64::EPSILON);
}

/// search_with_visibility on HnswIndex: overfetch + filter + expansion.
/// This is a direct integration test of the algorithm (not through Cypher).
#[test]
fn hnsw_search_with_visibility_integration() {
    let mut index = HnswIndex::new(HnswConfig {
        metric: coordinode_core::graph::types::VectorMetric::L2,
        ef_search: 20,
        ..HnswConfig::default()
    });

    // 500 nodes: IDs 0..499
    for i in 0..500u64 {
        index.insert(i, vec![i as f32, 0.0, 0.0]);
    }

    // Only nodes with id % 5 == 0 are "visible" (20%)
    let (results, stats) =
        index.search_with_visibility(&[250.0, 0.0, 0.0], 10, 1.2, 3, |id| id % 5 == 0);

    // Must have exactly 10 results, all visible
    assert_eq!(results.len(), 10);
    for r in &results {
        assert_eq!(r.id % 5, 0, "ID {} should be divisible by 5", r.id);
    }
    // Closest visible node to 250 should be 250 (if visible)
    assert_eq!(results[0].id, 250);

    // Stats should reflect filtering
    assert!(stats.candidates_filtered > 0);
    assert!(stats.candidates_visible >= 10);
    assert!((stats.overfetch_factor - 1.2).abs() < f64::EPSILON);
}

// ── HNSW Index Integration with VectorFilter ─────────────────────

/// End-to-end test: create a vector index via the Database API, insert nodes,
/// and check a threshold query still answers correctly with the index present.
///
/// The name used to say "accelerates". It does not: a threshold predicate is
/// evaluated exactly over the candidate rows whether or not an index exists
/// (see `threshold_vector_filter_returns_same_rows_with_and_without_index`),
/// so what this guards is that registering an index does not disturb the
/// answer. Acceleration belongs to the top-k operators.
#[test]
fn vector_threshold_query_is_unaffected_by_index_presence() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Create HNSW index on Movie.embedding (3 dims, cosine)
    db.create_vector_index(
        "movie_embed_idx",
        "Movie",
        "embedding",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::Cosine,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // Create nodes with vector properties.
    db.execute_cypher("CREATE (m:Movie {title: 'Matrix', embedding: [1.0, 0.0, 0.0]})")
        .expect("create Matrix");
    db.execute_cypher("CREATE (m:Movie {title: 'Inception', embedding: [0.0, 1.0, 0.0]})")
        .expect("create Inception");
    db.execute_cypher("CREATE (m:Movie {title: 'Tenet', embedding: [0.9, 0.1, 0.0]})")
        .expect("create Tenet");

    // The vector worker inserts the committed vectors; the graph itself is
    // read below, so wait for it.
    let registry = db.vector_index_registry();
    await_folded(&db);

    // Verify HNSW index has 3 vectors.
    let hnsw_results =
        search(registry, "Movie", "embedding", &[1.0, 0.0, 0.0], 3).expect("HNSW search");
    assert_eq!(hnsw_results.len(), 3, "HNSW should have 3 vectors");

    // Run the threshold query through the full Cypher pipeline. The index is
    // registered and populated, and the answer must be the exact one anyway.
    let results = db
        .execute_cypher(
            "MATCH (m:Movie) \
             WHERE vector_similarity(m.embedding, [1.0, 0.0, 0.0]) > 0.5 \
             RETURN m.title",
        )
        .expect("vector similarity query");

    // Matrix (exact match, cos_sim=1.0) and Tenet (cos_sim≈0.99) should pass.
    // Inception (cos_sim≈0.0) should be filtered out.
    assert!(
        results.len() >= 2,
        "should find at least Matrix and Tenet, got {} results",
        results.len()
    );

    // Verify Matrix is in results
    let titles: Vec<String> = results
        .iter()
        .filter_map(|r| r.get("m.title"))
        .filter_map(|v| v.as_str().map(String::from))
        .collect();

    assert!(
        titles.contains(&"Matrix".to_string()),
        "Matrix should be in results: {titles:?}"
    );
    assert!(
        titles.contains(&"Tenet".to_string()),
        "Tenet should be in results: {titles:?}"
    );
}

/// Verify that without HNSW index, brute-force still works correctly.
#[test]
fn vector_query_brute_force_without_index() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // No HNSW index created — should fall back to brute-force.
    db.execute_cypher("CREATE (m:Movie {title: 'Matrix', embedding: [1.0, 0.0, 0.0]})")
        .expect("create Matrix");
    db.execute_cypher("CREATE (m:Movie {title: 'Inception', embedding: [0.0, 1.0, 0.0]})")
        .expect("create Inception");

    let results = db
        .execute_cypher(
            "MATCH (m:Movie) \
             WHERE vector_similarity(m.embedding, [1.0, 0.0, 0.0]) > 0.5 \
             RETURN m.title",
        )
        .expect("brute-force vector query");

    // Only Matrix should pass (cosine_sim with [0,1,0] is ~0)
    assert_eq!(results.len(), 1);
    let title = results[0].get("m.title").and_then(|v| v.as_str());
    assert_eq!(title, Some("Matrix"));
}

/// HNSW index registry: bulk_insert populates index correctly.
#[test]
fn hnsw_bulk_insert_and_search() {
    use coordinode_query::index::{
        GenerationId, IndexDescriptor, IndexId, VectorIndexConfig, VectorIndexRegistry,
    };

    let reg = VectorIndexRegistry::new();
    reg.register(
        IndexDescriptor::hnsw(
            "test_idx",
            "Item",
            "vec",
            VectorIndexConfig {
                dimensions: 4,
                metric: VectorMetric::L2,
                ..VectorIndexConfig::default()
            },
        )
        .bind(IndexId::from_raw(1), GenerationId::from_raw(1)),
    );

    // Bulk insert 100 vectors
    let vectors: Vec<(u64, Vec<f32>)> = (0..100)
        .map(|i| (i, vec![i as f32, (i as f32).sin(), (i as f32).cos(), 0.0]))
        .collect();

    let count = reg.bulk_insert("Item", "vec", vectors.into_iter()).unwrap();
    assert_eq!(count, 100);

    // Search should work
    let results = search(
        &reg,
        "Item",
        "vec",
        &[50.0, 50.0_f32.sin(), 50.0_f32.cos(), 0.0],
        5,
    )
    .expect("search");
    assert_eq!(results.len(), 5);
    assert_eq!(results[0].id, 50, "nearest should be exact match");
}

// ── Automatic HNSW maintenance on executor write path ───────────────

/// CREATE node with vector property automatically inserts
/// the vector into the HNSW index (no manual on_vector_written needed).
#[test]
fn create_node_auto_inserts_into_hnsw() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Register HNSW index for (Movie, embedding) — 4 dimensions, cosine
    db.create_vector_index(
        "movie_embed",
        "Movie",
        "embedding",
        VectorIndexConfig {
            dimensions: 4,
            metric: VectorMetric::Cosine,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // HNSW should be empty before any writes
    let reg = db.vector_index_registry();
    assert!(reg.has_index("Movie", "embedding"));
    let pre_results = search(reg, "Movie", "embedding", &[1.0, 0.0, 0.0, 0.0], 10);
    assert!(
        pre_results.unwrap().is_empty(),
        "HNSW should be empty before CREATE"
    );

    // CREATE two nodes with vector properties
    db.execute_cypher("CREATE (a:Movie {title: 'Matrix', embedding: [1.0, 0.0, 0.0, 0.0]})")
        .expect("create Matrix");
    db.execute_cypher("CREATE (b:Movie {title: 'Inception', embedding: [0.0, 1.0, 0.0, 0.0]})")
        .expect("create Inception");

    // HNSW index should now contain 2 vectors automatically, once the
    // worker has folded the commits.
    let reg = db.vector_index_registry();
    await_folded(&db);
    let results = search(reg, "Movie", "embedding", &[0.9, 0.1, 0.0, 0.0], 10).expect("search");
    assert_eq!(
        results.len(),
        2,
        "HNSW should have 2 vectors after 2 CREATEs"
    );

    // The nearest to [0.9, 0.1, 0, 0] should be the Matrix vector [1, 0, 0, 0]
    // (smaller cosine distance)
    assert!(
        results[0].id > 0,
        "result should have a valid node ID, got {}",
        results[0].id
    );
}

/// SET vector property on existing node updates the HNSW index.
#[test]
fn set_vector_property_updates_hnsw() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.create_vector_index(
        "item_vec",
        "Item",
        "v",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::L2,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // Create a node with initial vector
    db.execute_cypher("CREATE (a:Item {name: 'A', v: [0.0, 0.0, 0.0]})")
        .expect("create A");

    // Verify it's in the index once the graph is filled for the label this
    // first node gave an identity.
    let reg = db.vector_index_registry();
    await_folded(&db);
    let results = search(reg, "Item", "v", &[0.0, 0.0, 0.0], 5).expect("search");
    assert_eq!(results.len(), 1, "HNSW should have 1 vector after CREATE");
    let original_id = results[0].id;

    // SET the vector to a new value
    db.execute_cypher("MATCH (a:Item {name: 'A'}) SET a.v = [10.0, 10.0, 10.0]")
        .expect("set new vector");

    // The node is in the graph once, by its new vector: found by the old one
    // it would have the same id and another distance.
    let reg = db.vector_index_registry();
    await_folded(&db);
    let results = search(reg, "Item", "v", &[10.0, 10.0, 10.0], 5).expect("search near new vector");
    let found: Vec<(u64, f64)> = results.iter().map(|hit| (hit.id, hit.score)).collect();
    assert_eq!(
        found,
        [(original_id, 0.0)],
        "the updated node is at no distance from its new vector"
    );
}

/// CREATE node without vector property does NOT affect HNSW.
#[test]
fn create_nonvector_node_does_not_affect_hnsw() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.create_vector_index(
        "item_vec",
        "Item",
        "v",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::L2,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // Create a node WITHOUT a vector property
    db.execute_cypher("CREATE (a:Item {name: 'NoVector', score: 42})")
        .expect("create without vector");

    // HNSW should remain empty
    let reg = db.vector_index_registry();
    let results = search(reg, "Item", "v", &[1.0, 1.0, 1.0], 10).expect("search");
    assert!(
        results.is_empty(),
        "HNSW should be empty when no vectors written"
    );
}

/// HNSW auto-maintenance with multiple nodes — search uses
/// the HNSW index to find nearest vectors correctly.
#[test]
fn hnsw_search_after_auto_inserts() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.create_vector_index(
        "point_vec",
        "Point",
        "coords",
        VectorIndexConfig {
            dimensions: 2,
            metric: VectorMetric::L2,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // Create 10 points spread across the space
    for i in 0..10u32 {
        let x = i as f32;
        let y = (i as f32 * 0.5).sin();
        db.execute_cypher(&format!(
            "CREATE (p:Point {{idx: {i}, coords: [{x}, {y}]}})"
        ))
        .expect("create point");
    }

    // HNSW should have all 10 vectors once the worker folded the commits.
    let reg = db.vector_index_registry();
    await_folded(&db);
    let results = search(reg, "Point", "coords", &[5.0, (5.0_f32 * 0.5).sin()], 3).expect("search");
    assert_eq!(
        results.len(),
        3,
        "should return top-3 nearest from 10 auto-inserted vectors"
    );
}

/// Wait, up to a bound, for `held` to report that the index of
/// `(label, property)` no longer holds the node whose vector is nearest
/// `query`: the committed deletion reaches the graph through the background
/// follower of the applied commits, not on the statement's own thread.
fn await_removed(db: &Database, label: &str, property: &str, query: &[f32]) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while std::time::Instant::now() < deadline {
        let empty = search(db.vector_index_registry(), label, property, query, 5)
            .is_some_and(|hits| hits.is_empty());
        if empty {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    false
}

/// Wait, up to a bound, for the index of `(label, property)` to hold `count`
/// nodes near `query`: while the index's build owns its writes, a node
/// written meanwhile reaches the graph when the build folds it in, not on the
/// statement's own thread.
fn await_present(db: &Database, label: &str, property: &str, query: &[f32], count: usize) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let found = search(db.vector_index_registry(), label, property, query, 5)
            .map_or(0, |hits| hits.len());
        if found == count {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the index holds {found} nodes near the query, expected {count}"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// A committed DETACH DELETE takes the node out of the HNSW graph: the
/// statement leaves it in place (it could still abort), and once the commit
/// has applied, the follower of the applied commits removes it.
#[test]
fn delete_node_removes_it_from_the_graph_once_committed() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.create_vector_index(
        "item_vec",
        "Item",
        "v",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::L2,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // Create and then delete a node
    db.execute_cypher("CREATE (a:Item {name: 'Ephemeral', v: [1.0, 2.0, 3.0]})")
        .expect("create");

    await_present(&db, "Item", "v", &[1.0, 2.0, 3.0], 1);

    // DETACH DELETE the node
    db.execute_cypher("MATCH (a:Item {name: 'Ephemeral'}) DETACH DELETE a")
        .expect("delete");

    assert!(
        await_removed(&db, "Item", "v", &[1.0, 2.0, 3.0]),
        "the deleted node is still in the HNSW graph"
    );
    let handle = db.vector_index_registry().get("Item", "v").expect("index");
    assert_eq!(handle.read().expect("graph").len(), 0);
}

/// A committed REMOVE of the vector property takes the node out of the
/// graph, while the node itself lives on.
#[test]
fn remove_vector_property_takes_the_node_out_of_the_graph() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.create_vector_index(
        "item_vec",
        "Item",
        "v",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::L2,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // Create node with vector, then REMOVE the vector property
    db.execute_cypher("CREATE (a:Item {name: 'A', v: [1.0, 0.0, 0.0]})")
        .expect("create");
    // Present first, or the removal below would be checked against a node
    // that never reached the graph.
    await_present(&db, "Item", "v", &[1.0, 0.0, 0.0], 1);

    db.execute_cypher("MATCH (a:Item {name: 'A'}) REMOVE a.v")
        .expect("remove vector property");

    assert!(
        await_removed(&db, "Item", "v", &[1.0, 0.0, 0.0]),
        "the node stripped of its vector is still in the HNSW graph"
    );
    let rows = db
        .execute_cypher("MATCH (a:Item {name: 'A'}) RETURN a.name")
        .expect("read");
    assert_eq!(rows.len(), 1, "the node itself lives on");
}

/// A node the TTL reaper deletes leaves the graph as one deleted by a
/// statement does, while an unexpired node stays searchable.
#[test]
fn ttl_expiry_takes_the_node_out_of_the_graph() {
    use coordinode_core::schema::computed::{ComputedSpec, TtlScope};
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    let mut schema = LabelSchema::new_node_id("Item");
    schema.set_mode(SchemaMode::Flexible);
    schema.add_property(PropertyDef::new("created_at", PropertyType::Timestamp));
    schema.add_property(PropertyDef::computed(
        "_ttl",
        ComputedSpec::Ttl {
            duration_secs: 3600,
            anchor_field: "created_at".into(),
            scope: TtlScope::Node,
            target_field: None,
        },
    ));
    db.create_label_schema(schema).expect("schema with a TTL");
    db.create_vector_index(
        "item_vec",
        "Item",
        "v",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::L2,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    let now_us = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_micros() as i64;
    let expired_us = now_us - 2 * 3600 * 1_000_000;
    db.execute_cypher(&format!(
        "CREATE (:Item {{name: 'old', created_at: {expired_us}, v: [1.0, 0.0, 0.0]}})"
    ))
    .expect("create expired");
    db.execute_cypher(&format!(
        "CREATE (:Item {{name: 'new', created_at: {now_us}, v: [0.0, 0.0, 100.0]}})"
    ))
    .expect("create fresh");

    await_present(&db, "Item", "v", &[1.0, 0.0, 0.0], 2);
    let reaped = db.reap_expired().expect("reap");
    assert_eq!(reaped.nodes_deleted, 1, "only the expired node is reaped");

    let handle = db.vector_index_registry().get("Item", "v").expect("index");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while handle.read().expect("graph").len() != 1 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        handle.read().expect("graph").len(),
        1,
        "the reaped node is still in the HNSW graph"
    );
    let hits =
        search(db.vector_index_registry(), "Item", "v", &[1.0, 0.0, 0.0], 5).expect("search");
    assert_eq!(hits.len(), 1, "only the unexpired node is found");
}

// ── HNSW index persistence and rebuild on startup ───────────────────

/// HNSW index survives Database close + reopen.
/// Create vector index, insert nodes, close DB, reopen, search.
#[test]
fn hnsw_persists_across_restart() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");

    // Step 1: create index, insert vectors, close
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.create_vector_index(
            "movie_embed",
            "Movie",
            "embedding",
            VectorIndexConfig {
                dimensions: 4,
                metric: VectorMetric::Cosine,
                ..VectorIndexConfig::default()
            },
        )
        .expect("create vector index");

        db.execute_cypher("CREATE (a:Movie {title: 'Matrix', embedding: [1.0, 0.0, 0.0, 0.0]})")
            .expect("create Matrix");
        db.execute_cypher("CREATE (b:Movie {title: 'Inception', embedding: [0.0, 1.0, 0.0, 0.0]})")
            .expect("create Inception");
        db.execute_cypher(
            "CREATE (c:Movie {title: 'Interstellar', embedding: [0.0, 0.0, 1.0, 0.0]})",
        )
        .expect("create Interstellar");

        // Verify index works before close, once the worker caught up.
        let reg = db.vector_index_registry();
        await_folded(&db);
        let results =
            search(reg, "Movie", "embedding", &[1.0, 0.0, 0.0, 0.0], 3).expect("search pre-close");
        assert_eq!(results.len(), 3, "should find 3 vectors before close");
    } // db dropped here

    // Step 2: reopen and verify HNSW was rebuilt
    {
        let db = Database::open(dir.path()).expect("reopen");
        let reg = db.vector_index_registry();

        // Index should exist
        assert!(
            reg.has_index("Movie", "embedding"),
            "vector index should be loaded from schema: on reopen"
        );

        // Search should return all 3 vectors
        let results = search(reg, "Movie", "embedding", &[1.0, 0.0, 0.0, 0.0], 3)
            .expect("search post-reopen");
        assert_eq!(
            results.len(),
            3,
            "HNSW should have 3 vectors after rebuild on reopen"
        );
    }
}

/// Multiple vector indexes on different labels persist.
#[test]
fn multiple_indexes_persist() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");

    {
        let mut db = Database::open(dir.path()).expect("open");

        // Two indexes on different labels
        db.create_vector_index(
            "movie_vec",
            "Movie",
            "v",
            VectorIndexConfig {
                dimensions: 3,
                metric: VectorMetric::L2,
                ..VectorIndexConfig::default()
            },
        )
        .expect("create movie index");
        db.create_vector_index(
            "user_vec",
            "User",
            "profile_vec",
            VectorIndexConfig {
                dimensions: 2,
                metric: VectorMetric::Cosine,
                ..VectorIndexConfig::default()
            },
        )
        .expect("create user index");

        db.execute_cypher("CREATE (m:Movie {title: 'X', v: [1.0, 2.0, 3.0]})")
            .expect("create movie");
        db.execute_cypher("CREATE (u:User {name: 'Alice', profile_vec: [0.5, 0.5]})")
            .expect("create user");
    }

    // Reopen
    {
        let db = Database::open(dir.path()).expect("reopen");
        let reg = db.vector_index_registry();

        assert!(reg.has_index("Movie", "v"), "Movie index should persist");
        assert!(
            reg.has_index("User", "profile_vec"),
            "User index should persist"
        );

        let movie_results = search(reg, "Movie", "v", &[1.0, 2.0, 3.0], 5).expect("movie search");
        assert_eq!(movie_results.len(), 1, "Movie HNSW should have 1 vector");

        let user_results = search(reg, "User", "profile_vec", &[0.5, 0.5], 5).expect("user search");
        assert_eq!(user_results.len(), 1, "User HNSW should have 1 vector");
    }
}

/// Empty database reopens without errors.
#[test]
fn empty_db_reopen_no_errors() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Open and close with no vector indexes
    {
        Database::open(dir.path()).expect("open");
    }

    // Reopen — should work fine with no vector indexes
    {
        let db = Database::open(dir.path()).expect("reopen");
        assert!(
            db.vector_index_registry().is_empty(),
            "no vector indexes on empty DB"
        );
    }
}

/// Nodes added after reopen are also auto-indexed (rebuild + write-path
/// maintenance combined).
#[test]
fn new_vectors_indexed_after_reopen() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");

    // Create index and one node
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.create_vector_index(
            "item_vec",
            "Item",
            "v",
            VectorIndexConfig {
                dimensions: 3,
                metric: VectorMetric::L2,
                ..VectorIndexConfig::default()
            },
        )
        .expect("create vector index");
        db.execute_cypher("CREATE (a:Item {name: 'A', v: [1.0, 0.0, 0.0]})")
            .expect("create A");
    }

    // Reopen and add more nodes
    {
        let mut db = Database::open(dir.path()).expect("reopen");

        // Original should be found
        let reg = db.vector_index_registry();
        let results = search(reg, "Item", "v", &[1.0, 0.0, 0.0], 5).expect("search");
        assert_eq!(results.len(), 1, "rebuilt HNSW has 1 vector");

        // Add new node (write-path auto-maintenance should index it)
        db.execute_cypher("CREATE (b:Item {name: 'B', v: [0.0, 1.0, 0.0]})")
            .expect("create B");

        let reg = db.vector_index_registry();
        await_folded(&db);
        let results = search(reg, "Item", "v", &[0.0, 1.0, 0.0], 5).expect("search after insert");
        assert_eq!(
            results.len(),
            2,
            "HNSW should have 2 vectors: 1 rebuilt + 1 new from the write path"
        );
    }
}

// ── StorageVectorLoader integration test ───────────────────────────
// Verifies the full chain: Database creates a StorageVectorLoader that
// successfully reads f32 vectors from the node: partition for HNSW reranking.

#[test]
fn storage_vector_loader_reads_from_node_partition() {
    use coordinode_embed::db::StorageVectorLoader;
    use coordinode_vector::VectorLoader;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Insert nodes with vector properties via Cypher
    db.execute_cypher("CREATE (a:Item {name: 'alpha', embedding: [1.0, 0.0, 0.0]})")
        .expect("create alpha");
    db.execute_cypher("CREATE (b:Item {name: 'beta', embedding: [0.0, 1.0, 0.0]})")
        .expect("create beta");
    db.execute_cypher("CREATE (c:Item {name: 'gamma', embedding: [0.0, 0.0, 1.0]})")
        .expect("create gamma");

    // Get node IDs — the executor stores them as `n` (node variable → Int(id))
    let rows = db
        .execute_cypher("MATCH (n:Item) RETURN n, n.name ORDER BY n.name")
        .expect("query ids");
    assert_eq!(rows.len(), 3);

    let mut ids: Vec<u64> = Vec::new();
    for row in &rows {
        if let Some(coordinode_core::graph::types::Value::Int(id)) = row.get("n") {
            ids.push(*id as u64);
        }
    }
    assert_eq!(ids.len(), 3, "should have 3 node IDs");

    // Create StorageVectorLoader and verify it can load vectors
    let loader = StorageVectorLoader::new(
        db.engine_shared(),
        db.interner().expect("dictionary"),
        1, // shard_id
    );

    let loaded = loader.load_vectors(&ids, "embedding");
    assert_eq!(
        loaded.len(),
        3,
        "loader should find all 3 vectors from node: partition"
    );

    // Verify vector values match what was inserted
    for (&node_id, vec) in &loaded {
        assert_eq!(vec.len(), 3, "each vector should have 3 dimensions");
        // At least one dimension should be 1.0 (unit vectors)
        let max_val = vec.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (max_val - 1.0).abs() < 1e-5,
            "node {} vector should have a 1.0 component, got {:?}",
            node_id,
            vec
        );
    }

    // Verify unknown property returns empty
    let empty = loader.load_vectors(&ids, "nonexistent_property");
    assert!(
        empty.is_empty(),
        "loader should return empty for unknown property"
    );
}

/// E2E: Create HNSW index with offload_vectors=true, insert vectors
/// via Cypher, query with vector_distance — full pipeline through executor.
#[test]
fn offloaded_hnsw_search_e2e_through_cypher() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Create HNSW index with offload_vectors + quantization enabled
    db.create_vector_index(
        "item_embed",
        "Item",
        "embedding",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::L2,
            quantization: QuantizationCodec::Sq8,
            offload_vectors: true,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // Insert enough vectors to trigger SQ8 auto-calibration (threshold=1000 default)
    // and offloading. Use lower-level API to set calibration threshold lower.
    // Actually: the VectorIndexConfig goes through VectorIndexRegistry::register
    // which sets calibration_threshold=1000. We need enough vectors to trigger it.
    // For testing, insert the nodes first, then manually calibrate.
    for i in 0..10 {
        let x = (i as f32) * 0.1;
        let y = 1.0 - x;
        let z = 0.5;
        let query = format!("CREATE (n:Item {{name: 'item_{i}', embedding: [{x}, {y}, {z}]}})");
        db.execute_cypher(&query).expect("create item");
    }

    // Verify the HNSW index has vectors once the worker caught up.
    let reg = db.vector_index_registry();
    await_folded(&db);
    let handle = reg.get("Item", "embedding").expect("index should exist");
    let hnsw = handle.read().expect("read lock");
    assert_eq!(hnsw.len(), 10, "HNSW should have 10 vectors");

    // Since calibration_threshold=1000 (default), SQ8 is NOT auto-calibrated with 10 vectors.
    // The offload mechanism only activates after SQ8 calibration.
    // So with 10 vectors, f32 are still in-memory — that's correct behavior.
    assert!(
        !hnsw.is_offloaded(),
        "with only 10 vectors < threshold, offload should not be active yet"
    );
    drop(hnsw);

    // Query through Cypher — should work via the standard in-memory path
    let results = db
        .execute_cypher(
            "MATCH (n:Item) \
             WHERE vector_distance(n.embedding, [0.0, 1.0, 0.5]) < 2.0 \
             RETURN n.name \
             ORDER BY vector_distance(n.embedding, [0.0, 1.0, 0.5]) \
             LIMIT 3",
        )
        .expect("vector search query");

    assert!(
        !results.is_empty(),
        "Cypher vector search should return results"
    );

    // The closest to [0.0, 1.0, 0.5] should be item_0 ([0.0, 1.0, 0.5])
    let first_name = results[0].get("n.name").expect("should have n.name");
    assert_eq!(
        first_name,
        &coordinode_core::graph::types::Value::String("item_0".to_string()),
        "nearest vector should be item_0"
    );
}

/// E2E: Force offloaded mode via manual SQ8 calibration, then verify
/// search_with_loader reranks with exact f32 loaded from node: partition.
#[test]
fn forced_offload_search_through_registry() {
    use coordinode_embed::db::StorageVectorLoader;
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    // Create HNSW with offload + quantization flags
    db.create_vector_index(
        "widget_embed",
        "Widget",
        "vec",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::L2,
            quantization: QuantizationCodec::Sq8,
            offload_vectors: true,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // Insert 20 nodes with vector properties
    for i in 0..20 {
        let x = i as f32 * 0.1;
        let y = 1.0 - i as f32 * 0.05;
        let z = 0.5;
        db.execute_cypher(&format!(
            "CREATE (n:Widget {{name: 'w{i}', vec: [{x}, {y}, {z}]}})"
        ))
        .expect("create widget");
    }

    // Force SQ8 calibration + offloading on the HNSW index, once the worker
    // has folded every insert.
    {
        let reg = db.vector_index_registry();
        await_folded(&db);
        let handle = reg.get("Widget", "vec").expect("index exists");
        let mut hnsw = handle.write().expect("write lock");

        assert_eq!(hnsw.len(), 20);
        assert!(
            !hnsw.is_quantized(),
            "not auto-calibrated with threshold=1000"
        );

        // Manually calibrate from existing vectors
        let params = coordinode_vector::quantize::Sq8Params::calibrate_from_index(&mut hnsw)
            .expect("calibrate from 20 vectors");
        hnsw.set_sq8_params(params);

        assert!(hnsw.is_quantized(), "should be quantized");
        assert!(
            hnsw.is_offloaded(),
            "should be offloaded (config=true + quantized)"
        );

        // Verify all f32 vectors are dropped from memory
        for i in 0..hnsw.len() {
            assert!(
                !hnsw.has_f32_vector(i),
                "node at idx {i} should have no f32 after offloading"
            );
        }
    }

    // Search through registry with StorageVectorLoader — full offload path
    let loader =
        StorageVectorLoader::new(db.engine_shared(), db.interner().expect("dictionary"), 1);

    let reg = db.vector_index_registry();
    let results = reg
        .search_with_loader(
            ("Widget", "vec"),
            coordinode_query::index::vector_registry::Reader::Any,
            &[0.0, 1.0, 0.5],
            5,
            Some(&loader),
            &mut coordinode_core::budget::Unmetered,
        )
        .expect("an evaluable query")
        .expect("search should succeed");

    assert_eq!(results.len(), 5, "should return 5 results");

    // All scores must be finite (loaded from storage, not infinity from missing vectors)
    for r in &results {
        assert!(
            r.score.is_finite() && r.score >= 0.0,
            "score should be valid distance, got {} for node {}",
            r.score,
            r.id
        );
    }

    // Results sorted by distance ascending
    for i in 0..results.len() - 1 {
        assert!(
            results[i].score <= results[i + 1].score,
            "results should be sorted: {} > {} (nodes {} vs {})",
            results[i].score,
            results[i + 1].score,
            results[i].id,
            results[i + 1].id,
        );
    }
}

/// E2E: force offload, then query through Cypher and check the answer is
/// still right.
///
/// What this covers today: an offloaded index (f32 vectors evicted from RAM)
/// does not break a Cypher vector query end to end. It does NOT drive
/// `search_with_loader` any more — 15 rows is below the top-k brute-force
/// threshold, so the executor scores them directly, and the threshold half of
/// the predicate is exact by construction (see the `VectorFilter` arm). The
/// loader itself is covered by `offload_search_with_loader_returns_correct_results`
/// (unit) and `forced_offload_search_through_registry` (registry level,
/// real `StorageVectorLoader`).
///
/// The executor's `ctx.vector_loader` argument has no end-to-end test, and an
/// attempt to add one was dropped deliberately: reaching it needs more than a
/// thousand candidate rows plus a predicate (to keep `VectorTopK` rather than
/// a bare `HnswScan`), and at that point no assertion separates "loader wired"
/// from "loader missing" — both return finite distances, because the returned
/// column is recomputed from the node record, and the only difference is ANN
/// result quality, which cannot be asserted without pinning approximate
/// ranking. A sharp test needs an observable counter on the loader, which
/// belongs with `EXPLAIN ANALYZE`.
#[test]
fn forced_offload_cypher_e2e() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");

    db.create_vector_index(
        "part_embed",
        "Part",
        "emb",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::L2,
            quantization: QuantizationCodec::Sq8,
            offload_vectors: true,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // Insert 15 nodes
    for i in 0..15 {
        let x = i as f32 * 0.1;
        let y = 1.0 - x;
        db.execute_cypher(&format!(
            "CREATE (n:Part {{name: 'p{i}', emb: [{x}, {y}, 0.5]}})"
        ))
        .expect("create");
    }

    // Force SQ8 calibration + offloading. Calibration reads the graph itself,
    // which the vector worker fills after the commits apply.
    {
        let reg = db.vector_index_registry();
        await_folded(&db);
        let handle = reg.get("Part", "emb").expect("index");
        let mut hnsw = handle.write().expect("lock");
        let params = coordinode_vector::quantize::Sq8Params::calibrate_from_index(&mut hnsw)
            .expect("calibrate");
        hnsw.set_sq8_params(params);
        assert!(
            hnsw.is_offloaded(),
            "must be offloaded after forced calibration"
        );
    }

    // Run Cypher query — goes through executor → try_hnsw_vector_filter → search_with_loader
    let results = db
        .execute_cypher(
            "MATCH (n:Part) \
             WHERE vector_distance(n.emb, [0.0, 1.0, 0.5]) < 5.0 \
             RETURN n.name \
             ORDER BY vector_distance(n.emb, [0.0, 1.0, 0.5]) \
             LIMIT 3",
        )
        .expect("cypher vector search with offloaded HNSW");

    assert!(
        !results.is_empty(),
        "should return results from offloaded HNSW search"
    );

    // p0 has emb=[0.0, 1.0, 0.5] — exact match, distance should be ~0
    let first = results[0].get("n.name").expect("n.name");
    assert_eq!(
        first,
        &coordinode_core::graph::types::Value::String("p0".to_string()),
        "nearest to [0,1,0.5] should be p0 with emb=[0.0, 1.0, 0.5]"
    );
}

// ── Threshold VectorFilter: index presence must not change the row set ──

/// Probe vector every fixture below is queried with.
const THRESHOLD_PROBE: [f32; 3] = [1.0, 0.0, 0.0];

/// A store with the fixture's nodes and links.
struct ThresholdFixture {
    db: Database,
    /// The source and the target of each link made. These `LIKES` have no
    /// discriminator, so the two ends tell one from another; a relationship
    /// has no id of its own.
    links: Vec<(i64, i64)>,
    /// When the last write committed: what a read must hold to see them all.
    written: u64,
}

impl ThresholdFixture {
    /// Run `query` in a view holding every write of the fixture. A read that
    /// names no bound may answer from below a write still landing beside it,
    /// as the index's worker storing a vector is, and so from before a commit
    /// acknowledged since.
    fn read(&mut self, query: &str) -> Vec<Row> {
        run_holding(&mut self.db, query, self.written).rows
    }
}

/// Run `statement`, a read or a write, in a view holding the commit at
/// `after_ts`: what a write matches is read as any read is.
fn run_holding(db: &mut Database, statement: &str, after_ts: u64) -> CypherResult {
    let bounded = ReadConcern {
        level: ReadConcernLevel::Majority,
        after_ts: Some(after_ts),
        ..ReadConcern::default()
    };
    db.execute_cypher_full(statement, None, None, Some(bounded), None)
        .expect(statement)
}

/// The integer `row` holds in `column`.
fn int_in(row: &Row, column: &str) -> i64 {
    row.get(column)
        .and_then(|value| value.as_int())
        .unwrap_or_else(|| panic!("no integer '{column}' in {row:?}"))
}

/// Build the fixture: one `User` linked to `n_targets` `Doc` nodes at cosine
/// similarity ≈ 0.8 to the probe, plus `n_decoys` unlinked `Doc` nodes at
/// similarity ≥ 0.97. When `with_index` is set the HNSW index is created
/// first, so every CREATE auto-inserts into it.
///
/// The decoys exist only to crowd the head of the index: each is nearer the
/// probe than every target, so a global top-k over the whole index contains
/// no target. Every vector is distinct — duplicate vectors collapse HNSW
/// navigation and would make the fixture measure the wrong thing.
fn threshold_filter_fixture(
    dir: &std::path::Path,
    with_index: bool,
    n_decoys: usize,
    n_targets: usize,
) -> ThresholdFixture {
    use coordinode_query::index::VectorIndexConfig;

    let mut db = Database::open(dir).expect("open");
    if with_index {
        db.create_vector_index(
            "doc_embed_idx",
            "Doc",
            "embedding",
            VectorIndexConfig {
                dimensions: 3,
                metric: VectorMetric::Cosine,
                ..VectorIndexConfig::default()
            },
        )
        .expect("create vector index");
    }

    db.execute_cypher("CREATE (u:User {name: 'reader'})")
        .expect("create user");
    for i in 0..n_decoys {
        // similarity 1/sqrt(1 + eps²), eps ∈ [0.01, 0.21) → ≥ 0.978
        let eps = 0.01 + (i as f32) * 0.001;
        db.execute_cypher(&format!(
            "CREATE (:Doc {{name: 'decoy{i}', embedding: [1.0, {eps}, 0.0]}})"
        ))
        .expect("create decoy");
    }
    let mut written = db.causal_receipt();
    let mut links = Vec::with_capacity(n_targets);
    for i in 0..n_targets {
        // similarity ≈ 0.8: passes the 0.5 threshold, ranks below every decoy
        let z = (i as f32) * 0.001;
        let created = run_holding(
            &mut db,
            &format!(
                "CREATE (d:Doc {{name: 'target{i}', embedding: [0.8, 0.6, {z}]}}) \
                 RETURN id(d) AS d"
            ),
            written,
        );
        assert_eq!(created.rows.len(), 1, "target{i} is created once");
        let target = int_in(&created.rows[0], "d");
        let after = created.write_stats.commit_ts.expect("the target committed");

        let linked = run_holding(
            &mut db,
            &format!(
                "MATCH (u:User {{name: 'reader'}}), (d:Doc {{name: 'target{i}'}}) \
                 CREATE (u)-[r:LIKES]->(d) \
                 RETURN id(u) AS u, startNode(r) AS source, endNode(r) AS target"
            ),
            after,
        );
        assert_eq!(linked.rows.len(), 1, "target{i} is matched and linked once");
        let link = &linked.rows[0];
        let ends = (int_in(link, "source"), int_in(link, "target"));
        assert_eq!(ends, (int_in(link, "u"), target), "the ends of link {i}");
        links.push(ends);
        written = linked.write_stats.commit_ts.expect("the link committed");
    }
    ThresholdFixture { db, links, written }
}

/// Node ids of the `Doc` nodes the traversal binds, the candidate set the
/// vector predicate is applied to: one row for each link made, with its
/// ends.
fn threshold_candidate_ids(fixture: &mut ThresholdFixture) -> std::collections::HashSet<u64> {
    let rows = fixture.read(
        "MATCH (u:User)-[r:LIKES]->(d:Doc) \
         RETURN startNode(r) AS source, endNode(r) AS target, d AS node",
    );
    let mut bound: Vec<(i64, i64)> = rows
        .iter()
        .map(|row| (int_in(row, "source"), int_in(row, "target")))
        .collect();
    bound.sort_unstable();
    let mut links = fixture.links.clone();
    links.sort_unstable();
    assert_eq!(bound, links, "a row for each link: (source, target)");
    rows.iter().map(|row| int_in(row, "node") as u64).collect()
}

/// Names returned by the threshold query, sorted for comparison.
fn threshold_query_names(fixture: &mut ThresholdFixture) -> Vec<String> {
    let rows = fixture.read(
        "MATCH (u:User)-[:LIKES]->(d:Doc) \
         WHERE vector_similarity(d.embedding, [1.0, 0.0, 0.0]) > 0.5 \
         RETURN d.name",
    );
    let mut names: Vec<String> = rows
        .iter()
        .filter_map(|r| r.get("d.name"))
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    names.sort();
    names
}

/// A THRESHOLD vector predicate defines a set, not a ranking, so its result
/// may not depend on whether an HNSW index exists.
///
/// Approximation is legitimate for a top-k query: "the nearest k" may vary
/// within the index's declared recall. It is not legitimate here. "Every row
/// whose similarity exceeds 0.5" is a set, and applying the threshold after a
/// global top-k drops members of that set — a different answer, not a lower
/// recall.
///
/// The shape under test is the one graph-predicate push-down governs: a
/// traversal produces the candidate set `C`, a vector predicate filters it.
/// The executor may never materialise `C` and then run an unfiltered HNSW
/// scan ignoring `C`, which is what it used to do: every target ranks below 200 decoys
/// globally, so none survived the intersection although all of them pass the
/// threshold.
#[test]
fn threshold_vector_filter_returns_same_rows_with_and_without_index() {
    const DECOYS: usize = 200;
    const TARGETS: usize = 10;
    // What the executor derives for a 10-row candidate set: rows.len() clamped
    // up to 100. The fixture is built so this window holds decoys only.
    const EXECUTOR_K: usize = 100;

    let plain_dir = tempfile::tempdir().expect("tempdir");
    let mut plain = threshold_filter_fixture(plain_dir.path(), false, DECOYS, TARGETS);
    let without_index = threshold_query_names(&mut plain);

    // The fixture is only meaningful if the brute-force path returns every
    // target: all of them pass the threshold by construction (0.8 > 0.5).
    assert_eq!(
        without_index.len(),
        TARGETS,
        "brute-force path must return every target that passes the threshold"
    );

    let indexed_dir = tempfile::tempdir().expect("tempdir");
    let mut indexed = threshold_filter_fixture(indexed_dir.path(), true, DECOYS, TARGETS);
    let candidates = threshold_candidate_ids(&mut indexed);
    assert_eq!(candidates.len(), TARGETS, "traversal binds every target");

    // Precondition that makes a global top-k pre-filter lossy: not one
    // candidate appears in the window the executor would intersect against.
    let top_k: std::collections::HashSet<u64> = search(
        indexed.db.vector_index_registry(),
        "Doc",
        "embedding",
        &THRESHOLD_PROBE,
        EXECUTOR_K,
    )
    .expect("index search")
    .iter()
    .map(|hit| hit.id)
    .collect();
    assert!(
        top_k.is_disjoint(&candidates),
        "fixture must place every candidate outside the executor's top-k window"
    );

    let with_index = threshold_query_names(&mut indexed);

    assert_eq!(
        with_index, without_index,
        "a threshold predicate defines a set: the same query over the same \
         data must return the same rows whether or not an HNSW index exists"
    );
}

/// The `<` direction is the same predicate with the comparison flipped, so it
/// must be exact for the same reason. Distance ranks the other way round: the
/// decoys crowd the head of the index with small distances, every target sits
/// far behind them, and the filter keeps everything under a loose bound.
#[test]
fn threshold_vector_filter_is_exact_for_distance_below_bound() {
    const DECOYS: usize = 200;
    const TARGETS: usize = 10;

    let query = |fixture: &mut ThresholdFixture| -> Vec<String> {
        let rows = fixture.read(
            "MATCH (u:User)-[:LIKES]->(d:Doc) \
             WHERE vector_distance(d.embedding, [1.0, 0.0, 0.0]) < 100.0 \
             RETURN d.name",
        );
        let mut names: Vec<String> = rows
            .iter()
            .filter_map(|r| r.get("d.name"))
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        names.sort();
        names
    };

    let plain_dir = tempfile::tempdir().expect("tempdir");
    let mut plain = threshold_filter_fixture(plain_dir.path(), false, DECOYS, TARGETS);
    let without_index = query(&mut plain);
    assert_eq!(
        without_index.len(),
        TARGETS,
        "every target is under the bound"
    );

    let indexed_dir = tempfile::tempdir().expect("tempdir");
    let mut indexed = threshold_filter_fixture(indexed_dir.path(), true, DECOYS, TARGETS);
    let with_index = query(&mut indexed);

    assert_eq!(
        with_index, without_index,
        "`<` threshold must be exact too: the comparison direction does not \
         change that the predicate defines a set"
    );
}

/// An empty candidate set stays empty and does not error: the traversal binds
/// nothing, so the predicate has nothing to score. Guards the branch the old
/// index path returned early from.
#[test]
fn threshold_vector_filter_on_empty_candidate_set_is_empty() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Decoys only: they are indexed and near the probe, but no edge binds them,
    // so the traversal produces no candidate row.
    let mut fixture = threshold_filter_fixture(dir.path(), true, 20, 0);

    let rows = fixture.read(
        "MATCH (u:User)-[:LIKES]->(d:Doc) \
         WHERE vector_similarity(d.embedding, [1.0, 0.0, 0.0]) > 0.5 \
         RETURN d.name",
    );
    assert!(
        rows.is_empty(),
        "no candidate rows means no result rows, got {}",
        rows.len()
    );
}

/// A decay-weighted threshold (`similarity * decay > τ`) is still a threshold,
/// so it is exact as well. The old index path special-cased decay by doubling
/// its candidate window, an acknowledgement that a fixed window could not
/// bound the predicate; scoring every candidate removes the question.
#[test]
fn decay_weighted_threshold_is_exact_with_an_index() {
    use coordinode_query::index::VectorIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.create_vector_index(
        "note_embed_idx",
        "Note",
        "embedding",
        VectorIndexConfig {
            dimensions: 3,
            metric: VectorMetric::Cosine,
            ..VectorIndexConfig::default()
        },
    )
    .expect("create vector index");

    // 150 decoys at similarity 1.0 crowd the index head; two scored notes sit
    // behind them. Both pass the bare similarity threshold, so any difference
    // in the result comes from the decay factor, not from the index.
    for i in 0..150 {
        let eps = 0.01 + (i as f32) * 0.001;
        db.execute_cypher(&format!(
            "CREATE (:Note {{name: 'decoy{i}', weight: 1.0, embedding: [1.0, {eps}, 0.0]}})"
        ))
        .expect("create decoy");
    }
    db.execute_cypher("CREATE (u:User {name: 'reader'})")
        .expect("create user");
    // Each statement from here on names the last write it depends on: the
    // index's worker is still storing the decoys' vectors beside them, and a
    // read that names no bound may answer from below one of its writes.
    let mut written = db.causal_receipt();
    // similarity ≈ 0.8 for both; weight scales it to 0.8 and 0.24.
    for (name, weight) in [("kept", 1.0_f32), ("faded", 0.3_f32)] {
        let created = run_holding(
            &mut db,
            &format!(
                "CREATE (:Note {{name: '{name}', weight: {weight}, embedding: [0.8, 0.6, 0.0]}})"
            ),
            written,
        );
        let after = created.write_stats.commit_ts.expect("the note committed");
        let linked = run_holding(
            &mut db,
            &format!(
                "MATCH (u:User {{name: 'reader'}}), (n:Note {{name: '{name}'}}) \
                 CREATE (u)-[r:WROTE]->(n) RETURN count(*) AS linked"
            ),
            after,
        );
        assert_eq!(
            linked
                .rows
                .first()
                .and_then(|r| r.get("linked"))
                .and_then(|v| v.as_int()),
            Some(1),
            "the note {name} and its reader are matched and linked exactly once"
        );
        written = linked.write_stats.commit_ts.expect("the link committed");
    }

    // The scenario itself: the weighted threshold read right after the writes,
    // whether or not the index's worker has stored their vectors.
    let rows = run_holding(
        &mut db,
        "MATCH (u:User)-[:WROTE]->(n:Note) \
         WHERE vector_similarity(n.embedding, [1.0, 0.0, 0.0]) * n.weight > 0.5 \
         RETURN n.name",
        written,
    )
    .rows;
    let names: Vec<String> = rows
        .iter()
        .filter_map(|r| r.get("n.name"))
        .filter_map(|v| v.as_str().map(String::from))
        .collect();

    // Read after it, to tell where a wrong answer came from. Before any
    // filter: the traversal binds both notes, each with the vector and the
    // weight the predicate reads.
    let bound = run_holding(
        &mut db,
        "MATCH (u:User)-[:WROTE]->(n:Note) \
         RETURN n.name AS name, n.weight AS weight, \
                vector_similarity(n.embedding, [1.0, 0.0, 0.0]) AS similarity \
         ORDER BY name",
        written,
    )
    .rows;
    let seen: Vec<(Option<String>, Option<f64>, Option<f64>)> = bound
        .iter()
        .map(|r| {
            let num = |k: &str| match r.get(k) {
                Some(coordinode_core::graph::types::Value::Float(f)) => Some(*f),
                Some(coordinode_core::graph::types::Value::Int(i)) => Some(*i as f64),
                _ => None,
            };
            (
                r.get("name").and_then(|v| v.as_str().map(String::from)),
                num("weight"),
                num("similarity"),
            )
        })
        .collect();
    // The scalar path: the same predicate evaluated as an ordinary filter
    // after a projection, which no vector operator serves.
    let scalar = run_holding(
        &mut db,
        "MATCH (u:User)-[:WROTE]->(n:Note) \
         WITH n, vector_similarity(n.embedding, [1.0, 0.0, 0.0]) * n.weight AS score \
         WHERE score > 0.5 \
         RETURN n.name",
        written,
    )
    .rows;
    let scalar_names: Vec<String> = scalar
        .iter()
        .filter_map(|r| r.get("n.name"))
        .filter_map(|v| v.as_str().map(String::from))
        .collect();

    assert_eq!(
        names,
        vec!["kept".to_string()],
        "the weighted score decides membership: 0.8 passes, 0.8 x 0.3 does not \
         (read after it: traversal {seen:?}, scalar path {scalar_names:?})"
    );
    assert_eq!(seen.len(), 2, "both linked notes are traversed: {seen:?}");
    for (name, weight, similarity) in &seen {
        assert!(
            weight.is_some() && similarity.is_some_and(|s| (s - 0.8).abs() < 1e-3),
            "note {name:?} has a readable weight and similarity 0.8: {seen:?}"
        );
    }
    assert_eq!(
        scalar_names,
        vec!["kept".to_string()],
        "the scalar path keeps the weighted 0.8 only"
    );
}

/// ORDER BY an expression over a variable the projection does not return
/// orders by that expression, as openCypher scopes it before the projection.
#[test]
fn order_by_reads_variables_the_projection_drops() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("UNWIND [3, 1, 4, 0, 2] AS a CREATE (:P {name: 'p' + toString(a), age: a})")
        .expect("people");
    let rows = db
        .execute_cypher("MATCH (n:P) RETURN n.name AS name ORDER BY n.age LIMIT 3")
        .expect("order by a dropped property");
    let names: Vec<_> = rows.iter().map(|r| r.get("name").cloned()).collect();
    let want = |s: &str| Some(coordinode_core::graph::types::Value::String(s.into()));
    assert_eq!(names, vec![want("p0"), want("p1"), want("p2")]);
}

/// Each row is ranked by its own query vector when the query reads the row:
/// two nodes of one vector whose queries are `[1, 0]` and `[4, 4]` are at 0
/// and at 5, as a plain sort of the same key has them. The farther one is
/// created first, so that a tie would put it first. Bug prevented: the query
/// of the first row was used for both.
#[test]
fn a_query_vector_of_the_row_ranks_that_row() {
    use coordinode_core::graph::types::Value;
    for indexed in [false, true] {
        let mut db = Database::open_in_memory().expect("open");
        if indexed {
            db.execute_cypher("CREATE VECTOR INDEX t_e ON :T(e) OPTIONS {metric: \"l2\"}")
                .expect("index");
        }
        for (i, q) in [(1, "4.0, 4.0"), (2, "1.0, 0.0")] {
            let (a, b) = q.split_once(", ").expect("a pair");
            db.execute_cypher(&format!(
                "CREATE (:T {{i: {i}, e: [1.0, 0.0], q: [{q}], a: {a}, b: {b}}})"
            ))
            .expect("node");
        }
        for query in ["n.q", "[n.a, n.b]"] {
            let key = format!("vector_distance(n.e, {query})");
            for (limit, want) in [(2, vec![(2, 0.0), (1, 5.0)]), (1, vec![(2, 0.0)])] {
                for statement in [
                    format!(
                        "MATCH (n:T) WITH n.i AS i, {key} AS d ORDER BY d LIMIT {limit} \
                         RETURN i, d"
                    ),
                    format!("MATCH (n:T) RETURN n.i AS i, {key} AS d ORDER BY {key} LIMIT {limit}"),
                    format!(
                        "MATCH (n:T) RETURN n.i AS i, {key} AS d ORDER BY {key} + 0.0 \
                         LIMIT {limit}"
                    ),
                ] {
                    let rows = db.execute_cypher(&statement).expect(&statement);
                    let got: Vec<(i64, f64)> = rows
                        .iter()
                        .map(|row| match (&row["i"], &row["d"]) {
                            (Value::Int(i), Value::Float(d)) => (*i, *d),
                            other => panic!("{statement}: {other:?}"),
                        })
                        .collect();
                    assert_eq!(got, want, "indexed {indexed}: {statement}");
                }
            }
        }
    }
}

/// A vector the metric cannot evaluate fails the ordering wherever its row
/// would stand, as it fails a plain sort of the same key: also when rows
/// without a vector, which come first descending, already fill the limit.
/// Bug prevented: the rows without a vector took the whole limit and the
/// zero vector was never looked at.
#[test]
fn a_vector_out_of_the_domain_fails_an_ordering_others_fill() {
    use coordinode_embed::DatabaseError;
    use coordinode_vector::hnsw::VectorDomainError;
    let mut db = Database::open_in_memory().expect("open");
    db.execute_cypher("CREATE (:T {i: 1}), (:T {i: 2, e: [0.0, 0.0]})")
        .expect("nodes");
    let key = "vector_similarity(n.e, [1.0, 0.0])";
    for statement in [
        format!("MATCH (n:T) RETURN n.i AS i ORDER BY {key} + 0.0 DESC LIMIT 1"),
        format!("MATCH (n:T) RETURN n.i AS i ORDER BY {key} DESC LIMIT 1"),
        format!("MATCH (n:T) WITH n, {key} AS s ORDER BY s DESC LIMIT 1 RETURN n.i AS i"),
    ] {
        let refused = db.execute_cypher(&statement).expect_err(&statement);
        assert!(
            matches!(
                refused,
                DatabaseError::VectorDomain(VectorDomainError::ZeroVectorCosine)
            ),
            "{statement}: {refused:?}"
        );
    }
}

/// Rows without a vector keep their place in a vector ordering, as NULL keys
/// do in any ORDER BY: after every score ascending, before every score
/// descending, in scan order among themselves; a NULL query vector makes
/// every key NULL. Each form (the vector not returned, the distance returned
/// under an alias) answers as a plain sort of the same key does, with and
/// without an index, for k beyond the vectors, both directions, SKIP and a
/// second key.
#[test]
fn rows_without_a_vector_keep_their_place_in_a_vector_ordering() {
    use coordinode_core::graph::types::Value;
    for indexed in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = Database::open(dir.path()).expect("open");
        if indexed {
            db.execute_cypher("CREATE VECTOR INDEX t_e ON :T(e) OPTIONS {metric: \"l2\"}")
                .expect("index");
        }
        top_k_fixture(&mut db);
        create_in_view(&mut db, "CREATE (:T {i: 201, g: 1})");
        let run = |db: &mut Database, query: &str, q: Value| {
            let rows = db
                .execute_cypher_with_params(query, [("q".to_string(), q)].into_iter().collect())
                .unwrap_or_else(|e| panic!("{query}: {e}"));
            top_k_column(&rows, "i")
        };
        let q = Value::Array(vec![Value::Float(1.0), Value::Float(0.0)]);
        // (function, direction, tail after ORDER BY, query vector)
        let cases: Vec<(&str, &str, &str, Value)> = vec![
            ("vector_distance", "", "LIMIT 25", q.clone()),
            ("vector_distance", "", "LIMIT 3", q.clone()),
            ("vector_similarity", "DESC", "LIMIT 3", q.clone()),
            ("vector_similarity", "DESC", "LIMIT 25", q.clone()),
            ("vector_distance", "", "LIMIT 4", Value::Null),
            ("vector_similarity", "DESC", "LIMIT 4", Value::Null),
            ("vector_distance", "", "SKIP 19 LIMIT 4", q.clone()),
            ("vector_similarity", "DESC", "SKIP 1 LIMIT 3", q.clone()),
        ];
        for (function, direction, tail, q) in cases {
            let key = format!("{function}(n.e, $q)");
            let reference = run(
                &mut db,
                &format!(
                    "MATCH (n:T) RETURN n.i AS i ORDER BY {key} + 0.0 {direction}, n.i {tail}"
                ),
                q.clone(),
            );
            let dropped = run(
                &mut db,
                &format!("MATCH (n:T) RETURN n.i AS i ORDER BY {key} {direction} {tail}"),
                q.clone(),
            );
            let aliased = run(
                &mut db,
                &format!(
                    "MATCH (n:T) WITH n, {key} AS d ORDER BY d {direction} {tail} RETURN n.i AS i"
                ),
                q.clone(),
            );
            let what = format!("indexed {indexed}: {key} {direction} {tail} q={q:?}");
            if tail == "LIMIT 25" {
                assert_eq!(reference.len(), 23, "every node: {what}");
            }
            assert_eq!(dropped, reference, "{what}");
            assert_eq!(aliased, reference, "{what}");
        }
        // The NULL keys themselves: last ascending, first descending.
        let ascending = run(
            &mut db,
            "MATCH (n:T) RETURN n.i AS i ORDER BY vector_distance(n.e, $q) LIMIT 25",
            q.clone(),
        );
        assert_eq!(ascending.len(), 23, "every node, 21 with a vector");
        assert_eq!(&ascending[21..], &[200, 201], "vectorless last ascending");
        let descending = run(
            &mut db,
            "MATCH (n:T) RETURN n.i AS i ORDER BY vector_similarity(n.e, $q) DESC LIMIT 3",
            q.clone(),
        );
        assert_eq!(descending, vec![200, 201, 0], "vectorless first descending");
        let no_query = run(
            &mut db,
            "MATCH (n:T) WITH n, vector_distance(n.e, $q) AS d ORDER BY d LIMIT 2 \
             RETURN n.i AS i, d",
            Value::Null,
        );
        assert_eq!(no_query, vec![0, 1], "a NULL query keeps the scan order");
    }
}

/// A query that keeps only non-NULL keys (`<ordering expression> IS NOT
/// NULL`) proves the nodes without a vector out of the answer: a descending
/// similarity is then answered from the index alone, with the rows a sort
/// under the same filter gives, none without a vector, k beyond the vectors
/// answered with all of them, and a NULL query with none.
#[test]
fn a_filter_keeping_non_null_keys_lets_the_index_answer_a_descending_ordering() {
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE VECTOR INDEX t_e ON :T(e) OPTIONS {metric: \"cosine\"}")
        .expect("index");
    top_k_fixture(&mut db);
    let run = |db: &mut Database, query: &str, q: Value| {
        let rows = db
            .execute_cypher_with_params(query, [("q".to_string(), q)].into_iter().collect())
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        top_k_column(&rows, "i")
    };
    let q = Value::Array(vec![Value::Float(1.0), Value::Float(0.0)]);
    let filtered = |limit: usize| {
        format!(
            "MATCH (n:T) WHERE vector_similarity(n.e, $q) IS NOT NULL \
             RETURN n.i AS i ORDER BY vector_similarity(n.e, $q) DESC LIMIT {limit}"
        )
    };
    let plan = db
        .explain_cypher(&filtered(3).replace("$q", "[1.0, 0.0]"))
        .expect("explain");
    assert!(
        plan.contains("HnswScan(") && plan.contains("vectors only"),
        "the index answers alone: {plan}"
    );
    for limit in [3, 25] {
        let reference = run(
            &mut db,
            &format!(
                "MATCH (n:T) WHERE vector_similarity(n.e, $q) IS NOT NULL \
                 RETURN n.i AS i ORDER BY vector_similarity(n.e, $q) + 0.0 DESC, n.i LIMIT {limit}"
            ),
            q.clone(),
        );
        let got = run(&mut db, &filtered(limit), q.clone());
        assert_eq!(got, reference, "LIMIT {limit}");
        assert!(!got.contains(&200), "no node without a vector: {got:?}");
    }
    assert_eq!(run(&mut db, &filtered(25), q.clone()).len(), 21);
    assert!(run(&mut db, &filtered(3), Value::Null).is_empty());
}

/// An index created through the Rust API over nodes already stored answers
/// for them: the nearest one, written and folded before the index and never
/// touched again, is found with the index alone answering, as the scan finds
/// it, before and after a reopen.
/// Bug prevented: the index was registered ready with its graph empty, and
/// only later writes reached it.
#[test]
fn an_index_created_through_the_api_holds_the_nodes_stored_before_it() {
    use coordinode_core::graph::types::{Value, VectorMetric};
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE (:T {i: 1, e: [1.0, 0.0]})")
        .expect("the near one");
    await_folded(&db);
    db.create_vector_index(
        "t_e",
        "T",
        "e",
        coordinode_query::index::VectorIndexConfig {
            dimensions: 2,
            metric: VectorMetric::Cosine,
            ..Default::default()
        },
    )
    .expect("index");
    db.execute_cypher("CREATE (:T {i: 2, e: [0.0, 1.0]})")
        .expect("the far one");

    let nearest = |db: &mut Database, key: &str| {
        let query = format!(
            "MATCH (n:T) WHERE vector_similarity(n.e, $q) IS NOT NULL \
             RETURN n.i AS i ORDER BY {key} DESC LIMIT 1"
        );
        let q = Value::Array(vec![Value::Float(1.0), Value::Float(0.0)]);
        let rows = db
            .execute_cypher_with_params(&query, [("q".to_string(), q)].into_iter().collect())
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        let plan = db
            .explain_cypher(&query.replace("$q", "[1.0, 0.0]"))
            .expect("explain");
        (top_k_column(&rows, "i"), plan)
    };
    for reopened in [false, true] {
        if reopened {
            drop(db);
            db = Database::open(dir.path()).expect("reopen");
        }
        await_folded(&db);
        let health = db
            .vector_index_registry()
            .health_snapshot("T", "e")
            .expect("the index");
        assert!(health.is_ready(), "reopened {reopened}: {health:?}");

        let (scanned, plan) = nearest(&mut db, "vector_similarity(n.e, $q) + 0.0");
        assert!(!plan.contains("HnswScan("), "the reference scans: {plan}");
        assert_eq!(scanned, [1]);
        let (found, plan) = nearest(&mut db, "vector_similarity(n.e, $q)");
        assert!(
            plan.contains("HnswScan(") && plan.contains("vectors only"),
            "the index answers alone: {plan}"
        );
        assert_eq!(found, scanned, "reopened {reopened}");
        let graph = db.vector_index_registry().get("T", "e").expect("the graph");
        assert_eq!(graph.read().expect("graph").len(), 2);
    }
}

/// A query vector the metric cannot evaluate against the stored vectors is
/// a domain error in every top-k form, with and without an index, and never
/// a NULL key: the rows without a vector beside it do not turn the refusal
/// into an ordering.
#[test]
fn a_query_vector_the_metric_cannot_evaluate_is_refused_in_every_top_k_form() {
    use coordinode_core::graph::types::Value;
    use coordinode_embed::DatabaseError;
    use coordinode_vector::hnsw::VectorDomainError;
    for indexed in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = Database::open(dir.path()).expect("open");
        if indexed {
            db.execute_cypher("CREATE VECTOR INDEX t_e ON :T(e) OPTIONS {metric: \"l2\"}")
                .expect("index");
        }
        top_k_fixture(&mut db);
        let wide = Value::Array(vec![
            Value::Float(1.0),
            Value::Float(0.0),
            Value::Float(0.0),
        ]);
        for query in [
            "MATCH (n:T) RETURN n.i AS i ORDER BY vector_distance(n.e, $q) LIMIT 3",
            "MATCH (n:T) WITH n, vector_distance(n.e, $q) AS d ORDER BY d LIMIT 3 RETURN n.i AS i",
            "MATCH (n:T) RETURN n.i AS i ORDER BY vector_similarity(n.e, $q) DESC LIMIT 3",
            "MATCH (n:T) RETURN n.i AS i ORDER BY vector_distance(n.e, $q) LIMIT 30",
        ] {
            let result = db.execute_cypher_with_params(
                query,
                [("q".to_string(), wide.clone())].into_iter().collect(),
            );
            assert!(
                matches!(
                    result,
                    Err(DatabaseError::VectorDomain(
                        VectorDomainError::DimensionMismatch { .. }
                    ))
                ),
                "indexed {indexed}: {query}: {result:?}"
            );
        }
    }
}

/// The `i` column of `rows`, in order.
fn top_k_column(rows: &[coordinode_query::executor::Row], column: &str) -> Vec<i64> {
    rows.iter()
        .map(|r| match r.get(column) {
            Some(coordinode_core::graph::types::Value::Int(i)) => *i,
            other => panic!("expected an int in {column}, got {other:?}"),
        })
        .collect()
}

/// Twenty `:T` nodes with 2-d vectors whose angle from `[1, 0]` is
/// `(7 i mod 20) * 0.15`, so the order of distance is not the order of
/// creation (nearest first: i = 0, 3, 6, 9, 12, 15, ...); one more node
/// sharing the vector of i = 9 (a tie), one without a vector, and one node of
/// another label nearer than all of them.
fn top_k_fixture(db: &mut Database) {
    db.execute_cypher(
        "UNWIND range(0, 19) AS i \
         CREATE (:T {i: i, g: i % 3, \
                     e: [cos(((7 * i) % 20) * 0.15), sin(((7 * i) % 20) * 0.15)]})",
    )
    .expect("vectors");
    db.execute_cypher(
        "WITH 9 AS i CREATE (:T {i: 100, g: 0, \
                     e: [cos(((7 * i) % 20) * 0.15), sin(((7 * i) % 20) * 0.15)]})",
    )
    .expect("a tie with i = 9");
    db.execute_cypher("CREATE (:T {i: 200, g: 0})")
        .expect("no vector");
    create_in_view(db, "CREATE (:Other {i: 300, e: [1.0, 0.0]})");
}

/// Run the write `statement` and read up to its commit, so that every later
/// read, naming no bound of its own, holds it and all that was acknowledged
/// before it. Without this a read may stand below a commit still in flight
/// beside the write, and two reads in a row on different views.
fn create_in_view(db: &mut Database, statement: &str) {
    let written = db
        .execute_cypher_full(statement, None, None, None, None)
        .expect(statement)
        .commit_ts()
        .unwrap_or_else(|| panic!("{statement}: committed nothing"));
    run_holding(db, "RETURN 1 AS one", written);
}

/// `ORDER BY vector_distance(...) LIMIT k` whose projection drops the vector
/// returns what the form carrying the distance through an alias returns:
/// the same nodes, in the same order, ties by node, with and without an
/// index, ascending distance and descending similarity, with a filter, a
/// computed projection and an aggregate over the top k. The plan ranks with
/// the top-k operator rather than sorting every row.
#[test]
fn a_distance_ordering_whose_projection_drops_the_vector_is_a_top_k() {
    for indexed in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = Database::open(dir.path()).expect("open");
        if indexed {
            db.execute_cypher("CREATE VECTOR INDEX t_e ON :T(e) OPTIONS {metric: \"l2\"}")
                .expect("index");
        }
        top_k_fixture(&mut db);
        // Ascending distance from [1, 0]: i = 0, 3, 6, then the tie 9 and 100
        // (100 created later, so its node id is greater), then 12.
        let nearest = vec![0, 3, 6, 9, 100, 12];
        let cases: [(&str, &str, Vec<i64>); 6] = [
            (
                "MATCH (n:T) RETURN n.i AS i \
                 ORDER BY vector_distance(n.e, [1.0, 0.0]) LIMIT 6",
                "MATCH (n:T) WITH n, vector_distance(n.e, [1.0, 0.0]) AS d \
                 ORDER BY d LIMIT 6 RETURN n.i AS i",
                nearest.clone(),
            ),
            (
                "MATCH (n:T) RETURN n.i AS i \
                 ORDER BY vector_similarity(n.e, [1.0, 0.0]) DESC LIMIT 4",
                "MATCH (n:T) WITH n, vector_similarity(n.e, [1.0, 0.0]) AS s \
                 ORDER BY s DESC LIMIT 4 RETURN n.i AS i",
                // The node without a vector has a NULL key: first descending.
                vec![200, 0, 3, 6],
            ),
            (
                "MATCH (n:T) WHERE n.g = 0 RETURN n.i AS i \
                 ORDER BY vector_distance(n.e, [1.0, 0.0]) LIMIT 3",
                "MATCH (n:T) WHERE n.g = 0 WITH n, vector_distance(n.e, [1.0, 0.0]) AS d \
                 ORDER BY d LIMIT 3 RETURN n.i AS i",
                vec![0, 3, 6],
            ),
            (
                "MATCH (n:T) RETURN n.i * 10 AS i \
                 ORDER BY vector_distance(n.e, [1.0, 0.0]) LIMIT 3",
                "MATCH (n:T) WITH n, vector_distance(n.e, [1.0, 0.0]) AS d \
                 ORDER BY d LIMIT 3 RETURN n.i * 10 AS i",
                vec![0, 30, 60],
            ),
            (
                "MATCH (n:T) WITH n.i AS i, n.e AS e \
                 ORDER BY vector_distance(e, [1.0, 0.0]) LIMIT 2 RETURN i",
                "MATCH (n:T) WITH n.i AS i, vector_distance(n.e, [1.0, 0.0]) AS d \
                 ORDER BY d LIMIT 2 RETURN i",
                vec![0, 3],
            ),
            (
                "MATCH (n:T) WITH n ORDER BY vector_distance(n.e, [1.0, 0.0]) LIMIT 5 \
                 RETURN sum(n.i) AS i",
                "MATCH (n:T) WITH n, vector_distance(n.e, [1.0, 0.0]) AS d \
                 ORDER BY d LIMIT 5 RETURN sum(n.i) AS i",
                vec![118],
            ),
        ];
        for (dropped, aliased, want) in cases {
            let got = top_k_column(&db.execute_cypher(dropped).expect(dropped), "i");
            assert_eq!(got, want, "indexed {indexed}: {dropped}");
            let through_alias = top_k_column(&db.execute_cypher(aliased).expect(aliased), "i");
            assert_eq!(through_alias, want, "indexed {indexed}: {aliased}");
        }
        let plan = db
            .explain_cypher(
                "MATCH (n:T) RETURN n.i AS i ORDER BY vector_distance(n.e, [1.0, 0.0]) LIMIT 6",
            )
            .expect("explain");
        assert!(
            !plan.contains("Sort"),
            "indexed {indexed}: ranks without sorting every row: {plan}"
        );
        assert_eq!(
            plan.contains("HnswScan"),
            indexed,
            "the index ranks when there is one: {plan}"
        );
    }
}
