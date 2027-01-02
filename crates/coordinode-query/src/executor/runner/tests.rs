use super::*;
use crate::cypher::ast::{BinaryOperator, Expr};
use crate::planner::logical::ProjectItem;
use coordinode_cypher::syntax::Value as Literal;
// Adjacency key encoders are no longer used by production code in this
// module (the typed EdgeStore wrappers own them) — only test fixtures
// that plant/inspect raw adj posting lists need them.
use coordinode_core::graph::edge::{
    encode_adj_key_forward, encode_adj_key_reverse, encode_edgeprop_key,
};
use coordinode_core::graph::node::NodeRecord;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};

mod check_wait;

/// Lower a cypher test expression into the neutral IR carried by `Filter`,
/// `NodeScan`, `Traverse`, and `IndexScan` operator fields.
fn nx(e: crate::cypher::ast::Expr) -> crate::plan::expr::Expr {
    crate::planner::lower_expr(&e).expect("lower test expression")
}

/// Create a test engine in a temp directory.
fn test_engine(dir: &std::path::Path) -> StorageEngine {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    StorageEngine::open(&config).expect("open engine")
}

/// Insert a test node into storage via the typed Layer-4
/// [`coordinode_modality::LocalNodeStore`]. Routing through
/// `NodeStore::put` instead of hand-building the key keeps the fixture
/// aligned with the engine's write path (see the encoder lockdown test).
fn insert_node(
    engine: &StorageEngine,
    shard_id: u16,
    node_id: u64,
    label: &str,
    props: &[(&str, Value)],
    interner: &mut FieldInterner,
) {
    let mut record = NodeRecord::new(bind(engine, label));
    for (name, value) in props {
        let field_id = interner.intern(name);
        record.set(field_id, value.clone());
    }
    seed_node_record(engine, shard_id, NodeId::from_raw(node_id), &record);
}

/// The identity of label `name`, bound as a statement's first use of it
/// binds it, so the records the tests seed directly are found by their
/// label's name.
fn bind(engine: &StorageEngine, name: &str) -> LabelId {
    coordinode_modality::LocalSchemaStore::new(engine)
        .bind_label(name)
        .expect("bind label")
}

/// The identity label `name` is bound to in what `engine` committed; `None`
/// when no write used it.
fn bound(engine: &StorageEngine, name: &str) -> Option<LabelId> {
    use coordinode_modality::SchemaStore as _;
    coordinode_modality::LocalSchemaStore::new(engine)
        .label_id(name)
        .expect("read label binding")
}

/// Commit a built node record in its own MVCC transaction.
fn seed_node_record(engine: &StorageEngine, shard_id: u16, node_id: NodeId, record: &NodeRecord) {
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_modality::{LocalNodeStore, NodeStore as _};
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let read_ts = oracle.next();
    let mut txn = Transaction::begin(engine, Some(&oracle), read_ts);
    LocalNodeStore
        .put(&mut txn, shard_id, node_id, record)
        .expect("put node");
    let wc = WriteConcern::majority();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    txn.commit(&ctx).expect("commit node");
}

/// An oracle-backed engine holding a `Doc.embedding` index (default `block`
/// policy) persisted as building and registered rebuilding, with no build
/// running yet.
fn building_vector_index() -> (
    tempfile::TempDir,
    Arc<coordinode_core::txn::timestamp::TimestampOracle>,
    Arc<StorageEngine>,
    crate::index::VectorIndexRegistry,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(
            &StorageConfig::with_endpoints(vec![EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            )]),
            Arc::clone(&oracle),
        )
        .expect("open engine"),
    );
    let registry = crate::index::VectorIndexRegistry::new();
    let def = doc_embedding(1, coordinode_core::graph::types::VectorMetric::Cosine);
    assert!(registry.register_for_build(def, None).is_some());
    (dir, oracle, engine, registry)
}

/// The definition of index `id` of `Doc.embedding` (default `block` policy)
/// by `metric`.
fn doc_embedding(
    id: u64,
    metric: coordinode_core::graph::types::VectorMetric,
) -> crate::index::IndexDefinition {
    crate::index::IndexDescriptor::hnsw(
        "emb",
        "Doc",
        "embedding",
        crate::index::VectorIndexConfig {
            dimensions: 3,
            metric,
            m: 16,
            ef_construction: 200,
            quantization: coordinode_vector::hnsw::QuantizationCodec::None,
            offload_vectors: false,
            ef_search: None,
            rerank_candidates: None,
        },
    )
    .bind(
        crate::index::IndexId::from_raw(id),
        crate::index::GenerationId::from_raw(id),
    )
}

fn vector_indexes<'a>(
    engine: &'a Arc<StorageEngine>,
    registry: &'a crate::index::VectorIndexRegistry,
    build_wait: std::time::Duration,
) -> VectorIndexes<'a> {
    VectorIndexes {
        registry,
        engine,
        build_wait,
    }
}

/// One read of `Doc.embedding` waiting for it to be ready for `reader`, in a
/// statement of `budget`.
fn gate(
    indexes: VectorIndexes<'_>,
    reader: crate::index::vector_registry::Reader<'_>,
    budget: &coordinode_core::budget::QueryBudget,
) -> Result<(), ExecutionError> {
    let index = ("Doc", "embedding");
    let mut judged = indexes.registry.serving(index.0, index.1);
    let mut wait = IndexReadWait::new(indexes.build_wait);
    gate_vector_index_read(indexes, index, reader, &mut judged, budget, &mut wait).map(|gate| {
        assert!(matches!(gate, IndexGate::Open), "nothing replaced it");
    })
}

/// The budget of a statement nobody stops.
fn unstopped() -> coordinode_core::budget::QueryBudget {
    coordinode_core::budget::QueryBudget::new(coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT)
}

/// A built `Doc.embedding` index (`block` policy) following a change of what
/// a type implies, as far as having begun it.
struct Following {
    _dir: tempfile::TempDir,
    engine: Arc<StorageEngine>,
    registry: crate::index::VectorIndexRegistry,
    /// The carriers the index holds, and those it is being prepared for.
    base: Option<crate::index::membership::LabelCarriers>,
    candidate: Option<crate::index::membership::LabelCarriers>,
    /// What finishes the preparation.
    guard: u64,
}

impl Following {
    fn new() -> Self {
        use coordinode_core::schema::label_id::LabelId;
        let (dir, _oracle, engine, building) = building_vector_index();
        let def = building
            .get_definition("Doc", "embedding")
            .expect("definition");
        let registry = crate::index::VectorIndexRegistry::new();
        registry.register(def);
        let id = |raw| LabelId::new(raw).expect("label id");
        let base = Some(crate::index::membership::LabelCarriers::stored_only(id(1)));
        let candidate = Some(crate::index::membership::LabelCarriers {
            label: id(1),
            implying: vec![id(2)],
        });
        registry.record_built("Doc", "embedding", base.clone());
        let (_, revision) = registry.held_at("Doc", "embedding").expect("recorded");
        let guard = registry
            .begin_change(
                ("Doc", "embedding"),
                revision,
                (base.clone(), candidate.clone()),
                None,
            )
            .expect("begun");
        Self {
            _dir: dir,
            engine,
            registry,
            base,
            candidate,
            guard,
        }
    }

    fn finish(&self) -> bool {
        self.registry
            .finish_change(("Doc", "embedding"), self.guard, None)
    }
}

/// A reader under the `Block` policy is served as soon as the build hands the
/// index over. The build then keeps its tap open until every transaction
/// opened before the handover has ended, the reader's own among them, so a
/// reader waiting for the persisted `Ready` would wait for itself.
#[test]
fn a_blocked_reader_is_served_once_the_build_hands_over() {
    let (_dir, oracle, engine, registry) = building_vector_index();
    let hnsw = registry.get("Doc", "embedding").expect("hnsw");
    let health = registry.health_handle("Doc", "embedding").expect("health");
    let field = FieldInterner::new().intern("embedding");
    let token = registry.new_build_token();

    // The reader's statement is running, its transaction open.
    let reader = coordinode_storage::engine::transaction::Transaction::begin(
        &engine,
        Some(&oracle),
        oracle.next(),
    );
    std::thread::scope(|scope| {
        let build = scope.spawn(|| {
            crate::index::VectorBuild {
                engine: &engine,
                token: &token,
                shard_id: 0,
                targets: &[crate::index::BuildTarget {
                    hnsw: hnsw.as_ref(),
                    health: health.as_ref(),
                    label: "Doc",
                    carriers: Some(&crate::index::membership::LabelCarriers::stored_only(bind(
                        &engine, "Doc",
                    ))),
                    field_id: field,
                    tier: None,
                }],
            }
            .run()
        });
        let started = std::time::Instant::now();
        gate(
            vector_indexes(&engine, &registry, std::time::Duration::from_secs(30)),
            crate::index::vector_registry::Reader::Any,
            &unstopped(),
        )
        .expect("the reader is served once the index is handed over");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "served at the handover, not after a timeout"
        );
        drop(reader);
        build.join().expect("build thread").expect("build");
    });
}

/// A built index still being prepared for a reader's interpretation of its
/// label (a member that put a change of what a type implies in force before
/// its worker followed it) is not ready for that reader: under the `Block`
/// policy the read waits its bound and is refused, naming the wait, while a
/// reader of the facts the index holds is served at once; once prepared, the
/// first reader is served too.
#[test]
fn a_blocked_reader_waits_for_an_index_following_its_interpretation() {
    use crate::index::vector_registry::Reader;
    let index = Following::new();
    let bound = std::time::Duration::from_millis(50);
    let indexes = vector_indexes(&index.engine, &index.registry, bound);
    let after = Reader::Of(index.candidate.as_ref());

    let refused =
        gate(indexes, after, &unstopped()).expect_err("not ready for the candidate's reader");
    assert!(
        refused.to_string().contains("vector_build_wait"),
        "{refused}"
    );
    gate(indexes, Reader::Of(index.base.as_ref()), &unstopped())
        .expect("the facts the index holds are served");
    assert!(index.finish());
    gate(indexes, after, &unstopped()).expect("served once prepared");
}

/// A read waiting for an index to follow a change ends with its statement,
/// long before the bound on that wait, with nothing announced meanwhile: at
/// the statement's own end, and as it is cancelled. The preparation is not
/// the reader's to stop, and serves the next one. Before, both waited for the
/// whole bound.
#[test]
fn a_blocked_reader_ends_with_its_statement() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    fn nanos() -> u64 {
        static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let epoch = *EPOCH.get_or_init(std::time::Instant::now);
        u64::try_from(epoch.elapsed().as_nanos()).expect("fits")
    }
    let index = Following::new();
    let bound = std::time::Duration::from_secs(60);
    let at_once = std::time::Duration::from_secs(20);
    let indexes = vector_indexes(&index.engine, &index.registry, bound);
    let reader = crate::index::vector_registry::Reader::Of(index.candidate.as_ref());

    let began = std::time::Instant::now();
    let short = unstopped().with_deadline(nanos() + 100_000_000, nanos);
    let ended = gate(indexes, reader, &short);
    assert!(
        matches!(ended, Err(ExecutionError::Budget(BudgetStop::Deadline))),
        "{ended:?}"
    );
    assert!(began.elapsed() < at_once, "late by {:?}", began.elapsed());

    let (parked, waits) = std::sync::mpsc::channel();
    *crate::index::selection::ON_HELD_WAIT.lock() =
        Some(Box::new(move || parked.send(()).unwrap_or_default()));
    let cancel = CancelFlag::new();
    let budget = unstopped().with_cancel(cancel.clone());
    let began = std::time::Instant::now();
    let ended = std::thread::scope(|scope| {
        let reading = scope.spawn(|| gate(indexes, reader, &budget));
        waits.recv_timeout(at_once).expect("the read waits");
        cancel.cancel();
        reading.join().expect("the read ends")
    });
    assert!(
        matches!(ended, Err(ExecutionError::Budget(BudgetStop::Cancelled))),
        "{ended:?}"
    );
    assert!(began.elapsed() < at_once, "deaf for {:?}", began.elapsed());

    assert!(index.finish(), "the preparation goes on");
    gate(indexes, reader, &unstopped()).expect("served once prepared");
}

/// A read that has to judge its index again, replaced under it, waits on what
/// is left of its bound: with none left it is refused without waiting.
#[test]
fn a_read_judging_its_index_again_keeps_its_bound() {
    let index = Following::new();
    let bound = std::time::Duration::from_millis(50);
    let indexes = vector_indexes(&index.engine, &index.registry, bound);
    let reader = crate::index::vector_registry::Reader::Of(index.candidate.as_ref());
    let budget = unstopped();
    let mut wait = IndexReadWait::new(bound);
    let mut judge = || {
        judge_index(
            indexes,
            ("Doc", "embedding"),
            reader,
            "vector_similarity",
            &budget,
            &mut wait,
        )
        .map(drop)
    };
    judge().expect_err("the bound runs out");

    let (parked, waits) = std::sync::mpsc::channel();
    *crate::index::selection::ON_HELD_WAIT.lock() =
        Some(Box::new(move || parked.send(()).unwrap_or_default()));
    judge().expect_err("nothing is left of the bound");
    assert!(waits.try_recv().is_err(), "the read waited afresh");
}

/// A read parked on an index being built goes by what takes that index's
/// place: an index already built answers it, one of another metric leaves it
/// to the nodes, and so does none at all. Nobody finishes the build it waited
/// for, whose signal it went on reading until the whole bound had passed.
#[test]
fn a_blocked_reader_judges_what_replaced_the_index_it_waits_for() {
    use coordinode_core::graph::types::VectorMetric;
    type Replace = fn(&crate::index::VectorIndexRegistry);
    // What the read is to search: the index in place, and whether it is
    // ready; `None` when that one does not rank by the read's function.
    let cases: [(&str, Replace, Option<Option<bool>>); 3] = [
        (
            "built",
            |registry| registry.register(doc_embedding(2, VectorMetric::Cosine)),
            Some(Some(true)),
        ),
        (
            "another metric",
            |registry| registry.register(doc_embedding(2, VectorMetric::L2)),
            None,
        ),
        (
            "dropped",
            |registry| registry.unregister("Doc", "embedding"),
            Some(None),
        ),
    ];
    for (case, replace, expected) in cases {
        let (_dir, _oracle, engine, registry) = building_vector_index();
        let bound = std::time::Duration::from_secs(5);
        let indexes = vector_indexes(&engine, &registry, bound);
        let (parked, waits) = std::sync::mpsc::channel();
        *crate::index::selection::ON_HELD_WAIT.lock() =
            Some(Box::new(move || parked.send(()).unwrap_or_default()));

        let judged = std::thread::scope(|scope| {
            let reading = scope.spawn(|| {
                judge_index(
                    indexes,
                    ("Doc", "embedding"),
                    crate::index::vector_registry::Reader::Any,
                    "vector_similarity",
                    &unstopped(),
                    &mut IndexReadWait::new(bound),
                )
            });
            waits.recv_timeout(bound).expect("the read waits");
            replace(&registry);
            reading.join().expect("the read ends")
        })
        .unwrap_or_else(|e| panic!("{case}: waited for the index before: {e}"));

        let ready = judged.map(|index| index.health().map(|state| state.is_ready()));
        assert_eq!(ready, expected, "{case}");
    }
}

/// The state of an index being built and the policy of a ready one that took
/// its place since are not put together into a refusal: neither index is a
/// reason for one, the first lets its readers wait and the second needs no
/// waiting for.
#[test]
fn a_read_is_not_refused_by_the_policy_of_another_index() {
    use coordinode_core::graph::types::VectorMetric;
    let (_dir, _oracle, engine, registry) = building_vector_index();
    let bound = std::time::Duration::from_secs(5);
    let indexes = vector_indexes(&engine, &registry, bound);
    let index = ("Doc", "embedding");
    let mut judged = registry.serving(index.0, index.1);

    let mut ready = doc_embedding(2, VectorMetric::Cosine);
    ready.online_during_build = OnlineDuringBuild::Offline;
    registry.register(ready);

    let gate = gate_vector_index_read(
        indexes,
        index,
        crate::index::vector_registry::Reader::Any,
        &mut judged,
        &unstopped(),
        &mut IndexReadWait::new(bound),
    )
    .expect("no index in place refuses the read");
    assert!(matches!(gate, IndexGate::Replaced), "judged again");
}

/// A blocked reader waits as long as its caller allows and no longer: with no
/// build to finish the index, a 50 ms bound fails the read in about 50 ms,
/// and the error says how to wait longer.
#[test]
fn a_blocked_reader_waits_no_longer_than_its_bound() {
    let (_dir, _oracle, engine, registry) = building_vector_index();
    let bound = std::time::Duration::from_millis(50);

    let started = std::time::Instant::now();
    let err = gate(
        vector_indexes(&engine, &registry, bound),
        crate::index::vector_registry::Reader::Any,
        &unstopped(),
    )
    .expect_err("the index never finishes, so the bound runs out");
    let waited = started.elapsed();

    assert!(
        waited >= bound,
        "gave up after {waited:?}, before its bound"
    );
    assert!(
        waited < std::time::Duration::from_secs(5),
        "waited {waited:?}, far past its 50 ms bound"
    );
    let message = err.to_string();
    assert!(
        message.contains("vector_build_wait"),
        "the error names the setting that bounds the wait: {message}"
    );
}

/// A zero bound refuses a building index at once instead of polling.
#[test]
fn a_zero_bound_refuses_a_building_index_at_once() {
    let (_dir, _oracle, engine, registry) = building_vector_index();

    let result = gate(
        vector_indexes(&engine, &registry, std::time::Duration::ZERO),
        crate::index::vector_registry::Reader::Any,
        &unstopped(),
    );
    assert!(result.is_err(), "a building index with no wait is refused");

    // Whether a step is slept is decided apart from the clock it would run
    // on, so a loaded host cannot make the answer look slept.
    let now = std::time::Instant::now();
    let step = std::time::Duration::from_millis(25);
    assert_eq!(
        build_poll_step(Some(now), now, step),
        None,
        "a zero bound sleeps no poll step"
    );
    assert_eq!(
        build_poll_step(
            now.checked_add(std::time::Duration::from_millis(10)),
            now,
            step
        ),
        Some(std::time::Duration::from_millis(10)),
        "never past the bound"
    );
    assert_eq!(
        build_poll_step(
            now.checked_add(std::time::Duration::from_secs(1)),
            now,
            step
        ),
        Some(step)
    );
    assert_eq!(build_poll_step(None, now, step), Some(step), "no bound");
}

/// Commit a temporal node version in its own MVCC transaction.
fn seed_node_temporal(
    engine: &StorageEngine,
    shard_id: u16,
    node_id: NodeId,
    valid_from_ms: i64,
    record: &NodeRecord,
) {
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_modality::{LocalNodeStore, NodeStore as _};
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let read_ts = oracle.next();
    let mut txn = Transaction::begin(engine, Some(&oracle), read_ts);
    // The seeded versions carry no valid end or deletion mark: open ended.
    LocalNodeStore
        .put_temporal(
            &mut txn,
            shard_id,
            node_id,
            valid_from_ms,
            coordinode_modality::VersionState::new(record, Default::default()),
            coordinode_core::graph::node_history::HistoryLayout::Entity,
        )
        .expect("put temporal node");
    let wc = WriteConcern::majority();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    txn.commit(&ctx).expect("commit node");
}

/// Read a node at the latest committed snapshot via an MVCC transaction.
fn read_node(engine: &StorageEngine, shard_id: u16, node_id: NodeId) -> Option<NodeRecord> {
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_modality::{LocalNodeStore, NodeStore as _};
    use coordinode_storage::engine::transaction::Transaction;
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let read_ts = oracle.next();
    let txn = Transaction::begin(engine, Some(&oracle), read_ts);
    LocalNodeStore
        .get(&txn, shard_id, node_id)
        .expect("get node")
}

/// Insert an edge via merge operator (both forward and reverse posting list).
/// Also registers the edge type in Schema so DETACH DELETE can use targeted lookup.
fn insert_edge(engine: &StorageEngine, edge_type: &str, source_id: u64, target_id: u64) {
    use coordinode_storage::engine::merge::encode_add;

    // Register edge type in schema (required for targeted DETACH DELETE lookup).
    coordinode_modality::LocalSchemaStore::new(engine)
        .register_edge_type(edge_type)
        .expect("register edge type in schema");

    // Forward posting list: merge add (no read needed)
    let fwd_key = encode_adj_key_forward(edge_type, NodeId::from_raw(source_id));
    engine
        .merge(Partition::Adj, &fwd_key, &encode_add(target_id))
        .expect("merge fwd");

    // Reverse posting list: merge add (no read needed)
    let rev_key = encode_adj_key_reverse(edge_type, NodeId::from_raw(target_id));
    engine
        .merge(Partition::Adj, &rev_key, &encode_add(source_id))
        .expect("merge rev");
}

fn setup_test_graph() -> (tempfile::TempDir, StorageEngine, FieldInterner) {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();

    // Create test nodes
    insert_node(
        &engine,
        1,
        1,
        "User",
        &[
            ("name", Value::String("Alice".into())),
            ("age", Value::Int(30)),
        ],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        2,
        "User",
        &[
            ("name", Value::String("Bob".into())),
            ("age", Value::Int(25)),
        ],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        3,
        "User",
        &[
            ("name", Value::String("Charlie".into())),
            ("age", Value::Int(35)),
        ],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        4,
        "Movie",
        &[("title", Value::String("Matrix".into()))],
        &mut interner,
    );

    // Create edges: Alice->Bob, Alice->Charlie, Bob->Charlie
    insert_edge(&engine, "KNOWS", 1, 2);
    insert_edge(&engine, "KNOWS", 1, 3);
    insert_edge(&engine, "KNOWS", 2, 3);

    // Alice likes Matrix
    insert_edge(&engine, "LIKES", 1, 4);

    (dir, engine, interner)
}

impl ExecutionContext<'_> {
    /// Move the context's snapshot to the present, as a statement of its own
    /// starts with one.
    fn refresh_read_snapshot(&mut self) {
        let Some(oracle) = self.mvcc_oracle else {
            return;
        };
        // Allocated and pinned in one step: pinned later, the watermark can
        // have passed it by the first read.
        let (now, pin) = self.engine.pin_new_snapshot(|| oracle.next().as_raw());
        self.mvcc_read_ts = Timestamp::from_raw(now);
        self.mvcc_snapshot = Some(now);
        self.txn.adopt_snapshot(now, pin);
        self.sync_txn_state();
    }
}

fn make_ctx<'a>(
    engine: &'a StorageEngine,
    interner: &'a mut FieldInterner,
    allocator: &'a NodeIdAllocator,
) -> ExecutionContext<'a> {
    ExecutionContext {
        engine,
        interner,
        field_registrar: None,
        name_registrar: None,
        id_allocator: allocator,
        shard_id: 1,
        scan_paging: None,
        scan_row_cap: None,
        bound_scans: Vec::new(),
        operations: None,
        transactions: None,
        adaptive: AdaptiveConfig::default(),
        dedup_varlen_targets: None,
        snapshot_ts: None,
        valid_now: super::wall_clock_us(),
        temporal_instants: Vec::new(),
        snapshot_pin: None,
        history_at: None,
        warnings: Vec::new(),
        write_stats: WriteStats::default(),
        key_claims: Default::default(),
        text_index: None,
        text_index_registry: None,
        vector_indexes: None,
        btree_index_registry: None,
        index_builds: None,
        namespace_catalog: None,
        extensions: None,
        vector_loader: None,
        mvcc_oracle: None,
        mvcc_read_ts: coordinode_core::txn::timestamp::Timestamp::ZERO,
        procedures: None,
        advisor: None,
        budget: std::sync::Arc::new(coordinode_core::budget::QueryBudget::new(
            coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT,
        )),
        unaccounted_operator: None,
        step: StatementStep::Whole,
        txn: Transaction::new(
            engine,
            None,
            coordinode_core::txn::timestamp::Timestamp::ZERO,
            None,
        ),
        vector_consistency: VectorConsistencyMode::default(),
        vector_overfetch_factor: 1.2,
        vector_mvcc_stats: None,
        vector_index_health: None,
        proposal_pipeline: None,
        actor: None,
        proposal_id_gen: None,
        read_concern: coordinode_core::txn::read_concern::ReadConcernLevel::Local,
        write_concern: coordinode_core::txn::write_concern::WriteConcern::majority(),
        mvcc_snapshot: None,
        // L1/L2 cascade tracking — counters start at zero per originating
        // user mutation; limits match the cluster setting defaults.
        cascade_depth: 0,
        cascade_depth_limit: 10,
        cascade_fire_counts: std::collections::HashMap::new(),
        cascade_fanout_limit: 100,
        cascade_chain: Vec::new(),
        after_commit_generation: 0,
        correlated_row: None,
        foreach_scope: None,
        feedback_cache: None,
        schema_label_cache: std::collections::HashMap::new(),
        label_schema_cache: std::collections::HashMap::new(),
        member_cache: Default::default(),
        text_searches: Default::default(),
        asked_revisions: None,
        final_projection: 0,
        index_scopes: Default::default(),
        labels: Default::default(),
        index_deferred: Default::default(),
        node_columns: None,
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        read_timeout: std::time::Duration::from_millis(2000),
        params: std::collections::HashMap::new(),
    }
}

#[test]
fn extension_op_dispatches_to_registered_handler() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct RecordingHandler {
        called: Arc<AtomicBool>,
    }
    impl ExtensionHandler for RecordingHandler {
        fn execute(
            &self,
            _ctx: &mut ExecutionContext<'_>,
            payload: &[u8],
        ) -> Result<Vec<Row>, ExecutionError> {
            self.called.store(true, Ordering::SeqCst);
            // One row per payload byte: proves the opaque payload reaches
            // the handler intact through the dispatch arm.
            Ok((0..payload.len()).map(|_| Row::new()).collect())
        }
    }

    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));

    let called = Arc::new(AtomicBool::new(false));
    let mut registry = ExtensionRegistry::new();
    registry.register(
        "ee.create_index.sharded",
        Arc::new(RecordingHandler {
            called: Arc::clone(&called),
        }),
    );

    let mut ctx = ExecutionContext {
        extensions: Some(&registry),
        ..make_ctx(&engine, &mut interner, &allocator)
    };

    // A registered handler runs and receives the opaque payload.
    let op = LogicalOp::Extension {
        name: "ee.create_index.sharded".to_string(),
        payload: vec![7, 8, 9],
    };
    let rows = execute_op(&op, &mut ctx).expect("registered extension handler runs");
    assert!(called.load(Ordering::SeqCst), "handler was invoked");
    assert_eq!(
        rows.len(),
        3,
        "payload (3 bytes) reached the handler intact"
    );

    // An unknown op errors clearly — the CE default registers no handlers,
    // so this is the state of a pure-CE engine seeing an extension op.
    let unknown = LogicalOp::Extension {
        name: "ee.nonexistent".to_string(),
        payload: vec![],
    };
    assert!(matches!(
        execute_op(&unknown, &mut ctx).unwrap_err(),
        ExecutionError::Unsupported(_)
    ));
}

// -- NodeScan --

#[test]
fn node_scan_all() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec![],
                property_filters: vec![],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Star),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 4); // Alice, Bob, Charlie, Matrix
}

#[test]
fn node_scan_by_label() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Star),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 3); // Alice, Bob, Charlie
}

#[test]
fn node_scan_with_property_filter() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Star),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    assert_eq!(
        result[0].get("n.name"),
        Some(&Value::String("Alice".into()))
    );
}

// -- Traverse --

#[test]
fn traverse_outgoing() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // MATCH (a:User {name: 'Alice'})-[:KNOWS]->(b) RETURN b.name
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::Traverse {
                input: Box::new(LogicalOp::NodeScan {
                    variable: "a".into(),
                    labels: vec!["User".into()],
                    property_filters: vec![(
                        "name".into(),
                        nx(Expr::Literal(Literal::String("Alice".into()))),
                    )],
                }),
                source: "a".into(),
                edge_types: vec!["KNOWS".into()],
                direction: Direction::Outgoing,
                target_variable: "b".into(),
                target_labels: vec![],
                length: None,
                edge_variable: None,
                target_filters: vec![],
                edge_filters: vec![],
                temporal_filter: None,
                path_variable: None,
                repeat_guard: Default::default(),
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("b".into())),
                    property: "name".into(),
                }),
                alias: Some("name".into()),
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 2); // Alice knows Bob and Charlie

    let names: Vec<&Value> = result.iter().filter_map(|r| r.get("name")).collect();
    assert!(names.contains(&&Value::String("Bob".into())));
    assert!(names.contains(&&Value::String("Charlie".into())));
}

// -- Filter --

#[test]
fn filter_by_age() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // MATCH (n:User) WHERE n.age > 28 RETURN n.name
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::Filter {
                input: Box::new(LogicalOp::NodeScan {
                    variable: "n".into(),
                    labels: vec!["User".into()],
                    property_filters: vec![],
                }),
                predicate: nx(Expr::BinaryOp {
                    left: Box::new(Expr::PropertyAccess {
                        expr: Box::new(Expr::Variable("n".into())),
                        property: "age".into(),
                    }),
                    op: BinaryOperator::Gt,
                    right: Box::new(Expr::Literal(Literal::Int(28))),
                }),
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "name".into(),
                }),
                alias: Some("name".into()),
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 2); // Alice (30) and Charlie (35)
}

// -- Aggregate --

#[test]
fn aggregate_count() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::Aggregate {
                input: Box::new(LogicalOp::NodeScan {
                    variable: "n".into(),
                    labels: vec!["User".into()],
                    property_filters: vec![],
                }),
                group_by: vec![],
                aggregates: vec![AggregateItem {
                    function: "count".into(),
                    arg: nx(Expr::Star),
                    distinct: false,
                    alias: Some("cnt".into()),
                    percentile_expr: None,
                }],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Variable("cnt".into())),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].get("cnt"), Some(&Value::Int(3)));
}

#[test]
fn aggregate_sum_avg() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // sum(n.age) and avg(n.age) for User nodes (ages: 30, 25, 35)
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::Aggregate {
                input: Box::new(LogicalOp::NodeScan {
                    variable: "n".into(),
                    labels: vec!["User".into()],
                    property_filters: vec![],
                }),
                group_by: vec![],
                aggregates: vec![
                    AggregateItem {
                        function: "sum".into(),
                        arg: nx(Expr::PropertyAccess {
                            expr: Box::new(Expr::Variable("n".into())),
                            property: "age".into(),
                        }),
                        distinct: false,
                        alias: Some("total".into()),
                        percentile_expr: None,
                    },
                    AggregateItem {
                        function: "avg".into(),
                        arg: nx(Expr::PropertyAccess {
                            expr: Box::new(Expr::Variable("n".into())),
                            property: "age".into(),
                        }),
                        distinct: false,
                        alias: Some("average".into()),
                        percentile_expr: None,
                    },
                ],
            }),
            items: vec![
                crate::planner::logical::ProjectItem {
                    expr: nx(Expr::Variable("total".into())),
                    alias: None,
                    group_key: None,
                },
                crate::planner::logical::ProjectItem {
                    expr: nx(Expr::Variable("average".into())),
                    alias: None,
                    group_key: None,
                },
            ],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].get("total"), Some(&Value::Int(90))); // 30+25+35 (all Int)
    assert_eq!(result[0].get("average"), Some(&Value::Float(30.0))); // 90/3
}

#[test]
fn aggregate_min_max() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![
                AggregateItem {
                    function: "min".into(),
                    arg: nx(Expr::PropertyAccess {
                        expr: Box::new(Expr::Variable("n".into())),
                        property: "age".into(),
                    }),
                    distinct: false,
                    alias: Some("youngest".into()),
                    percentile_expr: None,
                },
                AggregateItem {
                    function: "max".into(),
                    arg: nx(Expr::PropertyAccess {
                        expr: Box::new(Expr::Variable("n".into())),
                        property: "age".into(),
                    }),
                    distinct: false,
                    alias: Some("oldest".into()),
                    percentile_expr: None,
                },
            ],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].get("youngest"), Some(&Value::Int(25)));
    assert_eq!(result[0].get("oldest"), Some(&Value::Int(35)));
}

#[test]
fn aggregate_collect() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![AggregateItem {
                function: "collect".into(),
                arg: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "name".into(),
                }),
                distinct: false,
                alias: Some("names".into()),
                percentile_expr: None,
            }],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    if let Some(Value::Array(names)) = result[0].get("names") {
        assert_eq!(names.len(), 3);
        // Names should include Alice, Bob, Charlie (order may vary)
        let name_strings: Vec<&str> = names.iter().filter_map(|v| v.as_str()).collect();
        assert!(name_strings.contains(&"Alice"));
        assert!(name_strings.contains(&"Bob"));
        assert!(name_strings.contains(&"Charlie"));
    } else {
        panic!("expected Array for collect()");
    }
}

#[test]
fn aggregate_percentile_cont() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // percentileCont(n.age, 0.5) — median of [25, 30, 35] = 30.0
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![AggregateItem {
                function: "percentileCont".into(),
                arg: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "age".into(),
                }),
                distinct: false,
                alias: Some("median".into()),
                percentile_expr: None,
            }],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    // Median of [25, 30, 35] = 30.0
    assert_eq!(result[0].get("median"), Some(&Value::Float(30.0)));
}

#[test]
fn aggregate_percentile_cont_non_median() {
    // Regression test: verifies that the percentile argument is actually used,
    // not silently replaced with 0.5 (median). Ages: [25, 30, 35].
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // percentileCont(n.age, 1.0) — 100th percentile of [25, 30, 35] = 35.0
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![AggregateItem {
                function: "percentileCont".into(),
                arg: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "age".into(),
                }),
                distinct: false,
                alias: Some("p100".into()),
                percentile_expr: Some(nx(Expr::Literal(Literal::Float(1.0)))),
            }],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    // 100th percentile of [25, 30, 35] = 35.0 (not 30.0 = median)
    assert_eq!(result[0].get("p100"), Some(&Value::Float(35.0)));

    // Also verify percentileDisc(n.age, 0.0) = 25.0
    let plan2 = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![AggregateItem {
                function: "percentileDisc".into(),
                arg: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "age".into(),
                }),
                distinct: false,
                alias: Some("p0".into()),
                percentile_expr: Some(nx(Expr::Literal(Literal::Float(0.0)))),
            }],
        },
    };

    let result2 = execute(&plan2, &mut ctx).expect("execute");
    assert_eq!(result2.len(), 1);
    // 0th percentile of [25, 30, 35] = 25.0 (not 30.0 = median)
    assert_eq!(result2[0].get("p0"), Some(&Value::Float(25.0)));
}

#[test]
fn aggregate_stdev() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![AggregateItem {
                function: "stDev".into(),
                arg: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "age".into(),
                }),
                distinct: false,
                alias: Some("sd".into()),
                percentile_expr: None,
            }],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    // stDev of [25, 30, 35] = 5.0 (sample)
    if let Some(Value::Float(sd)) = result[0].get("sd") {
        assert!((sd - 5.0).abs() < 0.01, "expected ~5.0, got {sd}");
    } else {
        panic!("expected Float for stDev");
    }
}

#[test]
fn aggregate_empty_returns_null() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // sum/avg on empty set
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["NonExistent".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![
                AggregateItem {
                    function: "sum".into(),
                    arg: nx(Expr::PropertyAccess {
                        expr: Box::new(Expr::Variable("n".into())),
                        property: "age".into(),
                    }),
                    distinct: false,
                    alias: Some("total".into()),
                    percentile_expr: None,
                },
                AggregateItem {
                    function: "count".into(),
                    arg: nx(Expr::Star),
                    distinct: false,
                    alias: Some("cnt".into()),
                    percentile_expr: None,
                },
            ],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    // count(*) on empty set = 0
    assert_eq!(result[0].get("cnt"), Some(&Value::Int(0)));
    // sum on empty set = null
    assert_eq!(result[0].get("total"), Some(&Value::Null));
}

// -- Sort + Limit --

#[test]
fn sort_and_limit() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Limit {
            input: Box::new(LogicalOp::Sort {
                input: Box::new(LogicalOp::Project {
                    input: Box::new(LogicalOp::NodeScan {
                        variable: "n".into(),
                        labels: vec!["User".into()],
                        property_filters: vec![],
                    }),
                    items: vec![
                        crate::planner::logical::ProjectItem {
                            expr: nx(Expr::PropertyAccess {
                                expr: Box::new(Expr::Variable("n".into())),
                                property: "name".into(),
                            }),
                            alias: Some("name".into()),
                            group_key: None,
                        },
                        crate::planner::logical::ProjectItem {
                            expr: nx(Expr::PropertyAccess {
                                expr: Box::new(Expr::Variable("n".into())),
                                property: "age".into(),
                            }),
                            alias: Some("age".into()),
                            group_key: None,
                        },
                    ],
                    distinct: false,
                    asked_revisions: None,
                }),
                items: vec![crate::plan::SortItem {
                    expr: nx(Expr::Variable("age".into())),
                    ascending: false,
                }],
            }),
            count: crate::plan::expr::Expr::Literal(Value::Int(2)),
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 2);
    // Sorted by age DESC: Charlie (35), Alice (30)
    assert_eq!(
        result[0].get("name"),
        Some(&Value::String("Charlie".into()))
    );
    assert_eq!(result[1].get("name"), Some(&Value::String("Alice".into())));
}

// -- Empty result --

#[test]
fn empty_scan() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["NonExistent".into()],
                property_filters: vec![],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Star),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert!(result.is_empty());
}

// ====== Write operations ======

#[test]
fn create_node_writes_to_storage() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::CreateNode {
            input: None,
            variable: Some("n".into()),
            labels: vec!["User".into()],
            properties: vec![
                (
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                ),
                ("age".into(), nx(Expr::Literal(Literal::Int(30)))),
            ],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    assert!(result[0].contains_key("n")); // Should have node ID

    // Verify node was written to storage
    let node_id = result[0]
        .get("n")
        .and_then(|v| v.as_int())
        .expect("node id");
    let record = read_node(&engine, 1, NodeId::from_raw(node_id as u64)).expect("node exists");
    assert_eq!(record.primary_label(), bound(&engine, "User"));
    assert!(
        record.primary_label().is_some(),
        "the write bound the label"
    );
}

#[test]
fn create_and_return() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::CreateNode {
                input: None,
                variable: Some("n".into()),
                labels: vec!["User".into()],
                properties: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Bob".into()))),
                )],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "name".into(),
                }),
                alias: Some("name".into()),
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].get("name"), Some(&Value::String("Bob".into())));
}

#[test]
fn set_property_updates_storage() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // MATCH (n:User {name: 'Alice'}) SET n.name = 'Alicia'
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Update {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            items: vec![crate::plan::SetItem::Property {
                variable: "n".into(),
                property: "name".into(),
                expr: nx(Expr::Literal(Literal::String("Alicia".into()))),
            }],
            violation_mode: crate::plan::ViolationMode::Fail,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);

    // Verify the update persisted in storage
    let node_id = result[0].get("n").and_then(|v| v.as_int()).expect("id");
    let record = read_node(&engine, 1, NodeId::from_raw(node_id as u64)).expect("exists");
    let name_id = interner.lookup("name").expect("field id");
    assert_eq!(record.get(name_id), Some(&Value::String("Alicia".into())));
}

/// The rows of the node named Alice.
fn alice(ctx: &mut ExecutionContext<'_>) -> Vec<Row> {
    let rows = execute_node_scan(
        "n",
        &["User".to_string()],
        &[(
            "name".to_string(),
            nx(Expr::Literal(Literal::String("Alice".into()))),
        )],
        ctx,
    )
    .expect("scan");
    assert_eq!(rows.len(), 1);
    rows
}

/// SET `property` of Alice to `value` in a statement of its own, committed.
fn set_alice(engine: &StorageEngine, interner: &mut FieldInterner, property: &str, value: Value) {
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(engine, interner, &allocator);
    let rows = alice(&mut ctx);
    let items = vec![crate::plan::SetItem::Property {
        variable: "n".into(),
        property: property.into(),
        expr: crate::plan::Expr::Literal(value),
    }];
    execute_update(&rows, &items, &crate::plan::ViolationMode::Fail, &mut ctx).expect("set");
    ctx.mvcc_flush().expect("commit");
}

/// Give Alice a property large enough that a change of another one is
/// written as a delta.
fn make_alice_large(engine: &StorageEngine, interner: &mut FieldInterner) {
    set_alice(engine, interner, "bio", Value::String("x".repeat(4096)));
}

/// `SET n.p = v` on a top-level property of a large record stages a property
/// delta, not the whole record: a 20-byte heartbeat on a node that carries a
/// large property must not rewrite that property on every update. Several
/// items on one node stay deltas (a second item must not fold the first back
/// into a whole write), every value keeps its type, and the stored record
/// after the commit holds the new values next to the untouched ones.
#[test]
fn set_of_top_level_properties_stages_deltas_not_the_record() {
    let (_dir, engine, mut interner) = setup_test_graph();
    make_alice_large(&engine, &mut interner);
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let rows = alice(&mut ctx);
    let items = vec![
        crate::plan::SetItem::Property {
            variable: "n".into(),
            property: "seen".into(),
            expr: crate::plan::Expr::Literal(Value::Timestamp(1_700_000_000_000_000)),
        },
        crate::plan::SetItem::Property {
            variable: "n".into(),
            property: "visits".into(),
            expr: nx(Expr::Literal(Literal::Int(7))),
        },
    ];
    execute_update(&rows, &items, &crate::plan::ViolationMode::Fail, &mut ctx).expect("set");

    let node_id = rows[0].get("n").and_then(|v| v.as_int()).expect("id") as u64;
    let key =
        coordinode_core::graph::node::encode_node_key(ctx.shard_id, NodeId::from_raw(node_id));
    // This engine has no clock, so a whole write would already be in the
    // store; the deltas reach it only at the commit.
    let before = read_node(&engine, 1, NodeId::from_raw(node_id)).expect("exists");
    for name in ["seen", "visits"] {
        let field = ctx.interner.lookup(name).expect("registered by the set");
        assert_eq!(
            before.get(field),
            None,
            "the record itself is not rewritten: {before:?}"
        );
    }
    assert_eq!(
        ctx.txn
            .node_deltas()
            .iter()
            .filter(|(k, _)| *k == key)
            .count(),
        2,
        "one delta per property set"
    );

    ctx.mvcc_flush().expect("commit");
    drop(ctx);
    let record = read_node(&engine, 1, NodeId::from_raw(node_id)).expect("exists");
    let field = |name: &str| interner.lookup(name).expect("field id");
    assert_eq!(
        record.get(field("seen")),
        Some(&Value::Timestamp(1_700_000_000_000_000))
    );
    assert_eq!(record.get(field("visits")), Some(&Value::Int(7)));
    assert_eq!(
        record.get(field("name")),
        Some(&Value::String("Alice".into()))
    );
}

/// `SET n += {map}` on a large record writes each key of the map as its own
/// property delta: the properties the map does not name are not rewritten,
/// and the values keep their types.
#[test]
fn set_of_a_property_map_stages_deltas_not_the_record() {
    let (_dir, engine, mut interner) = setup_test_graph();
    make_alice_large(&engine, &mut interner);
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let rows = alice(&mut ctx);
    let map = std::collections::BTreeMap::from([
        ("seen".to_string(), Value::Timestamp(1_700_000_000_000_000)),
        ("visits".to_string(), Value::Int(7)),
    ]);
    let items = vec![crate::plan::SetItem::MergeProperties {
        variable: "n".into(),
        expr: crate::plan::Expr::Literal(Value::Map(map)),
    }];
    execute_update(&rows, &items, &crate::plan::ViolationMode::Fail, &mut ctx).expect("set");

    let node_id = rows[0].get("n").and_then(|v| v.as_int()).expect("id") as u64;
    let key =
        coordinode_core::graph::node::encode_node_key(ctx.shard_id, NodeId::from_raw(node_id));
    // This engine has no clock, so a whole write would already be in the
    // store; the deltas reach it only at the commit.
    let before = read_node(&engine, 1, NodeId::from_raw(node_id)).expect("exists");
    for name in ["seen", "visits"] {
        let field = ctx.interner.lookup(name).expect("registered by the set");
        assert_eq!(before.get(field), None, "the record is not rewritten");
    }
    assert_eq!(
        ctx.txn
            .node_deltas()
            .iter()
            .filter(|(k, _)| *k == key)
            .count(),
        2,
        "one delta per key of the map"
    );

    ctx.mvcc_flush().expect("commit");
    drop(ctx);
    let record = read_node(&engine, 1, NodeId::from_raw(node_id)).expect("exists");
    let field = |name: &str| interner.lookup(name).expect("field id");
    assert_eq!(
        record.get(field("seen")),
        Some(&Value::Timestamp(1_700_000_000_000_000))
    );
    assert_eq!(record.get(field("visits")), Some(&Value::Int(7)));
    assert_eq!(
        record.get(field("name")),
        Some(&Value::String("Alice".into()))
    );
}

/// A small record is rewritten whole: a delta would save nothing worth the
/// chain every read of the key then folds.
#[test]
fn set_of_a_small_record_writes_it_whole() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let rows = alice(&mut ctx);
    let items = vec![crate::plan::SetItem::Property {
        variable: "n".into(),
        property: "visits".into(),
        expr: nx(Expr::Literal(Literal::Int(7))),
    }];
    execute_update(&rows, &items, &crate::plan::ViolationMode::Fail, &mut ctx).expect("set");
    assert!(
        ctx.txn.node_deltas().is_empty(),
        "no delta for a small record"
    );
    ctx.mvcc_flush().expect("commit");
    drop(ctx);
    let node_id = rows[0].get("n").and_then(|v| v.as_int()).expect("id") as u64;
    let record = read_node(&engine, 1, NodeId::from_raw(node_id)).expect("exists");
    let visits = interner.lookup("visits").expect("field id");
    assert_eq!(record.get(visits), Some(&Value::Int(7)));
}

/// A change that carries most of a large record is written as the record:
/// a delta that size saves nothing, and every read of the key would unpack
/// and fold it until a compaction reaches its base.
#[test]
fn set_of_most_of_a_large_record_writes_it_whole() {
    let (_dir, engine, mut interner) = setup_test_graph();
    make_alice_large(&engine, &mut interner);
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let rows = alice(&mut ctx);
    let items = vec![crate::plan::SetItem::Property {
        variable: "n".into(),
        property: "bio".into(),
        expr: nx(Expr::Literal(Literal::String("y".repeat(4096)))),
    }];
    execute_update(&rows, &items, &crate::plan::ViolationMode::Fail, &mut ctx).expect("set");
    assert!(
        ctx.txn.node_deltas().is_empty(),
        "the new value is most of the record"
    );
}

/// Deltas to one key end in a whole write once their run is long: every
/// read of the key folds the run until a compaction reaches its base, so
/// the run is bounded. The whole write starts a new run, and the record
/// holds every value written.
#[test]
fn a_long_run_of_deltas_ends_in_a_whole_write() {
    let (_dir, engine, mut interner) = setup_test_graph();
    make_alice_large(&engine, &mut interner);
    let node_key = |interner: &mut FieldInterner| {
        let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
        let mut ctx = make_ctx(&engine, interner, &allocator);
        let rows = alice(&mut ctx);
        let id = rows[0].get("n").and_then(|v| v.as_int()).expect("id") as u64;
        coordinode_core::graph::node::encode_node_key(ctx.shard_id, NodeId::from_raw(id))
    };
    let key = node_key(&mut interner);
    for visit in 1..=32 {
        set_alice(&engine, &mut interner, "visits", Value::Int(visit));
        assert_eq!(engine.node_delta_run(&key), visit as u32, "a delta each");
    }
    set_alice(&engine, &mut interner, "visits", Value::Int(33));
    assert_eq!(engine.node_delta_run(&key), 0, "the 33rd is written whole");
    set_alice(&engine, &mut interner, "visits", Value::Int(34));
    assert_eq!(engine.node_delta_run(&key), 1, "a new run starts");

    let record = read_node(&engine, 1, NodeId::from_raw(1)).expect("exists");
    let visits = interner.lookup("visits").expect("field id");
    assert_eq!(record.get(visits), Some(&Value::Int(34)));
}

#[test]
fn delete_removes_from_storage() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // First, verify Alice exists
    assert!(read_node(&engine, 1, NodeId::from_raw(1)).is_some());

    // DETACH DELETE node 1 (Alice) — she has edges, so DETACH is required.
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Delete {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            variables: vec!["n".into()],
            detach: true,
        },
    };

    execute(&plan, &mut ctx).expect("execute");

    // Verify Alice was deleted
    assert!(read_node(&engine, 1, NodeId::from_raw(1)).is_none());
}

#[test]
fn remove_property_from_node() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // MATCH (n:User {name: 'Alice'}) REMOVE n.age
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::RemoveOp {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            items: vec![crate::plan::RemoveItem::Property {
                variable: "n".into(),
                property: "age".into(),
            }],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);

    // Verify age was removed
    let node_id = result[0].get("n").and_then(|v| v.as_int()).expect("id");
    let record = read_node(&engine, 1, NodeId::from_raw(node_id as u64)).expect("exists");
    let age_id = interner.lookup("age").expect("field id");
    assert!(record.get(age_id).is_none());
}

#[test]
fn create_multiple_nodes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // Create first node
    let plan1 = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::CreateNode {
            input: None,
            variable: Some("a".into()),
            labels: vec!["User".into()],
            properties: vec![(
                "name".into(),
                nx(Expr::Literal(Literal::String("X".into()))),
            )],
        },
    };
    execute(&plan1, &mut ctx).expect("create a");

    // Create second node
    let plan2 = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::CreateNode {
            input: None,
            variable: Some("b".into()),
            labels: vec!["User".into()],
            properties: vec![(
                "name".into(),
                nx(Expr::Literal(Literal::String("Y".into()))),
            )],
        },
    };
    execute(&plan2, &mut ctx).expect("create b");

    // Two ids were used: the next one handed out is the third.
    assert_eq!(allocator.next(None).expect("id").as_raw(), 3);
}

// ====== MERGE / UPSERT ======

#[test]
fn merge_creates_when_not_found() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // MERGE (n:User {email: 'alice@test.com'}) ON CREATE SET n.name = 'Alice'
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Merge {
            pattern: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "email".into(),
                    nx(Expr::Literal(Literal::String("alice@test.com".into()))),
                )],
            }),
            on_match: vec![],
            on_create: vec![crate::plan::SetItem::Property {
                variable: "n".into(),
                property: "name".into(),
                expr: nx(Expr::Literal(Literal::String("Alice".into()))),
            }],
            multi: false,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    // Node should have been created
    assert!(result[0].contains_key("n"));
}

#[test]
fn merge_updates_when_found() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // MERGE (n:User {name: 'Alice'}) ON MATCH SET n.age = 31
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Merge {
            pattern: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            on_match: vec![crate::plan::SetItem::Property {
                variable: "n".into(),
                property: "age".into(),
                expr: nx(Expr::Literal(Literal::Int(31))),
            }],
            on_create: vec![],
            multi: false,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);

    // Verify age was updated
    let node_id = result[0].get("n").and_then(|v| v.as_int()).expect("id");
    let record = read_node(&engine, 1, NodeId::from_raw(node_id as u64)).expect("exists");
    let age_id = interner.lookup("age").expect("field id");
    assert_eq!(record.get(age_id), Some(&Value::Int(31)));
}

#[test]
fn merge_no_duplicate_on_existing() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // MERGE on existing node should NOT create a new node
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Merge {
            pattern: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            on_match: vec![],
            on_create: vec![],
            multi: false,
        },
    };

    execute(&plan, &mut ctx).expect("execute");

    // Allocator should NOT have advanced (no new node created): the next id is
    // the first above the starting point.
    assert_eq!(allocator.next(None).expect("id").as_raw(), 101);
}

#[test]
fn upsert_creates_when_not_found() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // UPSERT MATCH (u:User {email: 'bob@test.com'})
    // ON CREATE CREATE (u:User {email: 'bob@test.com', name: 'Bob'})
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Upsert {
            pattern: Box::new(LogicalOp::NodeScan {
                variable: "u".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "email".into(),
                    nx(Expr::Literal(Literal::String("bob@test.com".into()))),
                )],
            }),
            on_match: vec![],
            on_create: Box::new(LogicalOp::CreateNode {
                input: Some(Box::new(LogicalOp::Empty)),
                variable: Some("u".into()),
                labels: vec!["User".into()],
                properties: vec![
                    (
                        "email".into(),
                        nx(Expr::Literal(Literal::String("bob@test.com".into()))),
                    ),
                    (
                        "name".into(),
                        nx(Expr::Literal(Literal::String("Bob".into()))),
                    ),
                ],
            }),
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].get("u.name"), Some(&Value::String("Bob".into())));
}

#[test]
fn upsert_updates_when_found() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // UPSERT MATCH (n:User {name: 'Alice'})
    // ON MATCH SET n.age = 31
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Upsert {
            pattern: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            on_match: vec![crate::plan::SetItem::Property {
                variable: "n".into(),
                property: "age".into(),
                expr: nx(Expr::Literal(Literal::Int(31))),
            }],
            on_create: Box::new(LogicalOp::Empty),
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);

    // Verify no new node was created: the next id is the first above the
    // starting point.
    assert_eq!(allocator.next(None).expect("id").as_raw(), 101);

    // Verify age was updated
    let node_id = result[0].get("n").and_then(|v| v.as_int()).expect("id");
    let record = read_node(&engine, 1, NodeId::from_raw(node_id as u64)).expect("exists");
    let age_id = interner.lookup("age").expect("field id");
    assert_eq!(record.get(age_id), Some(&Value::Int(31)));
}

// ====== UPSERT CAS conflict ======

#[test]
fn upsert_cas_conflict_on_external_modification() {
    // Test CAS conflict detection: modify node externally between
    // two sequential UPSERTs that target the same node.
    // The first UPSERT changes the node, the second should still succeed
    // because CAS reads fresh bytes before comparing.
    //
    // To test actual conflict detection, we'd need to inject a
    // modification between the MATCH and SET phases inside execute_upsert.
    // Since execute_upsert is private, we verify the mechanism indirectly:
    // two sequential UPSERTs both succeed (no false positives).
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));

    // First UPSERT: set age=50
    {
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        let plan = LogicalPlan {
            snapshot_ts: None,
            vector_consistency: VectorConsistencyMode::default(),
            read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(
            ),
            root: LogicalOp::Upsert {
                pattern: Box::new(LogicalOp::NodeScan {
                    variable: "n".into(),
                    labels: vec!["User".into()],
                    property_filters: vec![(
                        "name".into(),
                        nx(Expr::Literal(Literal::String("Alice".into()))),
                    )],
                }),
                on_match: vec![crate::plan::SetItem::Property {
                    variable: "n".into(),
                    property: "age".into(),
                    expr: nx(Expr::Literal(Literal::Int(50))),
                }],
                on_create: Box::new(LogicalOp::Empty),
            },
        };
        execute(&plan, &mut ctx).expect("first upsert");
    }

    // Externally modify Alice's age directly via storage (simulates
    // concurrent modification from another connection)
    let alice_id = NodeId::from_raw(1);
    {
        let mut record = read_node(&engine, 1, alice_id).unwrap();
        let age_id = interner.lookup("age").unwrap();
        record.set(age_id, Value::Int(999)); // external modification
        seed_node_record(&engine, 1, alice_id, &record);
    }

    // Second UPSERT: this reads fresh bytes in CAS snapshot,
    // then CAS re-reads and compares — they match because CAS
    // snapshot was taken after the external modification.
    // So this should succeed (CAS reads at the same moment).
    {
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        let plan = LogicalPlan {
            snapshot_ts: None,
            vector_consistency: VectorConsistencyMode::default(),
            read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(
            ),
            root: LogicalOp::Upsert {
                pattern: Box::new(LogicalOp::NodeScan {
                    variable: "n".into(),
                    labels: vec!["User".into()],
                    property_filters: vec![(
                        "name".into(),
                        nx(Expr::Literal(Literal::String("Alice".into()))),
                    )],
                }),
                on_match: vec![crate::plan::SetItem::Property {
                    variable: "n".into(),
                    property: "age".into(),
                    expr: nx(Expr::Literal(Literal::Int(60))),
                }],
                on_create: Box::new(LogicalOp::Empty),
            },
        };
        let result = execute(&plan, &mut ctx).expect("second upsert should succeed");
        assert_eq!(result.len(), 1);
    }

    // Verify final value is 60 (second UPSERT applied)
    let record = read_node(&engine, 1, alice_id).unwrap();
    let age_id = interner.lookup("age").unwrap();
    assert_eq!(record.get(age_id), Some(&Value::Int(60)));
}

#[test]
fn upsert_errconflict_variant_exists() {
    // Verify ExecutionError::Conflict variant exists and formats correctly
    let err = ExecutionError::Conflict("test conflict".into());
    let msg = format!("{err}");
    assert!(msg.contains("write conflict"));
    assert!(msg.contains("test conflict"));
}

// ====== Adaptive query plans ======

#[test]
fn adaptive_parallel_on_super_node() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);

    // Create source node
    insert_node(
        &engine,
        1,
        1,
        "User",
        &[("name", Value::String("Hub".into()))],
        &mut interner,
    );

    // Create 20 target nodes and edges (simulate high fan-out)
    for i in 2..=21u64 {
        insert_node(
            &engine,
            1,
            i,
            "User",
            &[("name", Value::String(format!("T{i}")))],
            &mut interner,
        );
        insert_edge(&engine, "FOLLOWS", 1, i);
    }

    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    // Set low threshold to trigger parallel processing on 20 edges
    ctx.adaptive.parallel_threshold = 5;

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::Traverse {
                input: Box::new(LogicalOp::NodeScan {
                    variable: "a".into(),
                    labels: vec!["User".into()],
                    property_filters: vec![(
                        "name".into(),
                        nx(Expr::Literal(Literal::String("Hub".into()))),
                    )],
                }),
                source: "a".into(),
                edge_types: vec!["FOLLOWS".into()],
                direction: Direction::Outgoing,
                target_variable: "b".into(),
                target_labels: vec![],
                length: None,
                edge_variable: None,
                target_filters: vec![],
                edge_filters: vec![],
                temporal_filter: None,
                path_variable: None,
                repeat_guard: Default::default(),
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Star),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    // ALL 20 results returned (no truncation — parallel processes all edges)
    assert_eq!(result.len(), 20);
    // Should have a warning about parallel activation
    assert!(
        ctx.warnings.iter().any(|w| w.contains("parallel")),
        "expected parallel activation warning, got: {:?}",
        ctx.warnings,
    );
}

#[test]
fn adaptive_disabled_no_cap() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);

    insert_node(
        &engine,
        1,
        1,
        "User",
        &[("name", Value::String("Hub".into()))],
        &mut interner,
    );
    for i in 2..=11u64 {
        insert_node(
            &engine,
            1,
            i,
            "User",
            &[("name", Value::String(format!("T{i}")))],
            &mut interner,
        );
        insert_edge(&engine, "FOLLOWS", 1, i);
    }

    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.adaptive.enabled = false; // Disable adaptive

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Hub".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["FOLLOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: None,
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    // All 10 results should be returned (no cap)
    assert_eq!(result.len(), 10);
    assert!(ctx.warnings.is_empty());
}

#[test]
fn adaptive_normal_fan_out_no_warning() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    // Default max_fan_out is 10_000, our test graph has 2-3 edges per node

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["KNOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: None,
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 2); // Alice knows Bob and Charlie
    assert!(ctx.warnings.is_empty()); // No super-node warning
}

#[test]
fn feedback_cache_records_super_node() {
    let cache = FeedbackCache::new(100);
    assert!(cache.lookup(42).is_none());

    cache.record(42, 50_000);
    assert_eq!(cache.lookup(42), Some(50_000));

    // Overwrite with new degree
    cache.record(42, 75_000);
    assert_eq!(cache.lookup(42), Some(75_000));
}

#[test]
fn feedback_cache_evicts_when_full() {
    let cache = FeedbackCache::new(10);
    for i in 0..10 {
        cache.record(i, 1000 + i as usize);
    }
    assert_eq!(cache.lookup(0), Some(1000));
    assert_eq!(cache.lookup(9), Some(1009));

    // Adding one more should trigger eviction of half (5 entries)
    cache.record(100, 9999);
    // After eviction, some early entries should be gone
    let remaining: usize = (0..10).filter(|i| cache.lookup(*i).is_some()).count();
    assert!(
        remaining < 10,
        "expected eviction, but {remaining}/10 entries remain"
    );
    // New entry should be present
    assert_eq!(cache.lookup(100), Some(9999));
}

#[test]
fn adaptive_parallel_correctness_matches_sequential() {
    // Verify parallel path produces the same results as sequential
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);

    insert_node(
        &engine,
        1,
        1,
        "User",
        &[("name", Value::String("Hub".into()))],
        &mut interner,
    );
    for i in 2..=11u64 {
        insert_node(
            &engine,
            1,
            i,
            "User",
            &[("name", Value::String(format!("T{i}")))],
            &mut interner,
        );
        insert_edge(&engine, "FOLLOWS", 1, i);
    }

    // Run with parallel (threshold = 5, so 10 edges triggers parallel)
    let mut ctx_par = make_ctx(&engine, &mut interner, &allocator);
    ctx_par.adaptive.parallel_threshold = 5;

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Hub".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["FOLLOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: None,
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };

    let result_par = execute(&plan, &mut ctx_par).expect("parallel execute");

    // Run without parallel (disabled)
    let mut ctx_seq = make_ctx(&engine, &mut interner, &allocator);
    ctx_seq.adaptive.enabled = false;

    let result_seq = execute(&plan, &mut ctx_seq).expect("sequential execute");

    // Same number of results
    assert_eq!(result_par.len(), result_seq.len());
    assert_eq!(result_par.len(), 10);

    // Same node IDs (order may differ due to parallel execution)
    let mut par_ids: Vec<i64> = result_par
        .iter()
        .filter_map(|r| {
            r.get("b").and_then(|v| {
                if let Value::Int(i) = v {
                    Some(*i)
                } else {
                    None
                }
            })
        })
        .collect();
    let mut seq_ids: Vec<i64> = result_seq
        .iter()
        .filter_map(|r| {
            r.get("b").and_then(|v| {
                if let Value::Int(i) = v {
                    Some(*i)
                } else {
                    None
                }
            })
        })
        .collect();
    par_ids.sort();
    seq_ids.sort();
    assert_eq!(par_ids, seq_ids);

    // A target filter by an expression over a binding the traversal does not
    // make, lent by a correlated join as its outer row: both paths find
    // exactly the target it names, for each value of the binding. Bug
    // prevented: the filter evaluated over the traversal's own row alone, the
    // outer binding read as null and every target dropped.
    let case = nx(Expr::Case {
        operand: Some(Box::new(Expr::Variable("k".into()))),
        when_clauses: vec![(
            Expr::Literal(Literal::Int(1)),
            Expr::Literal(Literal::String("T2".into())),
        )],
        else_clause: Some(Box::new(Expr::Literal(Literal::String("T7".into())))),
    });
    let correlated = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Hub".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["FOLLOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: None,
            edge_variable: None,
            target_filters: vec![("name".into(), case)],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };
    let targets = |rows: &[Row]| -> Vec<i64> {
        let mut ids: Vec<i64> = rows
            .iter()
            .filter_map(|r| match r.get("b") {
                Some(Value::Int(i)) => Some(*i),
                _ => None,
            })
            .collect();
        ids.sort_unstable();
        ids
    };
    for (k, target) in [(1, 2), (4, 7)] {
        let mut outer = Row::new();
        outer.insert("k".into(), Value::Int(k));

        let mut ctx_par = make_ctx(&engine, &mut interner, &allocator);
        ctx_par.adaptive.parallel_threshold = 5;
        ctx_par.correlated_row = Some(outer.clone());
        let par = execute(&correlated, &mut ctx_par).expect("parallel execute");
        assert!(
            ctx_par
                .warnings
                .iter()
                .any(|w| w.contains("parallel processing activated")),
            "k={k}: the parallel path ran: {:?}",
            ctx_par.warnings
        );
        let par = targets(&par);

        let mut ctx_seq = make_ctx(&engine, &mut interner, &allocator);
        ctx_seq.adaptive.enabled = false;
        ctx_seq.correlated_row = Some(outer);
        let seq = targets(&execute(&correlated, &mut ctx_seq).expect("sequential execute"));

        assert_eq!(par, vec![target], "k={k}: the parallel path");
        assert_eq!(seq, vec![target], "k={k}: the sequential path");
    }
}

// ====== AS OF TIMESTAMP ======

#[test]
fn as_of_timestamp_sets_snapshot() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // Use a recent timestamp (within retention window)
    let recent_ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
        - 3600 * 1_000_000; // 1 hour ago

    let plan = LogicalPlan {
        snapshot_ts: Some(nx(Expr::Literal(Literal::Int(recent_ts)))),
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Star),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert!(!result.is_empty());
    // Snapshot timestamp should be set
    assert_eq!(ctx.snapshot_ts, Some(recent_ts));
}

/// An `AS OF TIMESTAMP` below the engine's retention horizon is refused with
/// `OutsideRetention` naming the oldest readable timestamp. The horizon only
/// exists on a clock-backed (oracle) engine, where seqnos are HLC
/// microseconds and the window is `now - retention_window_secs`.
#[test]
fn as_of_timestamp_rejects_expired() {
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(
        &StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]),
        oracle,
    )
    .expect("open with oracle");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // Use a very old timestamp (30 days ago — outside 7-day retention)
    let old_ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
        - 30 * 24 * 3600 * 1_000_000; // 30 days ago

    let plan = LogicalPlan {
        snapshot_ts: Some(crate::plan::Expr::Literal(Value::Timestamp(old_ts))),
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Star),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx);
    let horizon = engine.oldest_readable_seqno().saturating_sub(1);
    match result {
        Err(ExecutionError::OutsideRetention {
            requested,
            oldest_readable,
        }) => {
            let old_ts = u64::try_from(old_ts).expect("positive");
            assert_eq!(requested, old_ts);
            assert_eq!(oldest_readable, horizon);
            assert!(old_ts < horizon, "30 days ago lies below a 7-day horizon");
        }
        other => panic!("expected OutsideRetention, got {other:?}"),
    }
    assert!(
        ctx.snapshot_pin.is_none(),
        "a refused read leaves no pin behind"
    );
}

/// An RFC 3339 string names the same HLC microsecond as its integer form, so
/// the snapshot is set to it instead of the string being read as "now".
#[test]
fn as_of_timestamp_string_is_parsed_as_rfc3339() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // One hour ago, inside the retention window, in the offset form.
    let recent_ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
        - 3600 * 1_000_000;
    let rfc3339 = time::OffsetDateTime::from_unix_timestamp_nanos(i128::from(recent_ts) * 1_000)
        .expect("in range")
        .to_offset(time::UtcOffset::from_hms(-5, 0, 0).expect("offset"))
        .format(&time::format_description::well_known::Rfc3339)
        .expect("formats");
    assert!(rfc3339.ends_with("-05:00"), "the offset form: {rfc3339}");

    let plan = LogicalPlan {
        snapshot_ts: Some(nx(Expr::Literal(Literal::String(rfc3339)))),
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Star),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert!(!result.is_empty());
    assert_eq!(ctx.snapshot_ts, Some(recent_ts));
}

/// A plan scanning every `User` as of `ts`.
fn users_as_of(ts: Value) -> LogicalPlan {
    LogicalPlan {
        snapshot_ts: Some(crate::plan::Expr::Literal(ts)),
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Star),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    }
}

/// A system time before the Unix epoch names no commit of any store: it is
/// refused, in every form a timestamp takes, never answered with the current
/// data. A negative microsecond count read as unsigned names a time past
/// every commit, which is how such a read used to see everything.
#[test]
fn as_of_before_the_epoch_is_refused() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    for ts in [
        Value::Int(-1),
        Value::Int(-2),
        Value::Timestamp(-1),
        Value::Timestamp(-2),
        Value::String("1900-01-01T00:00:00Z".into()),
        Value::String("1969-12-31T23:59:59.999999Z".into()),
    ] {
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        let result = execute(&users_as_of(ts.clone()), &mut ctx);
        match result {
            Err(ExecutionError::Unsupported(message)) => {
                assert!(message.contains("before"), "{ts:?}: {message}");
            }
            other => panic!("{ts:?}: expected a refusal, got {other:?}"),
        }
        assert!(
            ctx.snapshot_pin.is_none(),
            "{ts:?}: a refused read leaves no pin"
        );
    }
}

/// A system time this store has not reached yet can still be given to a
/// commit: a read there is not ready, and is refused as such rather than
/// answered with what is committed now.
#[test]
fn as_of_in_the_future_is_not_ready() {
    // A store whose seqnos are its clock: only there does a time compare
    // with what it has reached.
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open_with_oracle(
        &StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]),
        std::sync::Arc::new(TimestampOracle::new()),
    )
    .expect("open with oracle");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    // 2100-01-01T00:00:00Z.
    const Y2100_US: i64 = 4_102_444_800_000_000;
    for ts in [
        Value::Int(Y2100_US),
        Value::Timestamp(Y2100_US),
        Value::String("2100-01-01T00:00:00Z".into()),
    ] {
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        let result = execute(&users_as_of(ts.clone()), &mut ctx);
        assert!(
            matches!(
                result,
                Err(ExecutionError::ReadNotReady { requested, .. })
                    if requested == Y2100_US as u64
            ),
            "{ts:?}: expected not ready, got {result:?}"
        );
    }
}

#[test]
fn no_timestamp_leaves_snapshot_none() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Star),
                alias: None,
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    execute(&plan, &mut ctx).expect("execute");
    assert!(ctx.snapshot_ts.is_none());
}

// -- Variable-length path traversal --

/// Build a longer test graph for multi-hop tests:
/// A(1)→B(2)→C(3)→D(5)→E(6), plus A→C, B→C (already in setup)
fn setup_varlen_graph() -> (tempfile::TempDir, StorageEngine, FieldInterner) {
    let (dir, engine, mut interner) = setup_test_graph();

    // Add nodes D and E
    insert_node(
        &engine,
        1,
        5,
        "User",
        &[("name", Value::String("Dave".into()))],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        6,
        "User",
        &[("name", Value::String("Eve".into()))],
        &mut interner,
    );

    // Extend chain: Charlie(3)→Dave(5), Dave(5)→Eve(6)
    insert_edge(&engine, "KNOWS", 3, 5);
    insert_edge(&engine, "KNOWS", 5, 6);

    (dir, engine, interner)
}

#[test]
fn varlen_traverse_exact_2_hops() {
    // Alice -[:KNOWS*2..2]-> ? should find Charlie (via Alice→Bob→Charlie)
    // and Dave (via Alice→Charlie→Dave)
    let (_dir, engine, mut interner) = setup_varlen_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["KNOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: Some(LengthBound {
                min: Some(2),
                max: Some(2),
            }),
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };

    let results = execute(&plan, &mut ctx).expect("execute");
    let target_ids: Vec<i64> = results
        .iter()
        .filter_map(|r| match r.get("b") {
            Some(Value::Int(id)) => Some(*id),
            _ => None,
        })
        .collect();
    // At 2 hops from Alice: Charlie (via Bob) and Dave (via Charlie)
    assert!(target_ids.contains(&3), "should reach Charlie at 2 hops");
    assert!(target_ids.contains(&5), "should reach Dave at 2 hops");
}

/// `count(DISTINCT b)` over a var-length traverse whose targets are reachable
/// via multiple paths must equal the number of DISTINCT reached nodes. This
/// is the shape the planner enables target dedup for, so the test guards that
/// the per-node emission optimisation does not drop or double-count nodes.
#[test]
fn varlen_count_distinct_dedups_multipath_targets() {
    // A(1)→B(2)→C(3)→D(5)→E(6), plus A→C, B→C. From Alice within 1..3 the
    // distinct reachable set is {B, C, D, E} = 4, but C and D are each
    // reachable by two paths, so a per-edge emission would over-count.
    let (_dir, engine, mut interner) = setup_varlen_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let traverse = LogicalOp::Traverse {
        input: Box::new(LogicalOp::NodeScan {
            variable: "a".into(),
            labels: vec!["User".into()],
            property_filters: vec![(
                "name".into(),
                nx(Expr::Literal(Literal::String("Alice".into()))),
            )],
        }),
        source: "a".into(),
        edge_types: vec!["KNOWS".into()],
        direction: Direction::Outgoing,
        target_variable: "b".into(),
        target_labels: vec![],
        length: Some(LengthBound {
            min: Some(1),
            max: Some(3),
        }),
        edge_variable: None,
        target_filters: vec![],
        edge_filters: vec![],
        temporal_filter: None,
        path_variable: None,
        repeat_guard: Default::default(),
    };

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(traverse),
            group_by: vec![],
            aggregates: vec![crate::planner::logical::AggregateItem {
                function: "count".into(),
                arg: nx(Expr::Variable("b".into())),
                distinct: true,
                alias: Some("cnt".into()),
                percentile_expr: None,
            }],
        },
    };

    // The planner detector must enable dedup for exactly this shape.
    assert!(
        varlen_target_dedup(&plan.root).is_some(),
        "count(DISTINCT b) over a lone var-length traverse must allow dedup"
    );

    let results = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(results.len(), 1, "count aggregate yields one row");
    let cnt = match results[0].get("cnt") {
        Some(Value::Int(n)) => *n,
        other => panic!("expected Int count, got {other:?}"),
    };
    assert_eq!(
        cnt, 4,
        "distinct reachable nodes within 1..3 are B, C, D, E"
    );
}

/// A walk is charged for what it holds and once: a slot for each hop and each
/// step, whether the pair has one edge or several, and for each edge of
/// several its slot and what its discriminator allocated.
#[test]
fn a_walk_charges_each_edge_it_holds_once() {
    use coordinode_core::graph::edge::{EdgeProperties, encode_discriminated_edgeprop_key};

    let (_dir, engine, mut interner) = setup_test_graph();
    insert_edge(&engine, "CITES", 1, 2);
    let body = EdgeProperties::new().to_msgpack().expect("encode");
    for fact in [1, 2] {
        let ends = (NodeId::from_raw(1), NodeId::from_raw(2));
        let fact = Value::Binary(vec![fact; 16]);
        let key = encode_discriminated_edgeprop_key("CITES", ends.0, ends.1, &fact).expect("key");
        engine
            .put(Partition::EdgeProp, &key, &body)
            .expect("seed edge");
    }
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let edge_types = ["CITES".to_string(), "KNOWS".to_string()];
    let edge_shapes = [
        EdgeShape::Discriminated(EdgeDiscriminator {
            column: "fact_id".into(),
            value_type: PropertyType::Binary,
        }),
        EdgeShape::Sole,
    ];
    let params = TraverseParams {
        source: "a",
        edge_types: &edge_types,
        direction: Direction::Outgoing,
        target_variable: "b",
        target_labels: &[],
        length: Some(LengthBound {
            min: Some(1),
            max: Some(1),
        }),
        edge_variable: None,
        target_filters: &[],
        edge_filters: &[],
        edge_shapes: &edge_shapes,
        temporal_filter: None,
        path_variable: Some("p"),
        repeat_guard: Default::default(),
        target_dedup: None,
    };
    let budget = Arc::clone(&ctx.budget);
    let before = budget.memory_used();
    let row = Row::new();
    let origin = Origin {
        node: 1,
        row: &row,
        far: FarNode::Any,
        earlier: &[],
    };
    let mut walk = PathWalk::from_source(origin, None, budget.empty_charge(), &budget);
    walk.step(&params, &mut ctx).expect("step");

    // Two of the one pair, and Alice's two of the other type.
    assert_eq!(walk.hops.len(), 4);
    assert_eq!(walk.crossed.edges.len(), 2);
    let identifiers: usize = walk
        .crossed
        .edges
        .iter()
        .map(|edge| match edge.discriminator() {
            Some(Value::Binary(bytes)) => bytes.capacity(),
            other => panic!("a binary discriminator: {other:?}"),
        })
        .sum();
    let slots = 4 * (core::mem::size_of::<Hop>() + core::mem::size_of::<PathStep>())
        + 2 * core::mem::size_of::<CrossedEdge>();
    // The one node expanded is in the map of those. The edges' properties are
    // not kept: no variable is bound to them.
    let expected = SET_ENTRY + (slots + identifiers) as u64;
    assert_eq!(budget.memory_used() - before, expected);
    drop(walk);
    assert_eq!(budget.memory_used(), before, "nothing stays charged");
}

/// A plain `RETURN b` (no DISTINCT, no aggregate) must NOT trigger target
/// dedup: per-path multiplicity is observable, so a multi-path node appears
/// once per reaching path. Guards the detector against a false positive.
#[test]
fn varlen_plain_return_keeps_path_multiplicity() {
    let (_dir, engine, mut interner) = setup_varlen_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["KNOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: Some(LengthBound {
                min: Some(1),
                max: Some(3),
            }),
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };

    // A bare traverse (no count(DISTINCT) parent) must not allow dedup.
    assert!(
        varlen_target_dedup(&plan.root).is_none(),
        "a bare traverse must not enable target dedup"
    );

    let results = execute(&plan, &mut ctx).expect("execute");
    let charlie_rows = results
        .iter()
        .filter(|r| matches!(r.get("b"), Some(Value::Int(3))))
        .count();
    // Charlie (3) is reachable as A→C (1 hop) and A→B→C (2 hops): two paths,
    // so without dedup it must appear at least twice.
    assert!(
        charlie_rows >= 2,
        "multi-path node must keep per-path multiplicity without DISTINCT, got {charlie_rows}"
    );
}

#[test]
fn varlen_traverse_range_1_to_3() {
    // Alice -[:KNOWS*1..3]-> ? should find Bob(1hop), Charlie(1hop+2hop), Dave(2hop+3hop), Eve(3hop)
    let (_dir, engine, mut interner) = setup_varlen_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["KNOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: Some(LengthBound {
                min: Some(1),
                max: Some(3),
            }),
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };

    let results = execute(&plan, &mut ctx).expect("execute");
    let target_ids: Vec<i64> = results
        .iter()
        .filter_map(|r| match r.get("b") {
            Some(Value::Int(id)) => Some(*id),
            _ => None,
        })
        .collect();
    // Should reach: Bob(1), Charlie(1+2), Dave(2+3), Eve(3)
    assert!(target_ids.contains(&2), "should reach Bob");
    assert!(target_ids.contains(&3), "should reach Charlie");
    assert!(target_ids.contains(&5), "should reach Dave");
    assert!(target_ids.contains(&6), "should reach Eve");
}

#[test]
fn varlen_traverse_cycle_detection() {
    // Create a cycle: A→B→C→A
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();

    insert_node(
        &engine,
        1,
        1,
        "User",
        &[("name", Value::String("A".into()))],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        2,
        "User",
        &[("name", Value::String("B".into()))],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        3,
        "User",
        &[("name", Value::String("C".into()))],
        &mut interner,
    );

    insert_edge(&engine, "KNOWS", 1, 2); // A→B
    insert_edge(&engine, "KNOWS", 2, 3); // B→C
    insert_edge(&engine, "KNOWS", 3, 1); // C→A (cycle!)

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // Traverse *1..10 — should NOT loop forever thanks to edge-uniqueness
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("A".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["KNOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: Some(LengthBound {
                min: Some(1),
                max: Some(10),
            }),
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };

    let results = execute(&plan, &mut ctx).expect("execute should not hang");
    // With edge-uniqueness: 3 edges total (A→B, B→C, C→A), so max 3 results
    assert!(
        results.len() <= 3,
        "cycle detection should cap at 3 edges, got {}",
        results.len()
    );
}

#[test]
fn varlen_traverse_min_greater_than_max_yields_empty() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["KNOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: Some(LengthBound {
                min: Some(5),
                max: Some(2),
            }),
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };

    let results = execute(&plan, &mut ctx).expect("execute");
    assert!(results.is_empty(), "min > max should yield no results");
}

// -- UNWIND --

#[test]
fn unwind_list_expansion() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // UNWIND [1, 2, 3] AS x → 3 rows
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Unwind {
            input: Box::new(LogicalOp::Empty),
            expr: crate::plan::expr::Expr::List(vec![
                crate::plan::expr::Expr::Literal(Value::Int(1)),
                crate::plan::expr::Expr::Literal(Value::Int(2)),
                crate::plan::expr::Expr::Literal(Value::Int(3)),
            ]),
            variable: "x".into(),
            asked_revisions: None,
        },
    };

    let results = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(results.len(), 3, "UNWIND [1,2,3] should produce 3 rows");
    assert_eq!(results[0].get("x"), Some(&Value::Int(1)));
    assert_eq!(results[1].get("x"), Some(&Value::Int(2)));
    assert_eq!(results[2].get("x"), Some(&Value::Int(3)));
}

#[test]
fn unwind_null_produces_empty() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Unwind {
            input: Box::new(LogicalOp::Empty),
            expr: crate::plan::expr::Expr::Literal(Value::Null),
            variable: "x".into(),
            asked_revisions: None,
        },
    };

    let results = execute(&plan, &mut ctx).expect("execute");
    assert!(results.is_empty(), "UNWIND NULL should produce zero rows");
}

#[test]
fn unwind_scalar_single_row() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Unwind {
            input: Box::new(LogicalOp::Empty),
            expr: crate::plan::expr::Expr::Literal(Value::Int(42)),
            variable: "x".into(),
            asked_revisions: None,
        },
    };

    let results = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(results.len(), 1, "UNWIND scalar should produce 1 row");
    assert_eq!(results[0].get("x"), Some(&Value::Int(42)));
}

// -- OPTIONAL MATCH (LeftOuterJoin) --

#[test]
fn optional_match_with_results() {
    // Alice has KNOWS edges → should return real results
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::LeftOuterJoin {
            left: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            right: Box::new(LogicalOp::NodeScan {
                variable: "m".into(),
                labels: vec!["Movie".into()],
                property_filters: vec![],
            }),
        },
    };

    let results = execute(&plan, &mut ctx).expect("execute");
    // Alice × Movie(Matrix) → at least 1 row
    assert!(!results.is_empty(), "should have results from Movie scan");
    assert!(results[0].contains_key("a"), "left variable should be set");
    assert!(results[0].contains_key("m"), "right variable should be set");
}

#[test]
fn optional_match_no_results_nulls() {
    // Scan for non-existent label → right side empty → NULLs
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::LeftOuterJoin {
            left: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            right: Box::new(LogicalOp::NodeScan {
                variable: "x".into(),
                labels: vec!["NonExistent".into()],
                property_filters: vec![],
            }),
        },
    };

    let results = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(results.len(), 1, "should have 1 row (left row with NULLs)");
    assert!(results[0].contains_key("a"), "left variable should be set");
    assert_eq!(
        results[0].get("x"),
        Some(&Value::Null),
        "right var should be NULL"
    );
}

// -- Shortest Path --

#[test]
fn shortest_path_direct() {
    // Alice→Bob is 1 hop
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let mut input_row = Row::new();
    input_row.insert("a".into(), Value::Int(1)); // Alice
    input_row.insert("b".into(), Value::Int(2)); // Bob

    let sp = ShortestPathParams {
        source: "a",
        target: "b",
        edge_types: &["KNOWS".into()],
        direction: Direction::Outgoing,
        max_depth: 10,
        path_variable: "p",
    };

    let results = execute_shortest_path(&[input_row], &sp, &mut ctx).expect("sp");
    assert_eq!(results.len(), 1);
    // p is now a Path: Alice -[:KNOWS]-> Bob (length 1, nodes [1, 2]).
    assert_eq!(
        results[0].get("p"),
        Some(&Value::Path(coordinode_core::graph::types::PathValue {
            nodes: vec![1, 2],
            rels: vec![coordinode_core::graph::types::PathRel {
                edge_type: "KNOWS".into(),
                source: 1,
                target: 2,
                discriminator: None,
            }],
        }))
    );
}

#[test]
fn shortest_path_two_hops() {
    // Alice→Bob→Charlie is 2 hops; Alice→Charlie is 1 hop (direct)
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let mut input_row = Row::new();
    input_row.insert("a".into(), Value::Int(1)); // Alice
    input_row.insert("c".into(), Value::Int(3)); // Charlie

    let sp = ShortestPathParams {
        source: "a",
        target: "c",
        edge_types: &["KNOWS".into()],
        direction: Direction::Outgoing,
        max_depth: 10,
        path_variable: "p",
    };

    let results = execute_shortest_path(&[input_row], &sp, &mut ctx).expect("sp");
    assert_eq!(results.len(), 1);
    // Alice→Charlie is direct (1 hop): path nodes [1, 3], one KNOWS rel.
    assert_eq!(
        results[0].get("p"),
        Some(&Value::Path(coordinode_core::graph::types::PathValue {
            nodes: vec![1, 3],
            rels: vec![coordinode_core::graph::types::PathRel {
                edge_type: "KNOWS".into(),
                source: 1,
                target: 3,
                discriminator: None,
            }],
        }))
    );
}

#[test]
fn shortest_path_unreachable() {
    // Matrix(4) has no KNOWS edges to anyone
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let mut input_row = Row::new();
    input_row.insert("a".into(), Value::Int(4)); // Matrix
    input_row.insert("b".into(), Value::Int(1)); // Alice

    let sp = ShortestPathParams {
        source: "a",
        target: "b",
        edge_types: &["KNOWS".into()],
        direction: Direction::Outgoing,
        max_depth: 10,
        path_variable: "p",
    };

    let results = execute_shortest_path(&[input_row], &sp, &mut ctx).expect("sp");
    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].get("p"),
        Some(&Value::Null),
        "unreachable → NULL"
    );
}

#[test]
fn shortest_path_same_node() {
    // Alice→Alice is 0 hops
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let mut input_row = Row::new();
    input_row.insert("a".into(), Value::Int(1));
    input_row.insert("b".into(), Value::Int(1));

    let sp = ShortestPathParams {
        source: "a",
        target: "b",
        edge_types: &["KNOWS".into()],
        direction: Direction::Outgoing,
        max_depth: 10,
        path_variable: "p",
    };

    let results = execute_shortest_path(&[input_row], &sp, &mut ctx).expect("sp");
    // Alice→Alice is a zero-length path: a single node, no relationships.
    assert_eq!(
        results[0].get("p"),
        Some(&Value::Path(coordinode_core::graph::types::PathValue {
            nodes: vec![1],
            rels: vec![],
        }))
    );
}

// -- Aggregation: DISTINCT --

#[test]
fn aggregate_count_distinct() {
    // Create rows with duplicate age values
    let (_dir, engine, mut interner) = setup_test_graph();

    // Add another User with age=30 (same as Alice) — before ctx borrow
    insert_node(
        &engine,
        1,
        10,
        "User",
        &[
            ("name", Value::String("Frank".into())),
            ("age", Value::Int(30)),
        ],
        &mut interner,
    );

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // count(DISTINCT n.age) on all Users should be 3 (30, 25, 35) not 4
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![
                AggregateItem {
                    function: "count".into(),
                    arg: nx(Expr::PropertyAccess {
                        expr: Box::new(Expr::Variable("n".into())),
                        property: "age".into(),
                    }),
                    distinct: true,
                    alias: Some("unique_ages".into()),
                    percentile_expr: None,
                },
                AggregateItem {
                    function: "count".into(),
                    arg: nx(Expr::PropertyAccess {
                        expr: Box::new(Expr::Variable("n".into())),
                        property: "age".into(),
                    }),
                    distinct: false,
                    alias: Some("total_ages".into()),
                    percentile_expr: None,
                },
            ],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].get("unique_ages"), Some(&Value::Int(3))); // 30, 25, 35
    assert_eq!(result[0].get("total_ages"), Some(&Value::Int(4))); // 30, 25, 35, 30
}

#[test]
fn aggregate_collect_distinct() {
    let (_dir, engine, mut interner) = setup_test_graph();

    // Add user with duplicate age — before ctx borrow
    insert_node(
        &engine,
        1,
        10,
        "User",
        &[
            ("name", Value::String("Frank".into())),
            ("age", Value::Int(30)),
        ],
        &mut interner,
    );

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![AggregateItem {
                function: "collect".into(),
                arg: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "age".into(),
                }),
                distinct: true,
                alias: Some("ages".into()),
                percentile_expr: None,
            }],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    if let Some(Value::Array(ages)) = result[0].get("ages") {
        assert_eq!(ages.len(), 3, "collect(DISTINCT) should have 3 unique ages");
    } else {
        panic!("expected Array for collect(DISTINCT)");
    }
}

#[test]
fn aggregate_sum_int_preserves_type() {
    // sum() on all-Int values should return Int, not Float
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![AggregateItem {
                function: "sum".into(),
                arg: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "age".into(),
                }),
                distinct: false,
                alias: Some("total".into()),
                percentile_expr: None,
            }],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    // All ages are Int, so sum should be Int
    assert!(matches!(result[0].get("total"), Some(Value::Int(_))));
}

#[test]
fn aggregate_group_by_with_null() {
    // GROUP BY should create separate group for NULL values
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();

    insert_node(
        &engine,
        1,
        1,
        "Item",
        &[("category", Value::String("A".into()))],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        2,
        "Item",
        &[("category", Value::String("A".into()))],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        3,
        "Item",
        &[("category", Value::String("B".into()))],
        &mut interner,
    );
    insert_node(&engine, 1, 4, "Item", &[], &mut interner); // No category → NULL group

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["Item".into()],
                property_filters: vec![],
            }),
            group_by: vec![nx(Expr::PropertyAccess {
                expr: Box::new(Expr::Variable("n".into())),
                property: "category".into(),
            })],
            aggregates: vec![AggregateItem {
                function: "count".into(),
                arg: nx(Expr::Star),
                distinct: false,
                alias: Some("cnt".into()),
                percentile_expr: None,
            }],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    // Should have 3 groups: A (2 items), B (1 item), NULL (1 item)
    assert_eq!(result.len(), 3, "should have 3 groups (A, B, NULL)");
}

#[test]
fn aggregate_empty_input() {
    // Aggregation on empty input: count=0, sum/avg=NULL
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Aggregate {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["NonExistent".into()],
                property_filters: vec![],
            }),
            group_by: vec![],
            aggregates: vec![
                AggregateItem {
                    function: "count".into(),
                    arg: nx(Expr::Star),
                    distinct: false,
                    alias: Some("cnt".into()),
                    percentile_expr: None,
                },
                AggregateItem {
                    function: "sum".into(),
                    arg: nx(Expr::Literal(Literal::Int(1))),
                    distinct: false,
                    alias: Some("total".into()),
                    percentile_expr: None,
                },
                AggregateItem {
                    function: "avg".into(),
                    arg: nx(Expr::Literal(Literal::Int(1))),
                    distinct: false,
                    alias: Some("mean".into()),
                    percentile_expr: None,
                },
            ],
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1, "aggregate on empty → 1 row with defaults");
    assert_eq!(result[0].get("cnt"), Some(&Value::Int(0)));
    assert_eq!(result[0].get("total"), Some(&Value::Null));
    assert_eq!(result[0].get("mean"), Some(&Value::Null));
}

#[test]
fn aggregate_pipeline_with_then_group_by() {
    // Test multi-stage: scan → aggregate → project (WITH) → uses alias
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // Simulate: WITH count(*) AS cnt RETURN cnt
    // This is Aggregate → Project → Project
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Project {
            input: Box::new(LogicalOp::Project {
                input: Box::new(LogicalOp::Aggregate {
                    input: Box::new(LogicalOp::NodeScan {
                        variable: "n".into(),
                        labels: vec!["User".into()],
                        property_filters: vec![],
                    }),
                    group_by: vec![],
                    aggregates: vec![AggregateItem {
                        function: "count".into(),
                        arg: nx(Expr::Star),
                        distinct: false,
                        alias: Some("cnt".into()),
                        percentile_expr: None,
                    }],
                }),
                items: vec![ProjectItem {
                    expr: nx(Expr::Variable("cnt".into())),
                    alias: Some("cnt".into()),
                    group_key: None,
                }],
                distinct: false,
                asked_revisions: None,
            }),
            items: vec![ProjectItem {
                expr: nx(Expr::Variable("cnt".into())),
                alias: Some("total".into()),
                group_key: None,
            }],
            distinct: false,
            asked_revisions: None,
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].get("total"), Some(&Value::Int(3))); // 3 User nodes
}

// -- DETACH DELETE reverse posting list cleanup --

#[test]
fn detach_delete_cleans_reverse_posting_lists() {
    // Setup: Alice(1)->Bob(2) via KNOWS, Alice(1)->Charlie(3) via KNOWS,
    //        Bob(2)->Charlie(3) via KNOWS, Alice(1)->Matrix(4) via LIKES.
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // Verify Bob's incoming KNOWS posting list contains Alice(1) before delete
    let bob_in_key = encode_adj_key_reverse("KNOWS", NodeId::from_raw(2));
    let plist = ctx.adj_get(&bob_in_key).expect("read").expect("non-empty");
    assert!(
        plist.contains(1),
        "Bob's incoming KNOWS should contain Alice(1)"
    );

    // Verify Charlie's incoming KNOWS posting list contains Alice(1) and Bob(2)
    let charlie_in_key = encode_adj_key_reverse("KNOWS", NodeId::from_raw(3));
    let plist = ctx
        .adj_get(&charlie_in_key)
        .expect("read")
        .expect("non-empty");
    assert!(
        plist.contains(1),
        "Charlie's incoming KNOWS should contain Alice(1)"
    );
    assert!(
        plist.contains(2),
        "Charlie's incoming KNOWS should contain Bob(2)"
    );

    // Verify Matrix's incoming LIKES posting list contains Alice(1)
    let matrix_in_key = encode_adj_key_reverse("LIKES", NodeId::from_raw(4));
    let plist = ctx
        .adj_get(&matrix_in_key)
        .expect("read")
        .expect("non-empty");
    assert!(
        plist.contains(1),
        "Matrix's incoming LIKES should contain Alice(1)"
    );

    // DETACH DELETE Alice (node 1)
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Delete {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            variables: vec!["n".into()],
            detach: true,
        },
    };

    execute(&plan, &mut ctx).expect("execute DETACH DELETE");

    // Flush pending merge removes to storage
    // merge removes already flushed by execute() → mvcc_flush()

    // Verify Alice's node is gone
    assert!(read_node(&engine, 1, NodeId::from_raw(1)).is_none());

    // Verify Alice's own adj: keys are gone
    let alice_out_knows = encode_adj_key_forward("KNOWS", NodeId::from_raw(1));
    assert!(
        engine
            .get(Partition::Adj, &alice_out_knows)
            .expect("get")
            .is_none()
    );

    // KEY CHECK: Bob's incoming KNOWS should NO LONGER contain Alice(1)
    let bob_in_plist = match engine.get(Partition::Adj, &bob_in_key).expect("get") {
        Some(bytes) => PostingList::from_bytes(&bytes).expect("decode"),
        None => PostingList::new(),
    };
    assert!(
        !bob_in_plist.contains(1),
        "Bob's incoming KNOWS must not contain Alice(1) after DETACH DELETE"
    );

    // KEY CHECK: Charlie's incoming KNOWS should NO LONGER contain Alice(1)
    // but should STILL contain Bob(2)
    let charlie_in_plist = match engine.get(Partition::Adj, &charlie_in_key).expect("get") {
        Some(bytes) => PostingList::from_bytes(&bytes).expect("decode"),
        None => PostingList::new(),
    };
    assert!(
        !charlie_in_plist.contains(1),
        "Charlie's incoming KNOWS must not contain Alice(1) after DETACH DELETE"
    );
    assert!(
        charlie_in_plist.contains(2),
        "Charlie's incoming KNOWS must still contain Bob(2)"
    );

    // KEY CHECK: Matrix's incoming LIKES should NO LONGER contain Alice(1)
    let matrix_in_plist = match engine.get(Partition::Adj, &matrix_in_key).expect("get") {
        Some(bytes) => PostingList::from_bytes(&bytes).expect("decode"),
        None => PostingList::new(),
    };
    assert!(
        !matrix_in_plist.contains(1),
        "Matrix's incoming LIKES must not contain Alice(1) after DETACH DELETE"
    );
}

#[test]
fn detach_delete_cleans_incoming_edge_counterparts() {
    // Test: node with incoming edges only.
    // Bob(2)->Alice(1), Charlie(3)->Alice(1) via FOLLOWS.
    // DETACH DELETE Alice should remove Alice from Bob's and Charlie's outgoing FOLLOWS.
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();

    // Create nodes
    insert_node(
        &engine,
        1,
        1,
        "User",
        &[("name", Value::String("Alice".into()))],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        2,
        "User",
        &[("name", Value::String("Bob".into()))],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        3,
        "User",
        &[("name", Value::String("Charlie".into()))],
        &mut interner,
    );

    // Bob->Alice and Charlie->Alice via FOLLOWS
    insert_edge(&engine, "FOLLOWS", 2, 1);
    insert_edge(&engine, "FOLLOWS", 3, 1);

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // DETACH DELETE Alice
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Delete {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            variables: vec!["n".into()],
            detach: true,
        },
    };

    execute(&plan, &mut ctx).expect("execute DETACH DELETE");
    // merge removes already flushed by execute() → mvcc_flush()

    // Bob's outgoing FOLLOWS should not contain Alice(1)
    let bob_out_key = encode_adj_key_forward("FOLLOWS", NodeId::from_raw(2));
    let bob_plist = match engine.get(Partition::Adj, &bob_out_key).expect("get") {
        Some(bytes) => PostingList::from_bytes(&bytes).expect("decode"),
        None => PostingList::new(),
    };
    assert!(
        !bob_plist.contains(1),
        "Bob's outgoing FOLLOWS must not contain Alice(1)"
    );

    // Charlie's outgoing FOLLOWS should not contain Alice(1)
    let charlie_out_key = encode_adj_key_forward("FOLLOWS", NodeId::from_raw(3));
    let charlie_plist = match engine.get(Partition::Adj, &charlie_out_key).expect("get") {
        Some(bytes) => PostingList::from_bytes(&bytes).expect("decode"),
        None => PostingList::new(),
    };
    assert!(
        !charlie_plist.contains(1),
        "Charlie's outgoing FOLLOWS must not contain Alice(1)"
    );
}

// ── list_edge_types unit tests ──────────────────────────────────────────

/// Empty schema → empty edge type list.
#[test]
fn list_edge_types_empty_schema() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(1000));
    let ctx = make_ctx(&engine, &mut interner, &allocator);

    let types = ctx.list_edge_types().expect("list_edge_types");
    assert!(types.is_empty(), "no edge types in empty schema");
}

/// Registering edge types via insert_edge makes list_edge_types return them.
#[test]
fn list_edge_types_returns_registered() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());

    insert_edge(&engine, "FOLLOWS", 1, 2);
    insert_edge(&engine, "LIKES", 1, 3);
    // Duplicate registration for FOLLOWS is idempotent.
    insert_edge(&engine, "FOLLOWS", 2, 3);

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(1000));
    let ctx = make_ctx(&engine, &mut interner, &allocator);

    let mut types = ctx.list_edge_types().expect("list_edge_types");
    types.sort();
    assert_eq!(types, vec!["FOLLOWS", "LIKES"]);
}

/// A type a statement uses for the first time is known to the rest of it and
/// of its transaction, before anything commits, and once asked it is not
/// looked up again.
#[test]
fn list_edge_types_includes_one_first_used_by_the_statement() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(1000));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    ctx.register_edge_type("WORKS_AT").expect("register");
    assert!(ctx.txn.write_buffer().is_empty(), "nothing in the commit");
    assert!(ctx.labels.knows_relationship_type("WORKS_AT"));
    assert_eq!(
        ctx.list_edge_types().expect("list_edge_types"),
        ["WORKS_AT"]
    );
}

/// DETACH DELETE with two edge types uses targeted lookup: cleans up both.
#[test]
fn detach_delete_multi_edge_type_targeted_lookup() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();

    // Node 1 (Alice): has FOLLOWS and LIKES edges
    insert_node(
        &engine,
        1,
        1,
        "User",
        &[("name", Value::String("Alice".into()))],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        2,
        "User",
        &[("name", Value::String("Bob".into()))],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        3,
        "User",
        &[("name", Value::String("Carol".into()))],
        &mut interner,
    );

    // Alice -[FOLLOWS]-> Bob
    insert_edge(&engine, "FOLLOWS", 1, 2);
    // Alice -[LIKES]-> Carol
    insert_edge(&engine, "LIKES", 1, 3);
    // Bob -[FOLLOWS]-> Carol  (should not be affected)
    insert_edge(&engine, "FOLLOWS", 2, 3);

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(1000));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // DETACH DELETE Alice (node_id = 1)
    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Delete {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            variables: vec!["n".into()],
            detach: true,
        },
    };

    execute(&plan, &mut ctx).expect("DETACH DELETE Alice");

    // Bob's FOLLOWS posting list must not contain Alice(1).
    let bob_follows_out = encode_adj_key_forward("FOLLOWS", NodeId::from_raw(2));
    let plist = engine.get(Partition::Adj, &bob_follows_out).expect("get");
    if let Some(bytes) = plist {
        let pl = PostingList::from_bytes(&bytes).expect("decode");
        assert!(
            !pl.contains(1),
            "Bob's FOLLOWS must not contain Alice after delete"
        );
    }

    // Carol's LIKES incoming posting list must not contain Alice(1).
    let carol_likes_in = encode_adj_key_reverse("LIKES", NodeId::from_raw(3));
    let plist = engine.get(Partition::Adj, &carol_likes_in).expect("get");
    if let Some(bytes) = plist {
        let pl = PostingList::from_bytes(&bytes).expect("decode");
        assert!(
            !pl.contains(1),
            "Carol's LIKES-in must not contain Alice after delete"
        );
    }

    // Bob-[FOLLOWS]->Carol edge must be untouched.
    let bob_carol = encode_adj_key_forward("FOLLOWS", NodeId::from_raw(2));
    let plist = engine.get(Partition::Adj, &bob_carol).expect("get");
    if let Some(bytes) = plist {
        let pl = PostingList::from_bytes(&bytes).expect("decode");
        assert!(pl.contains(3), "Bob's FOLLOWS must still contain Carol(3)");
    }
}

/// Relationships of one pair are told apart as they are looked up: joining a
/// set of them to itself by the name costs a comparison or so each, not one
/// with every other.
#[test]
fn versions_of_one_pair_join_without_comparing_all() {
    const VERSIONS: i64 = 512;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let versions: Vec<Row> = (0..VERSIONS)
        .map(|n| {
            Row::from([
                ("r".to_string(), Value::String("CITES".into())),
                ("r.__type__".to_string(), Value::String("CITES".into())),
                ("r.__src__".to_string(), Value::Int(1)),
                ("r.__tgt__".to_string(), Value::Int(2)),
                ("r.n".to_string(), Value::Int(n)),
            ])
        })
        .collect();
    let mut shared = SharedNames {
        names: vec!["r"],
        edges: EdgeIdentities::default(),
    };
    shared
        .edges
        .discriminators
        .insert("CITES".to_string(), Some("n".to_string()));

    let before = ctx.budget.work_done();
    let joined = join_by_shared_names(versions.clone(), &versions, &mut shared, None, &mut ctx)
        .expect("join");
    assert_eq!(joined, versions);
    let work = ctx.budget.work_done() - before;
    assert!(work <= 8 * VERSIONS as u64, "{work} for {VERSIONS} rows");
}

/// The rows a pattern is joined to give each node of its scan once, with the
/// far nodes all rows of that node agree on. A row that binds one of them to
/// no node asks for none: it joins nothing the pattern gives.
#[test]
fn bound_scans_hold_each_node_once_with_what_its_rows_agree_on() {
    let row = |a: Value, h: Value| Row::from([("a".to_string(), a), ("h".to_string(), h)]);
    let rows = [
        row(Value::Int(1), Value::Int(5)),
        row(Value::Int(1), Value::Int(6)),
        row(Value::Int(2), Value::Null),
        row(Value::Null, Value::Int(5)),
        row(Value::Int(3), Value::Int(5)),
        row(Value::Int(3), Value::Int(5)),
        Row::from([("a".to_string(), Value::Int(4))]),
    ];
    let (variable, far) = ("a".to_string(), "h".to_string());
    let scans = |reached| {
        [crate::planner::builder::BoundStart {
            variable: &variable,
            reached,
        }]
    };
    let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
    let mut held = budget.empty_charge();

    let bound = bind_scans(&scans(vec![&far]), &rows, &mut held, &budget).expect("bind");
    let far_node = Row::from([("h".to_string(), Value::Int(5))]);
    assert_eq!(bound[0].starts, vec![(1, Row::new()), (3, far_node)]);
    // Four slots of the list and the far node kept, its name and its value:
    // the one the rows of node 1 do not agree on is paid for no longer.
    let slots = 4 * core::mem::size_of::<(i64, Row)>() as u64;
    let kept = bound[0].starts.iter().flat_map(|(_, reached)| reached);
    let entries: u64 = kept
        .map(|(name, far)| coordinode_core::graph::types::map_entry_bytes(name) + far.held_bytes())
        .sum();
    assert_eq!(held.bytes(), slots + entries);

    let bound = bind_scans(&scans(vec![]), &rows, &mut held, &budget).expect("bind");
    let nodes: Vec<i64> = bound[0].starts.iter().map(|(id, _)| *id).collect();
    assert_eq!(nodes, [1, 2, 3, 4]);

    let small = coordinode_core::budget::QueryBudget::new(16);
    let refused = bind_scans(&scans(vec![]), &rows, &mut small.empty_charge(), &small);
    assert!(matches!(
        refused.err(),
        Some(ExecutionError::Budget(
            coordinode_core::budget::BudgetStop::Memory { .. }
        ))
    ));
}

/// A scan of the nodes other rows bind pays for the rows it gives and for the
/// one list they are in. Bug prevented: every node was read into a list of
/// its own, whose slot stayed charged for the statement after the list was
/// gone, and a far node put in a row was paid for without its value. The two
/// errors offset each other, so rows without a far node are checked as well.
#[test]
fn a_scan_of_bound_nodes_pays_for_one_list() {
    use coordinode_core::budget::QueryBudget;
    const NODES: u64 = 1000;
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    for id in 1..=NODES {
        let props = [("k", Value::Int(id as i64))];
        insert_node(&engine, 1, id, "P", &props, &mut interner);
    }
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let (variable, labels) = ("a".to_string(), ["P".to_string()]);
    let far_node = Row::from([("h".to_string(), Value::Int(5))]);
    let scanned = [Row::new(), far_node].map(|far| {
        // One of them is not there: it gives no row.
        ctx.bound_scans = vec![BoundScan {
            place: variable.as_ptr().addr(),
            starts: (1..=NODES as i64 + 1).map(|id| (id, far.clone())).collect(),
        }];
        ctx.budget = Arc::new(QueryBudget::new(64 << 20));
        let rows = scan_bound_nodes::<()>(&variable, &labels, &[], &mut ctx)
            .expect("scan")
            .expect("bound");
        assert_eq!(rows.len(), NODES as usize);
        assert!(rows.iter().all(|row| row.get("h") == far.get("h")));
        let held = rows
            .iter()
            .map(crate::executor::row::row_held_bytes)
            .sum::<u64>()
            + list_bytes::<Row>(rows.capacity());
        (ctx.budget.memory_used(), held, far, rows)
    });
    let [charged, held] = [
        scanned.each_ref().map(|(charged, ..)| *charged),
        scanned.each_ref().map(|(_, held, ..)| *held),
    ];
    assert_eq!(charged, held, "without a far node and with one");

    // Room for that and for building one row, not for a slot more a node.
    let spare = 4096;
    for (_, held, far, rows) in scanned {
        assert!(spare < list_bytes::<Row>(rows.len()));
        ctx.bound_scans[0].starts = (1..=NODES as i64 + 1).map(|id| (id, far.clone())).collect();
        ctx.budget = Arc::new(QueryBudget::new(held + spare));
        let again = scan_bound_nodes::<()>(&variable, &labels, &[], &mut ctx).expect("fits");
        assert_eq!(again, Some(rows));
    }
}

// ── Correlated OPTIONAL MATCH detection ────────────────────────────

#[test]
fn needs_correlated_non_correlated() {
    // OPTIONAL MATCH (a)-[:KNOWS]->(b) — right side introduces a, b.
    // Filter predicate only references b.age (right-side variable).
    // → NOT correlated.
    let right = LogicalOp::Filter {
        input: Box::new(LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["Person".into()],
                property_filters: vec![],
            }),
            source: "a".into(),
            edge_types: vec!["KNOWS".into()],
            target_variable: "b".into(),
            target_labels: vec![],
            edge_variable: None,
            direction: Direction::Outgoing,
            length: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        }),
        predicate: nx(Expr::BinaryOp {
            left: Box::new(Expr::PropertyAccess {
                expr: Box::new(Expr::Variable("b".into())),
                property: "age".into(),
            }),
            op: BinaryOperator::Gt,
            right: Box::new(Expr::Literal(Literal::Int(30))),
        }),
    };
    assert!(
        !super::needs_correlated_execution(&right),
        "b.age > 30 references only right-side variable b"
    );
}

#[test]
fn needs_correlated_yes_cross_scope() {
    // OPTIONAL MATCH (b:Person) WHERE b.age > a.age
    // Right side introduces "b". Predicate references "a" (not introduced).
    // → IS correlated.
    let right = LogicalOp::Filter {
        input: Box::new(LogicalOp::NodeScan {
            variable: "b".into(),
            labels: vec!["Person".into()],
            property_filters: vec![],
        }),
        predicate: nx(Expr::BinaryOp {
            left: Box::new(Expr::PropertyAccess {
                expr: Box::new(Expr::Variable("b".into())),
                property: "age".into(),
            }),
            op: BinaryOperator::Gt,
            right: Box::new(Expr::PropertyAccess {
                expr: Box::new(Expr::Variable("a".into())),
                property: "age".into(),
            }),
        }),
    };
    assert!(
        super::needs_correlated_execution(&right),
        "a.age references left-scope variable a"
    );
}

/// A branch is run again for each outer row when a `text_match` of it reads a
/// node bound outside, and not for the private column its answers are in.
#[test]
fn a_text_match_correlates_by_the_node_it_reads() {
    for (condition, correlated) in [
        ("NOT text_match(n.title, 'rust')", false),
        ("text_match(n.title, 'rust') OR n.pinned = true", false),
        ("text_match(n.title, 'rust')", false),
        ("NOT text_match(a.title, 'rust')", true),
        ("text_match(a.title, 'rust')", true),
    ] {
        let query = format!("MATCH (a:Paper) OPTIONAL MATCH (n:Paper) WHERE {condition} RETURN n");
        let ast = crate::cypher::parse(&query).unwrap();
        let plan = crate::planner::build_logical_plan(&ast).unwrap();
        let LogicalOp::Project { input, .. } = &plan.root else {
            panic!("a projection: {:?}", plan.root);
        };
        let LogicalOp::LeftOuterJoin { right, .. } = input.as_ref() else {
            panic!("an optional branch: {input:?}");
        };
        assert_eq!(
            super::needs_correlated_execution(right),
            correlated,
            "{condition}"
        );
    }
}

#[test]
fn needs_correlated_no_filter() {
    // OPTIONAL MATCH (a)-[:KNOWS]->(b) — no filter at all.
    // → NOT correlated.
    let right = LogicalOp::Traverse {
        input: Box::new(LogicalOp::NodeScan {
            variable: "a".into(),
            labels: vec!["Person".into()],
            property_filters: vec![],
        }),
        source: "a".into(),
        edge_types: vec!["KNOWS".into()],
        target_variable: "b".into(),
        target_labels: vec![],
        edge_variable: None,
        direction: Direction::Outgoing,
        length: None,
        target_filters: vec![],
        edge_filters: vec![],
        temporal_filter: None,
        path_variable: None,
        repeat_guard: Default::default(),
    };
    assert!(
        !super::needs_correlated_execution(&right),
        "no filter = no correlation"
    );
}

#[test]
fn collect_expr_vars_covers_in_and_is_null() {
    // Verify collect_expr_vars extracts variables from In and IsNull.
    let expr = Expr::In {
        expr: Box::new(Expr::Variable("x".into())),
        list: Box::new(Expr::List(vec![Expr::Variable("y".into())])),
    };
    let mut vars = Vec::new();
    super::collect_expr_vars(&nx(expr), &mut vars);
    assert!(vars.contains(&"x".to_string()));
    assert!(vars.contains(&"y".to_string()));

    let expr2 = Expr::IsNull {
        expr: Box::new(Expr::Variable("z".into())),
        negated: false,
    };
    let mut vars2 = Vec::new();
    super::collect_expr_vars(&nx(expr2), &mut vars2);
    assert!(vars2.contains(&"z".to_string()));
}

#[test]
fn collect_expr_vars_covers_string_match() {
    let expr = Expr::StringMatch {
        expr: Box::new(Expr::Variable("a".into())),
        op: crate::cypher::ast::StringOp::StartsWith,
        pattern: Box::new(Expr::Variable("b".into())),
    };
    let mut vars = Vec::new();
    super::collect_expr_vars(&nx(expr), &mut vars);
    assert!(vars.contains(&"a".to_string()));
    assert!(vars.contains(&"b".to_string()));
}

// -- Parallel path OCC read-set tracking --

#[test]
fn parallel_traversal_leaves_no_occ_scope() {
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open with oracle");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);

    // Hub node with 10 targets (threshold=5 triggers parallel)
    insert_node(
        &engine,
        1,
        1,
        "User",
        &[("name", Value::String("Hub".into()))],
        &mut interner,
    );
    for i in 2..=11u64 {
        insert_node(
            &engine,
            1,
            i,
            "User",
            &[("name", Value::String(format!("T{i}")))],
            &mut interner,
        );
        insert_edge(&engine, "FOLLOWS", 1, i);
    }

    // Allocate a read timestamp and take a snapshot
    let read_ts = oracle.next();
    let snap = engine.snapshot_at(read_ts.as_raw());

    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = read_ts;
    ctx.mvcc_snapshot = snap;
    ctx.adaptive.parallel_threshold = 5; // trigger parallel on 10 edges

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Hub".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["FOLLOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: None,
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 10, "should return all 10 targets");

    // Verify parallel was triggered
    assert!(
        ctx.warnings.iter().any(|w| w.contains("parallel")),
        "expected parallel activation, got: {:?}",
        ctx.warnings,
    );

    // No OCC scope materialises: reads are not conflict-tracked at the
    // default level, sequential or parallel alike. This test asserted the
    // opposite while the engine validated read sets; it now pins the absence,
    // because the collection it used to verify was per-row work (a key copy
    // into a mutex-guarded set) feeding a check that no mainstream engine's
    // default performs. FOR UPDATE and the serializable level re-enable
    // tracking selectively when they land, with their own tests.
    assert!(
        ctx.txn.occ_scope().is_none(),
        "a plain traversal must not materialise an OCC scope",
    );
}

#[test]
fn ensure_occ_scope_idempotent_in_mvcc_mode() {
    // ensure_occ_scope must create scope exactly once per
    // transaction and return the same handle on subsequent
    // calls — otherwise tracked keys collected before the
    // second call would be lost.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open with oracle");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();

    // First call materialises the scope and tracks one key.
    {
        let scope = ctx.ensure_occ_scope().expect("MVCC mode → Some");
        scope.track(Partition::Node, b"k1");
    }
    // Second call returns the SAME scope — k1 is still tracked.
    let scope = ctx.ensure_occ_scope().expect("still Some");
    assert!(scope.contains(Partition::Node, b"k1"));
    scope.track(Partition::Node, b"k2");
    assert_eq!(scope.tracked_count(), 2);
}

#[test]
fn mvcc_get_node_temporal_leaves_no_occ_scope() {
    // Reads are not conflict-tracked at the default level, temporal reads
    // included. The 25-byte-vs-16-byte key precision this asserted on the
    // read side lives on the WRITE side (temporal writes buffer under
    // per-version keys, so different versions never write-write conflict).
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let id = NodeId::from_raw(77);
    // Seed a temporal version so the read returns Some, via the
    // typed Layer-4 `put_temporal` (raw-encoder-free fixture).
    let rec = NodeRecord::new(bind(&engine, "E"));
    seed_node_temporal(&engine, 0, id, 1234567890, &rec);

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();

    let _ = ctx
        .mvcc_get_node_temporal(0, id, 1234567890)
        .expect("get")
        .expect("Some");

    assert!(
        ctx.txn.occ_scope().is_none(),
        "a temporal node read must not materialise an OCC scope",
    );
}

/// The state a temporal node's timeline holds at an instant comes with the
/// charge of its record: the returned charge pays for the chosen record for
/// as long as the caller holds it, the version not chosen and the list of
/// versions are given back once the state is chosen, and dropping the charge
/// returns the rest. A state with no live record comes with nothing charged.
#[test]
fn a_temporal_state_comes_with_its_records_charge() {
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let id = NodeId::from_raw(77);
    let mut first = NodeRecord::new(bind(&engine, "E"));
    first.set(1, Value::String("f".repeat(64 << 10)));
    let mut second = NodeRecord::new(bind(&engine, "E"));
    second.set(1, Value::String("s".repeat(16 << 10)));
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    seed_node_temporal(&engine, ctx.shard_id, id, 100, &first);
    seed_node_temporal(&engine, ctx.shard_id, id, 200, &second);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();

    let budget = coordinode_core::budget::QueryBudget::new(1 << 30);
    let (state, charge) = ctx
        .temporal_node_state_charged(id, 150, &budget)
        .expect("state");
    let crate::executor::temporal_read::StateAt::Positive { record, .. } = &state else {
        panic!("the first version holds at 150: {state:?}");
    };
    assert_eq!(record, &first);
    assert_eq!(
        charge.bytes(),
        record.held_bytes(),
        "it pays for the record"
    );
    assert_eq!(
        budget.memory_used(),
        charge.bytes(),
        "the version not chosen and the list went back"
    );
    drop(charge);
    assert_eq!(
        budget.memory_used(),
        0,
        "the rest went back with the charge"
    );

    let (before, nothing) = ctx
        .temporal_node_state_charged(id, 50, &budget)
        .expect("state");
    assert!(before.positive().is_none(), "no version holds at 50");
    assert_eq!(nothing.bytes(), 0);
    assert_eq!(budget.memory_used(), 0);
}

/// Wait until the storage maintenance has counted the copies `engine`'s
/// namespace held at its open: no copy is kept before that.
fn wait_copies_counted(engine: &StorageEngine) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        // The look and the request under one hold of the book, as a fill
        // makes them: the count cannot finish between them, so a count
        // already done is never asked for again (that would set the
        // maintenance taking the book, and a fill that follows would skip
        // its copy). The book is let go before the wait; held by the
        // maintenance, it is looked at again on the next round.
        if let Some(book) = engine.try_copy_book().expect("bound") {
            if *book.counting() == coordinode_storage::engine::copy_book::Counting::Done {
                return;
            }
            engine.request_copy_count().expect("bound");
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the stored copies were never counted"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// A copy of a temporal state covers only the version it was read from. Two
/// adjacent versions holding the same observable state (they differ only in
/// their valid end) are one logical piece, but a read inside the second must
/// still answer the second version: its start and its whole record, as the
/// timeline gives them with no copy at all. A copy filled by a read inside
/// the first version must not answer for the second.
#[test]
fn a_copy_answers_only_for_the_version_it_was_read_from() {
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let id = NodeId::from_raw(78);
    let mut interner = FieldInterner::new();
    let valid_to = interner.intern("valid_to");
    let mut first = NodeRecord::new(bind(&engine, "E"));
    first.set(valid_to, Value::Int(20));
    let mut second = NodeRecord::new(bind(&engine, "E"));
    second.set(valid_to, Value::Int(30));
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    seed_node_temporal(&engine, ctx.shard_id, id, 10, &first);
    seed_node_temporal(&engine, ctx.shard_id, id, 20, &second);
    ctx.mvcc_oracle = Some(&oracle);
    assert!(engine.temporal_node_copies(), "copies are on by default");
    let copy_key = coordinode_core::graph::node::encode_node_key(ctx.shard_id, id);
    let stored_copy = || {
        let bytes = engine
            .get(Partition::Node, &copy_key)
            .expect("get")
            .expect("a copy is kept");
        coordinode_core::graph::node_history::NodeCopy::decode(&bytes).expect("a copy")
    };

    // Each read is its own command with its own snapshot, so a copy one
    // leaves is visible to the next. Copies are kept once the store's own
    // copies are counted.
    wait_copies_counted(&engine);
    let budget = coordinode_core::budget::QueryBudget::new(1 << 30);
    ctx.refresh_read_snapshot();
    let (at_15, _) = ctx
        .temporal_node_state_charged(id, 15, &budget)
        .expect("state at 15");
    assert_eq!(
        at_15.positive(),
        Some((10, first.clone())),
        "the first version holds at 15"
    );
    let copy = stored_copy();
    assert_eq!(
        (copy.from, copy.until, copy.base),
        (Some(10), Some(20), 10),
        "the copy covers the first version only"
    );
    assert_eq!(
        NodeRecord::from_msgpack(&copy.record).expect("record"),
        first
    );

    // Twice at 25: once past the copy the read at 15 left, once served by
    // the copy the first read at 25 left.
    for round in 0..2 {
        ctx.refresh_read_snapshot();
        let (at_25, _) = ctx
            .temporal_node_state_charged(id, 25, &budget)
            .expect("state at 25");
        assert_eq!(
            at_25.positive(),
            Some((20, second.clone())),
            "round {round}: the second version's start and record hold at 25"
        );
        let copy = stored_copy();
        assert_eq!(
            (copy.from, copy.until, copy.base),
            (Some(20), Some(30), 20),
            "round {round}: the copy now covers the second version"
        );
    }
    let reader = coordinode_storage::engine::transaction::Transaction::begin(
        &engine,
        Some(&oracle),
        oracle.next(),
    );
    assert!(
        matches!(
            coordinode_modality::node::copy::read(&reader, ctx.shard_id, id, 25).expect("read"),
            coordinode_modality::node::copy::CopyRead::Hit { base: 20, .. }
        ),
        "a later read at 25 is served by the copy"
    );
}

/// Reopened with copies off, a store answers temporal reads from the
/// timeline alone: a copy kept while copies were on, even one a later
/// correction made stale, is neither served, dropped nor rewritten.
#[test]
fn with_copies_off_a_reopened_store_reads_the_timeline_and_leaves_copies_alone() {
    use coordinode_storage::engine::config::StorageConfig;
    let dir = tempfile::tempdir().expect("tempdir");
    let config = |copies: bool| {
        let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        config.temporal_node_copies = copies;
        config
    };
    let id = NodeId::from_raw(79);
    let budget = coordinode_core::budget::QueryBudget::new(1 << 30);
    let copy_key;
    let copy_bytes;
    let shard;
    {
        let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
        let engine = StorageEngine::open_with_oracle(&config(true), oracle.clone()).expect("open");
        let mut interner = FieldInterner::new();
        let allocator = NodeIdAllocator::new(0);
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        shard = ctx.shard_id;
        seed_node_temporal(
            &engine,
            shard,
            id,
            10,
            &NodeRecord::new(bind(&engine, "Old")),
        );
        ctx.mvcc_oracle = Some(&oracle);
        wait_copies_counted(&engine);
        // A read command with its own snapshot: a copy needs one.
        ctx.refresh_read_snapshot();
        ctx.temporal_node_state_charged(id, 15, &budget)
            .expect("read fills a copy");
        copy_key = coordinode_core::graph::node::encode_node_key(shard, id);
        copy_bytes = engine
            .get(Partition::Node, &copy_key)
            .expect("get")
            .expect("a copy was kept");
        assert!(coordinode_core::graph::node_history::is_node_copy(
            &copy_bytes
        ));
        // A correction of the same version, committed after the fill: the
        // copy is stale from here on.
        {
            use coordinode_core::txn::write_concern::WriteConcern;
            use coordinode_modality::{LocalNodeStore, NodeStore as _};
            use coordinode_storage::engine::transaction::{CommitContext, Transaction};
            let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
            LocalNodeStore
                .put_temporal(
                    &mut txn,
                    shard,
                    id,
                    10,
                    coordinode_modality::VersionState::new(
                        &NodeRecord::new(bind(&engine, "New")),
                        Default::default(),
                    ),
                    coordinode_core::graph::node_history::HistoryLayout::Entity,
                )
                .expect("correction");
            let wc = WriteConcern::majority();
            txn.commit(&CommitContext {
                write_concern: &wc,
                pipeline: None,
                id_gen: None,
            })
            .expect("commit correction");
            let reader = Transaction::begin(&engine, Some(&oracle), oracle.next());
            assert!(
                matches!(
                    coordinode_modality::node::copy::read(&reader, shard, id, 15)
                        .expect("copy read"),
                    coordinode_modality::node::copy::CopyRead::Stale
                ),
                "the correction made the copy stale"
            );
        }
    }

    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(1_000)));
    let engine = StorageEngine::open_with_oracle(&config(false), oracle.clone()).expect("reopen");
    assert!(!engine.temporal_node_copies());
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    // With a snapshot, as a copy would need: none is still read or built.
    ctx.refresh_read_snapshot();
    let (state, _) = ctx
        .temporal_node_state_charged(id, 15, &budget)
        .expect("state");
    let (base, record) = state.positive().expect("a live state at 15");
    assert_eq!(base, 10);
    assert_eq!(
        record.primary_label(),
        Some(bind(&engine, "New")),
        "the corrected state, from the timeline"
    );
    assert_eq!(
        engine
            .get(Partition::Node, &copy_key)
            .expect("get")
            .as_deref(),
        Some(&copy_bytes[..]),
        "the stale copy is left as it was"
    );
}

/// The row a read by node id builds is charged entry by entry before each
/// copy is made: a budget the copy of a large property does not fit refuses
/// that copy itself (the refusal asks for exactly that column), not the
/// finished row afterwards. A row kept stays charged for the statement at
/// exactly what it holds, its list slot included; a row an inline filter
/// rejects leaves nothing charged.
#[test]
fn a_node_row_read_by_id_is_charged_before_its_copies() {
    use crate::executor::row::{column_entry_bytes, row_held_bytes};
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use std::sync::Arc;
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let name_field = interner.intern("name");
    let tag_field = interner.intern("tag");
    let allocator = NodeIdAllocator::new(0);
    let large = 1 << 20;
    let mut record = NodeRecord::new(bind(&engine, "P"));
    record.set(name_field, Value::String("n".repeat(large)));
    record.set(tag_field, Value::String("t".into()));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let id = NodeId::from_raw(91);
    seed_node_record(&engine, ctx.shard_id, id, &record);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    let labels = ["P".to_string()];

    // Room for the record's own read and the small columns, not for a
    // second copy of the name.
    ctx.budget = Arc::new(QueryBudget::new(large as u64 / 2));
    let refused = scan_by_node_id("n", &labels, 91, &[], &mut ctx);
    let name_entry =
        column_entry_bytes("n", "name") + Value::String("n".repeat(large)).held_bytes();
    match refused {
        Err(ExecutionError::Budget(BudgetStop::Memory { requested, .. })) => assert_eq!(
            requested, name_entry,
            "the refusal asks for the copy of the name, before it is made"
        ),
        other => panic!("the copy of the name does not fit: {other:?}"),
    }
    assert_eq!(ctx.budget.memory_used(), 0, "nothing stays charged");

    ctx.budget = Arc::new(QueryBudget::new(64 << 20));
    let rows = scan_by_node_id("n", &labels, 91, &[], &mut ctx).expect("fits");
    let [row] = rows.as_slice() else {
        panic!("one row: {rows:?}");
    };
    assert_eq!(
        ctx.budget.memory_used(),
        row_held_bytes(row) + core::mem::size_of::<Row>() as u64,
        "the row and its list slot stay charged for the statement"
    );

    ctx.budget = Arc::new(QueryBudget::new(64 << 20));
    let filter = [(
        "tag".to_string(),
        crate::plan::expr::Expr::Literal(Value::String("other".into())),
    )];
    let none = scan_by_node_id("n", &labels, 91, &filter, &mut ctx).expect("filtered");
    assert!(none.is_empty());
    assert_eq!(
        ctx.budget.memory_used(),
        0,
        "a row the filter rejects leaves nothing charged"
    );
}

/// An inline filter naming a binding of the outer row compares with it in
/// place: a budget that holds the node's row but not a copy of a large outer
/// row lets the filter through. A filter computed from the outer row is
/// evaluated over a copy charged while it runs: refused against that budget,
/// given back under an ample one.
#[test]
fn an_inline_filter_reads_the_outer_row_in_place() {
    use coordinode_core::budget::QueryBudget;
    use std::sync::Arc;
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let tag_field = interner.intern("tag");
    let allocator = NodeIdAllocator::new(0);
    let mut record = NodeRecord::new(bind(&engine, "P"));
    record.set(tag_field, Value::String("t".into()));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    seed_node_record(&engine, ctx.shard_id, NodeId::from_raw(5), &record);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    let mut outer = Row::new();
    outer.insert("e".into(), Value::String("t".into()));
    outer.insert("big".into(), Value::String("b".repeat(1 << 20)));
    ctx.correlated_row = Some(outer);
    let labels = ["P".to_string()];
    let by_binding = [(
        "tag".to_string(),
        crate::plan::expr::Expr::Variable("e".into()),
    )];
    let computed = [(
        "tag".to_string(),
        crate::plan::expr::Expr::Parameter("p".into()),
    )];

    ctx.budget = Arc::new(QueryBudget::new(256 << 10));
    let rows = scan_by_node_id("n", &labels, 5, &by_binding, &mut ctx).expect("in place");
    assert_eq!(rows.len(), 1, "the binding matches the tag");

    ctx.budget = Arc::new(QueryBudget::new(256 << 10));
    let refused = scan_by_node_id("n", &labels, 5, &computed, &mut ctx);
    assert!(
        matches!(refused, Err(ExecutionError::Budget(_))),
        "the copy of the outer row does not fit: {refused:?}"
    );
    assert_eq!(ctx.budget.memory_used(), 0, "nothing stays charged");

    ctx.budget = Arc::new(QueryBudget::new(64 << 20));
    let none = scan_by_node_id("n", &labels, 5, &computed, &mut ctx).expect("evaluated");
    assert!(none.is_empty(), "an unbound parameter is null");
    assert_eq!(ctx.budget.memory_used(), 0, "the copy went back");
}

/// Inline filters are judged in their order whatever their form: a computed
/// filter failing before a literal that does not match fails the read, and
/// a literal that does not match before a failing computed filter ends the
/// read first, as evaluating every filter over the extended row did.
#[test]
fn inline_filters_keep_their_order() {
    use crate::plan::expr::{BinOp, Expr};
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let tag_field = interner.intern("tag");
    let allocator = NodeIdAllocator::new(0);
    let mut record = NodeRecord::new(bind(&engine, "P"));
    record.set(tag_field, Value::String("t".into()));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    seed_node_record(&engine, ctx.shard_id, NodeId::from_raw(5), &record);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    let labels = ["P".to_string()];
    let failing = (
        "tag".to_string(),
        Expr::Binary {
            left: Box::new(Expr::Literal(Value::Int(1))),
            op: BinOp::Div,
            right: Box::new(Expr::Literal(Value::Int(0))),
        },
    );
    let other = ("tag".to_string(), Expr::Literal(Value::String("o".into())));

    let failed = scan_by_node_id("n", &labels, 5, &[failing.clone(), other.clone()], &mut ctx);
    assert!(
        matches!(failed, Err(ExecutionError::Arithmetic(_))),
        "the computed filter comes first: {failed:?}"
    );
    let rejected = scan_by_node_id("n", &labels, 5, &[other, failing], &mut ctx);
    assert!(
        matches!(&rejected, Ok(rows) if rows.is_empty()),
        "the literal comes first: {rejected:?}"
    );
    assert_eq!(ctx.budget.memory_used(), 0);
}

/// A filter value named in place is the value the evaluator gives over the
/// node's row extended over the outer one: a column of either row, the node's
/// winning over the outer's, a key of a map bound in either, a missing column
/// or key or binding as null. A key of a document is left to the evaluator.
#[test]
fn a_named_filter_value_is_what_the_evaluator_gives() {
    use crate::plan::expr::Expr;
    let mut row = Row::new();
    row.insert("n".into(), Value::Int(1));
    row.insert("n.a".into(), Value::String("local".into()));
    row.insert("both.k".into(), Value::Int(10));
    let mut map = std::collections::BTreeMap::new();
    map.insert("x".to_string(), Value::Int(7));
    let mut outer = Row::new();
    outer.insert("e".into(), Value::String("outer".into()));
    outer.insert("e.c".into(), Value::Int(3));
    outer.insert("both.k".into(), Value::Int(20));
    outer.insert("m".into(), Value::Map(map));
    outer.insert(
        "d".into(),
        Value::Document(rmpv::Value::Map(vec![(
            rmpv::Value::from("x"),
            rmpv::Value::from(9),
        )])),
    );
    let mut extended = outer.clone();
    extended.extend(row.clone());
    let property = |var: &str, key: &str| Expr::Property {
        base: Box::new(Expr::Variable(var.into())),
        key: key.into(),
    };
    for expr in [
        Expr::Literal(Value::Int(5)),
        Expr::Variable("n".into()),
        Expr::Variable("e".into()),
        Expr::Variable("missing".into()),
        property("n", "a"),
        property("e", "c"),
        property("both", "k"),
        property("m", "x"),
        property("m", "y"),
        property("e", "nothing"),
        property("missing", "k"),
    ] {
        let named = named_value(&expr, &row, Some(&outer)).cloned();
        let evaluated = eval_neutral(&expr, &extended).expect("evaluates");
        assert_eq!(named, Some(evaluated), "{expr:?}");
    }
    let in_document = property("d", "x");
    assert_eq!(named_value(&in_document, &row, Some(&outer)), None);
    assert_eq!(
        eval_neutral(&in_document, &extended).expect("evaluates"),
        Value::Int(9)
    );
}

/// A clone's properties are charged before they are copied: their names and
/// the list holding them, not only their values. A source of many long names
/// and small values is refused against a budget its values fit and its names
/// do not; under an ample budget the charge covers everything the list
/// holds, the clone's own `valid_from` included.
#[test]
fn a_clone_charges_its_property_names_and_list() {
    use coordinode_core::budget::QueryBudget;
    let mut interner = FieldInterner::new();
    let mut source = NodeRecord::new(LabelId::new(1).expect("a label id"));
    for i in 0..2_000 {
        let name = format!("{i:0>1000}");
        source.set(interner.intern(&name), Value::Int(i));
    }
    let names = 2_000 * 1_000;

    let small = QueryBudget::new(names / 2);
    let mut copies = small.empty_charge();
    let refused = clone_properties(&source, &interner, true, Some(7), &mut copies);
    assert!(
        matches!(refused, Err(ExecutionError::Budget(_))),
        "the names do not fit: {:?}",
        refused.map(|p| p.len())
    );
    drop(copies);
    assert_eq!(small.memory_used(), 0);

    let ample = QueryBudget::new(64 << 20);
    let mut copies = ample.empty_charge();
    let props = clone_properties(&source, &interner, true, Some(7), &mut copies).expect("fits");
    assert_eq!(props.len(), 2_001);
    let held = (props.capacity() * core::mem::size_of::<(String, crate::plan::expr::Expr)>())
        as u64
        + props
            .iter()
            .map(|(name, expr)| {
                let heap = match expr {
                    crate::plan::expr::Expr::Literal(v) => {
                        v.held_bytes() - core::mem::size_of::<Value>() as u64
                    }
                    other => panic!("a literal: {other:?}"),
                };
                name.capacity() as u64 + heap
            })
            .sum::<u64>();
    assert_eq!(copies.bytes(), held, "it pays for exactly what it holds");
    drop(copies);
    assert_eq!(ample.memory_used(), 0);

    // A budget of exactly what the copies hold takes them: a value's inline
    // part, already in its list slot, is not charged twice.
    let exact = QueryBudget::new(held);
    let mut copies = exact.empty_charge();
    clone_properties(&source, &interner, true, Some(7), &mut copies).expect("exactly fits");
}

#[test]
fn mvcc_put_node_temporal_does_not_track_in_occ_scope() {
    // Symmetric to mvcc_put_node_does_not_track: pure temporal write
    // must NOT enter the OCC scope (RYOW for own writes — never
    // self-conflict).
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();

    let id = NodeId::from_raw(88);
    ctx.mvcc_put_node_temporal(0, id, 1000, &NodeRecord::new(bind(&engine, "E")))
        .expect("put");
    match ctx.txn.occ_scope() {
        None => { /* fine — no scope materialised on pure write */ }
        Some(scope) => assert!(
            !scope.contains_node_temporal(0, id, 1000),
            "pure temporal write must NOT enter OCC scope",
        ),
    }
}

#[test]
fn mvcc_get_node_temporal_decode_error_surfaces() {
    // Corrupt bytes at a temporal key → ExecutionError::Serialization
    // with valid_from_ms in the diagnostic, not panic.
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
    )
    .expect("open");
    let id = NodeId::from_raw(66);
    let key = coordinode_core::graph::node::encode_temporal_node_key(0, id, 4242);
    engine
        .put(Partition::NodeHistory, &key, b"definitely-not-msgpack")
        .expect("seed");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let err = ctx
        .mvcc_get_node_temporal(0, id, 4242)
        .expect_err("must surface as error");
    match err {
        ExecutionError::Serialization(msg) => {
            assert!(msg.contains("66"), "diag has node id: {msg}");
            assert!(msg.contains("4242"), "diag has valid_from: {msg}");
        }
        other => panic!("wrong variant: {other:?}"),
    }
}

#[test]
fn mvcc_temporal_handles_negative_valid_from_ms() {
    // Pre-epoch timestamps (negative valid_from) MUST round-trip
    // through the helper — encode_valid_from_sortable uses XOR-flip
    // for sortable signed encoding. Guards against a regression that
    // would silently break pre-1970 historical data.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    let id = NodeId::from_raw(99);
    let pre_epoch = -1_577_836_800_000_i64; // ~1920
    let hist = bind(&engine, "Hist");
    let rec = NodeRecord::new(hist);
    ctx.mvcc_put_node_temporal(0, id, pre_epoch, &rec)
        .expect("put pre-epoch");
    let back = ctx
        .mvcc_get_node_temporal(0, id, pre_epoch)
        .expect("get")
        .expect("Some");
    assert_eq!(back.primary_label(), Some(hist));
}

#[test]
fn mvcc_get_edge_props_leaves_no_occ_scope() {
    // Reads are not conflict-tracked at the default level, typed edge-prop
    // reads included: an edge a transaction reads but does not write cannot
    // abort its commit. This asserted tracking while the engine validated
    // read sets; that strictness now belongs to the opt-in serializable
    // level and FOR UPDATE.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let src = NodeId::from_raw(1);
    let tgt = NodeId::from_raw(2);
    // Seed via the Layer-4 store. `EdgeProperties` and the
    // executor's `Vec<(field_id, Value)>` shape serialise to identical
    // bytes through the one canonical codec, so the executor reads this
    // fixture back verbatim.
    {
        use coordinode_core::graph::edge::EdgeProperties;
        use coordinode_core::txn::write_concern::WriteConcern;
        use coordinode_modality::{EdgeStore as _, LocalEdgeStore};
        use coordinode_storage::engine::transaction::{CommitContext, Transaction};
        let mut props = EdgeProperties::new();
        props.set(0, Value::Int(7));
        let read_ts = oracle.next();
        let mut txn = Transaction::begin(&engine, Some(&*oracle), read_ts);
        LocalEdgeStore
            .put_edge(&mut txn, "REL", src, tgt, Some(&props))
            .expect("seed");
        let wc = WriteConcern::majority();
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: None,
            id_gen: None,
        };
        txn.commit(&ctx).expect("commit seed");
    }

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();

    let _ = ctx
        .mvcc_get_edge_props("REL", src, tgt)
        .expect("get")
        .expect("Some");

    assert!(
        ctx.txn.occ_scope().is_none(),
        "a typed edge-prop read must not materialise an OCC scope",
    );
}

#[test]
fn reading_an_edge_version_materialises_no_occ_scope() {
    // Temporal read must populate OCC with the per-version key,
    // NOT the non-temporal `(src, tgt)` key — otherwise concurrent
    // writers on a different version would falsely conflict (and
    // vice versa).
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let src = NodeId::from_raw(11);
    let tgt = NodeId::from_raw(22);
    // Seed a temporal edge version through the Layer-4 store (canonical
    // edgeprop codec — wire-identical to the executor).
    {
        use coordinode_core::graph::edge::EdgeProperties;
        use coordinode_core::txn::write_concern::WriteConcern;
        use coordinode_modality::{EdgeStore as _, LocalEdgeStore};
        use coordinode_storage::engine::transaction::{CommitContext, Transaction};
        let mut props = EdgeProperties::new();
        props.set(1, Value::String("v".into()));
        let read_ts = oracle.next();
        let mut txn = Transaction::begin(&engine, Some(&*oracle), read_ts);
        LocalEdgeStore
            .put_edge_temporal(&mut txn, "REL", src, tgt, 5000, &props)
            .expect("seed");
        let wc = WriteConcern::majority();
        let ctx = CommitContext {
            write_concern: &wc,
            pipeline: None,
            id_gen: None,
        };
        txn.commit(&ctx).expect("commit seed");
    }

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();

    let _ = ctx
        .mvcc_get_edge_instance("REL", src, tgt, &EdgeInstance::StartingAt(5000))
        .expect("get")
        .expect("Some");

    // A temporal read tracks nothing: reads are outside conflict detection at
    // the default level. The per-version-vs-short-key precision this test
    // used to assert on the READ side still matters, but it lives on the
    // WRITE side now (temporal writes buffer under per-version keys, so two
    // transactions on different versions never write-write conflict), which
    // the temporal write-path tests cover.
    assert!(
        ctx.txn.occ_scope().is_none(),
        "a temporal read must not materialise an OCC scope",
    );
}

#[test]
fn mvcc_put_edge_props_does_not_track_in_occ_scope() {
    // Symmetric invariant to the node-side test: a pure write
    // must NOT enter the OCC scope, otherwise the put + subsequent
    // same-txn read would self-conflict at commit.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();

    let src = NodeId::from_raw(33);
    let tgt = NodeId::from_raw(44);
    let payload: Vec<(u32, Value)> = vec![(2, Value::Bool(true))];
    ctx.mvcc_put_edge_props("REL", src, tgt, &payload)
        .expect("put");

    match ctx.txn.occ_scope() {
        None => { /* no scope materialised on pure write — fine */ }
        Some(scope) => assert!(
            !scope.contains_edge_props("REL", src, tgt),
            "pure edge-prop write must NOT enter OCC scope",
        ),
    }
}

#[test]
fn mvcc_get_edge_props_decode_error_surfaces() {
    // Corrupt bytes at the EdgeProp key surface as
    // ExecutionError::Serialization with the (edge_type, src, tgt)
    // diagnostic, not panic.
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
    )
    .expect("open");
    let src = NodeId::from_raw(55);
    let tgt = NodeId::from_raw(66);
    let ep_key = encode_edgeprop_key("REL", src, tgt);
    engine
        .put(Partition::EdgeProp, &ep_key, b"this-is-not-msgpack")
        .expect("seed garbage");

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let err = ctx
        .mvcc_get_edge_props("REL", src, tgt)
        .expect_err("garbage must surface as error");
    match err {
        ExecutionError::Serialization(msg) => {
            assert!(msg.contains("REL"), "diag has edge_type: {msg}");
            assert!(msg.contains("55"), "diag has src id: {msg}");
            assert!(msg.contains("66"), "diag has tgt id: {msg}");
        }
        other => panic!("wrong error variant: {other:?}"),
    }
}

#[test]
fn mvcc_delete_edge_instance_deletes_the_one_it_names() {
    // Deleting one instance must tombstone exactly its key: the record at
    // the pair's own key, and the version of another start or the edge of
    // another discriminator, survive.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let src = NodeId::from_raw(1);
    let tgt = NodeId::from_raw(2);
    let payload: Vec<(u32, Value)> = vec![(0, Value::Int(42))];

    let deleted = EdgeInstance::StartingAt(5000);
    let kept = [
        EdgeInstance::Sole,
        EdgeInstance::StartingAt(5001),
        EdgeInstance::IdentifiedBy(Value::Binary(vec![])),
    ];
    {
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        ctx.mvcc_oracle = Some(&oracle);
        ctx.mvcc_read_ts = oracle.next();
        ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();
        for instance in kept.iter().chain([&deleted]) {
            ctx.mvcc_put_edge_instance("REL", src, tgt, instance, &payload)
                .expect("put");
        }
        ctx.mvcc_flush().expect("flush seed");
    }
    {
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        ctx.mvcc_oracle = Some(&oracle);
        ctx.mvcc_read_ts = oracle.next();
        ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();
        ctx.mvcc_delete_edge_instance("REL", src, tgt, &deleted)
            .expect("delete");
        ctx.mvcc_flush().expect("flush delete");
    }
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let gone = ctx
        .mvcc_get_edge_instance("REL", src, tgt, &deleted)
        .expect("read");
    assert_eq!(gone, None, "the named one is deleted");
    for instance in &kept {
        let stored = ctx
            .mvcc_get_edge_instance("REL", src, tgt, instance)
            .expect("read");
        assert_eq!(stored.as_ref(), Some(&payload), "{instance:?} stays");
    }
}

#[test]
fn mvcc_get_edge_props_round_trip_through_put() {
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    let src = NodeId::from_raw(10);
    let tgt = NodeId::from_raw(20);
    let fid_weight = ctx.interner.intern("weight");
    let fid_label = ctx.interner.intern("label");
    let payload: Vec<(u32, Value)> = vec![
        (fid_weight, Value::Float(0.85)),
        (fid_label, Value::String("close-friend".into())),
    ];

    ctx.mvcc_put_edge_props("KNOWS", src, tgt, &payload)
        .expect("put");
    // RYOW read.
    let back = ctx
        .mvcc_get_edge_props("KNOWS", src, tgt)
        .expect("get")
        .expect("Some");
    assert_eq!(back.len(), 2);
    assert!(
        back.iter().any(|(fid, v)| *fid == fid_weight
            && matches!(v, Value::Float(f) if (*f - 0.85).abs() < 1e-9))
    );
    assert!(
        back.iter()
            .any(|(fid, v)| *fid == fid_label
                && matches!(v, Value::String(s) if s == "close-friend"))
    );

    // Reverse direction must NOT see the entry — key includes (src, tgt) order.
    let reverse = ctx.mvcc_get_edge_props("KNOWS", tgt, src).expect("rev");
    assert!(
        reverse.is_none(),
        "edge props keyed by (src, tgt) — reverse order is a distinct key",
    );
}

#[test]
fn mvcc_get_edge_props_missing_returns_none() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let res = ctx
        .mvcc_get_edge_props("NONE", NodeId::from_raw(1), NodeId::from_raw(2))
        .expect("get");
    assert!(res.is_none());
}

#[test]
fn upsert_on_match_concurrent_write_is_caught_by_layer3_occ() {
    // execute_merge has no byte-CAS pre-flight, so Layer-3 OCC must
    // catch the "concurrent writer modified a matched node between MATCH
    // and SET" scenario at commit time via has_write_after.
    //
    // Scenario: txn MATCH-reads node `k`, a sibling txn writes `k`, then the
    // original txn's ON MATCH SET writes `k` and flushes — a write-write
    // overlap, surfaced as ExecutionError::Conflict at commit.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    // Seed a node so the simulated MATCH read returns Some.
    let id = NodeId::from_raw(700);
    let user = bind(&engine, "U");
    let seed = NodeRecord::new(user);
    seed_node_record(&engine, 0, id, &seed);

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    // MATCH-phase read of the node the upsert matched.
    let _ = ctx.mvcc_get_node(0, id).expect("match read").expect("Some");

    // Concurrent writer modifies the same node out-of-band, stamping a fresh
    // seqno that is necessarily > mvcc_read_ts.
    let mut altered = NodeRecord::new(user);
    altered.set(ctx.interner.intern("name"), Value::String("Bob".into()));
    seed_node_record(&engine, 0, id, &altered);

    // ON MATCH SET writes the MATCHED node, which is what the production
    // MERGE flow does: the SET's target is the node the MATCH found. That
    // makes the race a write-write overlap, so the conflict survives the
    // move from read-set to write-set validation. (A SET that wrote only
    // unrelated keys would commit under the new model, as it does in every
    // mainstream engine; guarding read-then-elsewhere-write is FOR UPDATE's
    // job.)
    let mut updated = NodeRecord::new(user);
    updated.set(ctx.interner.intern("name"), Value::String("Carol".into()));
    ctx.mvcc_put_node(0, id, &updated).expect("on-match set");

    let err = ctx
        .mvcc_flush()
        .expect_err("flush must surface the write-write conflict on the matched node");
    match err {
        ExecutionError::Conflict(msg) => {
            assert!(msg.contains("conflict"), "conflict message expected: {msg}",);
        }
        other => panic!("expected ExecutionError::Conflict, got {other:?}"),
    }
}

#[test]
fn mvcc_put_node_either_dispatches_on_temporal_flag() {
    // The runtime-branching write must dispatch correctly:
    //   None         → 16-byte non-temporal key
    //   Some(vf)     → 25-byte temporal key
    // Cross-contamination (e.g. non-temporal write read as temporal)
    // would silently return wrong data — pin both paths.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    let id = NodeId::from_raw(150);
    let (nt_label, t_label) = (bind(&engine, "NT"), bind(&engine, "T"));
    let nt = NodeRecord::new(nt_label);
    let tmp = NodeRecord::new(t_label);
    // Write non-temporal at id; write temporal at same id, vf=5000.
    ctx.mvcc_put_node_either(0, id, None, &nt).expect("put nt");
    ctx.mvcc_put_node_either(0, id, Some(5000), &tmp)
        .expect("put t");

    // Non-temporal read must surface NT, not T.
    let read_nt = ctx.mvcc_get_node(0, id).expect("read nt").expect("Some");
    assert_eq!(read_nt.primary_label(), Some(nt_label));
    // Temporal read at vf=5000 surfaces T.
    let read_t = ctx
        .mvcc_get_node_temporal(0, id, 5000)
        .expect("read t")
        .expect("Some");
    assert_eq!(read_t.primary_label(), Some(t_label));
    // Temporal read at a vf we did not write to is None.
    let read_miss = ctx.mvcc_get_node_temporal(0, id, 9999).expect("read miss");
    assert!(read_miss.is_none());
}

#[test]
fn mvcc_delete_node_temporal_ryow_within_txn() {
    // Same-transaction delete of a temporal version must be visible
    // to subsequent same-txn reads (RYOW for temporal tombstones).
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    // Seed v@1000 outside of the transaction-under-test.
    let id = NodeId::from_raw(44);
    let rec = NodeRecord::new(bind(&engine, "Tx"));
    seed_node_temporal(&engine, 0, id, 1000, &rec);

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    assert!(ctx.mvcc_get_node_temporal(0, id, 1000).unwrap().is_some());
    ctx.mvcc_delete_node_temporal(0, id, 1000)
        .expect("delete in-txn");
    assert!(
        ctx.mvcc_get_node_temporal(0, id, 1000).unwrap().is_none(),
        "RYOW: in-txn temporal tombstone visible to subsequent read",
    );
}

#[test]
fn mvcc_temporal_handles_i64_extreme_valid_from() {
    // Sortable encoding (encode_valid_from_sortable XOR-flip) must
    // handle i64::MIN and i64::MAX without corruption. Guards
    // against regressions in the boundary handling.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    let id = NodeId::from_raw(45);
    let (min_label, max_label) = (bind(&engine, "MinEdge"), bind(&engine, "MaxEdge"));
    let min_rec = NodeRecord::new(min_label);
    let max_rec = NodeRecord::new(max_label);

    ctx.mvcc_put_node_temporal(0, id, i64::MIN, &min_rec)
        .expect("put MIN");
    ctx.mvcc_put_node_temporal(0, id, i64::MAX, &max_rec)
        .expect("put MAX");

    let back_min = ctx
        .mvcc_get_node_temporal(0, id, i64::MIN)
        .expect("get MIN")
        .expect("Some");
    let back_max = ctx
        .mvcc_get_node_temporal(0, id, i64::MAX)
        .expect("get MAX")
        .expect("Some");
    assert_eq!(back_min.primary_label(), Some(min_label));
    assert_eq!(back_max.primary_label(), Some(max_label));
}

#[test]
fn mvcc_temporal_keys_isolated_per_node_id_at_same_valid_from() {
    // Two different node_ids at identical valid_from must NOT
    // collide. The temporal key includes node_id, so this is the
    // expected behaviour — but a regression in key layout (e.g.
    // accidentally dropping the id byte block) would silently
    // collapse them. Pin it.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    let id_a = NodeId::from_raw(100);
    let id_b = NodeId::from_raw(200);
    let vf = 9999;
    let (label_a, label_b) = (bind(&engine, "A"), bind(&engine, "B"));
    ctx.mvcc_put_node_temporal(0, id_a, vf, &NodeRecord::new(label_a))
        .expect("put A");
    ctx.mvcc_put_node_temporal(0, id_b, vf, &NodeRecord::new(label_b))
        .expect("put B");

    let back_a = ctx
        .mvcc_get_node_temporal(0, id_a, vf)
        .expect("get A")
        .expect("Some");
    let back_b = ctx
        .mvcc_get_node_temporal(0, id_b, vf)
        .expect("get B")
        .expect("Some");
    assert_eq!(back_a.primary_label(), Some(label_a));
    assert_eq!(back_b.primary_label(), Some(label_b));
}

#[test]
fn mvcc_get_node_temporal_round_trip() {
    // Write a versioned record at valid_from=1000, read back via
    // typed helper, verify per-version key isolation (write at 1000
    // does NOT show up when reading at 2000).
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    let id = NodeId::from_raw(20);
    let mut rec_v1 = NodeRecord::new(bind(&engine, "Event"));
    let name_fid = ctx.interner.intern("name");
    rec_v1.set(name_fid, Value::String("v1".into()));

    ctx.mvcc_put_node_temporal(0, id, 1000, &rec_v1)
        .expect("put v1");
    // RYOW: read back same version sees v1.
    let read_v1 = ctx
        .mvcc_get_node_temporal(0, id, 1000)
        .expect("get v1")
        .expect("Some");
    assert_eq!(read_v1.get(name_fid), Some(&Value::String("v1".into())));
    // Read at a DIFFERENT valid_from returns None — per-version key
    // isolation (writes do not bleed across versions).
    let read_v2 = ctx.mvcc_get_node_temporal(0, id, 2000).expect("get v2");
    assert!(
        read_v2.is_none(),
        "per-version key isolation: write at 1000 must not show at 2000",
    );
}

#[test]
fn mvcc_temporal_close_then_open_two_versions() {
    // The bitemporal close-current + open-new pair: write v1 at
    // valid_from=1000, then close it (set valid_to=2000 at SAME
    // key) + open v2 at valid_from=2000. Both versions remain
    // queryable at their respective per-version keys.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    let id = NodeId::from_raw(21);
    let vf_fid = ctx.interner.intern("valid_from");
    let vt_fid = ctx.interner.intern("valid_to");

    // v1 open at 1000.
    let event = bind(&engine, "Event");
    let mut rec_v1 = NodeRecord::new(event);
    rec_v1.set(vf_fid, Value::Int(1000));
    ctx.mvcc_put_node_temporal(0, id, 1000, &rec_v1)
        .expect("put v1");

    // Close v1: set valid_to=2000 at same per-version key.
    let mut closed_v1 = rec_v1.clone();
    closed_v1.set(vt_fid, Value::Int(2000));
    ctx.mvcc_put_node_temporal(0, id, 1000, &closed_v1)
        .expect("close v1");

    // Open v2 at fresh per-version key valid_from=2000.
    let mut rec_v2 = NodeRecord::new(event);
    rec_v2.set(vf_fid, Value::Int(2000));
    ctx.mvcc_put_node_temporal(0, id, 2000, &rec_v2)
        .expect("put v2");

    // Read v1 — sees the closed version (valid_to=2000 present).
    let read_v1 = ctx
        .mvcc_get_node_temporal(0, id, 1000)
        .expect("get v1")
        .expect("Some");
    assert_eq!(
        read_v1.get(vt_fid),
        Some(&Value::Int(2000)),
        "v1 must carry the close (valid_to=2000)",
    );
    // Read v2 — sees the open version (no valid_to).
    let read_v2 = ctx
        .mvcc_get_node_temporal(0, id, 2000)
        .expect("get v2")
        .expect("Some");
    assert!(
        !read_v2.props.contains_key(&vt_fid),
        "v2 is open — must not carry valid_to",
    );
}

#[test]
fn mvcc_delete_node_temporal_tombstones_specific_version() {
    // Tombstone version at valid_from=1000 must hide that version
    // only — other versions remain readable.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let id = NodeId::from_raw(22);
    let rec = NodeRecord::new(bind(&engine, "Event"));

    // Seed two versions in a flush'd txn.
    {
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        ctx.mvcc_oracle = Some(&oracle);
        ctx.mvcc_read_ts = oracle.next();
        ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();
        ctx.mvcc_put_node_temporal(0, id, 1000, &rec).expect("v1");
        ctx.mvcc_put_node_temporal(0, id, 2000, &rec).expect("v2");
        ctx.mvcc_flush().expect("flush seed");
    }
    // Delete v1 in a fresh txn.
    {
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        ctx.mvcc_oracle = Some(&oracle);
        ctx.mvcc_read_ts = oracle.next();
        ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();
        ctx.mvcc_delete_node_temporal(0, id, 1000)
            .expect("delete v1");
        ctx.mvcc_flush().expect("flush delete");
    }
    // Verify: v1 gone, v2 intact.
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    assert!(
        ctx.mvcc_get_node_temporal(0, id, 1000)
            .expect("get v1")
            .is_none(),
        "v1 tombstoned",
    );
    assert!(
        ctx.mvcc_get_node_temporal(0, id, 2000)
            .expect("get v2")
            .is_some(),
        "v2 untouched",
    );
}

#[test]
fn mvcc_put_node_does_not_track_in_occ_scope() {
    // OCC tracks READS, not writes. A pure mvcc_put_node call
    // must NOT enter the OCC scope (writes are flushed via
    // mvcc_write_buffer, not validated against read-set). If
    // they DID enter the scope, every put would self-conflict
    // when paired with a later read of the same key in the same
    // transaction.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();

    let id = NodeId::from_raw(33);
    let rec = NodeRecord::new(bind(&engine, "Probe"));
    ctx.mvcc_put_node(0, id, &rec).expect("put");

    match ctx.txn.occ_scope() {
        None => { /* fine — pure write created no scope */ }
        Some(scope) => assert!(
            !scope.contains_node(0, id),
            "pure write must NOT enter OCC scope — would self-conflict on later read",
        ),
    }
}

#[test]
fn mvcc_get_node_leaves_no_occ_scope() {
    // Reads are not conflict-tracked at the default level: a node a
    // transaction read but did not write cannot abort its commit, matching
    // every mainstream engine's default. Read-dependency conflicts are the
    // opt-in serializable level's and FOR UPDATE's job.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open with oracle");
    // Seed a node via the typed Layer-4 store.
    let id = NodeId::from_raw(99);
    let seed = NodeRecord::new(bind(&engine, "Probe"));
    seed_node_record(&engine, 0, id, &seed);

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();

    let _ = ctx.mvcc_get_node(0, id).expect("get").expect("Some");
    assert!(
        ctx.txn.occ_scope().is_none(),
        "a typed node read must not materialise an OCC scope",
    );
}

#[test]
fn mvcc_get_node_decode_error_surfaces_as_serialization_error() {
    // Corrupt bytes in the partition must not panic — they must
    // propagate as ExecutionError::Serialization through the
    // typed helper's decode boundary.
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
    )
    .expect("open");
    let id = NodeId::from_raw(55);
    let key = coordinode_core::graph::node::encode_node_key(0, id);
    // Plant garbage — not a valid MessagePack NodeRecord.
    engine
        .put(Partition::Node, &key, b"this-is-not-msgpack")
        .expect("seed garbage");

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let err = ctx
        .mvcc_get_node(0, id)
        .expect_err("garbage must surface as error");
    match err {
        ExecutionError::Serialization(msg) => {
            assert!(
                msg.contains("55"),
                "error message includes the node id for diagnostics: {msg}",
            );
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
}

#[test]
fn mvcc_delete_node_then_get_returns_none_within_txn() {
    // Same-transaction delete must be visible to subsequent
    // typed reads (RYOW for tombstones).
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open");
    // Seed.
    let id = NodeId::from_raw(11);
    let rec = NodeRecord::new(bind(&engine, "Item"));
    seed_node_record(&engine, 0, id, &rec);

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    // Initial read sees the seeded record.
    assert!(ctx.mvcc_get_node(0, id).expect("get").is_some());
    // Delete in-txn.
    ctx.mvcc_delete_node(0, id).expect("delete");
    // RYOW: subsequent same-txn read sees the tombstone.
    assert!(
        ctx.mvcc_get_node(0, id).expect("get").is_none(),
        "RYOW must surface the in-txn tombstone",
    );
}

#[test]
fn mvcc_get_node_round_trip_through_put() {
    // Write a NodeRecord via the typed helper, read it back via
    // the typed helper — values match end-to-end. Confirms encode +
    // serialize + mvcc_put / mvcc_get + decode wire up correctly.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open with oracle");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    let id = NodeId::from_raw(7);
    let user = bind(&engine, "User");
    let mut rec = NodeRecord::new(user);
    let fid = ctx.interner.intern("name");
    rec.set(fid, Value::String("Alice".into()));

    ctx.mvcc_put_node(1, id, &rec).expect("put");
    // RYOW: same-txn read sees the buffered write.
    let fetched = ctx.mvcc_get_node(1, id).expect("get").expect("Some — RYOW");
    assert_eq!(fetched.primary_label(), Some(user));
    assert_eq!(
        fetched.get(fid),
        Some(&Value::String("Alice".into())),
        "value field round-trips",
    );

    // Flush so the engine actually holds the record.
    ctx.mvcc_flush().expect("flush");
    // Re-open a fresh ctx — confirm post-flush durability through
    // the typed reader (legacy mode, no oracle).
    let mut ctx2 = make_ctx(&engine, &mut interner, &allocator);
    let post_flush = ctx2.mvcc_get_node(1, id).expect("get").expect("Some");
    assert_eq!(post_flush.primary_label(), Some(user));
}

#[test]
fn mvcc_get_node_missing_returns_none() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    // Legacy mode, no oracle — typed read goes through engine.get.
    let res = ctx.mvcc_get_node(0, NodeId::from_raw(99)).expect("get ok");
    assert!(res.is_none());
}

#[test]
fn mvcc_delete_node_tombstones_node_key() {
    // After mvcc_delete_node + flush, subsequent reads return None.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open with oracle");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    let id = NodeId::from_raw(42);
    let rec = NodeRecord::new(bind(&engine, "Tag"));
    ctx.mvcc_put_node(0, id, &rec).expect("put");
    ctx.mvcc_flush().expect("flush 1");

    // Fresh ctx for the delete — would conflict otherwise.
    let mut ctx2 = make_ctx(&engine, &mut interner, &allocator);
    ctx2.mvcc_oracle = Some(&oracle);
    ctx2.mvcc_read_ts = oracle.next();
    ctx2.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();
    ctx2.mvcc_delete_node(0, id).expect("delete");
    ctx2.mvcc_flush().expect("flush 2");

    let mut ctx3 = make_ctx(&engine, &mut interner, &allocator);
    let after_delete = ctx3.mvcc_get_node(0, id).expect("get ok");
    assert!(after_delete.is_none(), "tombstone hides the row");
}

#[test]
fn mvcc_flush_idempotent_under_second_call() {
    // Calling mvcc_flush twice on the same context must not
    // re-apply writes (otherwise w:0 fan-out triggers spurious
    // duplicate puts on retry / control-flow seams).
    // Expected semantics:
    //   1st call: drains write_buffer + merge buffers → commit_ts.
    //   2nd call: buffers empty → read-only path → returns
    //   Ok(Some(read_ts)), no further engine writes.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open with oracle");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();
    ctx.write_concern = coordinode_core::txn::write_concern::WriteConcern::w0();

    ctx.mvcc_put(Partition::Node, b"flush_key", b"v1")
        .expect("put");
    // First flush: drains buffer, returns commit_ts (Some).
    let first = ctx.mvcc_flush().expect("first flush ok");
    assert!(first.is_some(), "first flush must return commit_ts");
    // Engine sees the write after the first flush.
    assert_eq!(
        engine
            .get(Partition::Node, b"flush_key")
            .expect("get")
            .as_deref(),
        Some(b"v1".as_slice()),
    );
    // Second flush: buffer drained → read-only path → no engine
    // mutation. Capture state before and after.
    let second = ctx.mvcc_flush().expect("second flush ok");
    assert!(
        second.is_some(),
        "second flush returns read_ts (read-only path)"
    );
    // Engine state unchanged — second flush must be a no-op write.
    assert_eq!(
        engine
            .get(Partition::Node, b"flush_key")
            .expect("get")
            .as_deref(),
        Some(b"v1".as_slice()),
    );
}

#[test]
fn mvcc_flush_read_only_returns_what_its_view_saw_without_commit() {
    // Read-only transaction → flush takes the early-return path (no
    // oracle.next() allocation, no engine writes). Its receipt is what its
    // view saw, the last timestamp below the read, not the read's own
    // timestamp, which no commit may ever close.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open with oracle");
    engine.put(Partition::Node, b"k", b"v").expect("seed");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    let read_ts = oracle.next();
    ctx.mvcc_read_ts = read_ts;
    // Read-only — only mvcc_get, no mvcc_put.
    let _ = ctx.mvcc_get(Partition::Node, b"k").expect("get");
    let result = ctx.mvcc_flush().expect("flush ok");
    assert_eq!(
        result,
        engine
            .view_receipt(read_ts.as_raw())
            .map(Timestamp::from_raw),
        "read-only flush returns the receipt of its view",
    );
    assert!(
        result < Some(read_ts),
        "a receipt never names the read's own timestamp"
    );
}

#[test]
fn ryow_read_does_not_track_in_occ_scope() {
    // Reading-your-own-write (write_buffer hit) must NOT enter
    // the OCC scope — otherwise your own writes trigger
    // self-conflict at commit (a transaction that puts a key
    // and then reads it would always abort).
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open with oracle");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = oracle.next();

    // Write into the buffer (this is our own transaction's write).
    ctx.mvcc_put(Partition::Node, b"own_key", b"own_value")
        .expect("put");
    // Read it back — RYOW hit, returns from write_buffer.
    let v = ctx.mvcc_get(Partition::Node, b"own_key").expect("get");
    assert_eq!(v.as_deref(), Some(b"own_value".as_slice()));
    // The Layer-3 scope must NOT contain this key.
    // Two valid post-states:
    //   - no scope materialised at all (write-only path didn't
    //     trip ensure_occ_scope from the read side, since the
    //     read returned before the track call), OR
    //   - scope exists but does not contain own_key.
    match ctx.txn.occ_scope() {
        None => { /* fine — no scope means no tracking happened */ }
        Some(scope) => assert!(
            !scope.contains(Partition::Node, b"own_key"),
            "RYOW key must not be tracked in OCC scope",
        ),
    }
}

#[test]
fn legacy_mode_prefix_scan_does_not_materialise_scope() {
    // Without an MVCC oracle, mvcc_prefix_scan must not create
    // an OCC scope — there is no conflict detection in legacy
    // mode and any scope would be dead weight.
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
    )
    .expect("open");
    engine.put(Partition::Node, b"k1", b"v1").expect("seed");
    engine.put(Partition::Node, b"k2", b"v2").expect("seed");

    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    // ctx.mvcc_oracle remains None — legacy mode.

    let results = ctx.mvcc_prefix_scan(Partition::Node, b"k").expect("scan");
    assert_eq!(results.len(), 2);
    assert!(
        ctx.txn.occ_scope().is_none(),
        "legacy mode must NOT materialise an OCC scope",
    );
}

#[test]
fn ensure_occ_scope_returns_none_in_legacy_mode() {
    // Legacy mode (no MVCC oracle) → no OCC scope, no conflict
    // detection. Calling ensure_occ_scope must be safe and
    // return None.
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = StorageEngine::open(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
    )
    .expect("open");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    // ctx.mvcc_oracle stays None.
    assert!(ctx.ensure_occ_scope().is_none());
    assert!(ctx.txn.occ_scope().is_none(), "no scope materialised");
}

#[test]
fn parallel_occ_detects_conflict_on_target_node() {
    // End-to-end: parallel traversal reads target nodes, concurrent write
    // modifies one target, OCC conflict detection catches it.
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open with oracle");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);

    // Hub + 10 targets
    insert_node(
        &engine,
        1,
        1,
        "User",
        &[("name", Value::String("Hub".into()))],
        &mut interner,
    );
    for i in 2..=11u64 {
        insert_node(
            &engine,
            1,
            i,
            "User",
            &[("name", Value::String(format!("T{i}")))],
            &mut interner,
        );
        insert_edge(&engine, "FOLLOWS", 1, i);
    }

    // T1: Start read transaction
    let read_ts = oracle.next();
    let snap = engine.snapshot_at(read_ts.as_raw());

    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = read_ts;
    ctx.mvcc_snapshot = snap;
    ctx.adaptive.parallel_threshold = 5;

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Traverse {
            input: Box::new(LogicalOp::NodeScan {
                variable: "a".into(),
                labels: vec!["User".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Hub".into()))),
                )],
            }),
            source: "a".into(),
            edge_types: vec!["FOLLOWS".into()],
            direction: Direction::Outgoing,
            target_variable: "b".into(),
            target_labels: vec![],
            length: None,
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        },
    };

    let result = execute(&plan, &mut ctx).expect("execute");
    assert_eq!(result.len(), 10);

    // T2: Concurrent transaction modifies target node 5 (after T1's read_ts)
    let _write_ts = oracle.next();
    let mut modified_record = NodeRecord::new(bound(&engine, "User").expect("User bound"));
    // Use field_id 0 directly — "name" was interned first by insert_node,
    // so it has id 0. Avoids borrowing interner while ctx is alive.
    modified_record.set(0, Value::String("T5-modified".into()));
    seed_node_record(&engine, 1, NodeId::from_raw(5), &modified_record);

    // A write to an UNRELATED key commits fine: traversal reads are not
    // conflict-tracked at the default level, so the concurrent write to
    // target 5 is invisible to this commit. This test asserted the abort
    // while the engine validated the read set; that strictness now belongs to
    // the opt-in serializable level and FOR UPDATE.
    let dummy_key = coordinode_core::graph::node::encode_node_key(1, NodeId::from_raw(999));
    ctx.txn
        .put(Partition::Node, &dummy_key, b"dummy")
        .expect("buffer the unrelated write");

    // But a write to the SAME node the concurrent writer touched is a
    // write-write overlap and must lose (first committer wins).
    let contested_key = coordinode_core::graph::node::encode_node_key(1, NodeId::from_raw(5));
    ctx.txn
        .put(Partition::Node, &contested_key, b"from-txn")
        .expect("buffer the contested write");

    let conflict = ctx.mvcc_flush();
    assert!(
        conflict.is_err(),
        "a write to target node 5, also written after read_ts, must conflict",
    );
    let err_msg = format!("{}", conflict.unwrap_err());
    assert!(
        err_msg.contains("write conflict"),
        "expected a write conflict, got: {err_msg}",
    );
}

/// Regression: DETACH DELETE must purge the deleted node's own adjacency
/// posting lists through the MVCC write buffer (so they roll back with the
/// transaction), NOT via an immediate `engine.delete`. Before the fix the
/// DETACH path deleted the posting list directly on disk, so an OCC
/// conflict (or any error) raised at `mvcc_flush` rolled back the buffered
/// node-delete while the adjacency list stayed gone — orphaning the
/// surviving peer's edges.
///
/// The discriminating observation: between `execute` and `mvcc_flush` the
/// on-disk posting list is still present (buffered tombstone), while a
/// read-your-own-writes probe inside the transaction sees it as gone. The
/// immediate-delete bug fails the "still on disk before flush" assertion.
#[test]
fn detach_delete_adj_purge_is_buffered_not_immediate() {
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = std::sync::Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let engine = StorageEngine::open_with_oracle(
        &coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
            EndpointConfig::new(
                "default",
                dir.path(),
                Media::Hdd,
                Durability::Durable,
                Tier::Warm,
            ),
        ]),
        oracle.clone(),
    )
    .expect("open with oracle");
    let mut interner = FieldInterner::new();
    let allocator = NodeIdAllocator::new(0);

    // Alice (1) --KNOWS--> Bob (2)
    insert_node(
        &engine,
        1,
        1,
        "Person",
        &[("name", Value::String("Alice".into()))],
        &mut interner,
    );
    insert_node(
        &engine,
        1,
        2,
        "Person",
        &[("name", Value::String("Bob".into()))],
        &mut interner,
    );
    insert_edge(&engine, "KNOWS", 1, 2);

    let alice_fwd = encode_adj_key_forward("KNOWS", NodeId::from_raw(1));
    assert!(
        engine
            .get(Partition::Adj, &alice_fwd)
            .expect("get")
            .is_some(),
        "precondition: Alice's forward posting list exists on disk",
    );

    // Transaction: DETACH DELETE Alice. Do NOT flush — observe buffer state.
    let read_ts = oracle.next();
    let snap = engine.snapshot_at(read_ts.as_raw());
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.mvcc_oracle = Some(&oracle);
    ctx.mvcc_read_ts = read_ts;
    ctx.mvcc_snapshot = snap;

    let plan = LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root: LogicalOp::Delete {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["Person".into()],
                property_filters: vec![(
                    "name".into(),
                    nx(Expr::Literal(Literal::String("Alice".into()))),
                )],
            }),
            variables: vec!["n".into()],
            detach: true,
        },
    };
    // Use `execute_op` (not `execute`, which auto-commits) so the
    // transaction's buffered writes are observable before flush.
    let deleted = execute_op(&plan.root, &mut ctx).expect("detach delete execute");
    assert_eq!(deleted.len(), 1, "DETACH DELETE matched Alice");

    // The regression assertion: before flush the on-disk posting list is
    // STILL present because the purge is MVCC-buffered. The immediate-delete
    // bug (`engine.delete`) removes it here, so an OCC conflict or any error
    // at flush would roll back the buffered node-delete while the adjacency
    // stayed gone — orphaning Bob.
    assert!(
        engine
            .get(Partition::Adj, &alice_fwd)
            .expect("get")
            .is_some(),
        "DETACH purge must be MVCC-buffered, not an immediate engine.delete \
             — otherwise an aborted transaction orphans the surviving peer",
    );
    assert!(
        ctx.txn.buffered(Partition::Adj, &alice_fwd).is_some(),
        "DETACH purge must buffer an Adj tombstone in the MVCC write buffer",
    );

    // After commit the deletion lands on disk, proving the purge was real
    // (buffered, not skipped).
    ctx.mvcc_flush().expect("flush");
    assert!(
        engine
            .get(Partition::Adj, &alice_fwd)
            .expect("get")
            .is_none(),
        "post-commit: Alice's forward posting list is removed",
    );
    assert!(
        read_node(&engine, 1, NodeId::from_raw(1)).is_none(),
        "post-commit: Alice's node record is removed",
    );
}

// --- CREATE INDEX / DROP INDEX DDL integration tests ---

/// Helper: build an ExecutionContext with the btree_index_registry wired in.
/// The member `engine` belongs to, with its index registry and the executor
/// its index builds run on, resolving properties through `interner`.
fn btree_member(
    engine: StorageEngine,
    interner: &FieldInterner,
) -> (
    Arc<crate::index::lifecycle::test_env::TestEnv>,
    crate::index::IndexBuildService,
) {
    let env = crate::index::lifecycle::test_env::TestEnv::over(Arc::new(engine), None);
    env.set_fields(interner);
    let builds = env.service(1);
    (env, builds)
}

fn make_ctx_with_btree<'a>(
    env: &'a crate::index::lifecycle::test_env::TestEnv,
    interner: &'a mut FieldInterner,
    allocator: &'a NodeIdAllocator,
    builds: &'a crate::index::IndexBuildService,
) -> ExecutionContext<'a> {
    ExecutionContext {
        btree_index_registry: Some(&env.registry),
        index_builds: Some(builds),
        namespace_catalog: None,
        ..make_ctx(&env.engine, interner, allocator)
    }
}

#[test]
fn create_index_registers_and_backfills() {
    // Verify that CREATE INDEX registers the index in the registry and backfills
    // existing nodes.
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let (env, builds) = btree_member(engine, &interner);
    let registry = &env.registry;

    // Pre-condition: no index for User.name yet.
    assert!(registry.get("user_name_idx").is_none());

    let mut ctx = make_ctx_with_btree(&env, &mut interner, &allocator, &builds);

    let result = execute_op(
        &LogicalOp::CreateIndex {
            name: "user_name_idx".to_string(),
            label: "User".to_string(),
            property: "name".to_string(),
            unique: false,
            sparse: false,
            filter: None,
            maintenance: None,
            on_duplicate_rename: None,
        },
        &mut ctx,
    )
    .expect("CREATE INDEX failed");

    // Should return one row with index metadata.
    assert_eq!(result.len(), 1);
    assert_eq!(
        result[0].get("index"),
        Some(&Value::String("user_name_idx".to_string()))
    );

    // Registry should now contain the new index.
    assert!(
        registry.get("user_name_idx").is_some(),
        "index should be registered after CREATE INDEX"
    );

    // Backfill count: setup_test_graph inserts 3 User nodes and 1 Post.
    // All 3 Users have a 'name' property so nodes_indexed should be >= 1.
    let nodes_indexed = match result[0].get("nodes_indexed") {
        Some(Value::Int(n)) => *n,
        other => panic!("expected nodes_indexed as Int, got {other:?}"),
    };
    assert!(
        nodes_indexed >= 1,
        "expected at least 1 node backfilled, got {nodes_indexed}"
    );
}

/// What the statement's budget holds after writing a User whose name is a
/// list of `n` strings, under an index on it that is unique or not.
fn charged_by_list_write(unique: bool, n: usize) -> u64 {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let (env, builds) = btree_member(engine, &interner);
    let mut def = crate::index::IndexDescriptor::btree("u_name", "User", "name");
    if unique {
        def = def.unique();
    }
    env.registry.register_in_memory(def.bind(
        crate::index::IndexId::from_raw(1),
        crate::index::GenerationId::from_raw(1),
    ));
    let mut ctx = make_ctx_with_btree(&env, &mut interner, &allocator, &builds);
    // As a statement's execution does: what it stages is charged to it.
    ctx.txn
        .charge_writes_to(Some(std::sync::Arc::clone(&ctx.budget)));
    let names = (0..n)
        .map(|i| Value::String(format!("name{i:05}")))
        .collect();
    execute_op(
        &LogicalOp::CreateNode {
            input: None,
            variable: None,
            labels: vec!["User".to_string()],
            properties: vec![(
                "name".to_string(),
                crate::plan::Expr::Literal(Value::Array(names)),
            )],
        },
        &mut ctx,
    )
    .expect("write");
    ctx.budget.memory_used()
}

/// The claims a unique write keeps until it commits are charged to its
/// statement, before they are made: one per value of a list of two
/// thousand, so a write holding more than its budget is refused before
/// they grow. Writing the same list under an index that is not unique
/// keeps no claim, which is what the difference measures.
#[test]
fn a_unique_write_charges_the_claims_it_keeps() {
    let plain = charged_by_list_write(false, 2000);
    let unique = charged_by_list_write(true, 2000);
    let claims = (2000 * core::mem::size_of::<coordinode_core::txn::invariant::Claim>()) as u64;
    assert!(
        unique >= plain + claims,
        "{unique} charged for the unique write, {plain} for the plain one: \
         {claims} of claims not counted"
    );
}

/// The claims of a unique value list keep charged exactly what they keep:
/// the set's room for them, each claim's tuple and the one source they
/// share, not the list that carried the tuples. Stated again, the same
/// claims are dropped and so is everything charged for them: the budget
/// holds what it held.
#[test]
fn a_claim_stated_again_returns_its_charge() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let (env, builds) = btree_member(engine, &interner);
    let mut ctx = make_ctx_with_btree(&env, &mut interner, &allocator, &builds);
    ctx.txn
        .charge_writes_to(Some(std::sync::Arc::clone(&ctx.budget)));
    let index = crate::index::IndexDescriptor::btree("m_name", "Member", "name")
        .unique()
        .bind(
            crate::index::IndexId::from_raw(1),
            crate::index::GenerationId::from_raw(1),
        );
    let names = Value::Array(
        (0..2000)
            .map(|i| Value::String(format!("v{i:05}")))
            .collect(),
    );
    let claim = crate::index::UniqueClaim {
        index: index.clone(),
        values: vec![names],
        node_id: NodeId::from_raw(7),
        needs_source_proof: true,
    };
    // The set's room, the tuples as encoded and the shared source.
    let tuples: usize = coordinode_core::index::derive::tuples(&claim.values)
        .expect("tuples")
        .iter()
        .map(Vec::len)
        .sum();
    let expected = (ctx.txn.claims().room_for(2000) + tuples) as u64
        + (2 * core::mem::size_of::<usize>()
            + core::mem::size_of::<coordinode_core::txn::invariant::UncoveredSource>()
            + "Member".len()
            + index.interpretation_bytes()) as u64;

    ctx.key_claims.indexes.push(claim.clone());
    ctx.claim_uniques(0).expect("claimed");
    let first = ctx.budget.memory_used();
    assert_eq!(first, expected, "charged beyond what the claims keep");
    assert_eq!(ctx.txn.claims().len(), 2000);

    ctx.key_claims.indexes.push(claim);
    ctx.claim_uniques(1).expect("claimed again");
    assert_eq!(
        ctx.budget.memory_used(),
        first,
        "the claims stated again kept a charge"
    );
    assert_eq!(ctx.txn.claims().len(), 2000, "one claim per value");
}

#[test]
fn create_unique_index_enforces_constraint_on_insert() {
    // After CREATE UNIQUE INDEX, inserting a node with a duplicate property value
    // must return UniqueViolation.
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let (env, builds) = btree_member(engine, &interner);
    let registry = &env.registry;

    // Register a unique index on User.name (skip backfill — insert two fresh nodes).
    let unique_def = crate::index::IndexDescriptor::btree("u_name", "User", "name")
        .unique()
        .bind(
            crate::index::IndexId::from_raw(1),
            crate::index::GenerationId::from_raw(1),
        );
    registry.register_in_memory(unique_def);

    let mut ctx = make_ctx_with_btree(&env, &mut interner, &allocator, &builds);

    // First insert: should succeed.
    let r1 = execute_op(
        &LogicalOp::CreateNode {
            input: None,
            variable: None,
            labels: vec!["User".to_string()],
            properties: vec![(
                "name".to_string(),
                nx(crate::cypher::ast::Expr::Literal(Literal::String(
                    "UniqueUser".into(),
                ))),
            )],
        },
        &mut ctx,
    );
    assert!(r1.is_ok(), "first insert should succeed");

    // Second insert with same 'name' value: must fail with unique violation.
    let r2 = execute_op(
        &LogicalOp::CreateNode {
            input: None,
            variable: None,
            labels: vec!["User".to_string()],
            properties: vec![(
                "name".to_string(),
                nx(crate::cypher::ast::Expr::Literal(Literal::String(
                    "UniqueUser".into(),
                ))),
            )],
        },
        &mut ctx,
    );
    assert!(
        r2.is_err(),
        "second insert with duplicate name should fail with unique constraint violation"
    );
    let err_msg = format!("{}", r2.unwrap_err());
    assert!(
        err_msg.to_lowercase().contains("unique") || err_msg.to_lowercase().contains("constraint"),
        "error should mention unique constraint, got: {err_msg}"
    );
}

#[test]
fn drop_index_removes_from_registry() {
    // CREATE then DROP should leave the registry empty for that index name.
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let (env, builds) = btree_member(engine, &interner);
    let registry = &env.registry;

    let mut ctx = make_ctx_with_btree(&env, &mut interner, &allocator, &builds);
    // DROP INDEX acts on the stored catalog, so the index is created the way
    // a statement creates it.
    execute_op(
        &LogicalOp::CreateIndex {
            name: "to_drop".to_string(),
            label: "User".to_string(),
            property: "age".to_string(),
            unique: false,
            sparse: false,
            filter: None,
            maintenance: None,
            on_duplicate_rename: None,
        },
        &mut ctx,
    )
    .expect("CREATE INDEX failed");
    assert!(registry.get("to_drop").is_some());

    let result = execute_op(
        &LogicalOp::DropIndex {
            name: "to_drop".to_string(),
        },
        &mut ctx,
    )
    .expect("DROP INDEX failed");

    assert_eq!(result.len(), 1);
    assert_eq!(result[0].get("dropped"), Some(&Value::Bool(true)));

    // Index should be gone from registry.
    assert!(
        registry.get("to_drop").is_none(),
        "index should be absent after DROP INDEX"
    );
}

#[test]
fn drop_index_not_found_returns_error() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let (env, builds) = btree_member(engine, &interner);
    let mut ctx = make_ctx_with_btree(&env, &mut interner, &allocator, &builds);

    let result = execute_op(
        &LogicalOp::DropIndex {
            name: "nonexistent".to_string(),
        },
        &mut ctx,
    );
    assert!(
        result.is_err(),
        "DROP INDEX on nonexistent index should fail"
    );
    let err_msg = format!("{}", result.unwrap_err());
    assert!(
        err_msg.contains("nonexistent") || err_msg.contains("not found"),
        "error should mention missing index, got: {err_msg}"
    );
}

/// A name the catalog already binds is refused by the publication itself,
/// naming the index, whatever the in-memory registry holds.
#[test]
fn create_index_duplicate_name_returns_error() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let (env, builds) = btree_member(engine, &interner);
    let mut ctx = make_ctx_with_btree(&env, &mut interner, &allocator, &builds);
    let create = |property: &str| LogicalOp::CreateIndex {
        name: "dup_idx".to_string(),
        label: "User".to_string(),
        property: property.to_string(),
        unique: false,
        sparse: false,
        filter: None,
        maintenance: None,
        on_duplicate_rename: None,
    };

    execute_op(&create("age"), &mut ctx).expect("the first index");
    let result = execute_op(&create("name"), &mut ctx);
    assert!(
        matches!(
            result,
            Err(ExecutionError::CatalogObjectExists { object: CatalogObject::Index, ref name })
                if name == "dup_idx"
        ),
        "a second index of that name is refused: {result:?}"
    );
}

/// Regression test: after CREATE INDEX, EXPLAIN must show IndexScan
/// instead of NodeScan for a matching WHERE clause.
///
/// Without `optimize_index_selection`, MATCH (n:User) WHERE n.name = "Alice"
/// produces `Filter(NodeScan)`. After registering the index and running the
/// optimizer, the plan must be rewritten to `IndexScan`.
#[test]
fn explain_shows_index_scan_after_create_index() {
    use crate::planner::optimize_index_selection;
    use coordinode_core::graph::types::VectorConsistencyMode;

    let registry = crate::index::IndexRegistry::new();

    // Register a B-tree index on User.name (no storage needed for planner test).
    // We skip storage-backed register and use register_in_memory directly.
    let def = crate::index::IndexDescriptor::btree("user_name_idx", "User", "name").bind(
        crate::index::IndexId::from_raw(1),
        crate::index::GenerationId::from_raw(1),
    );
    registry.register_in_memory(def);

    // Build Filter(NodeScan) — what the planner emits BEFORE optimization.
    let node_scan = LogicalOp::NodeScan {
        variable: "n".to_string(),
        labels: vec!["User".to_string()],
        property_filters: vec![],
    };
    let filter_plan = LogicalOp::Filter {
        input: Box::new(node_scan),
        predicate: nx(Expr::BinaryOp {
            left: Box::new(Expr::PropertyAccess {
                expr: Box::new(Expr::Variable("n".to_string())),
                property: "name".to_string(),
            }),
            op: BinaryOperator::Eq,
            right: Box::new(Expr::Literal(Literal::String("Alice".into()))),
        }),
    };

    // Verify baseline EXPLAIN contains NodeScan (optimizer not applied yet).
    let baseline = crate::planner::logical::LogicalPlan {
        root: filter_plan.clone(),
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
    };
    let baseline_explain = baseline.explain();
    assert!(
        baseline_explain.contains("NodeScan"),
        "baseline plan should contain NodeScan, got:\n{baseline_explain}"
    );

    // Apply index selection optimizer — this is the post-build pass.
    let optimized_root = optimize_index_selection(filter_plan, &registry);
    let optimized_plan = crate::planner::logical::LogicalPlan {
        root: optimized_root,
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
    };

    let explain = optimized_plan.explain();

    // Primary assertion: IndexScan must appear, NodeScan must NOT.
    assert!(
        explain.contains("IndexScan"),
        "optimized plan EXPLAIN must contain 'IndexScan', got:\n{explain}"
    );
    assert!(
        !explain.contains("NodeScan"),
        "optimized plan EXPLAIN must NOT contain 'NodeScan' (should be rewritten), got:\n{explain}"
    );

    // Secondary: the EXPLAIN line should name the index and property.
    assert!(
        explain.contains("user_name_idx") && explain.contains("name"),
        "EXPLAIN must reference index name and property, got:\n{explain}"
    );
}

/// A correlated equality lifted above a join (a later MATCH building on a
/// prior binding, `... MATCH (b:Person) WHERE b.pid = e.d`) must become a
/// correlated IndexScan on the join's right side, not a full label scan.
/// Without this the endpoint lookup is O(label) per outer row, which is why
/// bulk edge loading was slow.
#[test]
fn lifted_correlated_equality_uses_index_scan() {
    use crate::planner::optimize_index_selection;

    let registry = crate::index::IndexRegistry::new();
    registry.register_in_memory(
        crate::index::IndexDescriptor::btree("person_pid", "Person", "pid").bind(
            crate::index::IndexId::from_raw(1),
            crate::index::GenerationId::from_raw(1),
        ),
    );

    // Filter(CartesianProduct(NodeScan(e), NodeScan(b:Person)), b.pid = e.d):
    // the shape the planner emits for the lifted correlated endpoint.
    let left = LogicalOp::NodeScan {
        variable: "e".to_string(),
        labels: vec![],
        property_filters: vec![],
    };
    let right = LogicalOp::NodeScan {
        variable: "b".to_string(),
        labels: vec!["Person".to_string()],
        property_filters: vec![],
    };
    let predicate = nx(Expr::BinaryOp {
        left: Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("b".to_string())),
            property: "pid".to_string(),
        }),
        op: BinaryOperator::Eq,
        right: Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("e".to_string())),
            property: "d".to_string(),
        }),
    });
    let plan = LogicalOp::Filter {
        input: Box::new(LogicalOp::CartesianProduct {
            left: Box::new(left),
            right: Box::new(right),
        }),
        predicate,
    };

    let optimized = optimize_index_selection(plan, &registry);
    // The right side is now an IndexScan; the Person NodeScan is gone.
    assert!(
        matches!(
            &optimized,
            LogicalOp::CartesianProduct { right, .. }
                if matches!(right.as_ref(), LogicalOp::IndexScan { .. })
        ),
        "expected CartesianProduct(.., IndexScan), got: {optimized:?}"
    );
}

/// Integration test: IndexScan execution returns nodes matching the index lookup.
///
/// Creates an index, inserts nodes, then queries via `LogicalOp::IndexScan`
/// directly and verifies the correct node is returned.
#[test]
fn index_scan_returns_correct_node() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let (env, builds) = btree_member(engine, &interner);
    let registry = &env.registry;

    // CREATE INDEX on User.name — will backfill Alice, Bob, Charlie.
    let mut ctx = make_ctx_with_btree(&env, &mut interner, &allocator, &builds);
    execute_op(
        &LogicalOp::CreateIndex {
            name: "user_name_idx".to_string(),
            label: "User".to_string(),
            property: "name".to_string(),
            unique: false,
            sparse: false,
            filter: None,
            maintenance: None,
            on_duplicate_rename: None,
        },
        &mut ctx,
    )
    .expect("CREATE INDEX failed");

    // Execute IndexScan for name = "Bob".
    let index = registry.get("user_name_idx").expect("created").id;
    let rows = execute_op(
        &LogicalOp::IndexScan {
            variable: "n".to_string(),
            label: "User".to_string(),
            index,
            index_name: "user_name_idx".to_string(),
            property: "name".to_string(),
            value_expr: nx(Expr::Literal(Literal::String("Bob".into()))),
        },
        &mut ctx,
    )
    .expect("IndexScan failed");

    // Should return exactly one row for Bob.
    assert_eq!(
        rows.len(),
        1,
        "IndexScan for 'Bob' should return exactly one row, got {}",
        rows.len()
    );

    // The row should bind variable 'n' with name = "Bob".
    let name_val = rows[0].get("n.name");
    assert_eq!(
        name_val,
        Some(&coordinode_core::graph::types::Value::String("Bob".into())),
        "row should have n.name = Bob, got {name_val:?}"
    );
}

/// Planner: a correlated equality (`a.pid = e.s` lowered to a property
/// filter) on an indexed property is rewritten to IndexScan, even when it
/// sits on the right of a CartesianProduct (optimizer must recurse there).
#[test]
fn correlated_property_filter_rewrites_to_index_scan() {
    let registry = crate::index::IndexRegistry::new();
    registry.register_in_memory(
        crate::index::IndexDescriptor::btree("person_pid", "Person", "pid").bind(
            crate::index::IndexId::from_raw(1),
            crate::index::GenerationId::from_raw(1),
        ),
    );

    // right = NodeScan(a:Person {pid: e.s}) — correlated key e.s.
    let right = LogicalOp::NodeScan {
        variable: "a".to_string(),
        labels: vec!["Person".to_string()],
        property_filters: vec![(
            "pid".to_string(),
            nx(Expr::PropertyAccess {
                expr: Box::new(Expr::Variable("e".to_string())),
                property: "s".to_string(),
            }),
        )],
    };
    let left = LogicalOp::NodeScan {
        variable: "e".to_string(),
        labels: vec!["Edge".to_string()],
        property_filters: vec![],
    };
    let plan = LogicalOp::CartesianProduct {
        left: Box::new(left),
        right: Box::new(right),
    };

    let optimized = crate::planner::optimize_index_selection(plan, &registry);
    let explain = crate::planner::logical::LogicalPlan {
        root: optimized,
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
    }
    .explain();

    assert!(
        explain.contains("IndexScan(a:Person ON person_pid(pid))"),
        "correlated filter must become IndexScan, got:\n{explain}"
    );
}

/// Planner: a self-referential equality (`a.pid = a.other`) must NOT be
/// rewritten to IndexScan — the key depends on the scanned row.
#[test]
fn self_referential_filter_stays_node_scan() {
    let registry = crate::index::IndexRegistry::new();
    registry.register_in_memory(
        crate::index::IndexDescriptor::btree("person_pid", "Person", "pid").bind(
            crate::index::IndexId::from_raw(1),
            crate::index::GenerationId::from_raw(1),
        ),
    );

    let plan = LogicalOp::NodeScan {
        variable: "a".to_string(),
        labels: vec!["Person".to_string()],
        property_filters: vec![(
            "pid".to_string(),
            nx(Expr::PropertyAccess {
                expr: Box::new(Expr::Variable("a".to_string())),
                property: "other".to_string(),
            }),
        )],
    };

    let optimized = crate::planner::optimize_index_selection(plan, &registry);
    let explain = crate::planner::logical::LogicalPlan {
        root: optimized,
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
    }
    .explain();

    assert!(
        !explain.contains("IndexScan"),
        "self-referential key must not use an index point lookup, got:\n{explain}"
    );
    assert!(
        explain.contains("NodeScan"),
        "expected NodeScan, got:\n{explain}"
    );
}

/// Executor: a correlated IndexScan resolves `value_expr` against
/// `correlated_row`, so a per-outer-row key (`e.s`) reaches the index.
#[test]
fn index_scan_resolves_correlated_key() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let (env, builds) = btree_member(engine, &interner);
    let registry = &env.registry;

    let mut ctx = make_ctx_with_btree(&env, &mut interner, &allocator, &builds);
    execute_op(
        &LogicalOp::CreateIndex {
            name: "user_name_idx".to_string(),
            label: "User".to_string(),
            property: "name".to_string(),
            unique: false,
            sparse: false,
            filter: None,
            maintenance: None,
            on_duplicate_rename: None,
        },
        &mut ctx,
    )
    .expect("CREATE INDEX failed");

    // Outer row binds e.s = "Bob"; the index key is the correlated e.s.
    let mut corr = Row::new();
    corr.insert(
        "e.s".to_string(),
        coordinode_core::graph::types::Value::String("Bob".into()),
    );
    ctx.correlated_row = Some(corr);

    let index = registry.get("user_name_idx").expect("created").id;
    let rows = execute_op(
        &LogicalOp::IndexScan {
            variable: "n".to_string(),
            label: "User".to_string(),
            index,
            index_name: "user_name_idx".to_string(),
            property: "name".to_string(),
            value_expr: nx(Expr::PropertyAccess {
                expr: Box::new(Expr::Variable("e".to_string())),
                property: "s".to_string(),
            }),
        },
        &mut ctx,
    )
    .expect("correlated IndexScan failed");

    assert_eq!(
        rows.len(),
        1,
        "correlated IndexScan for e.s='Bob' should return one row, got {}",
        rows.len()
    );
    assert_eq!(
        rows[0].get("n.name"),
        Some(&coordinode_core::graph::types::Value::String("Bob".into())),
        "correlated IndexScan should resolve to Bob"
    );
}

/// Executor: an optional match run under an enclosing correlation (a
/// subquery's outer row) sees that row beside its own left row, so a right
/// side keyed by the outer row finds its node. A lost outer row read the key
/// as NULL and left the optional side empty.
#[test]
fn optional_match_under_an_enclosing_correlation_sees_the_outer_row() {
    use coordinode_core::graph::types::Value;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let (env, builds) = btree_member(engine, &interner);
    let mut ctx = make_ctx_with_btree(&env, &mut interner, &allocator, &builds);

    // The outer row binds o.k = "Bob"; the left side binds Alice alone.
    let mut outer = Row::new();
    outer.insert("o.k".to_string(), Value::String("Bob".into()));
    ctx.correlated_row = Some(outer.clone());
    let name_of = |variable: &str| {
        Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable(variable.to_string())),
            property: "name".to_string(),
        })
    };
    let join = LogicalOp::LeftOuterJoin {
        left: Box::new(LogicalOp::NodeScan {
            variable: "x".to_string(),
            labels: vec!["User".to_string()],
            property_filters: vec![(
                "name".to_string(),
                nx(Expr::Literal(Literal::String("Alice".into()))),
            )],
        }),
        right: Box::new(LogicalOp::Filter {
            input: Box::new(LogicalOp::NodeScan {
                variable: "u".to_string(),
                labels: vec!["User".to_string()],
                property_filters: vec![],
            }),
            predicate: nx(Expr::BinaryOp {
                left: name_of("u"),
                op: BinaryOperator::Eq,
                right: Box::new(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("o".to_string())),
                    property: "k".to_string(),
                }),
            }),
        }),
    };
    let rows = execute_op(&join, &mut ctx).expect("optional match");

    assert_eq!(rows.len(), 1, "one left row, one match: {rows:?}");
    assert_eq!(
        rows[0].get("u.name"),
        Some(&Value::String("Bob".into())),
        "the right side reads the outer key: {rows:?}"
    );
    assert!(
        !rows[0].contains_key("o.k"),
        "the outer row is seen, not joined: {rows:?}"
    );
    assert_eq!(
        ctx.correlated_row,
        Some(outer),
        "the outer row comes back after the join"
    );
}

// -- edgeprop_write_key routing --

#[test]
fn edgeprop_write_key_non_temporal_uses_legacy_shape() {
    let key = edgeprop_write_key("KNOWS", NodeId::from_raw(1), NodeId::from_raw(2), None);
    // Legacy shape: `edgeprop:KNOWS:<src 8B>:<tgt 8B>` — 9 + 5 + 1 + 8 + 1 + 8 = 32 bytes.
    assert_eq!(key.len(), 9 + "KNOWS".len() + 1 + 8 + 1 + 8);
    assert!(key.starts_with(b"edgeprop:KNOWS:"));
}

#[test]
fn edgeprop_write_key_temporal_appends_valid_from() {
    let key = edgeprop_write_key(
        "WORKS_AT",
        NodeId::from_raw(1),
        NodeId::from_raw(2),
        Some(1_700_000_000_000),
    );
    // Temporal shape adds `:<valid_from 8B>` (9 more bytes).
    let legacy_len = 9 + "WORKS_AT".len() + 1 + 8 + 1 + 8;
    assert_eq!(key.len(), legacy_len + 1 + 8);
}

#[test]
fn edgeprop_write_key_temporal_keys_sort_by_valid_from() {
    let early = edgeprop_write_key(
        "WORKS_AT",
        NodeId::from_raw(1),
        NodeId::from_raw(2),
        Some(1_000),
    );
    let late = edgeprop_write_key(
        "WORKS_AT",
        NodeId::from_raw(1),
        NodeId::from_raw(2),
        Some(2_000),
    );
    assert!(early < late, "earlier valid_from must sort first");
}

// ── L1+L2 cascade tracking ──────────────────────────────────────────────────────

/// L1 trip: nesting deeper than the depth limit returns `CascadeOverflow`
/// with the full chain attached for diagnostics.
#[test]
fn cascade_l1_depth_trips_with_chain() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.cascade_depth_limit = 2;
    ctx.cascade_fanout_limit = 100;

    ctx.cascade_enter("audit_a", None, None).expect("depth 1");
    ctx.cascade_enter("audit_b", None, None).expect("depth 2");
    let err = ctx.cascade_enter("audit_c", None, None).unwrap_err();
    match err {
        ExecutionError::CascadeOverflow {
            current,
            limit,
            chain,
        } => {
            assert_eq!(current, 3);
            assert_eq!(limit, 2);
            assert_eq!(chain, vec!["audit_a", "audit_b", "audit_c"]);
        }
        other => panic!("expected CascadeOverflow, got {other:?}"),
    }
    ctx.cascade_exit();
    ctx.cascade_exit();
}

/// L2 trip: a single trigger firing more than `cascade_fanout_limit`
/// times within one cascade root returns `CascadeFanoutOverflow`.
#[test]
fn cascade_l2_fanout_trips_for_repeated_trigger() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.cascade_depth_limit = 100;
    ctx.cascade_fanout_limit = 3;

    for _ in 0..3 {
        ctx.cascade_enter("counter", None, None)
            .expect("fanout within limit");
        ctx.cascade_exit();
    }
    let err = ctx.cascade_enter("counter", None, None).unwrap_err();
    match err {
        ExecutionError::CascadeFanoutOverflow {
            trigger,
            count,
            limit,
        } => {
            assert_eq!(trigger, "counter");
            assert_eq!(count, 4);
            assert_eq!(limit, 3);
        }
        other => panic!("expected CascadeFanoutOverflow, got {other:?}"),
    }
}

/// Per-trigger `CASCADE_LIMIT n` tightens the cluster default; effective limit = min.
#[test]
fn cascade_per_trigger_override_takes_min() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.cascade_depth_limit = 5;

    ctx.cascade_enter("t", Some(2), None)
        .expect("depth 1 within tight override");
    ctx.cascade_enter("t", Some(2), None)
        .expect("depth 2 within tight override");
    let err = ctx.cascade_enter("t", Some(2), None).unwrap_err();
    assert!(matches!(
        err,
        ExecutionError::CascadeOverflow { limit: 2, .. }
    ));
    ctx.cascade_exit();
    ctx.cascade_exit();
}

/// Per-trigger override cannot raise the limit above the cluster cap.
#[test]
fn cascade_per_trigger_override_cannot_exceed_cluster() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.cascade_depth_limit = 3;

    ctx.cascade_enter("t", Some(100), None).expect("depth 1");
    ctx.cascade_enter("t", Some(100), None).expect("depth 2");
    ctx.cascade_enter("t", Some(100), None).expect("depth 3");
    let err = ctx.cascade_enter("t", Some(100), None).unwrap_err();
    assert!(matches!(
        err,
        ExecutionError::CascadeOverflow { limit: 3, .. }
    ));
    ctx.cascade_exit();
    ctx.cascade_exit();
    ctx.cascade_exit();
}

/// `cascade_exit` decrements depth so sibling cascades start fresh.
#[test]
fn cascade_exit_decrements_depth_for_siblings() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.cascade_depth_limit = 2;

    ctx.cascade_enter("a", None, None).unwrap();
    ctx.cascade_enter("b", None, None).unwrap();
    ctx.cascade_exit();
    ctx.cascade_exit();
    assert_eq!(ctx.cascade_depth, 0);

    ctx.cascade_enter("c", None, None).expect("fresh cascade");
    ctx.cascade_enter("d", None, None).expect("nested");
    ctx.cascade_exit();
    ctx.cascade_exit();
}

/// `cascade_reset()` wipes per-trigger fanout counts.
#[test]
fn cascade_reset_clears_fanout_counts() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.cascade_fanout_limit = 2;
    ctx.cascade_depth_limit = 100;

    ctx.cascade_enter("t", None, None).unwrap();
    ctx.cascade_exit();
    ctx.cascade_enter("t", None, None).unwrap();
    ctx.cascade_exit();

    ctx.cascade_reset();
    ctx.cascade_enter("t", None, None)
        .expect("fanout counter cleared");
    ctx.cascade_exit();
}

/// A lookup answered from the records is refused only under work outside
/// the statement's budget: an operator the executor does not count, named
/// by the first one found, whether it runs beside the lookup or inside a
/// subquery an accounted operator evaluates. A plan of accounted operators
/// has none.
#[test]
fn the_first_unaccounted_operator_is_found_beside_and_inside() {
    use crate::plan::expr::{BinOp, Expr};
    use crate::planner::logical::LogicalPlan;
    let scan = || LogicalOp::NodeScan {
        variable: "u".into(),
        labels: vec!["U".into()],
        property_filters: vec![("email".into(), Expr::Literal(Value::String("a".into())))],
    };
    let extension = || LogicalOp::Extension {
        name: "ext".into(),
        payload: Vec::new(),
    };
    let subplan = |root| {
        Box::new(LogicalPlan {
            root,
            snapshot_ts: None,
            vector_consistency: Default::default(),
            read_consistency: Default::default(),
        })
    };
    let filtered = |predicate| LogicalOp::Filter {
        input: Box::new(scan()),
        predicate,
    };

    assert_eq!(
        first_unaccounted_operator(&filtered(Expr::ExistsSubplan(subplan(scan())))),
        None
    );
    assert_eq!(
        first_unaccounted_operator(&LogicalOp::Union {
            inputs: vec![scan(), extension()],
            all: true,
        }),
        Some("Extension")
    );
    assert_eq!(
        first_unaccounted_operator(&filtered(Expr::Binary {
            left: Box::new(Expr::Literal(Value::Bool(true))),
            op: BinOp::And,
            right: Box::new(Expr::ExistsSubplan(subplan(extension()))),
        })),
        Some("Extension")
    );
}

/// The bound the carried columns are charged by before copying: a clone of
/// any value measures no more than its source, whose strings, vectors and
/// lists may hold capacity past their length that a clone does not.
#[test]
fn a_cloned_value_never_measures_more_than_its_source() {
    let mut string = String::with_capacity(4096);
    string.push_str("short");
    let mut vector = Vec::with_capacity(512);
    vector.extend([1.0f32, 2.0]);
    let mut blob = Vec::with_capacity(1024);
    blob.extend([1u8, 2, 3]);
    let mut items = Vec::with_capacity(64);
    items.push(Value::String(string.clone()));
    items.push(Value::Int(1));
    let mut map = std::collections::BTreeMap::new();
    map.insert(
        String::with_capacity(256) + "k",
        Value::Array(items.clone()),
    );
    let mut rows = Vec::with_capacity(16);
    rows.push(vector.clone());
    let values = [
        Value::String(string),
        Value::Vector(vector),
        Value::Blob(blob.clone()),
        Value::Binary(blob),
        Value::Array(items),
        Value::Map(map),
        Value::MultiVector(rows),
        Value::Document(rmpv::Value::Array(vec![rmpv::Value::from("d"); 3])),
    ];
    for value in values {
        let copy = value.clone();
        assert!(
            copy.held_bytes() <= value.held_bytes(),
            "{value:?}: copy {} against source {}",
            copy.held_bytes(),
            value.held_bytes()
        );
    }
    let mut key = String::with_capacity(128);
    key.push_str("a.blob");
    assert!(
        coordinode_core::graph::types::map_entry_bytes(&key.clone())
            <= coordinode_core::graph::types::map_entry_bytes(&key)
    );
}

/// A grouped entity's columns are charged before they are copied into the
/// group's row: a budget they do not fit refuses them and the row gets none,
/// so a large entity is never copied past the statement's memory. Copying
/// first and charging the row afterwards would leave the copy in the row.
#[test]
fn a_grouped_entity_is_charged_before_its_columns_are_copied() {
    use coordinode_core::budget::QueryBudget;
    let mut from = Row::new();
    from.insert("a".into(), Value::Int(7));
    from.insert("a.blob".into(), Value::String("b".repeat(1 << 20)));
    from.insert("a.name".into(), Value::String("n".into()));
    from.insert("other.blob".into(), Value::String("o".repeat(1 << 20)));

    let small = QueryBudget::new(64 << 10);
    let mut out = Row::new();
    let refused = carry_entity_columns(&mut out, &from, "a", &small);
    assert!(
        matches!(refused, Err(ExecutionError::Budget(_))),
        "{refused:?}"
    );
    assert!(
        out.is_empty(),
        "copied before the refusal: {:?}",
        out.keys()
    );
    assert!(small.memory_peak() <= small.memory_limit());

    let ample = QueryBudget::new(16 << 20);
    let mut out = Row::new();
    let charged = carry_entity_columns(&mut out, &from, "a", &ample).expect("fits");
    // Only `a`'s own columns, not the key itself or another entity's.
    let mut keys: Vec<&String> = out.keys().collect();
    keys.sort();
    assert_eq!(keys, ["a.blob", "a.name"]);
    assert_eq!(ample.memory_used(), charged);
    assert!(charged > 1 << 20);
}

/// A commit the log refused for a reason of its own answers a statement as a
/// write conflict does, in the same words.
#[test]
fn a_commit_the_log_refused_answers_as_a_conflict() {
    use coordinode_storage::engine::transaction::CommitError;
    for answer in [commit_err_to_execution, catalog_commit_error] {
        let of = |refused| match answer(refused) {
            ExecutionError::Conflict(message) => message,
            other => unreachable!("not a conflict: {other:?}"),
        };
        assert_eq!(
            of(CommitError::RefusedByLog("the reason".into())),
            of(CommitError::Conflict("the reason".into()))
        );
    }
}

/// A LIMIT bounds the scan below it by a filter only where the filter can be
/// judged on the scan's own row with the same answer: said in its names, once
/// and for all, and with nothing a projection dropped or computed.
#[test]
fn a_limit_judges_a_filter_only_in_the_names_of_the_scan() {
    let condition = |text: &str| {
        let query = crate::cypher::parser::parse(text).expect("parse");
        let plan = crate::planner::build_logical_plan(&query).expect("plan");
        let LogicalOp::Limit { input, .. } = plan.root else {
            unreachable!("{text}: no LIMIT on top");
        };
        let mut residual = Vec::new();
        scan_rows_reach(&input, &Default::default(), &mut residual).map(|_| residual)
    };
    let same = condition("MATCH (n:Item) WHERE n.rank > 1 RETURN n LIMIT 1");
    assert_eq!(same.as_ref().map(Vec::len), Some(1));
    for bounded in [
        "WITH n WHERE n.rank > 1 RETURN n",
        "WITH n AS m WHERE m.rank > 1 RETURN m",
        "WITH *, 1 AS one WHERE n.rank > 1 RETURN n",
        "WITH n.rank AS r WHERE r > 1 RETURN r",
        "WITH n.rank AS n WHERE n > 1 RETURN n",
        "WITH n AS m WITH m.rank AS n WHERE n > 1 RETURN n",
        "WITH n.name AS r, n.rank AS r WHERE r > 1 RETURN r",
    ] {
        let text = format!("MATCH (n:Item) {bounded} LIMIT 1");
        assert_eq!(condition(&text), same, "{text}");
    }
    for unbounded in [
        // Not the value the condition reads, or not one the scan's row has.
        "WITH n.rank + 1 AS n WHERE n > 1 RETURN n",
        "WITH n.rank AS r WHERE n.name IS NULL RETURN r",
        "WITH n.body AS n WHERE n.rank > 1 RETURN n",
        "WITH n.rank AS n WHERE id(n) > 1 RETURN n",
        "WITH n.rank AS n, * WHERE n > 1 RETURN n",
        // The list variable is not the node its name would become.
        "WITH n AS m WHERE size([n IN m.tags WHERE n = m.rank]) > 1 RETURN m",
        // Another answer each time it is asked.
        "WHERE rand() > 0.5 RETURN n",
        "WHERE coalesce(n.rank, rand()) > 0.5 RETURN n",
    ] {
        let text = format!("MATCH (n:Item) {unbounded} LIMIT 1");
        assert_eq!(condition(&text), None, "{text}");
    }
}
