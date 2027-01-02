use super::*;
use crate::cypher::ast::{BinaryOperator, Expr};
use crate::executor::eval_neutral::eval_neutral;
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

/// Reads of a node by a test that is not about what the read holds, each paid
/// by a budget of its own.
trait ReadNode {
    fn mvcc_get_node(
        &mut self,
        shard_id: u16,
        node_id: NodeId,
    ) -> Result<Option<NodeRecord>, ExecutionError>;

    fn mvcc_get_node_temporal(
        &mut self,
        shard_id: u16,
        node_id: NodeId,
        valid_from: i64,
    ) -> Result<Option<NodeRecord>, ExecutionError>;
}

impl ReadNode for ExecutionContext<'_> {
    fn mvcc_get_node(
        &mut self,
        shard_id: u16,
        node_id: NodeId,
    ) -> Result<Option<NodeRecord>, ExecutionError> {
        let budget = QueryBudget::new(1 << 20);
        self.read_node(shard_id, node_id, &mut budget.empty_charge())
    }

    fn mvcc_get_node_temporal(
        &mut self,
        shard_id: u16,
        node_id: NodeId,
        valid_from: i64,
    ) -> Result<Option<NodeRecord>, ExecutionError> {
        let budget = QueryBudget::new(1 << 20);
        self.read_node_version(shard_id, node_id, valid_from, &mut budget.empty_charge())
    }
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
    seed_node_records(engine, shard_id, [node_id], record);
}

/// [`seed_node_record`] for each of `node_ids`, in one commit.
fn seed_node_records(
    engine: &StorageEngine,
    shard_id: u16,
    node_ids: impl IntoIterator<Item = NodeId>,
    record: &NodeRecord,
) {
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_modality::{LocalNodeStore, NodeStore as _};
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let read_ts = oracle.next();
    let mut txn = Transaction::begin(engine, Some(&oracle), read_ts);
    for node_id in node_ids {
        LocalNodeStore
            .put(&mut txn, shard_id, node_id, record)
            .expect("put node");
    }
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

/// A zero bound refuses a building index at once, with no sleep.
#[test]
fn a_zero_bound_refuses_a_building_index_at_once() {
    let (_dir, _oracle, engine, registry) = building_vector_index();

    let parks = coordinode_core::wait::parks();
    let result = gate(
        vector_indexes(&engine, &registry, std::time::Duration::ZERO),
        crate::index::vector_registry::Reader::Any,
        &unstopped(),
    );
    assert!(result.is_err(), "a building index with no wait is refused");
    assert_eq!(coordinode_core::wait::parks(), parks, "it slept");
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
        label_schema_cache: Default::default(),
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
                kinds: None,
                slot: None,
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
                kinds: None,
                slot: None,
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
                kinds: None,
                slot: None,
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
                kinds: None,
                slot: None,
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
                kinds: None,
                slot: None,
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
                kinds: vec![],
            }),
            items: vec![crate::planner::logical::ProjectItem {
                expr: nx(Expr::Variable("cnt".into())),
                alias: None,
                kinds: None,
                slot: None,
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
                kinds: vec![],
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
                    kinds: None,
                    slot: None,
                },
                crate::planner::logical::ProjectItem {
                    expr: nx(Expr::Variable("average".into())),
                    alias: None,
                    kinds: None,
                    slot: None,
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
            kinds: vec![],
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
            kinds: vec![],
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
            kinds: vec![],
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
            kinds: vec![],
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
            kinds: vec![],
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
            kinds: vec![],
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
            kinds: vec![],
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
                            kinds: None,
                            slot: None,
                        },
                        crate::planner::logical::ProjectItem {
                            expr: nx(Expr::PropertyAccess {
                                expr: Box::new(Expr::Variable("n".into())),
                                property: "age".into(),
                            }),
                            alias: Some("age".into()),
                            kinds: None,
                            slot: None,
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
                kinds: None,
                slot: None,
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
                kinds: None,
                slot: None,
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
            nodes: NodeNames::default(),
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

/// `rows` as a SET of `items` leaves them.
fn update_merged(
    rows: Vec<Row>,
    items: &[crate::plan::SetItem],
    ctx: &mut ExecutionContext<'_>,
) -> Result<Vec<Row>, ExecutionError> {
    let budget = Arc::clone(&ctx.budget);
    let mut kept = budget.empty_charge();
    let paying = (&budget, &mut kept);
    execute_update(
        rows,
        (items, Names::NODES),
        &ViolationMode::Fail,
        paying,
        ctx,
    )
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
    update_merged(rows, &items, &mut ctx).expect("set");
    ctx.mvcc_flush().expect("commit");
}

/// Give Alice a property large enough that a change of another one is
/// written as a delta.
fn make_alice_large(engine: &StorageEngine, interner: &mut FieldInterner) {
    set_alice(engine, interner, "bio", Value::String("x".repeat(4096)));
}

/// A change of a node a constraint holds for is judged on the record as the
/// statement leaves it, rebuilt from the stored one and the staged delta
/// within the statement's own memory: without room for that nothing is
/// published, and with it the same change lands. Bug prevented: the record
/// was rebuilt outside the budget, whatever its size.
#[test]
fn a_constraint_is_checked_within_the_memory_of_the_statement() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::schema::definition::{
        ConstraintKind, ConstraintState, NodeConstraint, SchemaMode,
    };
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    const LARGE: usize = 1 << 20;
    let (_dir, engine, mut interner) = setup_test_graph();
    set_alice(
        &engine,
        &mut interner,
        "bio",
        Value::String("x".repeat(LARGE)),
    );
    let mut schema = LabelSchema::new_node_id("User");
    schema.set_mode(SchemaMode::Flexible);
    schema.add_constraint(NodeConstraint {
        name: "named".into(),
        properties: vec!["name".into()],
        kind: ConstraintKind::NotNull,
        state: ConstraintState::Active,
        scope: None,
    });
    LocalSchemaStore::new(&engine)
        .save_label(&schema)
        .expect("schema");

    for (room, lands) in [(LARGE / 2, false), (8 * LARGE, true)] {
        let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        let rows = alice(&mut ctx);
        let items = vec![crate::plan::SetItem::Property {
            variable: "n".into(),
            property: "visits".into(),
            expr: nx(Expr::Literal(Literal::Int(7))),
        }];
        let rows = update_merged(rows, &items, &mut ctx).expect("set");
        assert_eq!(ctx.txn.node_deltas().len(), 1, "staged as a delta");
        // What is left to the statement when it comes to its commit.
        ctx.budget = Arc::new(QueryBudget::new(room as u64));
        let done = ctx.mvcc_flush();
        assert_eq!(ctx.budget.memory_used(), 0, "the record is given back");
        drop(ctx);
        if lands {
            done.expect("commit");
        } else {
            assert!(
                matches!(done, Err(ExecutionError::Budget(BudgetStop::Memory { .. }))),
                "{done:?}"
            );
        }
        let id = rows[0].get("n").and_then(|v| v.as_int()).expect("id") as u64;
        let record = read_node(&engine, 1, NodeId::from_raw(id)).expect("exists");
        let visits = interner.lookup("visits").expect("registered by the set");
        assert_eq!(record.get(visits), lands.then_some(&Value::Int(7)));
    }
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
    let rows = update_merged(rows, &items, &mut ctx).expect("set");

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
    let rows = update_merged(rows, &items, &mut ctx).expect("set");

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
    let rows = update_merged(rows, &items, &mut ctx).expect("set");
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
    update_merged(rows, &items, &mut ctx).expect("set");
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

/// A SET over many rows that is cancelled, or has no room for what it notes
/// of them, ends before it writes the first. Bug prevented: what each row
/// binds was gathered unpaid, with no look at the cancellation.
#[test]
fn a_set_stopped_while_it_looks_at_its_rows_writes_nothing() {
    use coordinode_core::budget::{BudgetStop, CHECK_EVERY, QueryBudget};
    let (_dir, engine, mut interner) = setup_test_graph();
    make_alice_large(&engine, &mut interner);
    let items: Vec<_> = ["visits", "seen"]
        .into_iter()
        .map(|property| crate::plan::SetItem::Property {
            variable: "n".into(),
            property: property.into(),
            expr: nx(Expr::Literal(Literal::Int(7))),
        })
        .collect();
    let rows_of = CHECK_EVERY as usize;
    for cancelled in [true, false] {
        let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        let rows = vec![alice(&mut ctx).remove(0); rows_of];
        // One byte a row, for the one variable the items name.
        ctx.budget = Arc::new(QueryBudget::new(rows_of as u64));
        if cancelled {
            ctx.budget = Arc::new(QueryBudget::new(1 << 30));
            ctx.budget.cancel();
        }
        let stopped = update_merged(rows, &items, &mut ctx).expect_err("stopped");
        let ExecutionError::Budget(stop) = stopped else {
            panic!("{stopped:?}");
        };
        if cancelled {
            assert!(matches!(stop, BudgetStop::Cancelled), "{stop:?}");
        } else {
            assert!(matches!(stop, BudgetStop::Memory { .. }), "{stop:?}");
        }
        assert!(ctx.txn.node_deltas().is_empty(), "a property was written");
        assert_eq!(ctx.write_stats.properties_set, 0);
    }
}

/// Which values of a SET are made for every row before the first is written:
/// those with a subquery and those they read, through one another. A text
/// nobody reads ahead waits for its row. Bug prevented: a value with a
/// subquery read what the items before it set as it was before the clause.
#[test]
fn a_set_makes_ahead_only_what_its_subqueries_stand_beside() {
    use crate::planner::logical::LogicalOp;
    let count = "COUNT { MATCH (x:Item) }";
    for (items, ahead, read) in [
        (
            format!("n.big = $text + '!', n.a = n.i, n.b = n.a, n.c = n.b + {count}, n.d = n.c"),
            vec![false, true, true, true, false],
            vec![false, true, true, false, false],
        ),
        // Another node's, and what an item after it sets, are not read.
        (
            format!("m.a = 1, n.c = n.a + {count}, n.a = 2"),
            vec![false, true, false],
            vec![],
        ),
        (
            format!("n.doc.a = 1, n.other = 2, n.c = n.doc.a + {count}"),
            vec![true, false, true],
            vec![true, false, false],
        ),
        (
            // How a property compares is declared by the labels of its node.
            format!("n += {{a: 1}}, n:Extra, n.c = n.a + {count}"),
            vec![true, true, true],
            vec![true, true, false],
        ),
    ] {
        let query = format!("MATCH (n:Item), (m:Item) SET {items}");
        let parsed = crate::cypher::parse(&query).expect(&query);
        let plan = crate::planner::build_logical_plan(&parsed).expect(&query);
        let LogicalOp::Update { items, .. } = &plan.root else {
            panic!("not a SET: {:?}", plan.root);
        };
        let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
        let seen = SeenAhead::of_clause(items, Names::NODES, &budget).expect(&query);
        assert_eq!(seen.ahead, ahead, "{query}");
        assert_eq!(seen.reads.is_some(), !read.is_empty(), "{query}");
        if !read.is_empty() {
            assert_eq!(seen.read, read, "{query}");
        }
    }
}

/// What a chain of items reads of one another is one list, which grows with
/// the chain. Bug prevented: each link made the list of all after it anew and
/// kept paying for the one before, so that the memory a SET took grew as the
/// square of its items.
#[test]
fn a_chain_of_set_items_takes_memory_in_proportion_to_its_length() {
    use crate::planner::logical::LogicalOp;
    use coordinode_core::budget::QueryBudget;
    const LINKS: usize = 512;
    let mut items = vec!["n.p1 = n.i".to_string()];
    items.extend((2..=LINKS).map(|p| format!("n.p{p} = n.p{}", p - 1)));
    items.push(format!("n.last = n.p{LINKS} + COUNT {{ MATCH (x:Item) }}"));
    let query = format!("MATCH (n:Item) SET {}", items.join(", "));
    let parsed = crate::cypher::parse(&query).expect("parse");
    let plan = crate::planner::build_logical_plan(&parsed).expect("plan");
    let LogicalOp::Update { items, .. } = &plan.root else {
        panic!("not a SET: {:?}", plan.root);
    };
    let budget = QueryBudget::new(1 << 30);
    let seen = SeenAhead::of_clause(items, Names::NODES, &budget).expect("seen");
    assert!(seen.ahead.iter().all(|ahead| *ahead));
    // Two flags an item, and a slot of at most 64 bytes for each property
    // read in a list that doubles.
    let peak = budget.memory_peak();
    let room = (2 * items.len() + 2 * 64 * (LINKS + 1)) as u64;
    assert!(peak <= room, "{peak} of {room} for {LINKS} links");
}

/// The types a row of a SET that skips is judged under take a table charged
/// before it is made and used again for the next row, and the definition the
/// statement has already read. Bug prevented: each node of the row had a copy
/// of the whole definition, paid for by nobody.
#[test]
fn judged_types_share_the_definition_and_pay_for_their_table() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let definition = Arc::new(LabelSchema::new_node_id("User"));
    ctx.label_schema_cache
        .insert("User".into(), Some(Arc::clone(&definition)));

    let budget = Arc::new(QueryBudget::new(1 << 20));
    let mut types = JudgedTypes::none(&budget);
    for id in [1, 2, 1] {
        let judged = types.read(NodeId::from_raw(id), &mut ctx).expect("read");
        assert!(judged.typed, "node {id}");
        let schema = judged.schema.as_ref().expect("declared");
        assert!(Arc::ptr_eq(schema, &definition), "node {id}: a copy");
    }
    assert_eq!(types.of.len(), 2);
    // Nodes there are not take a place too, and refuse nothing.
    for id in 1_000..1_100 {
        let judged = types.read(NodeId::from_raw(id), &mut ctx).expect("read");
        assert!(!judged.typed && judged.schema.is_none(), "node {id}");
    }
    let paid = budget.memory_used();
    let entries = types.of.capacity() * core::mem::size_of::<(NodeId, JudgedType)>();
    assert!(paid >= entries as u64, "{paid} for {entries}");
    // The next row: the labels of the one before are let go, not the table.
    types.clear();
    let table = budget.memory_used();
    assert!(entries as u64 <= table && table < paid, "{table} of {paid}");
    for id in [1, 2].into_iter().chain(1_000..1_100) {
        types.read(NodeId::from_raw(id), &mut ctx).expect("read");
    }
    assert_eq!(budget.memory_used(), paid, "the table is used again");
    drop(types);
    assert_eq!(budget.memory_used(), 0);

    let none = Arc::new(QueryBudget::new(1));
    let mut types = JudgedTypes::none(&none);
    let refused = types.read(NodeId::from_raw(1), &mut ctx).map(|_| ());
    assert!(
        matches!(
            refused,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert_eq!(types.of.capacity(), 0, "nothing is made that is not paid");
}

/// `User` at `revision`, declaring `properties` of them.
fn user_declaring(properties: usize, revision: u64) -> LabelSchema {
    use coordinode_core::schema::definition::{PropertyDef, PropertyType, SchemaMode};
    let mut schema = LabelSchema::new_node_id("User");
    // The users of the test graph have properties it does not declare.
    schema.mode = SchemaMode::Validated;
    schema.schema_revision = revision;
    for n in 0..properties {
        schema.add_property(PropertyDef::new(format!("p{n:05}"), PropertyType::String));
    }
    schema
}

/// Store the name of every id `interner` gave out: a commit that judges the
/// stored nodes reads the names from there.
#[allow(clippy::disallowed_types)] // stores the names where the registrar does
fn store_names(engine: &StorageEngine, interner: &FieldInterner) {
    use coordinode_core::graph::intern::{encode_field_id, field_id_key, field_name_key};
    use coordinode_storage::engine::partition::Partition;
    for (name, id) in interner.iter() {
        for (key, value) in [
            (field_name_key(name), encode_field_id(id).to_vec()),
            (field_id_key(id), name.as_bytes().to_vec()),
        ] {
            engine
                .put(Partition::Schema, &key, &value)
                .expect("store a name");
        }
    }
}

/// Commit `schema` to the catalog, and when it was.
fn publish(
    engine: &StorageEngine,
    oracle: &coordinode_core::txn::timestamp::TimestampOracle,
    schema: &LabelSchema,
) -> coordinode_core::txn::timestamp::Timestamp {
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};
    let mut txn = Transaction::begin(engine, Some(oracle), oracle.next());
    LocalSchemaStore::new(engine)
        .save_label_txn(&mut txn, schema)
        .expect("stage the definition");
    let committed = txn
        .commit(&CommitContext {
            write_concern: &WriteConcern::majority(),
            pipeline: None,
            id_gen: None,
        })
        .expect("publish the definition");
    committed.commit_ts.expect("a time")
}

/// What a label implies under its candidate is the candidate's list where it
/// declares one, sorted and each once as activating it leaves it, an empty one
/// included; otherwise, or when the candidate is not asked for, the list in
/// force. A long list is paid for, by its places alone.
#[test]
fn implied_names_are_those_the_candidate_would_leave() {
    use coordinode_core::budget::QueryBudget;
    use coordinode_core::schema::definition::LabelCandidate;
    let budget = QueryBudget::new(1 << 20);
    let mut schema = LabelSchema::new_node_id("User");
    schema.set_implies(vec!["Party".into(), "Agent".into()]);
    let names_of = |schema: &LabelSchema, candidate: bool| -> Vec<String> {
        let (names, _paid) = implied_names(schema, candidate, &budget).expect("room");
        names.iter().map(ToString::to_string).collect()
    };
    assert_eq!(names_of(&schema, true), ["Agent", "Party"], "no candidate");
    for (declared, expected) in [
        (None, vec!["Agent", "Party"]),
        (Some(vec![]), vec![]),
        (Some(vec!["Z", "A", "Z"]), vec!["A", "Z"]),
    ] {
        schema.set_candidate(LabelCandidate {
            properties: schema.properties.clone(),
            mode: schema.mode,
            implies: declared
                .as_ref()
                .map(|names| names.iter().map(ToString::to_string).collect()),
            operation: crate::index::GenerationId::from_raw(1),
        });
        assert_eq!(names_of(&schema, true), expected, "{declared:?}");
        assert_eq!(names_of(&schema, false), ["Agent", "Party"], "{declared:?}");
        let next = schema.candidate_schema().expect("a candidate");
        assert_eq!(next.implies(), expected, "as activating it does");
    }

    let many: Vec<String> = (0..1_000).map(|n| format!("L{n:04}")).collect();
    schema.set_implies(many.clone());
    let (names, paid) = implied_names(&schema, false, &budget).expect("room");
    assert_eq!(names.as_slice(), many);
    assert!(paid.bytes() >= (many.len() * size_of::<&str>()) as u64);
    drop((names, paid));
    let refused = implied_names(&schema, false, &QueryBudget::new(1_000)).map(drop);
    assert!(
        matches!(refused, Err(ExecutionError::Budget(_))),
        "{refused:?}"
    );
}

/// The first statement to need a definition pays for it before it is decoded
/// and for as long as it is kept: without room for it the statement is
/// refused, and holds nothing of it.
/// Bug prevented: the definition was decoded outside the statement's memory,
/// and only one another statement had read already was tested.
#[test]
fn a_definition_is_paid_for_by_the_statement_that_first_reads_it() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    let (_dir, engine, mut interner) = setup_test_graph();
    store_names(&engine, &interner);
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1_000));
    let large = user_declaring(4_000, 1);
    publish(&engine, &oracle, &large);
    // Less than it takes decoded, whatever pays for it.
    let short = large.to_msgpack().expect("encode").len() as u64;
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));

    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let budget = Arc::new(QueryBudget::new(short));
    ctx.budget = Arc::clone(&budget);
    let refused = ctx.shared_label_schema("User").map(|found| found.is_some());
    assert!(
        matches!(
            refused,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert_eq!(budget.memory_used(), 0, "nothing of it is kept");

    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let budget = Arc::clone(&ctx.budget);
    let read = ctx.shared_label_schema("User").expect("room for it");
    assert_eq!(read.map(|schema| (**schema).clone()), Some(large));
    let held = budget.memory_used();
    assert!(held > short, "{held} bytes paid of more than {short} held");
    ctx.shared_label_schema("User").expect("read already");
    assert_eq!(budget.memory_used(), held, "it is read and paid for once");
    ctx.label_schema_cache.clear();
    assert_eq!(budget.memory_used(), 0, "given back with it");
}

/// The check of what a write leaves pays for the definition it is held to,
/// one nobody has read before included: a small record under a large
/// definition is refused for memory where there is no room for that, and
/// judged by it where there is.
/// Bug prevented: the check paid for the record alone.
#[test]
fn a_check_of_what_is_written_pays_for_the_definition() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use coordinode_core::graph::node::encode_node_key;
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_storage::engine::transaction::Transaction;
    let (_dir, engine, interner) = setup_test_graph();
    store_names(&engine, &interner);
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1_000));
    let large = user_declaring(4_000, 1);
    publish(&engine, &oracle, &large);
    let short = large.to_msgpack().expect("encode").len() as u64;

    let written = |limit: u64| {
        let budget = QueryBudget::new(limit);
        let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
        // Alice, stored and small.
        txn.note_post_state_check(&encode_node_key(1, NodeId::from_raw(1)));
        let checked = check_post_state(&mut txn, &engine, &interner, None, Some(&budget));
        assert_eq!(budget.memory_used(), 0, "the check keeps nothing");
        (checked, budget.memory_peak())
    };
    let (refused, _) = written(short);
    assert!(
        matches!(
            refused,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    let (judged, peak) = written(1 << 30);
    judged.expect("room for the definition");
    assert!(peak > short, "{peak} bytes paid of more than {short} held");
}

/// A statement that reads the past pays for the definition in force then, not
/// for the current one: whichever of the two is the large one, only the read
/// that needs it is refused for it.
/// Bug prevented: a definition of the past was decoded by a path of its own,
/// outside the statement's memory.
#[test]
fn a_read_of_the_past_pays_for_the_definition_of_then() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    const MANY: usize = 4_000;
    for (then, now) in [(MANY, 1), (1, MANY)] {
        let (_dir, engine, mut interner) = setup_test_graph();
        store_names(&engine, &interner);
        let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1_000));
        let past = publish(&engine, &oracle, &user_declaring(then, 1));
        publish(&engine, &oracle, &user_declaring(now, 2));
        let limit = user_declaring(MANY, 1).to_msgpack().expect("encode").len() as u64;
        let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
        for (at, declared) in [(Some(past), then), (None, now)] {
            for limit in [limit, 1 << 30] {
                let what = format!("{declared} properties at {at:?} within {limit}");
                let mut ctx = make_ctx(&engine, &mut interner, &allocator);
                ctx.history_at = at;
                let budget = Arc::new(QueryBudget::new(limit));
                ctx.budget = Arc::clone(&budget);
                let read = ctx
                    .shared_label_schema("User")
                    .map(|found| found.map(|schema| schema.properties.len()));
                if declared == MANY && limit < 1 << 30 {
                    assert!(
                        matches!(read, Err(ExecutionError::Budget(BudgetStop::Memory { .. }))),
                        "{what}: {read:?}"
                    );
                    assert_eq!(budget.memory_used(), 0, "{what}");
                } else {
                    assert_eq!(read.expect(&what), Some(declared), "{what}");
                    assert!(budget.memory_used() > 0, "{what}: paid for by nobody");
                }
            }
        }
    }
}

/// A write commits only under the definitions its statement read, those of the
/// types a scan passed over included, whether the scan ended or was refused
/// midway: the definition changed meanwhile refuses the commit, and without
/// the scan it does not. Bug prevented: a scan that reads the catalog beside
/// the transaction and leaves out of it what it read.
#[test]
fn a_write_depends_on_the_types_a_scan_passed_over() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    const TITLE: usize = 256 << 10;
    for scanned_within in [None, Some(TITLE as u64 / 4), Some(64 << 20)] {
        let (_dir, engine, mut interner) = setup_test_graph();
        // Behind every User, and too long for the narrow scan.
        let title = [("title", Value::String("t".repeat(TITLE)))];
        insert_node(&engine, 1, 9, "Movie", &title, &mut interner);
        store_names(&engine, &interner);
        let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1_000));
        publish(&engine, &oracle, &user_declaring(1, 1));
        let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        ctx.mvcc_oracle = Some(&oracle);
        ctx.mvcc_read_ts = oracle.next();
        if let Some(limit) = scanned_within {
            ctx.budget = Arc::new(QueryBudget::new(limit));
            let scanned = execute_node_scan("m", &["Movie".to_string()], &[], &mut ctx);
            if limit < TITLE as u64 {
                assert!(
                    matches!(
                        scanned,
                        Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
                    ),
                    "{scanned:?}"
                );
            } else {
                assert_eq!(scanned.expect("scan").len(), 2);
            }
            assert!(ctx.label_schema_cache.has_read("User"), "kept: {limit}");
        }
        publish(&engine, &oracle, &user_declaring(1, 2));

        execute_op(
            &LogicalOp::CreateNode {
                input: None,
                variable: None,
                labels: vec!["Movie".to_string()],
                properties: Vec::new(),
            },
            &mut ctx,
        )
        .expect("staged");
        let committed = ctx.mvcc_flush();
        if scanned_within.is_none() {
            committed.expect("nothing it read has changed");
        } else {
            assert!(
                matches!(&committed, Err(ExecutionError::InvariantRefused(told))
                    if told.contains("SchemaRead") && told.contains("User")),
                "{scanned_within:?}: {committed:?}"
            );
        }
    }
}

/// Rows joined to a left one take the columns of the right rows with what
/// paid for them: once those rows are gone, exactly what the joined rows and
/// their list hold stays charged, a column both sides have held once. Bugs
/// prevented: the right columns were charged again as they moved, and the
/// list by its length, not the room it has.
#[test]
fn joined_rows_stay_charged_for_what_they_hold() {
    use crate::executor::row::row_columns_bytes;
    use std::borrow::Cow;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let text = |of: &str, bytes: usize| Value::String(of.repeat(bytes));
    let left = Row::from([
        ("own".to_string(), text("l", 100)),
        ("both".to_string(), text("b", 300)),
    ]);
    // The large one is moved into a copy of the left row, or, as the last,
    // into the left row itself.
    for large in [2, 4] {
        let rights: Vec<Row> = (0..5)
            .map(|nr| {
                let bytes = if nr == large { 1 << 20 } else { 10 };
                Row::from([
                    ("both".to_string(), text("b", 300)),
                    ("text".to_string(), text("r", bytes)),
                ])
            })
            .collect();
        let at = |row: &Row| row["text"].as_str().map(str::as_ptr);
        let places: Vec<_> = rights.iter().map(at).collect();
        let budget = Arc::new(QueryBudget::new(3 << 19));
        ctx.budget = Arc::clone(&budget);
        let paid = budget.reserve(row_columns_bytes(&left)).expect("the left");
        paid.keep_until_query_ends();
        let of_rights = rights.iter().map(row_columns_bytes).sum();
        let mut part = budget.reserve(of_rights).expect("the right");

        let mut shared = SharedNames {
            names: vec!["both"],
            edges: EdgeIdentities::default(),
        };
        let mut work = BatchedWork::new(&budget);
        let mut result = Vec::new();
        let moved = join_to_row(
            left.clone(),
            rights.into_iter().map(Cow::Owned),
            &mut shared,
            None,
            &mut work,
            &mut result,
            &mut ctx,
        )
        .expect("room for the large column once");
        work.finish().expect("no limit of work");
        let mut kept = budget.empty_charge();
        part.transfer(moved, &mut kept).expect("one budget");
        kept.keep_until_query_ends();
        drop(part);

        assert_eq!(result.len(), 5);
        assert!(
            result.capacity() > result.len(),
            "a list with room to spare"
        );
        assert!(result.iter().all(|row| row["own"] == left["own"]));
        let joined: Vec<_> = result.iter().map(at).collect();
        assert_eq!(joined, places, "the texts were copied");
        let list = result.capacity() * core::mem::size_of::<Row>();
        let held = result.iter().map(row_columns_bytes).sum::<u64>() + list as u64;
        assert_eq!(budget.memory_used(), held, "the large one is {large}");
    }
}

/// A join that takes a row past what one tree node holds pays for the nodes
/// the joined row has then, whether the right row is copied or moves, and
/// into a copy of the left row or the left row itself.
#[test]
fn a_join_past_one_tree_node_pays_for_the_nodes_it_makes() {
    use crate::executor::row::row_columns_bytes;
    use std::borrow::Cow;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    for (width, copied) in [
        (9, true),
        (9, false),
        (10, true),
        (10, false),
        (11, true),
        (11, false),
    ] {
        let left: Row = (0..width)
            .map(|at| (format!("c{at:02}"), Value::Int(at)))
            .collect();
        let rights: Vec<Row> = (0..3)
            .map(|nr| {
                Row::from([
                    ("c00".to_string(), Value::Int(0)),
                    ("text".to_string(), Value::String(nr.to_string().repeat(9))),
                ])
            })
            .collect();
        let budget = Arc::new(QueryBudget::new(1 << 20));
        ctx.budget = Arc::clone(&budget);
        let paid = budget.reserve(row_columns_bytes(&left)).expect("the left");
        paid.keep_until_query_ends();
        let of_rights = rights.iter().map(row_columns_bytes).sum();
        let mut part = budget.reserve(of_rights).expect("the right");
        let mut shared = SharedNames {
            names: vec!["c00"],
            edges: EdgeIdentities::default(),
        };
        let mut work = BatchedWork::new(&budget);
        let mut result = Vec::new();
        let given: Vec<Cow<'_, Row>> = if copied {
            rights.iter().map(Cow::Borrowed).collect()
        } else {
            rights.iter().cloned().map(Cow::Owned).collect()
        };
        let moved = join_to_row(
            left,
            given,
            &mut shared,
            None,
            &mut work,
            &mut result,
            &mut ctx,
        )
        .expect("room");
        work.finish().expect("no limit of work");
        assert_eq!(moved == 0, copied, "only an owned row moves");
        let mut kept = budget.empty_charge();
        part.transfer(moved, &mut kept).expect("one budget");
        kept.keep_until_query_ends();
        drop(part);

        let joined: Vec<usize> = result.iter().map(Row::len).collect();
        assert_eq!(joined, [width as usize + 1; 3]);
        let list = result.capacity() * core::mem::size_of::<Row>();
        let held = result.iter().map(row_columns_bytes).sum::<u64>() + list as u64;
        assert_eq!(
            budget.memory_used(),
            held,
            "{width} columns, copied: {copied}"
        );
    }
}

/// The rows a subquery gives are paid for with the list they are in, its free
/// places too, up to the row that makes it grow and past it. Bug prevented:
/// each row paid for one place, and the row after the thousand and twenty
/// fourth took a thousand free ones unpaid.
#[test]
fn the_rows_of_a_subquery_are_paid_for_with_their_list() {
    use crate::executor::row::row_columns_bytes;
    use crate::planner::logical::LogicalOp;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let query = "UNWIND range(1, 2) AS i CALL { WITH i RETURN i AS j } RETURN j";
    let parsed = crate::cypher::parse(query).expect("parse");
    let plan = crate::planner::build_logical_plan(&parsed).expect("plan");
    let mut op = &plan.root;
    let body = loop {
        op = match op {
            LogicalOp::CallSubquery { body, .. } => break body,
            LogicalOp::Project { input, .. } => input,
            other => panic!("no subquery under {other:?}"),
        };
    };
    let place = core::mem::size_of::<Row>();
    for (count, room) in [(1_024, 1_024), (1_025, 2_048)] {
        let rows: Vec<Row> = (0..count)
            .map(|at| Row::from([("i".to_string(), Value::Int(at))]))
            .collect();
        let budget = Arc::new(QueryBudget::new(1 << 24));
        ctx.budget = Arc::clone(&budget);
        let outer = rows.iter().map(row_columns_bytes).sum();
        let paid = budget.reserve(outer).expect("the outer rows");
        paid.keep_until_query_ends();
        let called = call_per_row(rows, body, false, |_, _, _| Ok(()), &mut ctx).expect("room");
        assert_eq!((called.len(), called.capacity()), (count as usize, room));
        let columns: u64 = called.iter().map(row_columns_bytes).sum();
        let held = columns + (called.capacity() * place) as u64;
        assert_eq!(budget.memory_used(), held, "{count} rows");
    }
}

/// A check there is no room for stops the statement and says nothing of the
/// value: a SET that passes over the values it cannot store must not pass over
/// one it could not check. With room, the repeated member is what refuses it.
#[test]
fn a_check_without_room_is_no_violation() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::schema::definition::PropertyType;
    let mut def = PropertyDef::new("tags", PropertyType::Array(Box::new(PropertyType::String)));
    def.unordered = vec![Vec::new()];
    let mut schema = LabelSchema::new_node_id("Doc");
    schema.mode = SchemaMode::Flexible;
    schema.add_property(def);
    let twice = Value::Array(vec![Value::String("x".repeat(1_000)); 2]);
    let judged = |limit| {
        let budget = QueryBudget::new(limit);
        let judged = set_property_violation(Some(&schema), "Doc", "tags", Some(&twice), &budget);
        assert_eq!(budget.memory_used(), 0, "the check's memory goes with it");
        judged
    };
    assert!(matches!(
        judged(1_000),
        Err(BudgetStop::Memory { limit: 1_000, .. })
    ));
    assert!(matches!(
        judged(1 << 20),
        Ok(Some(ExecutionError::DuplicateMember { .. }))
    ));
}

/// The labels a SET or REMOVE of one changes are a copy of the record's, paid
/// for before it is made.
#[test]
fn the_labels_to_change_are_paid_for_before_they_are_copied() {
    let labels: Vec<_> = (1..=1_000).map(|id| LabelId::new(id).unwrap()).collect();
    let record = NodeRecord::with_labels(labels.clone());
    let short = QueryBudget::new(1 << 10);
    let mut paid = short.empty_charge();
    assert!(matches!(
        labels_to_change(&record, &mut paid),
        Err(coordinode_core::budget::BudgetStop::Memory { .. })
    ));
    assert_eq!(paid.bytes(), 0);
    let ample = QueryBudget::new(1 << 20);
    let mut paid = ample.empty_charge();
    let copy = labels_to_change(&record, &mut paid).expect("room");
    assert_eq!(copy, labels);
    assert!(paid.bytes() >= (copy.capacity() * core::mem::size_of::<LabelId>()) as u64);
}

/// The first label a SET gives a node without one is the type the items after
/// it are judged under; before it nothing is refused, and a node with a type
/// keeps that one.
#[test]
fn a_node_without_a_label_is_judged_under_the_one_it_gets() {
    use crate::planner::logical::LogicalOp;
    use coordinode_core::schema::definition::SchemaMode;
    let (_dir, engine, mut interner) = setup_test_graph();
    seed_node_record(
        &engine,
        1,
        NodeId::from_raw(50),
        &NodeRecord::with_labels(Vec::new()),
    );
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let mut strict = LabelSchema::new_node_id("Strict");
    strict.set_mode(SchemaMode::Strict);
    ctx.label_schema_cache
        .insert("Strict".into(), Some(Arc::new(strict)));
    ctx.label_schema_cache.insert("User".into(), None);

    let query = "MATCH (n) SET n.nick = 1, n:Strict, n.nick = 1";
    let parsed = crate::cypher::parse(query).expect("parse");
    let plan = crate::planner::build_logical_plan(&parsed).expect("plan");
    let LogicalOp::Update { items, .. } = &plan.root else {
        panic!("not a SET: {:?}", plan.root);
    };
    let budget = Arc::new(QueryBudget::new(1 << 20));
    for (id, want) in [(50, [false, false, true]), (1, [false; 3])] {
        let row = Row::from([("n".to_string(), Value::Int(id))]);
        let mut types = JudgedTypes::none(&budget);
        let refused: Vec<bool> = items
            .iter()
            .map(|item| {
                let bound = (&row, Names::NODES);
                let refused =
                    item_violation(item, &Value::Int(1), bound, &[], &mut types, &mut ctx)
                        .expect("judged");
                if let Some(refused) = &refused {
                    let told = refused.to_string();
                    assert!(
                        told.contains("'nick'") && told.contains("'Strict'"),
                        "{told}"
                    );
                }
                refused.is_some()
            })
            .collect();
        assert_eq!(refused, want, "node {id}");
    }
}

/// The items after the one giving a node its first label see that label, with
/// SKIP and without it, and so does what follows the clause.
#[test]
fn a_node_without_a_label_shows_the_one_it_gets() {
    for skip in ["", " ON VIOLATION SKIP"] {
        let (_dir, engine, mut interner) = setup_test_graph();
        seed_node_record(
            &engine,
            1,
            NodeId::from_raw(50),
            &NodeRecord::with_labels(Vec::new()),
        );
        let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        let query = format!(
            "MATCH (n) WHERE id(n) = 50 SET n.before = size(labels(n)), n:User, \
             n.after = size(labels(n)){skip} \
             RETURN n.before AS before, n.after AS after, labels(n) AS labels"
        );
        let parsed = crate::cypher::parse(&query).expect("parse");
        let plan = crate::planner::build_logical_plan(&parsed).expect("plan");
        let rows = execute(&plan, &mut ctx).expect("execute");
        let user = Value::Array(vec![Value::String("User".into())]);
        let expected = Row::from([
            ("before".to_string(), Value::Int(0)),
            ("after".to_string(), Value::Int(1)),
            ("labels".to_string(), user),
        ]);
        assert_eq!(rows, [expected], "{query}");
    }
}

/// The check that no item changes a key ends within itself when the statement
/// is cancelled: it goes over every item for every row before anything is
/// written. Bug prevented: the whole pass ran uncounted, and the cancel was
/// noticed after it.
#[test]
fn a_cancelled_set_ends_in_its_key_check() {
    use crate::planner::logical::LogicalOp;
    use coordinode_core::budget::{BatchedWork, BudgetStop, CHECK_EVERY};
    let count = 2 * CHECK_EVERY as usize;
    let items: Vec<String> = (0..count).map(|i| format!("n.p{i} = 1")).collect();
    let query = format!("MATCH (n:Item) SET {}", items.join(", "));
    let parsed = crate::cypher::parse(&query).expect("parse");
    let plan = crate::planner::build_logical_plan(&parsed).expect("plan");
    let LogicalOp::Update { items, .. } = &plan.root else {
        panic!("not a SET: {:?}", plan.root);
    };
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let row = Row::from([("n".to_string(), Value::Int(1))]);

    let budget = QueryBudget::new(1 << 30);
    let mut work = BatchedWork::new(&budget);
    refuse_key_changes_in_set(&row, items, &mut work, &mut ctx).expect("no key is changed");
    work.finish().expect("not cancelled");

    budget.cancel();
    let mut work = BatchedWork::new(&budget);
    let ended = refuse_key_changes_in_set(&row, items, &mut work, &mut ctx);
    assert!(
        matches!(ended, Err(ExecutionError::Budget(BudgetStop::Cancelled))),
        "{ended:?}"
    );
}

#[test]
fn delete_removes_from_storage() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    // First, verify Alice exists
    assert!(read_node(&engine, 1, NodeId::from_raw(1)).is_some());

    // DETACH DELETE node 1 (Alice): it has edges, so DETACH is required.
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
            nodes: NodeNames::default(),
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
            nodes: NodeNames::default(),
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
            nodes: NodeNames::default(),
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
            nodes: NodeNames::default(),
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
            nodes: NodeNames::default(),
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
            nodes: NodeNames::default(),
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
            nodes: NodeNames::default(),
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
                nodes: NodeNames::default(),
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
                nodes: NodeNames::default(),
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
                kinds: None,
                slot: None,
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
                kinds: None,
                slot: None,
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
                kinds: None,
                slot: None,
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
                kinds: None,
                slot: None,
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
                kinds: None,
                slot: None,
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
                kinds: None,
                slot: None,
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
            kinds: vec![],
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

/// The shape of a type whose edges `column` tells apart, held to the budget
/// of `ctx`.
fn identified_by(column: &str, value_type: PropertyType) -> EdgeShape {
    EdgeShape::Discriminated(Arc::new(EdgeDiscriminator {
        column: column.into(),
        value_type,
    }))
}

/// A worker takes room for the keys it reads properties by and for no longer
/// one: a type that keeps several relationships between two nodes has them in
/// hand when the rows are built, however long its name. Bug prevented: the
/// longest type of the pattern was paid for, whether its keys were made or
/// not.
#[test]
fn a_worker_pays_for_no_key_it_does_not_make() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let long = "L".repeat(40_000);
    // The room taken for a type holds the key of any version of a pair.
    let versioned = coordinode_core::graph::edge::edgeprop_instance_key_len;
    let long_key = versioned(&long, size_of::<i64>()) as u64;
    let edge_types = ["KNOWS".to_string(), long];
    let row = Row::from([("a".to_string(), Value::Int(1))]);
    let hop = |edge_type, target| {
        let hop = Hop {
            target,
            edge_type,
            incoming: false,
            instance: None,
        };
        (1, hop)
    };
    let (short_type, long_type) = (0, 1);

    let mut built = |of_long: EdgeShape, neighbors: &[(u64, Hop)]| {
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        ctx.mvcc_snapshot = Some(engine.view_snapshot());
        // Room for the rows and the short type's key alone.
        ctx.budget = Arc::new(QueryBudget::new(long_key - 1));
        let budget = Arc::clone(&ctx.budget);
        let edge_shapes = [EdgeShape::Sole, of_long];
        let params = TraverseParams {
            source: "a",
            edge_types: &edge_types,
            direction: Direction::Outgoing,
            target_variable: "b",
            target_labels: &[],
            length: None,
            edge_variable: Some("r"),
            target_filters: &[],
            edge_filters: &[],
            edge_shapes: &edge_shapes,
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
            target_dedup: None,
        };
        let source = RowSource {
            params: &params,
            filters: &TraversalFilters::of(&params, &ctx),
            crossed: &[],
            earlier: &[],
        };
        let mut out = KeptRows::on(&budget);
        let left = rows_in_parallel::<()>(neighbors, &row, source, &mut out, &mut ctx)?;
        assert!(
            left.0.is_empty(),
            "left to the sequential path: {:?}",
            left.0
        );
        Ok::<_, ExecutionError>(out.into_rows())
    };

    // A relationship its pair has one of is read by its key.
    let refused = built(EdgeShape::Sole, &[hop(long_type, 2)]).expect_err("no room for the key");
    assert!(
        matches!(
            refused,
            ExecutionError::Budget(BudgetStop::Memory { requested, .. }) if requested == long_key
        ),
        "{refused:?}"
    );
    let several = identified_by("k", PropertyType::String);
    let short = [hop(short_type, 2), hop(short_type, 3)];
    let rows = built(several, &short).expect("no long key to pay for");
    let reached: Vec<_> = rows.iter().map(|row| row.get("b").cloned()).collect();
    assert_eq!(reached, [2, 3].map(|id| Some(Value::Int(id))));
}

/// A walk is charged for what it holds and once: the lists of its hops, steps
/// and edges of several with the room they have, the map of the nodes it
/// expanded, and what each discriminator allocated.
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
        identified_by("fact_id", PropertyType::Binary),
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
    let mut followed = Followed::over(&edge_types, params.direction, &budget).expect("a key");
    walk.step(&params, &mut followed, &mut ctx).expect("step");
    drop(followed);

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
    // Every list and the map of the nodes expanded with all the room it has.
    // The edges' properties are not kept: no variable is bound to them.
    let expected = list_bytes::<Hop>(walk.hops.capacity())
        + list_bytes::<PathStep>(walk.steps.capacity())
        + list_bytes::<CrossedEdge>(walk.crossed.edges.capacity())
        + crate::executor::row::table_bytes::<(u64, core::ops::Range<usize>)>(
            walk.expanded.capacity(),
        )
        + identifiers as u64;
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
            elements: crate::plan::expr::Elements::VALUES,
            unread_above: Vec::new(),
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
            elements: crate::plan::expr::Elements::VALUES,
            unread_above: Vec::new(),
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
            elements: crate::plan::expr::Elements::VALUES,
            unread_above: Vec::new(),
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

    let results = execute_shortest_path(vec![input_row], &sp, &mut ctx).expect("sp");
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

    let results = execute_shortest_path(vec![input_row], &sp, &mut ctx).expect("sp");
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

    let results = execute_shortest_path(vec![input_row], &sp, &mut ctx).expect("sp");
    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].get("p"),
        Some(&Value::Null),
        "unreachable → NULL"
    );
}

/// The rows a shortest path is found for go on as they are, with the path and
/// nothing else to pay for, and those that bind no node at an end do not go
/// on. Bug prevented: each row was copied whole before its copy was charged.
#[test]
fn a_shortest_path_pays_for_its_path_alone() {
    use crate::executor::row::row_held_bytes;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let row = |source: Value| {
        let text = Value::String("t".repeat(1 << 20));
        Row::from([
            ("a".to_string(), source),
            ("b".to_string(), Value::Int(2)),
            ("t".to_string(), text),
        ])
    };
    let rows = vec![row(Value::Null), row(Value::Int(1))];
    let carried = row_held_bytes(&rows[1]);
    // Room for the traversal and the path, and not for a copy of a row.
    ctx.budget = Arc::new(QueryBudget::new(carried / 2));
    let sp = ShortestPathParams {
        source: "a",
        target: "b",
        edge_types: &["KNOWS".into()],
        direction: Direction::Outgoing,
        max_depth: 10,
        path_variable: "p",
    };

    let results = execute_shortest_path(rows, &sp, &mut ctx).expect("room for the path");
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].get("a"), Some(&Value::Int(1)));
    let Some(path @ Value::Path(_)) = results[0].get("p") else {
        panic!("a path, got {:?}", results[0].get("p"));
    };
    // Its name and what it holds: the row's node has a place for it.
    let added = 1 + path.allocated_bytes();
    assert_eq!(row_held_bytes(&results[0]), carried + added);
    let used = ctx.budget.memory_used();
    assert!(used >= added, "{used} charged of {added} added");
}

/// Scoring no documents follows no relationship, so it takes no room for the
/// key of one, and what it is given to compare with is judged all the same.
/// Bug prevented: the key was made before the first document was looked at.
#[test]
fn scoring_no_documents_makes_no_key() {
    use crate::plan::expr::Expr;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.budget = Arc::new(QueryBudget::new(0));
    let weight = Expr::Literal(Value::Float(0.5));
    let mut scored = |query: Value| {
        let weights = [&weight, &weight, &weight];
        execute_doc_score(Vec::new(), "d", &Expr::Literal(query), weights, &mut ctx)
    };

    let none = scored(Value::Vector(vec![1.0, 0.0])).expect("nothing to pay for");
    assert_eq!(none, []);
    for (query, told) in [
        (Value::String("near".into()), "must be a vector"),
        (Value::Vector(Vec::new()), "query vector is empty"),
    ] {
        let refused = scored(query).expect_err(told);
        assert!(
            matches!(&refused, ExecutionError::Unsupported(why) if why.contains(told)),
            "{refused:?}"
        );
    }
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

    let results = execute_shortest_path(vec![input_row], &sp, &mut ctx).expect("sp");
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
            kinds: vec![],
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
            kinds: vec![],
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
            kinds: vec![],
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
            group_by: vec![crate::planner::logical::GroupKey {
                expr: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "category".into(),
                }),
                column: None,
            }],
            kinds: vec![],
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
            kinds: vec![],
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
                    kinds: vec![],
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
                    kinds: None,
                    slot: None,
                }],
                distinct: false,
                asked_revisions: None,
            }),
            items: vec![ProjectItem {
                expr: nx(Expr::Variable("cnt".into())),
                alias: Some("total".into()),
                kinds: None,
                slot: None,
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
            nodes: NodeNames::default(),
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
            nodes: NodeNames::default(),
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

    let mut paid = ctx.budget.empty_charge();
    let types = ctx.list_edge_types(&mut paid).expect("list_edge_types");
    assert!(types.is_empty(), "no edge types in empty schema");
    assert_eq!(paid.bytes(), 0);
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

    let mut paid = ctx.budget.empty_charge();
    let mut types = ctx.list_edge_types(&mut paid).expect("list_edge_types");
    types.sort();
    assert_eq!(types, vec!["FOLLOWS", "LIKES"]);
    let names: usize = types.iter().map(String::len).sum();
    assert!(paid.bytes() >= names as u64, "the names are paid for");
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
    let mut paid = ctx.budget.empty_charge();
    let types = ctx.list_edge_types(&mut paid).expect("list_edge_types");
    assert_eq!(types, ["WORKS_AT"]);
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
            nodes: NodeNames::default(),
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
/// with every other, by one shared name as by many.
#[test]
fn versions_of_one_pair_join_without_comparing_all() {
    const VERSIONS: i64 = 512;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    for others in [0, 40] {
        let nodes: Vec<String> = (0..others).map(|at| format!("a{at}")).collect();
        let versions: Vec<Row> = (0..VERSIONS)
            .map(|n| {
                let mut row = Row::from([
                    ("r".to_string(), Value::String("CITES".into())),
                    ("r.__type__".to_string(), Value::String("CITES".into())),
                    ("r.__src__".to_string(), Value::Int(1)),
                    ("r.__tgt__".to_string(), Value::Int(2)),
                    ("r.n".to_string(), Value::Int(n)),
                ]);
                row.extend(nodes.iter().map(|node| (node.clone(), Value::Int(1))));
                row
            })
            .collect();
        let names = nodes.iter().map(String::as_str).chain(["r"]).collect();
        let mut shared = SharedNames {
            names,
            edges: EdgeIdentities::default(),
        };
        let shape = identified_by("n", PropertyType::Int);
        shared.edges.shapes.insert("CITES".to_string(), Ok(shape));

        let before = ctx.budget.work_done();
        let joined = join_by_shared_names(versions.clone(), &versions, &mut shared, None, &mut ctx)
            .expect("join");
        assert_eq!(joined, versions);
        let work = ctx.budget.work_done() - before;
        // What a row shares and the three parts that tell its relationship:
        // hashed on both sides, compared once, and a little for the row.
        let values = nodes.len() as u64 + 4;
        let most = 4 * values * VERSIONS as u64;
        assert!(work <= most, "{work} for {VERSIONS} rows of {values}");
    }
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
    // Four slots of the list and the far node kept: the one the rows of node 1
    // do not agree on is paid for no longer, only the tree node its row had it
    // in, which stays with the emptied row.
    let slots = 4 * core::mem::size_of::<(i64, Row)>() as u64;
    let nodes = 2 * coordinode_core::graph::types::map_nodes_bytes(1);
    let kept = bound[0].starts.iter();
    let contents = kept.map(|(_, reached)| crate::executor::row::row_contents_bytes(reached));
    assert_eq!(held.bytes(), slots + nodes + contents.sum::<u64>());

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
            .map(crate::executor::row::row_columns_bytes)
            .sum::<u64>()
            + list_bytes::<Row>(rows.capacity());
        // What is known of the label's definition is paid for apart.
        ctx.label_schema_cache.clear();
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

    ctx.sync_txn_state();
    // First call materialises the scope and tracks one key.
    {
        let scope = ctx.txn.ensure_occ_scope().expect("MVCC mode → Some");
        scope.track(Partition::Node, b"k1");
    }
    // Second call returns the SAME scope — k1 is still tracked.
    let scope = ctx.txn.ensure_occ_scope().expect("still Some");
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
            coordinode_modality::node::copy::read(
                &reader,
                ctx.shard_id,
                id,
                25,
                &mut budget.empty_charge()
            )
            .expect("read"),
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
                    coordinode_modality::node::copy::read(
                        &reader,
                        shard,
                        id,
                        15,
                        &mut coordinode_core::budget::QueryBudget::new(1 << 20).empty_charge()
                    )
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

/// What `work` allocated, with the most of it that stood over what it paid for
/// at that moment.
fn paid_by<T>(
    budget: &Arc<coordinode_core::budget::QueryBudget>,
    work: impl FnOnce() -> T,
) -> (T, usize, u64) {
    let (spent, before) = (Arc::clone(budget), budget.memory_used());
    // The work gives back nothing it did not take.
    let paid = Arc::new(move || spent.memory_used() - before);
    let (value, held) = coordinode_test_fixtures::alloc_peak::held_against(paid, work);
    let unpaid = held
        .whole_over
        .map_or(0, |(_, held, paid)| held as u64 - paid);
    (value, held.whole, unpaid)
}

/// The name of a label met by its identity is paid for before it is copied out
/// of the catalog, by a statement and by a pass of its own over the catalog,
/// and without room for it no copy is made. Bug prevented: the name was copied
/// first, and refused with the copy made.
#[test]
fn a_label_name_is_paid_for_before_it_is_copied_out() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use coordinode_modality::LocalSchemaStore;
    const NAME: usize = 32 << 10;
    let fixture = coordinode_test_fixtures::engine_unflushed();
    let engine = &fixture.engine;
    let id = bind(engine, &"N".repeat(NAME));
    let told = |by: &str, limit: u64, (read, made, unpaid): (Result<usize, _>, usize, u64)| {
        // The key it is looked up by is no part of it.
        assert!(
            unpaid < NAME as u64 / 8,
            "{by}, limit {limit}: {unpaid} bytes unpaid"
        );
        match read {
            Ok(length) => assert_eq!((length, limit), (NAME, 1 << 20), "{by}"),
            Err(ExecutionError::Budget(BudgetStop::Memory { .. })) => {
                assert_eq!(limit, NAME as u64 / 2, "{by}");
                assert!(made < NAME / 8, "{by}: {made} bytes made");
            }
            Err(other) => panic!("{by}, limit {limit}: {other:?}"),
        }
    };
    for limit in [1 << 20, NAME as u64 / 2] {
        let budget = Arc::new(QueryBudget::new(limit));
        let mut catalog = LabelCatalog::on(&budget);
        let mut reads = SnapshotReads {
            store: LocalSchemaStore::new(engine),
            snapshot: engine.snapshot(),
        };
        let read = paid_by(&budget, || catalog.name(&mut reads, id).map(str::len));
        told("a pass", limit, read);

        let mut interner = FieldInterner::new();
        let allocator = NodeIdAllocator::new(0);
        let mut ctx = make_ctx(engine, &mut interner, &allocator);
        let budget = Arc::new(QueryBudget::new(limit));
        ctx.budget = Arc::clone(&budget);
        let read = paid_by(&budget, || ctx.label_name(id).map(str::len));
        told("a statement", limit, read);
    }
}

/// What a type implies is paid for from the walk that finds it until the
/// catalog forgets it: another reader taking all the room left in between, as
/// a chunk beside this one may, refuses nothing. Asked for again, for each node
/// of the type, it takes neither room nor work nor memory, however many labels
/// it is and however long their names; a list of them made for a node is paid
/// for first. Bugs prevented: the walk gave its room back and the catalog asked
/// for the same list anew; each node of a type implying many labels made a list
/// of them, and a copy of its type's name, which nothing paid for.
#[test]
fn what_a_type_implies_stays_paid_for_until_it_is_kept() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use coordinode_core::schema::definition::LabelCandidate;
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    let dir = tempfile::tempdir().expect("tempdir");
    let oracle = Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(100)));
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open_with_oracle(&config, oracle.clone()).expect("open");
    let store = LocalSchemaStore::new(&engine);
    // `Leaf` implies `Mid`, which implies many more. The candidate of `Leaf`
    // adds one. `First` makes the table of what is kept: a second type fits.
    // The names are long: a copy of one is seen beside anything else.
    let long = |name: &str| format!("{name}{}", "x".repeat(1 << 10));
    let bases: Vec<String> = (0..100).map(|n| long(&format!("Base{n:03}"))).collect();
    let [first_name, leaf_name] = ["First", "Leaf"].map(long);
    for (name, implies) in [
        ("Mid", bases.clone()),
        (first_name.as_str(), vec!["Mid".to_string()]),
        (leaf_name.as_str(), vec!["Mid".to_string()]),
    ] {
        let mut schema = LabelSchema::new_node_id(name);
        schema.set_implies(implies);
        if name == leaf_name {
            schema.set_candidate(LabelCandidate {
                properties: schema.properties.clone(),
                mode: schema.mode,
                implies: Some(vec!["Mid".into(), "More".into()]),
                operation: crate::index::GenerationId::from_raw(1),
            });
            bind(&engine, "More");
        }
        store.save_label(&schema).expect("save");
    }
    let [first, leaf] = [&first_name, &leaf_name].map(|name| bind(&engine, name));
    // Itself is not among what a type implies.
    let implies = |candidate: bool| bases.len() + 1 + usize::from(candidate);
    // Room to read the definitions, each paid for by the most its encoding could
    // decode to. What is left of it is taken once they are known.
    let limit = 64 << 20;

    for candidate in [false, true] {
        let budget = Arc::new(QueryBudget::new(limit));
        let mut catalog = LabelCatalog::on(&budget);
        let mut reads = SnapshotReads {
            store: LocalSchemaStore::new(&engine),
            snapshot: engine.snapshot(),
        };
        // As for a node of type `label`: how many labels it gains when asked of
        // the candidates.
        let asked = |catalog: &mut LabelCatalog<'_>, reads: &mut SnapshotReads<'_>, label| {
            let stored = [label];
            if candidate {
                let mut list = budget.empty_charge();
                let gained = catalog.gained(reads, &stored, &stored, &mut list)?;
                Ok(gained.len())
            } else {
                catalog.bind(reads, &stored)?;
                catalog.schema_of(reads, label).map(|_| 0)
            }
        };
        asked(&mut catalog, &mut reads, first).expect("room");
        let implied = catalog
            .compile(&mut reads, (leaf, candidate))
            .expect("room");
        assert_eq!(implied.as_slice().len(), implies(candidate));
        let mut beside = budget.empty_charge();
        beside.grow(limit - budget.memory_used()).expect("the rest");
        let view = &mut catalog.view;
        let known = match candidate {
            true => view.candidate_implied_mut(),
            false => view.implied_mut(),
        };
        known
            .keep(leaf, implied, &mut catalog.paid)
            .expect("paid for since it was found");
        assert_eq!(budget.memory_used(), limit);
        let work = budget.work_done();
        // With no room at all, a list of its own is refused.
        match (candidate, asked(&mut catalog, &mut reads, leaf)) {
            (false, Ok(0)) | (true, Err(ExecutionError::Budget(BudgetStop::Memory { .. }))) => {}
            (_, other) => panic!("candidate {candidate}: {other:?}"),
        }
        assert_eq!((budget.memory_used(), budget.work_done()), (limit, work));
        drop(beside);
        let used = budget.memory_used();
        let (gained, made, unpaid) = paid_by(&budget, || asked(&mut catalog, &mut reads, leaf));
        let gained = gained.expect("known already");
        assert_eq!(gained, if candidate { implies(true) } else { 0 });
        assert_eq!(made, gained * size_of::<LabelId>(), "candidate {candidate}");
        assert_eq!(unpaid, 0, "candidate {candidate}");
        assert_eq!((budget.memory_used(), budget.work_done()), (used, work));
        drop(catalog);
        assert_eq!(budget.memory_used(), 0, "all of it goes back");
    }

    for candidate in [false, true] {
        let mut interner = FieldInterner::new();
        let allocator = NodeIdAllocator::new(0);
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        let budget = Arc::new(QueryBudget::new(limit));
        ctx.budget = Arc::clone(&budget);
        ctx.mvcc_oracle = Some(&oracle);
        ctx.mvcc_read_ts = oracle.next();
        // As for a node of type `label`: how many labels the list made for it
        // holds.
        let asked = |ctx: &mut ExecutionContext<'_>, label: LabelId| match candidate {
            true => ctx.candidate_carried_labels(&[label]).map(|l| l.len()),
            false => ctx.bind_membership(&[label]).map(|()| 0),
        };
        asked(&mut ctx, first).expect("room");
        let implied = ctx.compiled(leaf, candidate).expect("room");
        assert_eq!(implied.as_slice().len(), implies(candidate));
        let mut beside = budget.empty_charge();
        beside.grow(limit - budget.memory_used()).expect("the rest");
        let known = match candidate {
            true => ctx.labels.candidate_implied_mut(),
            false => ctx.labels.implied_mut(),
        };
        ctx.label_schema_cache
            .pay_for_labels(&ctx.budget, |paid| known.keep(leaf, implied, paid))
            .expect("paid for since it was found");
        assert_eq!(budget.memory_used(), limit);
        drop(beside);
        // The transaction takes note of the type once.
        asked(&mut ctx, leaf).expect("room");
        let (used, work) = (budget.memory_used(), budget.work_done());
        let (listed, made, unpaid) = paid_by(&budget, || asked(&mut ctx, leaf));
        let listed = listed.expect("known already");
        assert_eq!(listed, if candidate { 1 + implies(true) } else { 0 });
        assert_eq!(made, listed * size_of::<LabelId>(), "candidate {candidate}");
        assert_eq!(unpaid, 0, "candidate {candidate}");
        assert_eq!((budget.memory_used(), budget.work_done()), (used, work));
        ctx.labels = Default::default();
        ctx.label_schema_cache.clear();
    }
}

/// The row a read by node id builds takes the properties of the record with
/// what the read paid for them, so a large one needs room once. Without that
/// room the read is refused before the record is made. A row kept stays
/// charged for the statement at exactly what it holds, its list slot included;
/// a row an inline filter rejects leaves nothing charged. What the statement
/// knows of the label's definition it pays for apart, so that is let go first.
#[test]
fn a_node_row_read_by_id_takes_what_the_read_paid_for() {
    use crate::executor::row::row_held_bytes;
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

    // No room for the name even once.
    ctx.budget = Arc::new(QueryBudget::new(large as u64 / 2));
    let refused = scan_by_node_id("n", &labels, 91, &[], &mut ctx);
    match refused {
        Err(ExecutionError::Budget(BudgetStop::Memory { requested, .. })) => {
            assert!(
                requested >= large as u64,
                "{requested} asked before it is read"
            );
        }
        other => panic!("the name does not fit: {other:?}"),
    }
    // What is known of the label is paid for apart, and goes with what pays
    // for it.
    ctx.labels = Default::default();
    ctx.label_schema_cache.clear();
    assert_eq!(ctx.budget.memory_used(), 0, "nothing stays charged");

    // The name moves from the record into the row with what paid for it: room
    // for it once is enough.
    ctx.budget = Arc::new(QueryBudget::new(large as u64 * 3 / 2));
    let rows = scan_by_node_id("n", &labels, 91, &[], &mut ctx).expect("fits once");
    let [row] = rows.as_slice() else {
        panic!("one row: {rows:?}");
    };
    assert_eq!(
        crate::executor::row::property(row, "n", "name"),
        Some(&Value::String("n".repeat(large)))
    );
    ctx.labels = Default::default();
    ctx.label_schema_cache.clear();
    assert_eq!(
        ctx.budget.memory_used(),
        row_held_bytes(row),
        "the row, its place in the list once, stays charged for the statement"
    );

    ctx.budget = Arc::new(QueryBudget::new(64 << 20));
    let filter = [(
        "tag".to_string(),
        crate::plan::expr::Expr::Literal(Value::String("other".into())),
    )];
    let none = scan_by_node_id("n", &labels, 91, &filter, &mut ctx).expect("filtered");
    assert!(none.is_empty());
    ctx.labels = Default::default();
    ctx.label_schema_cache.clear();
    assert_eq!(
        ctx.budget.memory_used(),
        0,
        "a row the filter rejects leaves nothing charged"
    );
}

/// A scan charges the columns of a row in as few steps as it can tell them,
/// and ends holding exactly its rows and their list, whatever the number of
/// properties makes of the row's nodes: none, a leaf filled to its last place,
/// a leaf split. A node with changes pending is charged as changed. Bug
/// prevented: the place of a row in the list was charged for the row as well.
#[test]
fn a_scan_ends_holding_exactly_its_rows() {
    use crate::executor::row::row_columns_bytes;
    use coordinode_core::budget::QueryBudget;
    use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let label = bind(&engine, "Wide");
    let fields: Vec<u32> = (0..26)
        .map(|at| interner.intern(&format!("p{at}")))
        .collect();
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    for count in 0..=fields.len() {
        let mut record = NodeRecord::new(label);
        for (at, field) in fields[..count].iter().enumerate() {
            record.set(*field, Value::String("v".repeat(at)));
        }
        let id = NodeId::from_raw(900 + count as u64);
        seed_node_record(&engine, ctx.shard_id, id, &record);
    }
    ctx.refresh_read_snapshot();
    let set = DocDelta::SetProperty {
        target: PathTarget::PropField(fields[0]),
        key: None,
        value: Value::String("changed".repeat(40)),
    };
    for changed in [false, true] {
        if changed {
            use coordinode_modality::NodeStore as _;
            let operand = set.encode().expect("encode");
            coordinode_modality::LocalNodeStore
                .buffer_node_delta(
                    &mut ctx.txn,
                    ctx.shard_id,
                    NodeId::from_raw(901),
                    operand,
                    None,
                )
                .expect("stage");
        }
        ctx.budget = Arc::new(QueryBudget::new(64 << 20));
        let rows = execute_node_scan("n", &["Wide".to_string()], &[], &mut ctx).expect("scan");
        assert_eq!(rows.len(), fields.len() + 1);
        for (count, row) in rows.iter().enumerate() {
            assert_eq!(
                row.len(),
                rows[0].len() + count,
                "every property is a column"
            );
        }
        let first = crate::executor::row::property(&rows[1], "n", "p0");
        let expected = if changed {
            "changed".repeat(40)
        } else {
            String::new()
        };
        assert_eq!(first, Some(&Value::String(expected)));
        let held: u64 = rows.iter().map(row_columns_bytes).sum();
        let list = (rows.capacity() * core::mem::size_of::<Row>()) as u64;
        // What is known of the label's definition is paid for apart.
        ctx.label_schema_cache.clear();
        assert_eq!(ctx.budget.memory_used(), held + list, "changed: {changed}");
    }
}

/// A budget with room for the rows, for their places once and for what the
/// scan reads them by is enough. Bug prevented: the place of each row was
/// charged twice, and a statement was refused that had room for all it held.
#[test]
fn rows_fit_where_their_places_are_paid_for_once() {
    use crate::executor::row::row_columns_bytes;
    use coordinode_core::budget::QueryBudget;
    const NODES: u64 = 16_384;
    /// What the scan reads them by: less than the places take.
    const REST: u64 = 256 << 10;
    let places = NODES * core::mem::size_of::<Row>() as u64;
    assert!(REST < places);
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut record = NodeRecord::new(bind(&engine, "Many"));
    record.set(interner.intern("i"), Value::Int(1));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let ids = (0..NODES).map(|id| NodeId::from_raw(10_000 + id));
    seed_node_records(&engine, ctx.shard_id, ids, &record);
    ctx.refresh_read_snapshot();

    let mut scan = |limit| {
        ctx.label_schema_cache.clear();
        ctx.labels = Default::default();
        ctx.budget = Arc::new(QueryBudget::new(limit));
        execute_node_scan("n", &["Many".to_string()], &[], &mut ctx)
    };
    let rows = scan(u64::MAX).expect("ample");
    assert_eq!(rows.len() as u64, NODES);
    let columns: u64 = rows.iter().map(row_columns_bytes).sum();
    let list = (rows.capacity() * core::mem::size_of::<Row>()) as u64;
    assert_eq!(list, places, "no place to spare");
    let within = scan(columns + list + REST).expect("room for each once");
    assert_eq!(within, rows);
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
    // What is known of the label's definition is paid for apart.
    ctx.label_schema_cache.clear();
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

    let budget = QueryBudget::new(u64::MAX);
    let _ = ctx
        .mvcc_get_edge_props("REL", src, tgt, &mut budget.empty_charge())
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

    let budget = QueryBudget::new(u64::MAX);
    let mut paid = budget.empty_charge();
    let _ = ctx
        .mvcc_get_edge_instance("REL", src, tgt, &EdgeInstance::StartingAt(5000), &mut paid)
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
    let budget = QueryBudget::new(u64::MAX);
    let err = ctx
        .mvcc_get_edge_props("REL", src, tgt, &mut budget.empty_charge())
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

/// The matches of `MATCH (a:Hub)-[r:R]->(b)`, every column of both nodes and
/// of the relationship asked for; its targets are read beside each other when
/// `parallel`.
fn hub_and_targets(
    engine: &StorageEngine,
    interner: &mut FieldInterner,
    parallel: bool,
) -> Result<Vec<Row>, ExecutionError> {
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(engine, interner, &allocator);
    ctx.adaptive.enabled = parallel;
    ctx.adaptive.parallel_threshold = 5;
    let root = LogicalOp::Traverse {
        input: Box::new(LogicalOp::NodeScan {
            variable: "a".into(),
            labels: vec!["Hub".into()],
            property_filters: vec![],
        }),
        source: "a".into(),
        edge_types: vec!["R".into()],
        direction: Direction::Outgoing,
        target_variable: "b".into(),
        target_labels: vec![],
        length: None,
        edge_variable: Some("r".into()),
        target_filters: vec![],
        edge_filters: vec![],
        temporal_filter: None,
        path_variable: None,
        repeat_guard: Default::default(),
    };
    execute(&plan_of(root), &mut ctx)
}

fn plan_of(root: LogicalOp) -> LogicalPlan {
    LogicalPlan {
        snapshot_ts: None,
        vector_consistency: VectorConsistencyMode::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        root,
    }
}

/// A hub with ten targets, each a node `name`d and related to by a
/// relationship with a `weight`.
fn hub_of_ten() -> (tempfile::TempDir, StorageEngine, FieldInterner) {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = test_engine(dir.path());
    let mut interner = FieldInterner::new();
    insert_node(&engine, 1, 1, "Hub", &[], &mut interner);
    let weight = interner.intern("weight");
    for id in 2..=11 {
        let name = [("name", Value::String(format!("T{id}")))];
        insert_node(&engine, 1, id, "T", &name, &mut interner);
        insert_edge(&engine, "R", 1, id);
        put_edge_props(&engine, 1, id, &[(weight, Value::Int(1))]);
    }
    (dir, engine, interner)
}

/// Stores the properties of the relationship `R` from `source` to `target`.
fn put_edge_props(engine: &StorageEngine, source: u64, target: u64, props: &[(u32, Value)]) {
    let ends = (NodeId::from_raw(source), NodeId::from_raw(target));
    let bytes = coordinode_core::graph::edge::encode_edge_props(props).expect("encode");
    engine
        .put(
            Partition::EdgeProp,
            &encode_edgeprop_key("R", ends.0, ends.1),
            &bytes,
        )
        .expect("edge properties");
}

/// Whether `read` ended by naming `id` as one stored without a name.
fn names_unbound<T: std::fmt::Debug>(read: Result<T, ExecutionError>, id: u32) {
    use coordinode_core::graph::intern::DictionaryError;
    assert!(
        matches!(
            read,
            Err(ExecutionError::FieldDictionary(DictionaryError::Unbound(found))) if found == id
        ),
        "{read:?}"
    );
}

/// A stored property whose id has no name is an error wherever its record is
/// read, a node's or a relationship's, one after another or beside each
/// other. Bug prevented: the property was left out of the row, so damaged
/// data read as a property nobody had set.
#[test]
fn a_stored_id_without_a_name_is_an_error() {
    const UNNAMED: u32 = 900;
    for parallel in [false, true] {
        let (_dir, engine, mut interner) = hub_of_ten();
        let rows = hub_and_targets(&engine, &mut interner, parallel).expect("all are named");
        assert_eq!(rows.len(), 10);
        assert!(
            rows.iter()
                .all(|row| row.get("r.weight") == Some(&Value::Int(1))
                    && row.get("b.name").is_some())
        );

        put_edge_props(&engine, 1, 7, &[(UNNAMED, Value::Int(1))]);
        names_unbound(hub_and_targets(&engine, &mut interner, parallel), UNNAMED);

        let (_dir, engine, mut interner) = hub_of_ten();
        let mut record = NodeRecord::new(bind(&engine, "T"));
        record.set(UNNAMED, Value::Int(1));
        seed_node_record(&engine, 1, NodeId::from_raw(7), &record);
        names_unbound(hub_and_targets(&engine, &mut interner, parallel), UNNAMED);
    }
}

/// A relationship whose properties do not decode is an error for targets read
/// beside each other as it is for those read one after another. Bug
/// prevented: beside each other it was bound without its properties.
#[test]
fn undecodable_edge_properties_are_an_error_either_way() {
    for parallel in [false, true] {
        let (_dir, engine, mut interner) = hub_of_ten();
        let ends = (NodeId::from_raw(1), NodeId::from_raw(7));
        let key = encode_edgeprop_key("R", ends.0, ends.1);
        engine
            .put(Partition::EdgeProp, &key, b"this-is-not-msgpack")
            .expect("seed garbage");
        let read = hub_and_targets(&engine, &mut interner, parallel);
        assert!(
            matches!(&read, Err(ExecutionError::Serialization(why)) if why.contains("R/1/7")),
            "{read:?}"
        );
    }
}

/// A property a node lacks is absent, whether the store has ever named one so
/// or not. Only of a node holding an id without a name is a property unknown
/// to the store no absence: that id may be the one asked for. Bug prevented:
/// such a node answered NULL for a property it may hold.
#[test]
fn a_property_asked_for_is_absent_unless_an_unnamed_id_may_be_it() {
    const UNNAMED: u32 = 900;
    let ask = |engine: &StorageEngine, interner: &mut FieldInterner, property: &str| {
        let allocator = NodeIdAllocator::new(0);
        let mut ctx = make_ctx(engine, interner, &allocator);
        let read = nx(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("n".into())),
            property: property.into(),
        });
        let plan = plan_of(LogicalOp::Project {
            input: Box::new(LogicalOp::NodeScan {
                variable: "n".into(),
                labels: vec!["Hub".into()],
                property_filters: vec![],
            }),
            items: vec![ProjectItem {
                expr: read,
                alias: Some("asked".into()),
                kinds: None,
                slot: None,
            }],
            distinct: false,
            asked_revisions: None,
        });
        execute(&plan, &mut ctx).map(|rows| rows[0].get("asked").cloned())
    };
    let (_dir, engine, mut interner) = hub_of_ten();
    for lacked in ["name", "never_stored"] {
        let absent = ask(&engine, &mut interner, lacked).expect("read");
        assert_eq!(absent, Some(Value::Null), "{lacked}");
    }

    let mut record = NodeRecord::new(bind(&engine, "Hub"));
    record.set(UNNAMED, Value::Int(1));
    seed_node_record(&engine, 1, NodeId::from_raw(1), &record);
    let absent = ask(&engine, &mut interner, "name").expect("read");
    assert_eq!(absent, Some(Value::Null), "it has an id, and not that one");
    names_unbound(ask(&engine, &mut interner, "never_stored"), UNNAMED);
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
    let budget = QueryBudget::new(u64::MAX);
    let mut paid = budget.empty_charge();
    let gone = ctx
        .mvcc_get_edge_instance("REL", src, tgt, &deleted, &mut paid)
        .expect("read");
    assert_eq!(gone, None, "the named one is deleted");
    for instance in &kept {
        let stored = ctx
            .mvcc_get_edge_instance("REL", src, tgt, instance, &mut paid)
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
    let budget = QueryBudget::new(u64::MAX);
    let mut paid = budget.empty_charge();
    let back = ctx
        .mvcc_get_edge_props("KNOWS", src, tgt, &mut paid)
        .expect("get")
        .expect("Some");
    assert_eq!(back.len(), 2);
    assert_eq!(paid.bytes(), edge_props_held_bytes(&back), "what they hold");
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
    let reverse = ctx
        .mvcc_get_edge_props("KNOWS", tgt, src, &mut paid)
        .expect("rev");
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
    let budget = QueryBudget::new(u64::MAX);
    let mut paid = budget.empty_charge();
    let (src, tgt) = (NodeId::from_raw(1), NodeId::from_raw(2));
    let res = ctx
        .mvcc_get_edge_props("NONE", src, tgt, &mut paid)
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
    ctx.sync_txn_state();
    assert!(ctx.txn.ensure_occ_scope().is_none());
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
            nodes: NodeNames::default(),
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
    let row = Row::from([(key, Value::Null)]);
    let held = crate::executor::row::row_held_bytes;
    assert!(held(&row.clone()) <= held(&row));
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
    from.insert(kind_column("a"), Value::Int(0));
    from.insert(kind_column("other"), Value::Int(0));

    let small = QueryBudget::new(64 << 10);
    let mut out = Row::new();
    let refused = carry_entity_columns(&mut out, &from, "a", &mut small.empty_charge());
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
    let mut kept = ample.empty_charge();
    carry_entity_columns(&mut out, &from, "a", &mut kept).expect("fits");
    // Only `a`'s own columns and kinds, not the key itself or another
    // entity's.
    let keys: Vec<&String> = out.keys().collect();
    assert_eq!(keys, [kind_column("a").as_str(), "a.blob", "a.name"]);
    assert_eq!(kept.bytes(), super::super::row::row_columns_bytes(&out));

    // A column the row has already, such as an aggregate named like one,
    // stays its own and is neither copied nor paid for.
    let mut out = Row::new();
    out.insert("a.blob".into(), Value::Int(1));
    let mut kept = ample.empty_charge();
    carry_entity_columns(&mut out, &from, "a", &mut kept).expect("fits");
    assert_eq!(out["a.blob"], Value::Int(1));
    assert_eq!(out["a.name"], Value::String("n".into()));
    assert!(kept.bytes() < 1 << 10, "{}", kept.bytes());
}

/// The row a join's right side sees is paid for before it is copied and until
/// it goes. Bug prevented: under an enclosing correlation both rows were
/// copied for every left row and nobody was charged.
#[test]
fn a_correlation_scope_is_charged_before_it_is_copied() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let row = |columns: &[(&str, &str)]| -> Row {
        let owned = |(k, v): &(&str, &str)| ((*k).to_owned(), Value::String((*v).to_owned()));
        columns.iter().map(owned).collect()
    };
    let text = "t".repeat(1 << 20);
    let outer = row(&[("a", "outer"), ("t", &text)]);
    let left = row(&[("a", "left"), ("b", "left")]);

    let ample = QueryBudget::new(16 << 20);
    let (scope, paid) = correlation_scope(Some(&outer), &left, &ample).expect("fits");
    assert_eq!(scope, row(&[("a", "left"), ("b", "left"), ("t", &text)]));
    assert!(paid.bytes() >= super::super::row::row_held_bytes(&scope));
    assert_eq!(ample.memory_used(), paid.bytes());
    drop(paid);
    assert_eq!(ample.memory_used(), 0);
    let (scope, _paid) = correlation_scope(None, &left, &ample).expect("fits");
    assert_eq!(scope, left);

    let small = QueryBudget::new(64 << 10);
    let refused = correlation_scope(Some(&outer), &left, &small).map(|_| ());
    assert!(
        matches!(
            refused,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert_eq!(small.memory_used(), 0);
}

/// Rows with equal values are equal when these are also the same things: a node
/// is not the number of its id, nor a relationship. They share a hash either
/// way, so that they are compared.
#[test]
fn equal_rows_are_found_beside_their_kinds() {
    use coordinode_core::budget::Unmetered;

    use crate::executor::kinds::Kind;
    use crate::executor::row::row_hash;
    use crate::plan::origin::Origin;
    let row = |kind: Option<Kind>, value: i64| -> Row {
        let kind = kind.map(|kind| (kind_column("xs"), kind.written()));
        let value = ("xs".to_owned(), Value::Int(value));
        kind.into_iter().chain([value]).collect()
    };
    let node = |value| row(Some(Kind::Told(Origin::Node)), value);
    let relationship = row(Some(Kind::Told(Origin::Relationship)), 5);
    let number = row(None, 5);
    let hash = |row: &Row| {
        let Ok(hash) = row_hash(values_alone(row), &mut Unmetered);
        hash
    };
    let equal = |one: &Row, other: &Row| {
        let Ok(equal) = equal_values(one, other, true, &mut Unmetered);
        equal
    };
    assert!(equal(&node(5), &node(5)));
    assert!(equal(&number, &row(None, 5)));
    for other in [&relationship, &number] {
        assert!(!equal(&node(5), other), "{other:?}");
        assert!(!equal(other, &node(5)), "{other:?}");
        assert_eq!(hash(&node(5)), hash(other));
    }
    assert!(!equal(&node(5), &node(6)));
    assert_ne!(hash(&node(5)), hash(&node(6)));
}

/// Looking for the equal of a large value is counted by what is in the value,
/// hashing it and comparing it, wherever the statement looks for one, and ends
/// inside it when the statement is cancelled. What is found stays the same.
/// Bug prevented: a row counted as one unit however much it held, so a
/// cancelled statement went on to the end of its values.
#[test]
fn looking_for_equal_large_values_is_counted_and_ends_with_the_statement() {
    use coordinode_core::budget::{BudgetStop, CHECK_EVERY, QueryBudget};
    const MEMBERS: u64 = 16 * CHECK_EVERY;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let numbers = || (0..MEMBERS as i64).map(Value::Int);
    let list = Value::Array(numbers().collect());
    let document = Value::Document(list.to_rmpv());
    let fields = numbers().enumerate().map(|(at, n)| (at.to_string(), n));
    let map = Value::Map(fields.collect());
    let vector = Value::Vector(vec![0.5; MEMBERS as usize]);
    // Rows without a number in them are gone over as well.
    let empty_rows = Value::MultiVector(vec![vec![]; MEMBERS as usize]);

    type Way = fn(Vec<Row>, &mut ExecutionContext<'_>) -> Result<usize, ExecutionError>;
    let count = |distinct: bool| AggregateItem {
        function: "count".into(),
        arg: if distinct {
            nx(Expr::Variable("xs".into()))
        } else {
            crate::plan::expr::Expr::Star
        },
        distinct,
        alias: Some("n".into()),
        percentile_expr: None,
    };
    let rows_kept: Way = |mut rows, ctx| {
        drop_repeated(&mut rows, ctx)?;
        Ok(rows.len())
    };
    let union: Way = |rows, ctx| {
        let mut kept = Vec::new();
        let branches = rows.into_iter().map(|row| vec![row]).collect();
        extend_distinct(&mut kept, branches, ctx)?;
        Ok(kept.len())
    };
    let grouped = |rows: Vec<Row>, ctx: &mut ExecutionContext<'_>| {
        let key = crate::planner::logical::GroupKey {
            expr: nx(Expr::Variable("xs".into())),
            column: None,
        };
        let made = execute_aggregate(&rows, &[key], &[count(false)], &[], ctx)?;
        Ok(made.len())
    };
    let counted = |rows: Vec<Row>, ctx: &mut ExecutionContext<'_>| {
        let made = execute_aggregate(&rows, &[], &[count(true)], &[], ctx)?;
        match made[0].get("n") {
            Some(Value::Int(n)) => Ok(*n as usize),
            other => panic!("{other:?}"),
        }
    };
    type AnyWay<'w> =
        &'w dyn Fn(Vec<Row>, &mut ExecutionContext<'_>) -> Result<usize, ExecutionError>;
    let ways: [(&str, AnyWay<'_>); 4] = [
        ("DISTINCT rows", &rows_kept),
        ("UNION", &union),
        ("group keys", &grouped),
        ("count(DISTINCT)", &counted),
    ];
    for (what, way) in ways {
        for value in [&list, &document, &map, &vector, &empty_rows] {
            let rows = || {
                let row = Row::from([("xs".to_string(), value.clone())]);
                vec![row.clone(), row]
            };
            ctx.budget = Arc::new(QueryBudget::new(1 << 30));
            assert_eq!(way(rows(), &mut ctx).expect("runs"), 1, "{what}");
            // Each of the two is hashed, and then one compared.
            let work = ctx.budget.work_done();
            assert!(work >= 3 * MEMBERS, "{what}: {work} units");

            ctx.budget = Arc::new(QueryBudget::new(1 << 30));
            ctx.budget.cancel();
            let ended = way(rows(), &mut ctx);
            assert!(
                matches!(ended, Err(ExecutionError::Budget(BudgetStop::Cancelled))),
                "{what}: {ended:?}"
            );
            let work = ctx.budget.work_done();
            assert!(work < MEMBERS, "{what}: {work} units after the cancel");
        }
    }
}

/// Many groups of one small row each: once they are found, the index over
/// their keys is gone and paid for no longer, and each group's list of
/// members goes with the group. Bug prevented: both stayed charged until the
/// last group's row was made, and a statement was refused for memory nobody
/// held.
#[test]
fn grouping_gives_its_index_and_member_lists_back() {
    const GROUPS: usize = 4096;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let rows: Vec<Row> = (0..GROUPS)
        .map(|i| Row::from([("i".to_string(), Value::Int(i as i64))]))
        .collect();
    let count = AggregateItem {
        function: "count".into(),
        arg: crate::plan::expr::Expr::Star,
        distinct: false,
        alias: Some("n".into()),
        percentile_expr: None,
    };
    let group_by = [crate::planner::logical::GroupKey {
        expr: nx(Expr::Variable("i".into())),
        column: None,
    }];

    let made = execute_aggregate(&rows, &group_by, &[count], &[], &mut ctx).expect("aggregate");

    assert_eq!(made.len(), GROUPS);
    for (i, row) in made.iter().enumerate() {
        assert_eq!(row.get("i"), Some(&Value::Int(i as i64)));
        assert_eq!(row.get("n"), Some(&Value::Int(1)));
    }
    // The rows made are all that is still paid for.
    let held: u64 = made.iter().map(super::super::row::row_held_bytes).sum();
    assert_eq!(ctx.budget.memory_used(), held);
    // Beside them at the furthest: the list of the groups, moved out of one
    // by one, and the slots of a buffer or two.
    type Listed<'r> = (Vec<Value>, Vec<&'r Row>, Vec<(usize, Kind)>);
    let list = (GROUPS * core::mem::size_of::<Listed<'_>>()) as u64;
    let peak = ctx.budget.memory_peak();
    assert!(
        peak <= held + list + (1 << 10),
        "{peak} charged at the furthest for {held} of rows and {list} of groups"
    );
}

/// Rows aggregated without a key are one group, whose place in the list of
/// groups is paid for beside its members. Bug prevented: the list grew for it
/// uncharged.
#[test]
fn the_one_group_of_an_aggregate_without_a_key_is_paid_for() {
    const ROWS: usize = 64;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let rows = vec![Row::new(); ROWS];
    let count = AggregateItem {
        function: "count".into(),
        arg: crate::plan::expr::Expr::Star,
        distinct: false,
        alias: Some("n".into()),
        percentile_expr: None,
    };

    let made = execute_aggregate(&rows, &[], &[count], &[], &mut ctx).expect("aggregate");

    assert_eq!(
        made,
        [Row::from([("n".to_string(), Value::Int(ROWS as i64))])]
    );
    let row: u64 = made.iter().map(super::super::row::row_held_bytes).sum();
    assert_eq!(ctx.budget.memory_used(), row);
    // The row is made while the group still stands: its key, its members and
    // the kinds of its key, and a reference to each row.
    type Listed<'r> = (Vec<Value>, Vec<&'r Row>, Vec<(usize, Kind)>);
    let members = (ROWS * core::mem::size_of::<&Row>()) as u64;
    let group = core::mem::size_of::<Listed<'_>>() as u64;
    let peak = ctx.budget.memory_peak();
    assert!(
        peak >= row + members + group,
        "{peak} charged at the furthest for {row} of the row, {members} of members and {group} of the group"
    );
}

/// The columns a later item passes on again, told from the items alone, are
/// the ones asking every later item about every column would find: with `*`,
/// aliases, an entity and its own property, and a name another one starts
/// with. Bug prevented: a column moved out from under a later item, which
/// then reads NULL, or copied for none.
#[test]
fn columns_passed_again_are_told_from_the_items() {
    let property = |of: &str, name: &str| Expr::PropertyAccess {
        expr: Box::new(Expr::Variable(of.into())),
        property: name.into(),
    };
    let item = |expr: Expr, alias: Option<&str>| ProjectItem {
        expr: nx(expr),
        alias: alias.map(str::to_owned),
        kinds: None,
        slot: None,
    };
    let items = [
        item(Expr::Star, None),
        item(Expr::Variable("n".into()), None),
        item(Expr::Variable("n".into()), Some("m")),
        item(property("n", "prop"), None),
        item(property("n", "prop"), Some("p")),
        item(property("n", "other"), None),
        // A name of its own ending as an entity's columns start.
        item(property("n", "end."), None),
        item(Expr::Variable("nn".into()), None),
        item(Expr::Variable("m".into()), None),
        item(Expr::Variable("n.prop".into()), None),
    ];
    let names = [
        "n",
        "n.prop",
        "n.other",
        "n.end.",
        "n.end.deeper",
        "n.prop.deeper",
        "n.__label__",
        "nn",
        "nn.prop",
        "m",
        "m.prop",
    ];
    let passes = |item: &Projected<'_>, name: &str| match &item.passed {
        Passed::All => true,
        Passed::Entity(from, _) => Some(name) == item.source() || name.starts_with(from.as_str()),
        Passed::Column => Some(name) == item.source(),
    };
    let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
    for first in &items {
        for second in &items {
            for third in &items {
                let mut paid = budget.empty_charge();
                let projected = [first, second, third]
                    .map(|item| Projected::of(item, &mut paid).expect("room for its names"));
                let last = LastPassing::of(&projected);
                for (at, item) in projected.iter().enumerate() {
                    let again = PassedAgain::of(at, &projected, &last);
                    for name in names.iter().filter(|name| passes(item, name)) {
                        let asked = projected[at + 1..].iter().any(|other| passes(other, name));
                        let told = if Some(*name) == item.source() {
                            again.source
                        } else {
                            again.has(name)
                        };
                        assert_eq!(
                            told, asked,
                            "{name} of {at}: {first:?}, {second:?}, {third:?}"
                        );
                        assert!(!asked || Some(*name) == item.source() || !again.nothing);
                    }
                }
            }
        }
    }
}

/// What the input rows have already is told by the plan: a variable, a property
/// of one, and what the aggregation below computed. A computed item is looked
/// up under no name, and one with an alias has none made. Bugs prevented: a
/// variable called `size` taken for the value of `size([1])`, and a bound list
/// rendered whole into a name nobody asked for.
#[test]
fn only_the_plan_tells_what_a_row_has_already() {
    let property = Expr::PropertyAccess {
        expr: Box::new(Expr::Variable("n".into())),
        property: "p".into(),
    };
    let call = Expr::FunctionCall {
        name: "size".into(),
        args: vec![Expr::Literal(Literal::String("t".repeat(1 << 16)))],
        distinct: false,
    };
    let of_call = Expr::PropertyAccess {
        expr: Box::new(call.clone()),
        property: "p".into(),
    };
    let budget = coordinode_core::budget::QueryBudget::new(1 << 10);
    // The expression, its slot, and the column a row has it as.
    for (expr, slot, source) in [
        (Expr::Variable("n".into()), None, Some("n")),
        (property, None, Some("n.p")),
        (call.clone(), None, None),
        (of_call, None, None),
        (call, Some("_a"), Some("_a")),
    ] {
        let item = ProjectItem {
            expr: nx(expr),
            alias: Some("a".into()),
            kinds: None,
            slot: slot.map(str::to_owned),
        };
        let mut paid = budget.empty_charge();
        let projected = Projected::of(&item, &mut paid).expect("room for its names");
        assert_eq!(projected.source(), source, "{:?}", item.slot);
        assert_eq!(projected.column(), "a");
    }
}

/// `n, n.prop AS p`: the property is copied for the entity and moved to the
/// item reading it last, one copy paid for beside the one moved.
#[test]
fn a_property_projected_with_its_entity_is_copied_once() {
    const LARGE: usize = 1 << 20;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let text = Value::String("t".repeat(LARGE));
    let row = Row::from([
        ("n".to_string(), Value::Int(7)),
        ("n.prop".to_string(), text.clone()),
    ]);
    let items = [
        ProjectItem {
            expr: nx(Expr::Variable("n".into())),
            alias: None,
            kinds: None,
            slot: None,
        },
        ProjectItem {
            expr: nx(Expr::PropertyAccess {
                expr: Box::new(Expr::Variable("n".into())),
                property: "prop".into(),
            }),
            alias: Some("p".into()),
            kinds: None,
            slot: None,
        },
    ];

    let (made, moved) =
        project_rows((vec![row], 0), (&items, None), false, &mut ctx).expect("project");

    let expected = Row::from([
        ("n".to_string(), Value::Int(7)),
        ("n.prop".to_string(), text.clone()),
        ("p".to_string(), text),
    ]);
    assert_eq!(made, [expected]);
    let large = LARGE as u64;
    assert!((large..large + 1024).contains(&moved), "{moved} moved");
    let copied = ctx.budget.memory_used();
    assert!((large..large + 1024).contains(&copied), "{copied} charged");
}

/// The last item of a projection takes its value out of the row where it finds
/// it, unless another item passes the column on or its origin is to be kept.
/// Either way the projection answers alike, what it makes is paid for once, and
/// a row without the column gives NULL. Bug prevented: a column taken from
/// under an item that copies it afterwards.
#[test]
fn the_last_item_takes_the_column_only_it_passes_on() {
    use crate::executor::row::row_columns_bytes;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let item = |expr: Expr, alias: Option<&str>| ProjectItem {
        expr: nx(expr),
        alias: alias.map(str::to_owned),
        kinds: None,
        slot: None,
    };
    let node = || Expr::Variable("n".into());
    let of_node = |name: &str| Expr::PropertyAccess {
        expr: Box::new(node()),
        property: name.into(),
    };
    let text = |c: &str| Value::String(c.repeat(100));
    let (one, two) = (text("1"), text("2"));
    let whole = Row::from([
        ("n".to_string(), Value::Int(7)),
        ("n.one".to_string(), one.clone()),
        ("n.two".to_string(), two.clone()),
    ]);
    let without = Row::from([("n".to_string(), Value::Int(7))]);
    let answer = |columns: &[(&str, &Value)]| -> Row {
        let columns = columns.iter();
        columns
            .map(|&(name, value)| (name.to_string(), value.clone()))
            .collect()
    };
    let (id, null) = (&Value::Int(7), &Value::Null);

    // The items, the column the last one takes, and the answers for the row
    // with the properties and for the one without.
    let cases = [
        (
            vec![item(of_node("two"), Some("b"))],
            Some("n.two"),
            answer(&[("b", &two)]),
            answer(&[("b", null)]),
        ),
        (
            vec![
                item(of_node("one"), Some("a")),
                item(of_node("two"), Some("b")),
            ],
            Some("n.two"),
            answer(&[("a", &one), ("b", &two)]),
            answer(&[("a", null), ("b", null)]),
        ),
        (
            vec![
                item(of_node("two"), Some("a")),
                item(of_node("two"), Some("b")),
            ],
            None,
            answer(&[("a", &two), ("b", &two)]),
            answer(&[("a", null), ("b", null)]),
        ),
        (
            vec![item(node(), None), item(of_node("two"), Some("b"))],
            None,
            answer(&[("n", id), ("n.one", &one), ("n.two", &two), ("b", &two)]),
            answer(&[("n", id), ("b", null)]),
        ),
        (
            vec![item(Expr::Star, None), item(of_node("two"), Some("b"))],
            None,
            answer(&[("n", id), ("n.one", &one), ("n.two", &two), ("b", &two)]),
            answer(&[("n", id), ("b", null)]),
        ),
        (
            vec![item(of_node("two"), Some("b")), item(node(), Some("m"))],
            None,
            answer(&[("b", &two), ("m", id), ("m.one", &one), ("m.two", &two)]),
            answer(&[("b", null), ("m", id)]),
        ),
    ];
    for (items, taken, of_whole, of_without) in cases {
        let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
        let mut paid = budget.empty_charge();
        let projected: Vec<_> = items
            .iter()
            .map(|item| Projected::of(item, &mut paid).expect("room for its names"))
            .collect();
        assert_eq!(Projected::taken_last(&projected, false), taken, "{items:?}");
        assert_eq!(Projected::taken_last(&projected, true), None, "{items:?}");
        for (row, expected) in [(&whole, of_whole), (&without, of_without)] {
            ctx.budget = Arc::new(coordinode_core::budget::QueryBudget::new(1 << 20));
            let (made, moved) =
                project_rows((vec![row.clone()], 0), (&items, None), false, &mut ctx)
                    .expect("project");
            assert_eq!(made, [expected], "{items:?}");
            // An upper bound of the nodes, and exactly what the rest holds.
            let held = core::mem::size_of::<Row>() as u64 + row_columns_bytes(&made[0]);
            let charged = ctx.budget.memory_used() + moved;
            assert!(charged >= held, "{items:?}: {charged} for {held}");
        }
    }
}

/// The columns of a node's labels are told before they are made: exactly for a
/// node of one label, and with the list the others are sorted in for one of
/// several, which has its type first. Bug prevented: a name charged twice on
/// every row, or a list made before it is paid for.
#[test]
fn label_columns_are_told_as_they_are_written() {
    use crate::executor::row::ColumnsToAdd;
    let [person, writer, author] = [1, 2, 3].map(|id| LabelId::new(id).expect("not zero"));
    let mut view = coordinode_core::schema::labels::LabelView::default();
    for (name, id) in [("Person", person), ("Writer", writer), ("Author", author)] {
        view.learn_id(name, Some(id));
    }
    view.implied_mut()
        .compile(
            person,
            |_| Ok::<_, core::convert::Infallible>(Default::default()),
            |_| Ok(()),
        )
        .expect("nothing fails")
        .expect("no cycle");
    let written = |labels: &[LabelId]| {
        let columns = LabelColumns::of("n", labels, &view);
        let mut row = Row::new();
        columns.write(&mut row);
        (columns.to_add(), row)
    };

    let (told, row) = written(&[person]);
    assert_eq!(told, ColumnsToAdd::of(&row));
    let expected = Row::from([("n.__label__".to_string(), Value::String("Person".into()))]);
    assert_eq!(row, expected);

    let (told, row) = written(&[person, writer, author]);
    let sorted_in = (2 * core::mem::size_of::<&str>()) as u64;
    let made = ColumnsToAdd::of(&row);
    assert_eq!(
        (told.count, told.contents),
        (made.count, made.contents + sorted_in)
    );
    let names = ["Person", "Author", "Writer"].map(|name| Value::String(name.into()));
    assert_eq!(row["n.__labels__"], Value::Array(names.to_vec()));
}

/// What a node's row is kept for is exactly what it holds, whatever columns
/// take one another's place: a property named as the label column is, one
/// stored undeclared under the name of a declared one, a computed one stored
/// before it was declared so. Bug prevented: a displaced value, or a name the
/// row had already, kept paid for with the row.
#[test]
fn a_node_row_pays_for_the_columns_it_is_left_with() {
    use crate::executor::row::row_columns_bytes;
    use coordinode_core::budget::QueryBudget;
    use coordinode_core::schema::computed::{ComputedSpec, TtlScope};
    use coordinode_core::schema::definition::{PlacementPolicy, PropertyDef, PropertyType};
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let [named, label, age, seen] =
        ["tags", "__label__", "age", "seen"].map(|name| interner.intern(name));
    let person = LabelId::new(1).expect("not zero");
    let large = || {
        let tags = Value::Array((0..5_000).map(Value::Int).collect());
        Value::Map(std::collections::BTreeMap::from([("all".into(), tags)]))
    };
    let mut record = NodeRecord::with_labels(vec![person]);
    record.set(named, large());
    record.set(label, large());
    record.set(age, large());
    record.set(seen, Value::Timestamp(0));
    record.set_extra("tags", Value::String("other".into()));
    let mut schema = LabelSchema::new("Person", PlacementPolicy::NodeId);
    schema.add_property(PropertyDef::computed(
        "age",
        ComputedSpec::Ttl {
            duration_secs: 60,
            anchor_field: "seen".into(),
            scope: TtlScope::Field,
            target_field: None,
        },
    ));
    assert!(matches!(
        schema.properties["age"].property_type,
        PropertyType::Computed(_)
    ));

    for computed in [false, true] {
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        ctx.labels.learn_id("Person", Some(person));
        ctx.labels
            .implied_mut()
            .compile(
                person,
                |_| Ok::<_, core::convert::Infallible>(Default::default()),
                |_| Ok(()),
            )
            .expect("nothing fails")
            .expect("no cycle");
        let declared = computed.then(|| Arc::new(schema.clone()));
        let schemas = HashMap::from([("Person".to_string(), declared)]);
        let budget = QueryBudget::new(1 << 30);
        let mut record = record.clone();
        let heap = record.held_bytes() - core::mem::size_of::<NodeRecord>() as u64;
        let mut read = budget.reserve(heap).expect("the record");
        let mut kept = budget.empty_charge();

        let row = node_row_from(
            "n",
            7,
            (&mut record, (), &mut read),
            &[],
            &NodeRowEnv::under(&ctx, &schemas, &ctx.labels),
            &mut kept,
        )
        .expect("a row")
        .expect("no filters");

        assert_eq!(row["n.__label__"], Value::String("Person".into()));
        assert_eq!(row["n.tags"], Value::String("other".into()));
        assert_eq!(row["n.age"] == large(), !computed);
        assert_eq!(
            kept.bytes(),
            row_columns_bytes(&row),
            "computed: {computed}"
        );
        // Its lists are counted as they are measured.
        drop((read, kept));
        assert!(budget.work_done() >= 15_000, "{}", budget.work_done());
    }
}

/// Measuring a list a row takes ends where the statement is stopped, with
/// nothing of the row left paid for.
#[test]
fn a_node_row_of_a_large_list_ends_with_its_statement() {
    use coordinode_core::budget::{BudgetStop, CHECK_EVERY, QueryBudget};
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let tags = interner.intern("tags");
    let ctx = make_ctx(&engine, &mut interner, &allocator);
    let mut record = NodeRecord::with_labels(Vec::new());
    let members = 16 * CHECK_EVERY as i64;
    record.set(tags, Value::Array((0..members).map(Value::Int).collect()));
    let budget = QueryBudget::new(1 << 30);
    let heap = record.held_bytes() - core::mem::size_of::<NodeRecord>() as u64;
    let mut read = budget.reserve(heap).expect("the record");
    let mut kept = budget.empty_charge();
    budget.cancel();

    let ended = node_row_from(
        "n",
        7,
        (&mut record, (), &mut read),
        &[],
        &NodeRowEnv::of(&ctx),
        &mut kept,
    );

    assert!(
        matches!(ended, Err(ExecutionError::Budget(BudgetStop::Cancelled))),
        "{ended:?}"
    );
    assert!(budget.work_done() <= CHECK_EVERY, "{}", budget.work_done());
    assert_eq!(kept.bytes(), 0);
}

/// Few groups of many rows pay for an index over the groups, and DISTINCT over
/// the rows it keeps. Bug prevented: both reserved one for every row read,
/// refused where the answer takes a few bytes.
#[test]
fn few_distinct_rows_take_an_index_for_themselves() {
    use coordinode_core::budget::QueryBudget;
    const ROWS: usize = 1 << 16;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let mut rows: Vec<Row> = (0..ROWS)
        .map(|i| Row::from([("i".to_string(), Value::Int(i as i64 % 3))]))
        .collect();
    let count = AggregateItem {
        function: "count".into(),
        arg: crate::plan::expr::Expr::Star,
        distinct: false,
        alias: Some("n".into()),
        percentile_expr: None,
    };
    let group_by = [crate::planner::logical::GroupKey {
        expr: nx(Expr::Variable("i".into())),
        column: None,
    }];

    // The references to the members double beside the list they leave.
    let members = (2 * ROWS * core::mem::size_of::<&Row>()) as u64;
    ctx.budget = Arc::new(QueryBudget::new(members + (1 << 13)));
    let made = execute_aggregate(&rows, &group_by, &[count], &[], &mut ctx).expect("aggregate");
    let counts: Vec<_> = made.iter().map(|row| row["n"].clone()).collect();
    let third = (ROWS / 3) as i64;
    assert_eq!(counts, [third + 1, third, third].map(Value::Int));

    let first = [0, 1, 2].map(Value::Int);
    let held = |rows: &[Row]| rows.iter().map(|row| row["i"].clone()).collect::<Vec<_>>();
    ctx.budget = Arc::new(QueryBudget::new(1 << 10));
    let mut united = Vec::new();
    extend_distinct(&mut united, vec![rows.clone(), rows.clone()], &ctx).expect("union");
    assert_eq!(held(&united), first);
    drop_repeated(&mut rows, &ctx).expect("distinct");
    assert_eq!(held(&rows), first);
}

/// A projection of few items and one of more answer alike, a value several
/// name copied for each but the last; what the second keeps of its items is
/// paid for while it runs, and the first allocates no such thing.
#[test]
fn what_a_projection_keeps_of_its_items_is_paid_for_past_a_few() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let text = Value::String("t".repeat(100));
    for count in [1, FEW_ITEMS, FEW_ITEMS + 1, 3 * FEW_ITEMS] {
        let items: Vec<ProjectItem> = (0..count)
            .map(|at| ProjectItem {
                expr: nx(Expr::PropertyAccess {
                    expr: Box::new(Expr::Variable("n".into())),
                    property: "prop".into(),
                }),
                alias: Some(format!("p{at}")),
                kinds: None,
                slot: None,
            })
            .collect();
        let row = Row::from([("n.prop".to_string(), text.clone())]);
        ctx.budget = Arc::new(coordinode_core::budget::QueryBudget::new(1 << 20));

        let (made, _) =
            project_rows((vec![row], 0), (&items, None), false, &mut ctx).expect("project");

        let expected: Row = (0..count)
            .map(|at| (format!("p{at}"), text.clone()))
            .collect();
        assert_eq!(made, [expected], "{count} items");
        let returned = ctx.budget.memory_peak() - ctx.budget.memory_used();
        let lists = (count * core::mem::size_of::<Projected<'_>>()) as u64;
        assert_eq!(returned >= lists, count > FEW_ITEMS, "{count}: {returned}");
    }
}

/// Items of a projection that name columns the rows have pass the rows
/// themselves on, what no item names taken out, for the bytes those hold and
/// nothing charged beside; whatever else they ask, a row paid for elsewhere
/// included, is made anew with the same columns. Bug prevented: a second set of
/// rows paid for beside the first, a column left in a row or lost from it.
#[test]
fn rows_passed_on_whole_are_not_made_again() {
    use crate::executor::row::row_held_bytes;
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let item = |expr: Expr, alias: Option<&str>| ProjectItem {
        expr: nx(expr),
        alias: alias.map(str::to_owned),
        kinds: None,
        slot: None,
    };
    let variable = |name: &str| Expr::Variable(name.into());
    let property = |of: &str, name: &str| Expr::PropertyAccess {
        expr: Box::new(variable(of)),
        property: name.into(),
    };
    let text = |of: &str| Value::String(of.repeat(100));
    // Wide enough for more nodes than one, which taking columns out frees.
    let row = |at: i64| -> Row {
        let mut row = Row::from([
            ("n".to_string(), Value::Int(at)),
            ("n.a".to_string(), text("a")),
            ("n.b".to_string(), text("b")),
            ("nn".to_string(), text("n")),
            ("t".to_string(), Value::Null),
        ]);
        row.extend((0..20).map(|at| (format!("z.{at}"), text("z"))));
        row
    };
    let only = |names: &[&str]| -> Vec<Row> {
        let of = |mut row: Row| {
            row.retain(|name, _| names.contains(&name.as_str()));
            row
        };
        (0..3).map(|at| of(row(at))).collect()
    };
    let all: Vec<Row> = (0..3).map(row).collect();
    let cases: [(Vec<ProjectItem>, Vec<Row>, bool); 7] = [
        (vec![item(Expr::Star, None)], all.clone(), true),
        (vec![item(variable("t"), None)], only(&["t"]), true),
        (
            vec![item(variable("n"), None), item(variable("n"), None)],
            only(&["n", "n.a", "n.b"]),
            true,
        ),
        (
            vec![
                item(property("n", "b"), None),
                item(variable("t"), Some("t")),
            ],
            only(&["n.b", "t"]),
            true,
        ),
        (
            vec![item(variable("n"), Some("m"))],
            (0..3)
                .map(|at| {
                    Row::from([
                        ("m".to_string(), Value::Int(at)),
                        ("m.a".to_string(), text("a")),
                        ("m.b".to_string(), text("b")),
                    ])
                })
                .collect(),
            false,
        ),
        // A column no row has is NULL in each, not absent from it.
        (
            vec![item(variable("t"), None), item(variable("gone"), None)],
            vec![
                Row::from([
                    ("gone".to_string(), Value::Null),
                    ("t".to_string(), Value::Null),
                ]);
                3
            ],
            false,
        ),
        (
            vec![item(Expr::Literal(Literal::Int(7)), Some("x"))],
            vec![Row::from([("x".to_string(), Value::Int(7))]); 3],
            false,
        ),
    ];
    for (at, (items, expected, whole)) in cases.into_iter().enumerate() {
        // Every row filtered out: the room they were in is let go of, whether
        // the part pays for all of it, for less, or for none.
        let slots = (3 * core::mem::size_of::<Row>()) as u64;
        for pays in [0, slots - 1, slots] {
            ctx.budget = Arc::new(coordinode_core::budget::QueryBudget::new(1 << 20));
            let made = ctx
                .in_budget_part_paying(
                    |ctx| {
                        ctx.budget.reserve(pays)?.keep_until_query_ends();
                        let mut given: Vec<Row> = (0..3).map(row).collect();
                        given.clear();
                        Ok(given)
                    },
                    |ctx, rows, paid| {
                        assert_eq!(paid, pays, "case {at}");
                        project_rows((rows, paid), (&items, None), false, ctx)
                    },
                )
                .expect("project no rows");
            assert!(made.is_empty(), "case {at}");
            assert_eq!(made.capacity(), 0, "case {at}");
            assert_eq!(ctx.budget.memory_used(), 0, "case {at}, {pays} paid");
        }
        for paid_for in [true, false] {
            let given: Vec<Row> = (0..3).map(row).collect();
            let slots = (given.capacity() * core::mem::size_of::<Row>()) as u64;
            let nodes = |row: &Row| row_held_bytes(row) - core::mem::size_of::<Row>() as u64;
            let paid = slots + given.iter().map(nodes).sum::<u64>();
            // Short of the rows by one byte: whoever made them pays otherwise.
            let paid = if paid_for { paid } else { paid - 1 };
            ctx.budget = Arc::new(coordinode_core::budget::QueryBudget::new(1 << 20));

            let (made, moved) =
                project_rows((given, paid), (&items, None), false, &mut ctx).expect("project");

            assert_eq!(made, expected, "case {at}");
            let charged = ctx.budget.memory_used();
            if whole && paid_for {
                assert_eq!(charged, 0, "case {at}");
                assert_eq!(
                    moved,
                    slots + made.iter().map(nodes).sum::<u64>(),
                    "case {at}"
                );
            } else {
                assert!(charged > 0, "case {at}");
                assert!(moved <= paid, "case {at}");
            }
        }
    }
}

/// A label's definition is read once and answered by its identity from then
/// on: the same one while the statement leaves the label alone, the absence of
/// one too, the new one once the statement changed it, and none for the
/// identity a dropped label leaves behind, whatever its name is bound to
/// since. Bug prevented: a definition remembered by name alone answering for
/// another identity, or past the change of it.
#[test]
fn a_definition_met_answers_for_its_identity_alone() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let mut schema = LabelSchema::new_node_id("User");
    ctx.save_current_label_schema(&schema).expect("define");
    let user = ctx.label_id("User").expect("read").expect("bound");
    let movie = ctx.label_id("Movie").expect("read").expect("bound");

    assert!(ctx.met_schema(user).is_none(), "nothing read yet");
    let first = ctx.label_schema_of(user).expect("read").expect("defined");
    let again = ctx.label_schema_of(user).expect("read").expect("defined");
    assert!(Arc::ptr_eq(&first, &again));
    assert_eq!(first.mode, SchemaMode::Strict);

    // A type nobody defined is remembered as one.
    assert!(ctx.label_schema_of(movie).expect("read").is_none());
    assert!(matches!(ctx.met_schema(movie), Some(None)));

    schema.schema_revision += 1;
    schema.set_mode(SchemaMode::Validated);
    ctx.save_current_label_schema(&schema).expect("change");
    assert_eq!(ctx.label_id("User").expect("read"), Some(user));
    let changed = ctx.label_schema_of(user).expect("read").expect("defined");
    assert_eq!(changed.mode, SchemaMode::Validated);

    // Without an oracle each write lands as it is made: the identity is
    // retired in the store before the label is created again.
    ctx.drop_current_label_schema("User").expect("drop");
    assert_eq!(bound(&engine, "User"), None);
    assert!(ctx.label_schema_of(user).expect("read").is_none());

    // Created again, the name is another identity's, with its own definition.
    let mut anew = LabelSchema::new_node_id("User");
    anew.set_mode(SchemaMode::Flexible);
    ctx.save_current_label_schema(&anew).expect("create again");
    let next = ctx.label_id("User").expect("read").expect("bound");
    assert_ne!(next, user);
    let of_next = ctx.label_schema_of(next).expect("read").expect("defined");
    assert_eq!(of_next.mode, SchemaMode::Flexible);
    // With the new definition met, the identity left behind still has none.
    assert!(ctx.met_schema(user).is_none());
    assert!(ctx.label_schema_of(user).expect("read").is_none());
}

/// However an evaluation in a part of the budget ends, the statement has its
/// own budget back and pays for what was moved to it alone. Bug prevented: a
/// refusal that leaves the context spending from an evaluation's part, or
/// keeps that part's bytes from the statement.
#[test]
fn a_part_of_the_budget_ends_with_its_evaluation_whatever_the_outcome() {
    use coordinode_core::budget::{QueryBudget, TransferRefused};
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let whole = Arc::new(QueryBudget::new(1 << 10));
    ctx.budget = Arc::clone(&whole);
    let failed = || ExecutionError::Unsupported("asked to fail".into());
    let keep = |ctx: &mut ExecutionContext<'_>| -> Result<Arc<QueryBudget>, ExecutionError> {
        ctx.budget.reserve(100)?.keep_until_query_ends();
        Ok(Arc::clone(&ctx.budget))
    };
    let is_whole = |ctx: &ExecutionContext<'_>| Arc::ptr_eq(&ctx.budget, &whole);

    let refused = ctx.in_budget_part_paying(
        |ctx| {
            keep(ctx)?;
            Err::<(), _>(failed())
        },
        |_, (), _| Ok(((), 0)),
    );
    assert!(matches!(refused, Err(ExecutionError::Unsupported(_))));
    assert!(is_whole(&ctx));
    assert_eq!(whole.memory_used(), 0);

    let refused = ctx.in_budget_part_paying(
        |ctx| keep(ctx).map(drop),
        |ctx, (), paid| {
            assert_eq!(paid, 100);
            assert!(is_whole(ctx));
            // What the evaluation kept is held while its result is finished.
            assert_eq!(whole.memory_used(), 100);
            Err::<((), u64), _>(failed())
        },
    );
    assert!(matches!(refused, Err(ExecutionError::Unsupported(_))));
    assert_eq!(whole.memory_used(), 0);

    // More than the evaluation paid for, or of a part someone still shares.
    let refused = ctx.in_budget_part_paying(|ctx| keep(ctx).map(drop), |_, (), _| Ok(((), 101)));
    assert!(matches!(
        refused,
        Err(ExecutionError::ChargeTransfer(
            TransferRefused::MoreThanHeld {
                held: 100,
                asked: 101
            }
        ))
    ));
    assert_eq!(whole.memory_used(), 0);
    let mut shared = None;
    let refused = ctx.in_budget_part_paying(keep, |_, part, _| {
        shared = Some(part);
        Ok(((), 1))
    });
    assert!(matches!(
        refused,
        Err(ExecutionError::ChargeTransfer(TransferRefused::StillShared))
    ));
    assert!(is_whole(&ctx));
    drop(shared);
    assert_eq!(whole.memory_used(), 0);

    ctx.in_budget_part_paying(|ctx| keep(ctx).map(drop), |_, (), _| Ok(((), 40)))
        .expect("move a share of it");
    assert!(is_whole(&ctx));
    assert_eq!(whole.memory_used(), 40);
}

/// A list a later stage may compare as its property declares does not go on
/// in its row as it is when it has to be told where it came from: the row is
/// made anew, and the origin with it only where a definition asks for one.
#[test]
fn a_list_that_may_need_its_origin_is_projected_apart() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let items = [ProjectItem {
        expr: nx(Expr::Variable("t".into())),
        alias: None,
        kinds: None,
        slot: None,
    }];
    for (value, apart) in [
        (Value::Array(vec![Value::Int(1)]), true),
        (Value::Int(1), false),
    ] {
        let row = Row::from([("t".to_string(), value)]);
        ctx.budget = Arc::new(coordinode_core::budget::QueryBudget::new(1 << 20));
        let given = (vec![row.clone()], 1 << 10);

        let (made, _) = project_rows(given, (&items, None), true, &mut ctx).expect("project");

        assert_eq!(made, [row]);
        assert_eq!(ctx.budget.memory_used() > 0, apart);
    }
}

/// A filter keeps the rows it was given in their list and their order, and
/// charges nothing for them: they are paid for already. Bug prevented: a
/// second list charged beside the first, or a row lost or moved out of place
/// where one before it goes.
#[test]
fn a_filter_keeps_rows_where_they_are() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let keep = nx(Expr::Variable("keep".into()));
    for kept in ["", "0", "4", "0134", "24", "01234"] {
        let row = |at: usize| {
            Row::from([
                ("at".to_string(), Value::Int(at as i64)),
                (
                    "keep".to_string(),
                    Value::Bool(kept.contains(&at.to_string())),
                ),
            ])
        };
        let rows: Vec<Row> = (0..5).map(row).collect();
        let list = rows.as_ptr();
        ctx.budget = Arc::new(coordinode_core::budget::QueryBudget::new(0));

        let left = keep_matching(rows, &keep, &mut ctx).expect("filter");

        let expected = (0..5).filter(|at| kept.contains(&at.to_string()));
        assert_eq!(left, expected.map(row).collect::<Vec<_>>());
        assert_eq!(left.as_ptr(), list);
    }
}

/// A count of an expression looks at each value and keeps none: it fits a
/// budget the values do not, counts what is not NULL, and stops when the
/// statement is cancelled. Bug prevented: every value copied into a list only
/// to ask how many there are.
#[test]
fn a_count_keeps_no_value() {
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let rows: Vec<Row> = (0..1_000)
        .map(|at| match at % 4 {
            0 => Row::from([("t".to_string(), Value::Null)]),
            1 => Row::new(),
            _ => Row::from([("t".to_string(), Value::String("t".repeat(64)))]),
        })
        .collect();
    let rows: Vec<&Row> = rows.iter().collect();
    let arg = nx(Expr::Variable("t".into()));
    let budget = Arc::new(coordinode_core::budget::QueryBudget::new(1 << 10));
    ctx.budget = Arc::clone(&budget);

    let counted = count_values(&arg, &rows, &budget, &mut ctx).expect("count");

    assert_eq!(counted, 500);
    assert_eq!(budget.memory_used(), 0);
    assert_eq!(budget.work_done(), rows.len() as u64);

    let cancel = coordinode_core::budget::CancelFlag::default();
    cancel.cancel();
    let budget = Arc::new(coordinode_core::budget::QueryBudget::new(1 << 10).with_cancel(cancel));
    ctx.budget = Arc::clone(&budget);
    let stopped = count_values(&arg, &rows, &budget, &mut ctx);
    assert!(
        matches!(
            stopped,
            Err(ExecutionError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled
            ))
        ),
        "{stopped:?}"
    );
}

/// Every place gets the item its order names, whatever cycles the order is
/// made of: none, one through all of them, several apart, places that stay.
#[test]
fn items_are_put_in_the_order_given() {
    for order in [
        vec![],
        vec![0],
        vec![0, 1, 2],
        vec![1, 2, 3, 0],
        vec![3, 2, 1, 0],
        vec![2, 1, 4, 5, 0, 3],
    ] {
        let budget = QueryBudget::new(0);
        let mut work = coordinode_core::budget::BatchedWork::new(&budget);
        let mut items: Vec<usize> = (0..order.len()).collect();
        coordinode_core::budget::put_in_order(&mut items, &mut order.clone(), &mut work).unwrap();
        assert_eq!(items, order);
    }
}

/// The counted sort gives what the library's stable sort gives, at lengths
/// around its runs and their merges, items of equal keys as they came.
#[test]
fn a_counted_sort_keeps_equal_items_as_they_came() {
    let budget = QueryBudget::new(0);
    for count in [0, 1, 15, 16, 17, 32, 33, 48, 100, 1000] {
        for keys in [1, 3, 7, 1009] {
            // Few keys, or as many as items in no order, up and down.
            for turn in [1, 388, 1008] {
                let given: Vec<(usize, usize)> =
                    (0..count).map(|at| (at * turn % keys, at)).collect();
                let mut expected = given.clone();
                expected.sort_by_key(|item| item.0);
                let mut sorted = given;
                let mut work = coordinode_core::budget::BatchedWork::new(&budget);
                sort_counted(&mut sorted, &mut work, |a, b| a.0.cmp(&b.0)).unwrap();
                assert_eq!(sorted, expected, "{count} items, {keys} keys, {turn}");
            }
        }
    }
}

/// A sort cancelled while it compares ends there with the refusal, not after
/// the comparisons left. Bug prevented: the whole sort was counted before it
/// began and then ran to its end.
#[test]
fn a_sort_is_cancelled_midway() {
    use coordinode_core::budget::{BudgetStop, CHECK_EVERY};
    const ITEMS: usize = 1 << 14;
    let cancel = coordinode_core::budget::CancelFlag::default();
    let budget = QueryBudget::new(0).with_cancel(cancel.clone());
    // No order, so that no run is skipped as sorted.
    let mut items: Vec<usize> = (0..ITEMS).map(|at| at * 7919 % ITEMS).collect();
    let mut compared = 0u64;
    let cancelled_at = 3 * ITEMS as u64;
    let mut work = coordinode_core::budget::BatchedWork::new(&budget);
    let ended = sort_counted(&mut items, &mut work, |a, b| {
        compared += 1;
        if compared == cancelled_at {
            cancel.cancel();
        }
        a.cmp(b)
    });
    assert!(matches!(ended, Err(BudgetStop::Cancelled)), "{ended:?}");
    // A run of sixteen is sorted between two units at most.
    let after = compared - cancelled_at;
    assert!(after <= 16 * CHECK_EVERY, "{after} comparisons after it");
}

/// An event queued for after the commit is refused before it is encoded when
/// the transaction has no room for it, and nothing is staged; with room, the
/// one event staged is the one the change makes. Bug prevented: the event was
/// encoded first, and the transaction asked to pay for a second copy.
#[test]
fn an_event_without_room_is_neither_encoded_nor_staged() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::schema::triggers::{
        PendingTriggerEvent, TriggerEventsSchema, TriggerTimingSchema, trigger_pending_scan_prefix,
    };
    const TEXT: usize = 1 << 20;
    let (_dir, _shared, engine, _) = building_vector_index();
    let oracle = coordinode_core::txn::timestamp::TimestampOracle::new();
    let trigger = TriggerSchema {
        name: "later".into(),
        target: TriggerTargetSchema::label("User"),
        events: TriggerEventsSchema::default(),
        timing: TriggerTimingSchema::AfterCommit,
        body_source: "CREATE (x:Audit)".into(),
        cascade_limit: None,
        cascade_fanout: None,
        on_error: None,
        enabled: true,
        created_at_hlc_us: 0,
    };
    let after =
        std::collections::BTreeMap::from([("text".to_string(), Value::String("x".repeat(TEXT)))]);
    let params = trigger_params_for_node_create(NodeId::from_raw(7), after);
    for (room, fits) in [(TEXT as u64 / 2, false), (4 * TEXT as u64, true)] {
        let mut interner = FieldInterner::new();
        let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        ctx.mvcc_oracle = Some(&oracle);
        ctx.sync_txn_state();
        let budget = Arc::new(QueryBudget::new(room));
        ctx.budget = Arc::clone(&budget);
        ctx.txn.charge_writes_to(Some(Arc::clone(&budget)));

        let done = fire_before_commit_triggers(std::slice::from_ref(&trigger), &params, &mut ctx);
        let prefix = trigger_pending_scan_prefix();
        let queued: Vec<&[u8]> = ctx
            .txn
            .write_buffer()
            .iter()
            .filter(|((part, key), _)| *part == Partition::Schema && key.starts_with(prefix))
            .filter_map(|(_, value)| value.as_deref())
            .collect();
        if !fits {
            assert!(
                matches!(done, Err(ExecutionError::Budget(BudgetStop::Memory { .. }))),
                "{done:?}"
            );
            assert!(queued.is_empty(), "nothing is staged");
            assert!(budget.memory_peak() < room, "the refused room is not taken");
            continue;
        }
        done.expect("room for the event");
        let [queued] = queued[..] else {
            panic!("{} events for one change", queued.len());
        };
        let queued: PendingTriggerEvent = rmp_serde::from_slice(queued).expect("decode");
        assert_eq!((queued.attempt, queued.generation), (0, 1));
        assert_eq!(queued.trigger_name, "later");
        let sent: std::collections::BTreeMap<String, Value> = params.clone().into_iter().collect();
        assert_eq!(queued.params, sent);
    }
}

/// Looking through the triggers of a change ends where the statement's time
/// does, the disabled ones it only skips counted too, and each once. A target
/// without triggers counts nothing. Bug prevented: every trigger was counted
/// before the first was read, and none after it.
#[test]
fn a_look_through_many_triggers_is_stopped_midway() {
    use coordinode_core::budget::{BudgetStop, CHECK_EVERY};
    use coordinode_core::schema::triggers::{TriggerEventsSchema, TriggerTimingSchema};
    use coordinode_modality::{LocalTriggerStore, TriggerStore as _};
    use core::sync::atomic::{AtomicU64, Ordering};
    static CHECKS: AtomicU64 = AtomicU64::new(0);
    /// Past the deadline at the second look at it.
    fn clock() -> u64 {
        CHECKS.fetch_add(1, Ordering::Relaxed)
    }
    let (_dir, engine, mut interner) = setup_test_graph();
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let idle = TriggerSchema {
        name: "idle".into(),
        target: TriggerTargetSchema::label("User"),
        events: TriggerEventsSchema::default(),
        timing: TriggerTimingSchema::BeforeCommit,
        body_source: "CREATE (x:Audit)".into(),
        cascade_limit: None,
        cascade_fanout: None,
        on_error: None,
        enabled: false,
        created_at_hlc_us: 0,
    };
    let stored = rmp_serde::to_vec(&idle).expect("encode");
    LocalTriggerStore
        .put_definition(&mut ctx.txn, "idle", &stored)
        .expect("the definition");
    let names = vec!["idle"; 4 * CHECK_EVERY as usize];
    let index = rmp_serde::to_vec(&names).expect("encode");
    let target = idle.target.index_key_segment();
    LocalTriggerStore
        .put_index(&mut ctx.txn, &target, "u", &index)
        .expect("the index");

    let whole = QueryBudget::new(u64::MAX);
    let mut paid = whole.empty_charge();
    let found = ctx.lookup_matching_triggers(&target, "u", &mut paid);
    assert!(found.expect("all of them").is_empty());
    assert_eq!(whole.work_done(), names.len() as u64);
    assert_eq!(paid.bytes(), 0, "a disabled trigger is kept by nobody");

    let timed = QueryBudget::new(u64::MAX).with_deadline(1, clock);
    let mut paid = timed.empty_charge();
    let stopped = ctx.lookup_matching_triggers(&target, "u", &mut paid);
    assert!(
        matches!(stopped, Err(ExecutionError::Budget(BudgetStop::Deadline))),
        "{stopped:?}"
    );
    assert_eq!(timed.work_done(), 2 * CHECK_EVERY);

    let idle = QueryBudget::new(0);
    let mut paid = idle.empty_charge();
    let none = ctx.lookup_matching_triggers(&target, "d", &mut paid);
    assert!(none.expect("no index").is_empty());
    assert_eq!((idle.work_done(), idle.memory_peak()), (0, 0));
}

/// Putting the rows in order ends where the statement is cancelled too.
#[test]
fn putting_items_in_order_is_cancelled_midway() {
    use coordinode_core::budget::{BudgetStop, CHECK_EVERY};
    let cancel = coordinode_core::budget::CancelFlag::default();
    let budget = QueryBudget::new(0).with_cancel(cancel.clone());
    cancel.cancel();
    let count = 4 * CHECK_EVERY as usize;
    let mut items: Vec<usize> = (0..count).collect();
    let mut order: Vec<usize> = (0..count).rev().collect();
    let mut work = coordinode_core::budget::BatchedWork::new(&budget);
    let ended = coordinode_core::budget::put_in_order(&mut items, &mut order, &mut work);
    assert!(matches!(ended, Err(BudgetStop::Cancelled)), "{ended:?}");
    assert_eq!(items[count / 2], count / 2, "the middle was not reached");
}

/// The lists a ranking keeps are paid for as they are allocated, that of the
/// rows without a score included, and a ranking too large for the budget is
/// refused before it is made. Bug prevented: the rows without a vector were
/// collected in a list nobody paid for.
#[test]
fn a_ranking_pays_for_the_rows_without_a_score() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let count = 4096;
    let rows = vec![Row::new(); count];
    let scored = list_bytes::<(f64, Option<u64>, usize)>(count);
    let unscored = list_bytes::<usize>(count);
    for (limit, fits) in [(1 << 30, true), (scored + unscored - 1, false)] {
        let budget = QueryBudget::new(limit);
        let mut ranked = Vec::with_capacity(count);
        let none = |_: &Row| Ok(None);
        let made = rank_every_row(&rows, (count, true), None, none, &mut ranked, &budget);
        if fits {
            made.expect("ranked");
            assert!(ranked.iter().map(|r| r.at).eq(0..count));
            assert!(budget.memory_peak() >= scored + unscored);
        } else {
            let refused = made.expect_err("does not fit");
            assert!(
                matches!(refused, ExecutionError::Budget(BudgetStop::Memory { .. })),
                "{refused:?}"
            );
        }
        assert_eq!(budget.memory_used(), 0, "nothing outlives the ranking");
    }
}

/// A statement cancelled while rows are ranked ends in that pass, within one
/// batch of work, and none of the other passes over the rows runs to its end.
#[test]
fn a_cancelled_statement_ends_in_a_pass_over_ranked_rows() {
    use coordinode_core::budget::{BudgetStop, CHECK_EVERY, QueryBudget};
    let batch = CHECK_EVERY as usize;
    let count = 4 * batch;
    let rows: Vec<Row> = (0..count)
        .map(|i| Row::from([("n".to_string(), Value::Int(i as i64))]))
        .collect();
    let cancelled =
        |ended: ExecutionError| matches!(ended, ExecutionError::Budget(BudgetStop::Cancelled));

    let budget = QueryBudget::new(1 << 30);
    let mut seen = 0;
    let mut ranked = Vec::with_capacity(count);
    let score = |_: &Row| {
        seen += 1;
        if seen == batch {
            budget.cancel();
        }
        Ok(Some(1.0))
    };
    let ended = rank_every_row(&rows, (count, true), None, score, &mut ranked, &budget);
    assert!(cancelled(ended.expect_err("cancelled")));
    assert!(seen <= 2 * batch, "{seen} rows scored after the cancel");

    let budget = QueryBudget::new(1 << 30);
    budget.cancel();
    let ended = VectorRanking::rows_by_node(&rows, "n", None, &budget);
    assert!(cancelled(ended.expect_err("cancelled")));
    let all = (0..count).map(|at| Ranked { at, score: None }).collect();
    let mut kept = budget.empty_charge();
    let ended = take_ranked(rows, all, None, &budget, &mut kept);
    assert!(cancelled(ended.expect_err("cancelled")));
}

thread_local! {
    /// Called at every check of a budget reading [`checked_clock`] on this
    /// thread.
    static ON_CHECK: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

/// A clock that never moves and tells [`ON_CHECK`] of each reading.
fn checked_clock() -> u64 {
    // Out of its place while it runs: what it calls may check a budget too.
    if let Some(mut on_check) = ON_CHECK.with(|slot| slot.borrow_mut().take()) {
        on_check();
        ON_CHECK.with(|slot| *slot.borrow_mut() = Some(on_check));
    }
    0
}

/// A store of temporal nodes of type `Emp`, whose history lies in records of
/// their own (layout `time`), and what a change of the layout is run with.
#[derive(Clone)]
struct Histories {
    engine: std::sync::Arc<StorageEngine>,
    oracle: std::sync::Arc<coordinode_core::txn::timestamp::TimestampOracle>,
    _dir: std::sync::Arc<tempfile::TempDir>,
}

impl Histories {
    const SHARD: u16 = 1;
    /// Conditions of commits the store holds reserved at most.
    const CLAIMS: usize = 64;

    /// Nodes `1..=nodes`, each of `versions` versions.
    fn open(nodes: u64, versions: i64) -> Self {
        use coordinode_core::graph::node_history::HistoryLayout;
        use coordinode_modality::{
            LocalNodeStore, LocalSchemaStore, NodeStore as _, SchemaStore as _,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let oracle = std::sync::Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
        let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]);
        config.max_invariant_claims = Self::CLAIMS;
        let engine = StorageEngine::open_with_oracle(&config, oracle.clone()).expect("open");
        let mut schema = LabelSchema::new_node_id("Emp");
        schema.set_temporal(true);
        schema.set_history_layout(HistoryLayout::Time);
        LocalSchemaStore::new(&engine)
            .save_label(&schema)
            .expect("schema");
        let label = bind(&engine, "Emp");
        let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
        let record = NodeRecord::new(label);
        for node in 1..=nodes {
            for from in 0..versions {
                let state = coordinode_modality::VersionState::new(&record, Default::default());
                let id = NodeId::from_raw(node);
                LocalNodeStore
                    .put_temporal(&mut txn, Self::SHARD, id, from, state, HistoryLayout::Time)
                    .expect("version");
            }
        }
        Self::commit(&mut txn);
        Self {
            engine: std::sync::Arc::new(engine),
            oracle,
            _dir: std::sync::Arc::new(dir),
        }
    }

    fn commit(txn: &mut Transaction<'_>) {
        txn.commit(&coordinode_storage::engine::transaction::CommitContext {
            write_concern: &coordinode_core::txn::write_concern::WriteConcern::majority(),
            pipeline: None,
            id_gen: None,
        })
        .expect("commit");
    }

    /// Change the layout to `layout` in a statement of `budget`: how many
    /// assertions it moved.
    fn alter(&self, layout: &str, budget: QueryBudget) -> Result<i64, ExecutionError> {
        let mut interner = FieldInterner::new();
        let allocator = NodeIdAllocator::new(0);
        let mut ctx = make_ctx(&self.engine, &mut interner, &allocator);
        ctx.mvcc_oracle = Some(&self.oracle);
        ctx.mvcc_read_ts = self.oracle.next();
        ctx.budget = std::sync::Arc::new(budget);
        let query = format!("ALTER LABEL Emp SET history.layout = '{layout}'");
        let ast = crate::cypher::parse(&query).expect("parse");
        let plan = crate::planner::build_logical_plan(&ast).expect("plan");
        let rows = execute(&plan, &mut ctx)?;
        match rows[0].get("moved") {
            Some(Value::Int(moved)) => Ok(*moved),
            other => panic!("moved: {other:?}"),
        }
    }

    fn unlimited() -> QueryBudget {
        QueryBudget::new(1 << 30)
    }

    /// The layout the schema names now.
    fn layout(&self) -> coordinode_core::graph::node_history::HistoryLayout {
        use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
        LocalSchemaStore::new(&self.engine)
            .load_label("Emp")
            .expect("schema")
            .expect("declared")
            .history_layout()
    }

    /// The record of the type's current revision, which a published change
    /// replaces. Read past any view: a budget is also checked under the lock
    /// that admits a commit, which opening a view takes too.
    fn revision(&self) -> Option<Vec<u8>> {
        let key = coordinode_core::schema::definition::encode_label_current_revision_key("Emp");
        let record = self.engine.get(Partition::Schema, &key).expect("revision");
        record.map(|bytes| bytes.to_vec())
    }

    /// How many blocks and how many records of their own the histories lie in.
    fn physical_form(&self, nodes: u64) -> (usize, usize) {
        use coordinode_core::graph::node_history::{TIME_RECORD_PREFIX, block_key_prefix};
        let count = |prefix: &[u8]| {
            self.engine
                .prefix_scan(Partition::NodeHistory, prefix)
                .expect("scan")
                .fold(0, |rows, guard| {
                    guard.into_inner().expect("row");
                    rows + 1
                })
        };
        let blocks = (1..=nodes)
            .map(|node| count(&block_key_prefix(Self::SHARD, NodeId::from_raw(node))))
            .sum();
        (blocks, count(TIME_RECORD_PREFIX))
    }

    /// The valid starts of `node` as known at `at`.
    fn known_at(&self, node: u64, at: Timestamp) -> Vec<i64> {
        let mut known = Vec::new();
        coordinode_modality::LocalNodeStore::versions_known_at::<coordinode_modality::StoreError>(
            &self.engine,
            Self::SHARD,
            NodeId::from_raw(node),
            at,
            &Self::unlimited(),
            |valid_from, _, _| {
                known.push(valid_from);
                Ok(())
            },
        )
        .expect("history");
        known
    }

    /// Change the layout from `time` to `entity`, calling `on_check` at
    /// every check of the statement's budget.
    fn alter_watched(
        &self,
        budget: QueryBudget,
        on_check: impl FnMut() + 'static,
    ) -> Result<i64, ExecutionError> {
        ON_CHECK.with(|slot| *slot.borrow_mut() = Some(Box::new(on_check)));
        let done = self.alter("entity", budget.with_deadline(u64::MAX, checked_clock));
        ON_CHECK.with(|slot| *slot.borrow_mut() = None);
        done
    }

    /// Change the layout from `time` to `entity`, calling `then` at check
    /// `at` of the statement's budget after the new layout is published.
    /// Returns what the statement did and how many such checks came.
    fn alter_and_at_check(
        &self,
        at: usize,
        mut then: impl FnMut() + 'static,
    ) -> (Result<i64, ExecutionError>, usize) {
        let checks = std::rc::Rc::new(std::cell::Cell::new(0));
        let (seen, store, before) = (std::rc::Rc::clone(&checks), self.clone(), self.revision());
        let on_check = move || {
            if seen.get() == 0 && store.revision() == before {
                return;
            }
            seen.set(seen.get() + 1);
            if seen.get() == at {
                then();
            }
        };
        let done = self.alter_watched(Self::unlimited(), on_check);
        (done, checks.get())
    }
}

/// A change of the layout published by another statement ends the one that is
/// moving, whether it lands while the nodes of a page are chosen or while
/// their histories are moved: the histories lie as the last change says, and
/// nothing of the earlier target is left. Bug prevented: the target was read
/// before the page's transaction began, so a page whose target had been
/// replaced since still committed, and left blocks under a layout that has
/// none.
#[test]
fn a_later_layout_ends_the_move_to_the_earlier_one() {
    use coordinode_core::graph::node_history::HistoryLayout;
    const VERSIONS: i64 = 3000;
    // One node: its versions are counted once as the page is chosen (checks
    // 1 and 2) and once more as its history is read to be moved (check 4).
    for at in [2, 4] {
        let store = Histories::open(1, VERSIONS);
        let other = store.clone();
        let (done, checks) = store.alter_and_at_check(at, move || {
            let moved = other.alter("time", Histories::unlimited());
            assert_eq!(moved.expect("the later change"), 0, "nothing moved yet");
        });
        assert!(checks >= at, "check {at} never came: {checks}");
        let moved = done.expect("the earlier change");
        assert_eq!(store.layout(), HistoryLayout::Time);
        assert_eq!(
            store.physical_form(1),
            (0, VERSIONS as usize),
            "check {at}: the history lies as the later change says"
        );
        assert_eq!(moved, 0, "check {at}");

        // Left alone, the same change moves the whole history.
        let moved = store.alter("entity", Histories::unlimited());
        assert_eq!(moved.expect("alone"), VERSIONS);
        let (blocks, records) = store.physical_form(1);
        assert!(blocks > 0);
        assert_eq!(records, 0);
    }
}

/// A change of the schema that leaves the layout as it is does not end the
/// move: the page is moved again under the new schema.
#[test]
fn another_schema_change_does_not_end_the_move() {
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    const VERSIONS: i64 = 3000;
    let store = Histories::open(1, VERSIONS);
    let other = store.clone();
    let (done, checks) = store.alter_and_at_check(4, move || {
        let mut txn = Transaction::begin(&other.engine, Some(&other.oracle), other.oracle.next());
        let schemas = LocalSchemaStore::new(&other.engine);
        let mut schema = schemas
            .load_label_for_update_txn(&mut txn, "Emp", None)
            .expect("schema")
            .expect("declared");
        schema.schema_revision += 1;
        schemas
            .save_label_admitting_txn(&mut txn, &schema)
            .expect("revision");
        Histories::commit(&mut txn);
    });
    assert!(checks >= 4, "check 4 never came: {checks}");
    assert_eq!(done.expect("the move"), VERSIONS);
    let (blocks, records) = store.physical_form(1);
    assert!(blocks > 0);
    assert_eq!(records, 0);
}

/// A page refused under the schema it read is not moved again: the statement
/// answers with the refusal, and moves the history once what refused it is
/// gone. Bug prevented: any refused condition counted as a schema change, so
/// while the table of conditions was full a page was read and rebuilt over and
/// over.
#[test]
fn a_page_refused_under_the_same_schema_is_not_moved_again() {
    use coordinode_core::graph::node_history::HistoryLayout;
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope, ClaimSet};
    const VERSIONS: i64 = 3000;
    let store = Histories::open(1, VERSIONS);
    // Other commits in flight, on nothing the statement touches.
    let mut others = ClaimSet::new();
    for node in 0..Histories::CLAIMS as u64 {
        others.insert(Claim::new(
            ClaimScope::Node(NodeId::from_raw(1000 + node)),
            ClaimPredicate::EndpointAlive,
            0,
        ));
    }
    let (watched, before) = (store.clone(), store.revision());
    let (mut checks, mut in_flight) = (0, Vec::new());
    let done = store.alter_watched(Histories::unlimited(), move || {
        if watched.revision() == before {
            return;
        }
        checks += 1;
        match checks {
            // While the page is staged, its target read.
            4 => {
                let full = watched.engine.claim_registry().reserve_attempt(&others);
                in_flight.push(full.expect("the table fits them"));
            }
            // Far past one attempt: the statement would move the page again.
            100 => in_flight.clear(),
            _ => {}
        }
    });
    match done {
        Err(ExecutionError::InvariantRefused(reason)) => {
            assert!(reason.contains("AtCapacity"), "{reason}");
        }
        other => panic!("the refusal is the answer: {other:?}"),
    }
    assert_eq!(store.layout(), HistoryLayout::Entity);
    assert_eq!(store.physical_form(1), (0, VERSIONS as usize));

    // The commits in flight ended with the statement's watcher.
    assert_eq!(store.engine.claim_registry().reserved_claims(), 0);
    let moved = store.alter("entity", Histories::unlimited());
    assert_eq!(moved.expect("with room"), VERSIONS);
    assert_eq!(store.physical_form(1).1, 0);
}

/// A statement cancelled once it chose its nodes keeps the pages it moved,
/// answers for every system time as before, and moves only the rest when it
/// is issued again.
#[test]
fn a_cancelled_layout_change_is_completed_by_the_next_one() {
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    // More nodes than one page moves, of more versions than one check covers.
    const NODES: u64 = HISTORY_RELAYOUT_PAGE as u64 + 44;
    const VERSIONS: i64 = 12;
    let all = NODES as i64 * VERSIONS;
    let store = Histories::open(NODES, VERSIONS);
    let at = store.oracle.next();
    let known = |store: &Histories| [1, NODES].map(|node| store.known_at(node, at));
    let before = known(&store);
    assert_eq!(before[0].len(), VERSIONS as usize);

    // Cancelled as soon as the first page is seen moved, before the second is.
    let flag = CancelFlag::new();
    let (throw, watched) = (flag.clone(), store.clone());
    let budget = Histories::unlimited().with_cancel(flag);
    let done = store.alter_watched(budget, move || {
        if watched.physical_form(1).0 > 0 {
            throw.cancel();
        }
    });
    assert!(
        matches!(done, Err(ExecutionError::Budget(BudgetStop::Cancelled))),
        "{done:?}"
    );
    let left = store.physical_form(NODES).1 as i64;
    assert_eq!(left, 44 * VERSIONS, "the first page stays moved");
    assert_eq!(known(&store), before);

    let rest = store.alter("entity", Histories::unlimited());
    assert_eq!(rest.expect("the rest"), left);
    assert!(left < all);
    assert_eq!(store.physical_form(NODES).1, 0);
    assert_eq!(known(&store), before);
}

/// A map is paid for as the one table it is, before `entry` could make it
/// grow. One without room for the larger table is refused as it was.
#[test]
fn a_charged_map_pays_for_its_table_before_it_grows() {
    use crate::executor::row::{reserve_entry_charged, table_bytes};
    let budget = QueryBudget::new(u64::MAX);
    let mut charge = budget.empty_charge();
    let mut map: rustc_hash::FxHashMap<u64, u64> = rustc_hash::FxHashMap::default();
    for i in 0..1_000 {
        reserve_entry_charged(&mut map, &mut charge).expect("room");
        let room = map.capacity();
        assert!(room > map.len());
        map.entry(i).or_insert(i);
        assert_eq!(map.capacity(), room, "the entry made no room itself");
        assert_eq!(charge.bytes(), table_bytes::<(u64, u64)>(room));
    }

    // Both tables are there while the entries move.
    let both = table_bytes::<(u64, u64)>(3) + table_bytes::<(u64, u64)>(4);
    for (limit, fits) in [(both, true), (both - 1, false)] {
        let budget = QueryBudget::new(limit);
        let mut charge = budget.empty_charge();
        let mut map: rustc_hash::FxHashMap<u64, u64> = rustc_hash::FxHashMap::default();
        for i in 0..3 {
            reserve_entry_charged(&mut map, &mut charge).expect("the first table");
            map.insert(i, i);
        }
        let grown = reserve_entry_charged(&mut map, &mut charge);
        assert_eq!(grown.is_ok(), fits, "{limit}: {grown:?}");
        assert_eq!(map.capacity(), if fits { 7 } else { 3 });
        assert_eq!(
            charge.bytes(),
            table_bytes::<(u64, u64)>(map.capacity()),
            "{limit}"
        );
    }
}

/// How the edges of a type are told apart is read within the statement's
/// memory: the property that tells them apart is paid for before it is copied
/// and until the statement forgets it, and all of it is given back. The rest
/// of the definition is not made to be read. Bugs prevented: the definition
/// was read outside the limit, once for every row that binds an edge; and it
/// took room for all of it decoded.
#[test]
fn the_shape_of_an_edge_type_is_read_once_and_paid_for_while_it_is_kept() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
    const NAME: usize = 256 << 10;

    let (_dir, engine, mut interner) = setup_test_graph();
    let mut cites = EdgeTypeSchema::new("CITES");
    let told_by = "f".repeat(NAME);
    cites.add_property(PropertyDef::new(told_by.clone(), PropertyType::Binary).not_null());
    cites.add_property(PropertyDef::new("n".repeat(NAME), PropertyType::String));
    cites.resolve_identity(Some(&told_by)).expect("identity");
    LocalSchemaStore::new(&engine)
        .save_edge_type(&cites)
        .expect("save");
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);

    let budget = Arc::new(QueryBudget::new(1 << 30));
    ctx.budget = Arc::clone(&budget);
    let shape = edge_type_shape("CITES", &mut ctx).expect("read");
    let Ok(EdgeShape::Discriminated(first)) = &shape else {
        panic!("{shape:?}");
    };
    assert_eq!(first.column, told_by);
    let kept = budget.memory_used();
    assert!(
        (NAME as u64..NAME as u64 + 4096).contains(&kept),
        "{kept} bytes: the property's name, not the definition"
    );
    // The next edge of the type is told by the same one, with no more read:
    // there would be no room for the definition.
    let narrow = Arc::new(QueryBudget::new(0));
    ctx.budget = Arc::clone(&narrow);
    let again = edge_type_shape("CITES", &mut ctx).expect("known");
    let Ok(EdgeShape::Discriminated(second)) = &again else {
        panic!("{again:?}");
    };
    assert!(Arc::ptr_eq(first, second), "one for the statement");
    assert_eq!(narrow.memory_peak(), 0);
    ctx.budget = Arc::clone(&budget);
    drop((shape, again));
    ctx.label_schema_cache.clear();
    assert_eq!(budget.memory_used(), 0, "all of it is given back");

    // An aggregation keeps it, and the name of the type, until it ends.
    let mut row = Row::new();
    row.insert("r".into(), Value::String("CITES".into()));
    row.insert("r.__type__".into(), Value::String("CITES".into()));
    let mut edges = EdgeIdentities::default();
    assert!(edges.identify("r", &row, &mut ctx).expect("read").is_some());
    let kept = budget.memory_used();
    assert!(kept >= (NAME + "CITES".len()) as u64, "{kept} bytes");
    edges.identify("r", &row, &mut ctx).expect("known");
    assert_eq!(budget.memory_used(), kept, "read once");
    drop(edges);
    ctx.label_schema_cache.clear();
    assert_eq!(budget.memory_used(), 0, "all of it is given back");

    // Room for what is kept is enough: the definition it is taken from, twice
    // as long as encoded, is not decoded.
    ctx.budget = Arc::new(QueryBudget::new(NAME as u64 + 4096));
    let shape = edge_type_shape("CITES", &mut ctx).expect("room for the property's name");
    assert!(matches!(shape, Ok(EdgeShape::Discriminated(_))));
    drop(shape);
    ctx.label_schema_cache.clear();
    ctx.budget = Arc::new(QueryBudget::new(NAME as u64));
    let refused = edge_type_shape("CITES", &mut ctx).expect_err("no room to read it");
    assert!(
        matches!(
            refused,
            ExecutionError::Modality(StoreError::Budget(BudgetStop::Memory { .. }))
                | ExecutionError::Budget(BudgetStop::Memory { .. })
        ),
        "{refused:?}"
    );
    assert_eq!(ctx.budget.memory_used(), 0, "nothing is kept of a refusal");
}

/// The identifiers of edges between one pair are paid for once, from when
/// they are read to where they are kept: a path's own, a walk's, and those of
/// every edge a deletion hands its triggers. Bug prevented: each was charged
/// again where it was moved, so a statement was refused for copies that were
/// never made.
#[test]
fn a_moved_discriminator_is_paid_for_once() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::graph::edge::{EdgeProperties, encode_discriminated_edgeprop_key};
    use coordinode_core::graph::types::{PathRel, PathValue};
    const LEN: usize = 32 << 10;
    const EDGES: usize = 32;
    /// Lists, names and maps beside the identifiers.
    const REST: usize = 24 << 10;

    let (_dir, engine, mut interner) = setup_test_graph();
    let body = EdgeProperties::new().to_msgpack().expect("encode");
    let seed = |edge_type: &str, edges: usize| {
        insert_edge(&engine, edge_type, 1, 2);
        let ends = (NodeId::from_raw(1), NodeId::from_raw(2));
        for i in 0..edges {
            let id = Value::Binary(vec![i as u8; LEN]);
            let key =
                encode_discriminated_edgeprop_key(edge_type, ends.0, ends.1, &id).expect("key");
            engine
                .put(Partition::EdgeProp, &key, &body)
                .expect("seed edge");
        }
    };
    seed("ONE", 1);
    seed("MANY", EDGES);
    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    let discriminator = EdgeDiscriminator {
        column: "fact_id".into(),
        value_type: PropertyType::Binary,
    };
    let shapes = [identified_by("fact_id", PropertyType::Binary)];
    let within = |ctx: &mut ExecutionContext<'_>, copies: usize| {
        ctx.budget = Arc::new(QueryBudget::new((copies * LEN + REST) as u64));
        Arc::clone(&ctx.budget)
    };
    let refused = |e: ExecutionError| {
        assert!(
            matches!(e, ExecutionError::Budget(BudgetStop::Memory { .. })),
            "{e:?}"
        );
    };

    // One edge: its identifier and the stored form it is read from.
    let one = ["ONE".to_string()];
    let identify = |ctx: &mut ExecutionContext<'_>, copies: usize| {
        let budget = within(ctx, copies);
        let mut paid = budget.empty_charge();
        let mut path = PathValue {
            nodes: vec![1, 2],
            rels: vec![PathRel {
                edge_type: "ONE".into(),
                source: 1,
                target: 2,
                discriminator: None,
            }],
        };
        let mut followed = Followed::over(&one, Direction::Outgoing, &budget)?;
        identify_path_edges(&mut path, &mut followed, &shapes, &mut paid, ctx)
            .map(|()| (path.rels.remove(0).discriminator, paid.bytes()))
    };
    let (found, paid) = identify(&mut ctx, 2).expect("room for both");
    assert_eq!(found, Some(Value::Binary(vec![0; LEN])));
    assert_eq!(paid, LEN as u64);
    refused(identify(&mut ctx, 1).expect_err("no room for the value"));

    let params = TraverseParams {
        source: "a",
        edge_types: &one,
        direction: Direction::Outgoing,
        target_variable: "b",
        target_labels: &[],
        length: None,
        edge_variable: None,
        target_filters: &[],
        edge_filters: &[],
        edge_shapes: &shapes,
        temporal_filter: None,
        path_variable: Some("p"),
        repeat_guard: Default::default(),
        target_dedup: None,
    };
    let row = Row::new();
    let origin = Origin {
        node: 1,
        row: &row,
        far: FarNode::Any,
        earlier: &[],
    };
    let walk = |ctx: &mut ExecutionContext<'_>, copies: usize| {
        let budget = within(ctx, copies);
        let mut walk = PathWalk::from_source(origin, None, budget.empty_charge(), &budget);
        let mut followed = Followed::over(&one, params.direction, &budget)?;
        walk.step(&params, &mut followed, ctx)
            .map(|_| walk.crossed.edges.len())
    };
    assert_eq!(walk(&mut ctx, 2).expect("room for both"), 1);
    refused(walk(&mut ctx, 1).expect_err("no room for the value"));

    // Many: all of them, and the stored form of the one that is read.
    let pair = ("MANY", NodeId::from_raw(1), NodeId::from_raw(2));
    let all = |ctx: &mut ExecutionContext<'_>, copies: usize| {
        let budget = within(ctx, copies);
        let mut paid = budget.empty_charge();
        edge_instances_props(pair, &discriminator, &mut paid, ctx)
    };
    let props = all(&mut ctx, EDGES + 1).expect("room for each once");
    let ids: Vec<_> = props.iter().map(|props| props.get("fact_id")).collect();
    let expected: Vec<_> = (0..EDGES)
        .map(|i| Value::Binary(vec![i as u8; LEN]))
        .collect();
    assert_eq!(ids, expected.iter().map(Some).collect::<Vec<_>>());
    refused(all(&mut ctx, EDGES - 1).expect_err("no room for the last"));
}

/// A reader blocked on a building index stops with its statement: cancelled
/// or out of its own time long before the bound of that wait, it is told
/// which, and not that the index is unavailable. The build is not touched and
/// serves the next reader. Bug prevented: only the bound of the wait was
/// looked at, so a cancelled statement slept it out.
#[test]
fn a_stopped_reader_leaves_the_build_to_the_next_one() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    use std::time::Duration;
    fn clock() -> u64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let start = START.get_or_init(std::time::Instant::now);
        u64::try_from(start.elapsed().as_nanos()).expect("a short test")
    }
    const BOUND: Duration = Duration::from_secs(5);
    const SOON: Duration = Duration::from_millis(100);

    let (_dir, _oracle, engine, registry) = building_vector_index();
    let token = registry.new_build_token();
    // Asks for no hits, so it ends as soon as the index may be read.
    let read = |budget: QueryBudget| {
        let mut interner = FieldInterner::new();
        let allocator = NodeIdAllocator::new(0);
        let mut ctx = make_ctx(&engine, &mut interner, &allocator);
        ctx.vector_indexes = Some(vector_indexes(&engine, &registry, BOUND));
        ctx.budget = Arc::new(budget);
        let query = nx(Expr::Literal(Literal::Vector(vec![1.0, 0.0, 0.0])));
        let ranked_by = "vector_similarity";
        execute_hnsw_scan(
            "Doc",
            "embedding",
            "n",
            &query,
            0,
            ranked_by,
            None,
            "emb",
            false,
            &mut ctx,
        )
    };

    // No build runs: only the statement's own end can come before the bound.
    let flag = CancelFlag::new();
    let cancelled = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(SOON);
            flag.cancel();
        });
        read(QueryBudget::new(u64::MAX).with_cancel(flag.clone()))
    });
    assert!(
        matches!(
            cancelled,
            Err(ExecutionError::Budget(BudgetStop::Cancelled))
        ),
        "{cancelled:?}"
    );
    let deadline = clock() + SOON.as_nanos() as u64;
    let late = read(QueryBudget::new(u64::MAX).with_deadline(deadline, clock));
    assert!(
        matches!(late, Err(ExecutionError::Budget(BudgetStop::Deadline))),
        "{late:?}"
    );
    assert!(!token.is_cancelled(), "a reader leaving stops no build");

    let hnsw = registry.get("Doc", "embedding").expect("hnsw");
    let health = registry.health_handle("Doc", "embedding").expect("health");
    let carriers = crate::index::membership::LabelCarriers::stored_only(bind(&engine, "Doc"));
    let targets = [crate::index::BuildTarget {
        hnsw: hnsw.as_ref(),
        health: health.as_ref(),
        label: "Doc",
        carriers: Some(&carriers),
        field_id: FieldInterner::new().intern("embedding"),
        tier: None,
    }];
    let build = crate::index::VectorBuild {
        engine: &engine,
        token: &token,
        shard_id: 0,
        targets: &targets,
    };
    build.run().expect("build");
    let served = read(QueryBudget::new(u64::MAX)).expect("served after the handover");
    assert!(served.is_some_and(|rows| rows.is_empty()));
}

/// The nodes a transaction wrote are ranked among the index's hits by the one
/// order, equal scores by id wherever they come from, a moved node where it is
/// now; and what ordering them takes is paid for, though one row is asked
/// for. Bug prevented: the two lists were joined and sorted unpaid.
#[test]
fn own_writes_are_ranked_among_the_hits_and_paid_for() {
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_modality::{LocalNodeStore, NodeStore as _};
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};
    const STORED: u64 = 200;
    const WRITTEN: u64 = 1000;
    let field = FieldInterner::new().intern("embedding");
    let (_dir, oracle, engine, registry) = building_vector_index();
    let label = bind(&engine, "Doc");
    // Further from the query with every step.
    let at_step = |step: u64| {
        let angle = (step + 1) as f32 * 0.001;
        let mut record = NodeRecord::new(label);
        record.set(field, Value::Vector(vec![angle.cos(), angle.sin(), 0.0]));
        record
    };
    let put = |txn: &mut Transaction<'_>, id: u64, record: &NodeRecord| {
        LocalNodeStore
            .put(txn, 1, NodeId::from_raw(id), record)
            .expect("put");
    };
    let mut seed = Transaction::begin(&engine, Some(&oracle), oracle.next());
    for step in 0..STORED {
        put(&mut seed, 2 * step + 2, &at_step(step));
    }
    seed.commit(&CommitContext {
        write_concern: &WriteConcern::majority(),
        pipeline: None,
        id_gen: None,
    })
    .expect("commit");
    let carriers = crate::index::membership::LabelCarriers::stored_only(label);
    let hnsw = registry.get("Doc", "embedding").expect("hnsw");
    let health = registry.health_handle("Doc", "embedding").expect("health");
    crate::index::VectorBuild {
        engine: &engine,
        token: &registry.new_build_token(),
        shard_id: 1,
        targets: &[crate::index::BuildTarget {
            hnsw: hnsw.as_ref(),
            health: health.as_ref(),
            label: "Doc",
            carriers: Some(&carriers),
            field_id: field,
            tier: None,
        }],
    }
    .run()
    .expect("build");
    registry.record_built("Doc", "embedding", Some(carriers));

    // Beside every stored node one as near, of the next id, and more past
    // them; the nearest stored one moves behind all.
    let moved = 2;
    let mut ranked: Vec<(u64, u64)> = (0..STORED).map(|step| (step, 2 * step + 2)).collect();
    ranked[0].0 = WRITTEN;
    ranked.extend((0..WRITTEN).map(|step| (step, 2 * step + 3)));
    ranked.sort_unstable();
    let mut interner = FieldInterner::new();
    interner.intern("embedding");
    let allocator = NodeIdAllocator::new(0);
    let mut ctx = make_ctx(&engine, &mut interner, &allocator);
    ctx.vector_indexes = Some(vector_indexes(
        &engine,
        &registry,
        std::time::Duration::from_secs(5),
    ));
    ctx.txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
    put(&mut ctx.txn, moved, &at_step(WRITTEN));
    for step in 0..WRITTEN {
        put(&mut ctx.txn, 2 * step + 3, &at_step(step));
    }

    let query = nx(Expr::Literal(Literal::Vector(vec![1.0, 0.0, 0.0])));
    let mut read = |k: usize, limit: u64| {
        ctx.budget = Arc::new(QueryBudget::new(limit));
        let rows = execute_hnsw_scan(
            "Doc",
            "embedding",
            "n",
            &query,
            k,
            "vector_similarity",
            None,
            "emb",
            true,
            &mut ctx,
        );
        let ids = rows.map(|rows| {
            let rows = rows.expect("answered through the index");
            let ids = rows.iter().map(|row| match row.get("n") {
                Some(Value::Int(id)) => *id as u64,
                other => unreachable!("not a node: {other:?}"),
            });
            ids.collect::<Vec<_>>()
        });
        (ids, ctx.budget.memory_peak())
    };
    for k in [ranked.len(), ranked.len() / 2, 1] {
        let expected: Vec<u64> = ranked[..k].iter().map(|(_, id)| *id).collect();
        assert_eq!(read(k, u64::MAX).0.expect("ranked"), expected, "k = {k}");
        let from_index = take_index_answer().expect("the index answered");
        assert!(!from_index.is_empty(), "k = {k}");
        assert!(!from_index.contains(&NodeId::from_raw(moved)), "k = {k}");
    }

    // For the one nearest every written node is held beside the keys they are
    // ordered by, twice while they are.
    let held = at_step(0).held_bytes() + core::mem::size_of::<u64>() as u64;
    let keys = 2 * core::mem::size_of::<(f64, u64, usize)>() as u64;
    let least = (WRITTEN + 1) * (held + keys);
    let (_, peak) = read(1, u64::MAX);
    assert!(peak >= least, "{peak} paid for {least} held");
    let (refused, _) = read(1, least - 1);
    assert!(
        matches!(
            refused,
            Err(ExecutionError::Budget(
                coordinode_core::budget::BudgetStop::Memory { .. }
            ))
        ),
        "{refused:?}"
    );
}

/// A blocked reader sleeps until something it waits for happens, and each of
/// them ends its wait: the build turning ready or failing, the index prepared
/// for the reader's facts, the index dropped, another generation in its place
/// once that one is ready, and the statement's cancellation. Bug prevented:
/// the wait looked again every 25 ms, and answered from the signal of an index
/// no longer there.
#[test]
fn a_blocked_reader_is_woken_by_events_alone() {
    use crate::index::vector_registry::Reader;
    use coordinode_core::budget::{BudgetStop, CancelFlag};
    use std::time::{Duration, Instant};
    const LONG: Duration = Duration::from_secs(30);
    let index = ("Doc", "embedding");
    let await_waiting = |registry: &crate::index::VectorIndexRegistry| {
        let deadline = Instant::now() + LONG;
        while registry.held_changes().waiting() == 0 {
            assert!(Instant::now() < deadline, "the reader never waited");
            std::thread::yield_now();
        }
    };
    // What the reader is told (whether the index it is to search is ready,
    // if there is one), and how often it parked for it.
    let blocked = |registry: &crate::index::VectorIndexRegistry,
                   reader: Reader<'_>,
                   event: &dyn Fn(&CancelFlag)| {
        let (_dir, _oracle, engine, _) = building_vector_index();
        let flag = CancelFlag::new();
        let budget = QueryBudget::new(u64::MAX).with_cancel(flag.clone());
        std::thread::scope(|scope| {
            let read = scope.spawn(|| {
                let told = judge_index(
                    vector_indexes(&engine, registry, LONG),
                    index,
                    reader,
                    "vector_similarity",
                    &budget,
                    &mut IndexReadWait::new(LONG),
                );
                let told = told.map(|judged| {
                    let index = judged.expect("ranks by the read's function");
                    index.health().map(|state| state.is_ready())
                });
                (told, coordinode_core::wait::parks())
            });
            await_waiting(registry);
            std::thread::sleep(Duration::from_millis(300));
            let happened = Instant::now();
            event(&flag);
            let (told, parks) = read.join().expect("the reader");
            assert!(happened.elapsed() < LONG / 2, "not woken by the event");
            (told, parks)
        })
    };

    let (_dir, _oracle, _engine, registry) = building_vector_index();
    let health = registry.health_handle("Doc", "embedding").expect("health");
    let (told, parks) = blocked(&registry, Reader::Any, &|flag| {
        // Progress is no reason to wake.
        health.report_rebuild_progress(0.5, 1);
        health.advance_indexed_hlc(9);
        flag.cancel();
    });
    assert!(
        matches!(told, Err(ExecutionError::Budget(BudgetStop::Cancelled))),
        "{told:?}"
    );
    assert!(parks <= 2, "parked {parks} times until cancelled");

    let (told, parks) = blocked(&registry, Reader::Any, &|_| health.mark_offline("disk_io"));
    let told = told.expect_err("the build failed").to_string();
    assert!(told.contains("failed to build"), "{told}");
    assert!(parks <= 2, "parked {parks} times until it failed");

    health.report_rebuild_progress(0.0, 0);
    let (told, parks) = blocked(&registry, Reader::Any, &|_| {
        health.hand_over();
        assert!(health.mark_ready_after_handover());
    });
    assert_eq!(told.expect("served once ready"), Some(true));
    assert!(parks <= 2, "parked {parks} times until ready");

    // Still prepared for the facts the reader reads under.
    let id = |raw| coordinode_core::schema::label_id::LabelId::new(raw).expect("label id");
    let base = Some(crate::index::membership::LabelCarriers::stored_only(id(1)));
    let candidate = Some(crate::index::membership::LabelCarriers {
        label: id(1),
        implying: vec![id(2)],
    });
    registry.record_built("Doc", "embedding", base.clone());
    let (_, revision) = registry.held_at("Doc", "embedding").expect("recorded");
    let revision = registry
        .begin_change(index, revision, (base, candidate.clone()), None)
        .expect("begun");
    let (told, parks) = blocked(&registry, Reader::Of(candidate.as_ref()), &|_| {
        assert!(registry.finish_change(index, revision, None));
    });
    assert_eq!(told.expect("served once prepared"), Some(true));
    assert!(parks <= 2, "parked {parks} times until prepared");

    // A newer generation in its place: its own build is what counts now.
    health.report_rebuild_progress(0.0, 0);
    let mut def = registry
        .get_definition("Doc", "embedding")
        .expect("definition");
    def.generation = crate::index::GenerationId::from_raw(2);
    let (told, parks) = blocked(&registry, Reader::Any, &|_| {
        let claim = registry.register_for_build(def.clone(), None);
        assert!(claim.is_some(), "another generation");
        health.mark_ready();
        std::thread::sleep(Duration::from_millis(50));
        await_waiting(&registry);
        let newer = registry.health_handle("Doc", "embedding").expect("health");
        assert!(!newer.snapshot().is_ready());
        newer.mark_ready();
    });
    assert_eq!(told.expect("served by the newer generation"), Some(true));
    assert!(parks <= 4, "parked {parks} times for two generations");

    let newer = registry.health_handle("Doc", "embedding").expect("health");
    newer.report_rebuild_progress(0.0, 0);
    let (told, parks) = blocked(&registry, Reader::Any, &|_| {
        registry.unregister("Doc", "embedding");
    });
    assert_eq!(told.expect("nothing left to wait for"), None);
    assert!(parks <= 2, "parked {parks} times until dropped");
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
        let budget = QueryBudget::new(u64::MAX);
        let mut residual = Vec::new();
        let paying = (&budget, &mut budget.empty_charge());
        scan_rows_reach(&input, &Default::default(), &mut residual, paying)?;
        Some(
            residual
                .into_iter()
                .map(Cow::into_owned)
                .collect::<Vec<_>>(),
        )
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
