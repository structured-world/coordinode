//! Shared test fixtures for integration tests.
//!
//! Reduces ExecutionContext boilerplate from ~20 lines to 1 function call.
//! Three variants: legacy (no MVCC), MVCC (oracle + snapshot), MVCC + pipeline.

#![allow(dead_code)]

use std::collections::HashMap;

use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::NodeIdAllocator;
use coordinode_core::graph::types::VectorConsistencyMode;
use coordinode_core::txn::proposal::{ProposalIdGenerator, ProposalPipeline};
use coordinode_core::txn::read_concern::ReadConcernLevel;
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_query::executor::runner::{AdaptiveConfig, ExecutionContext, WriteStats};
use coordinode_storage::engine::StorageSnapshot;
use coordinode_storage::engine::core::StorageEngine;

// Parents check the child's signal on Unix only.
#[cfg(unix)]
pub use coordinode_test_fixtures::CHILD_KILL_SIGNAL;
pub use coordinode_test_fixtures::die_killed;

/// A store that syncs its journal for no age: the journal flusher stays
/// asleep, and no memtable is flushed for how long it has held data. A
/// volatile write stays unsynced until a statement or background work syncs
/// the journal; [`settle`] ends the background work the setup started.
#[allow(clippy::unwrap_used)]
pub fn open_flusher_held(dir: &std::path::Path) -> coordinode_embed::Database {
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.join("data"),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.volatile_flush_interval_ms = 600_000;
    config.max_memtable_age_secs = 0;
    coordinode_embed::Database::open_with_config(config).unwrap()
}

/// Let the background work the setup started finish and make it durable, so
/// that every sync afterwards is one a statement asked for: the label
/// lookup's build, and the spare NodeId lease the first CREATE asks for (a
/// durable grant, whose sync covers every entry journaled before it) would
/// otherwise add one when the machine is slow. Call after the first CREATE.
#[allow(clippy::expect_used)]
pub fn settle(db: &coordinode_embed::Database) {
    // The first CREATE takes the lease (0, 10000] and asks for the spare
    // (10000, 20000] in the background.
    const SPARE_LEASE_CEILING: u64 = 20_000;
    use coordinode_modality::{IndexStore as _, LocalIndexStore};
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let lookup = LocalIndexStore::new(db.engine())
            .label_lookup()
            .expect("read")
            .expect("every store has its label lookup");
        let spare = coordinode_storage::engine::metadata::node_lease_ceiling(db.engine())
            .expect("read the lease records");
        if lookup.state == coordinode_modality::IndexState::Ready && spare >= SPARE_LEASE_CEILING {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the setup's background work never finished: label lookup {:?}, lease ceiling {spare}",
            lookup.state
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    db.engine().sync_applied().expect("sync");
}

/// The catalog identity of `label`, bound on first use as a write binds it.
#[allow(clippy::expect_used)]
pub fn bind_label(
    engine: &StorageEngine,
    label: &str,
) -> coordinode_core::schema::label_id::LabelId {
    coordinode_modality::LocalSchemaStore::new(engine)
        .bind_label(label)
        .expect("bind label")
}

/// The catalog identity `label` holds now, `None` when it was never bound.
#[allow(clippy::expect_used)]
pub fn label_id(
    engine: &StorageEngine,
    label: &str,
) -> Option<coordinode_core::schema::label_id::LabelId> {
    use coordinode_modality::SchemaStore as _;
    coordinode_modality::LocalSchemaStore::new(engine)
        .label_id(label)
        .expect("read label binding")
}

/// Every stored version of every temporal node labelled `label`, in key order
/// (by node, then by `valid_from`): the history a bare MATCH, which projects
/// each node's state valid now, does not show. Each row holds `id`,
/// `valid_from` and the version's properties by name, `valid_to` and
/// `__deleted__` included when the version carries them.
#[allow(clippy::expect_used)]
pub fn temporal_versions(
    db: &coordinode_embed::Database,
    label: &str,
) -> Vec<std::collections::BTreeMap<String, coordinode_core::graph::types::Value>> {
    use coordinode_core::graph::node::{NodeRecord, decode_temporal_node_key};
    use coordinode_core::graph::types::Value;
    use coordinode_modality::{LocalNodeStore, NodeStore as _};

    // The shard an embedded database keeps its nodes in.
    const SHARD: u16 = 1;
    let interner = db.interner().expect("interner");
    let txn = coordinode_storage::engine::transaction::Transaction::new(
        db.engine(),
        None,
        Timestamp::ZERO,
        None,
    );
    let mut scanned = Vec::new();
    LocalNodeStore::prefix_for_each_record(
        &txn,
        &LocalNodeStore.shard_scan_prefix(SHARD),
        |_| Ok(()),
        |key, value, ()| {
            scanned.push((key.to_vec(), value.to_vec()));
            Ok::<(), coordinode_storage::error::StorageError>(())
        },
    )
    .expect("scan nodes");
    let mut out = Vec::new();
    let Some(label) = label_id(db.engine(), label) else {
        return out;
    };
    for (key, bytes) in scanned {
        let Some((_, id, valid_from)) = decode_temporal_node_key(&key) else {
            continue;
        };
        let record = NodeRecord::from_msgpack(&bytes).expect("decode version");
        if !record.stores_label(label) {
            continue;
        }
        let mut row = std::collections::BTreeMap::new();
        for (field, value) in &record.props {
            let name = interner.resolve(*field).expect("registered field");
            row.insert(name.to_string(), value.clone());
        }
        for (name, value) in record.extra.iter().flatten() {
            row.insert(name.clone(), value.clone());
        }
        row.insert("id".to_string(), Value::Int(id.as_raw() as i64));
        row.insert("valid_from".to_string(), Value::Int(valid_from));
        out.push(row);
    }
    out
}

/// The stored definition of the index named `name`, resolved through the
/// catalog's name binding, or `None` when no index holds the name.
#[allow(clippy::expect_used)]
pub fn index_named(
    engine: &StorageEngine,
    name: &str,
) -> Option<coordinode_modality::IndexDefinition> {
    use coordinode_modality::{IndexStore as _, LocalIndexStore};
    let store = LocalIndexStore::new(engine);
    let id = store.resolve_name(name).expect("resolve name")?;
    store.load_definition(id).expect("load definition")
}

/// Publish `descriptor` through the catalog of `engine` in a direct-mode
/// transaction, as a database opened over it afterwards will find it.
#[allow(clippy::expect_used)]
pub fn publish_index(
    engine: &StorageEngine,
    descriptor: coordinode_modality::IndexDescriptor,
) -> coordinode_modality::IndexDefinition {
    use coordinode_modality::{IndexStore as _, LocalIndexStore};
    LocalIndexStore::new(engine)
        .publish_definition_txn(
            &mut coordinode_storage::engine::transaction::Transaction::new(
                engine,
                None,
                Timestamp::ZERO,
                None,
            ),
            descriptor,
        )
        .expect("publish index")
}

/// Publish `descriptor` as building with its build admitted, as a CREATE
/// whose statement never returned leaves it: the next open of a database
/// over `engine` takes the build up.
#[allow(clippy::expect_used)]
pub fn admit_index(
    engine: &StorageEngine,
    mut descriptor: coordinode_modality::IndexDescriptor,
) -> coordinode_modality::IndexDefinition {
    use coordinode_modality::{
        BuildFailure, IndexBuildRecord, IndexState, IndexStore as _, LocalIndexStore,
    };
    descriptor.state = IndexState::Building {
        written: 0,
        estimated_total: 0,
    };
    let store = LocalIndexStore::new(engine);
    let mut txn = coordinode_storage::engine::transaction::Transaction::new(
        engine,
        None,
        Timestamp::ZERO,
        None,
    );
    let def = store
        .publish_definition_txn(&mut txn, descriptor)
        .expect("publish index");
    store
        .put_build_txn(
            &mut txn,
            &IndexBuildRecord::accepted(def.id, def.generation, BuildFailure::Withdraw),
            None,
        )
        .expect("admit build");
    def
}

/// Have the next vector build to reach `step` stop there: the receiver is
/// told once it has, and the build goes on when the sender goes, or when it
/// is cancelled. It holds no lock of the index, so statements go on running
/// beside it.
pub fn hold_at(
    step: &parking_lot::Mutex<Option<coordinode_query::index::vector_build::BeforeTakeHook>>,
) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>) {
    let (reached, reaches) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    *step.lock() = Some(Box::new(move |token| {
        reached.send(()).unwrap_or_default();
        while !token.is_cancelled()
            && matches!(
                released.recv_timeout(std::time::Duration::from_millis(10)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            )
        {}
    }));
    (reaches, release)
}

/// The budget a hand-built test context runs under: the default memory
/// limit, no deadline.
fn test_budget() -> std::sync::Arc<coordinode_core::budget::QueryBudget> {
    std::sync::Arc::new(coordinode_core::budget::QueryBudget::new(
        coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT,
    ))
}

/// Build an ExecutionContext in legacy mode (no MVCC, no oracle).
///
/// Used by tests that write directly to engine without MVCC versioning.
pub fn make_ctx_legacy<'a>(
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
        valid_now: coordinode_query::executor::runner::wall_clock_us(),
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
        mvcc_read_ts: Timestamp::ZERO,
        txn: coordinode_storage::engine::transaction::Transaction::new(
            engine,
            None,
            Timestamp::ZERO,
            None,
        ),
        procedures: None,
        advisor: None,
        budget: test_budget(),
        unaccounted_operator: None,
        step: coordinode_query::executor::runner::StatementStep::Whole,
        vector_consistency: VectorConsistencyMode::default(),
        vector_overfetch_factor: 1.2,
        vector_mvcc_stats: None,
        vector_index_health: None,
        proposal_pipeline: None,
        actor: None,
        proposal_id_gen: None,
        read_concern: ReadConcernLevel::Local,
        write_concern: WriteConcern::majority(),
        mvcc_snapshot: None,
        text_searches: Default::default(),
        asked_revisions: None,
        cascade_depth: 0,
        cascade_depth_limit: 10,
        cascade_fire_counts: std::collections::HashMap::new(),
        cascade_fanout_limit: 100,
        cascade_chain: Vec::new(),
        after_commit_generation: 0,
        correlated_row: None,
        foreach_scope: None,
        feedback_cache: None,
        schema_label_cache: HashMap::new(),
        label_schema_cache: Default::default(),
        member_cache: Default::default(),
        final_projection: 0,
        index_scopes: Default::default(),
        labels: Default::default(),
        index_deferred: Default::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        read_timeout: std::time::Duration::from_millis(2000),
        params: HashMap::new(),
        node_columns: None,
    }
}

/// Build an ExecutionContext with MVCC enabled (oracle + read_ts).
///
/// `snapshot` is optional — if None, `execute()` will create one lazily.
pub fn make_ctx_mvcc<'a>(
    engine: &'a StorageEngine,
    oracle: &'a TimestampOracle,
    read_ts: Timestamp,
    snapshot: Option<StorageSnapshot>,
    interner: &'a mut FieldInterner,
    allocator: &'a NodeIdAllocator,
) -> ExecutionContext<'a> {
    ExecutionContext {
        engine,
        interner,
        field_registrar: None,
        name_registrar: None,
        id_allocator: allocator,
        shard_id: 0,
        scan_paging: None,
        scan_row_cap: None,
        bound_scans: Vec::new(),
        operations: None,
        transactions: None,
        adaptive: AdaptiveConfig::default(),
        dedup_varlen_targets: None,
        snapshot_ts: None,
        valid_now: coordinode_query::executor::runner::wall_clock_us(),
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
        mvcc_oracle: Some(oracle),
        mvcc_read_ts: read_ts,
        txn: coordinode_storage::engine::transaction::Transaction::new(
            engine,
            None,
            Timestamp::ZERO,
            None,
        ),
        procedures: None,
        advisor: None,
        budget: test_budget(),
        unaccounted_operator: None,
        step: coordinode_query::executor::runner::StatementStep::Whole,
        vector_consistency: VectorConsistencyMode::default(),
        vector_overfetch_factor: 1.2,
        vector_mvcc_stats: None,
        vector_index_health: None,
        proposal_pipeline: None,
        actor: None,
        proposal_id_gen: None,
        read_concern: ReadConcernLevel::Local,
        write_concern: WriteConcern::majority(),
        mvcc_snapshot: snapshot,
        text_searches: Default::default(),
        asked_revisions: None,
        cascade_depth: 0,
        cascade_depth_limit: 10,
        cascade_fire_counts: std::collections::HashMap::new(),
        cascade_fanout_limit: 100,
        cascade_chain: Vec::new(),
        after_commit_generation: 0,
        correlated_row: None,
        foreach_scope: None,
        feedback_cache: None,
        schema_label_cache: HashMap::new(),
        label_schema_cache: Default::default(),
        member_cache: Default::default(),
        final_projection: 0,
        index_scopes: Default::default(),
        labels: Default::default(),
        index_deferred: Default::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        read_timeout: std::time::Duration::from_millis(2000),
        params: HashMap::new(),
        node_columns: None,
    }
}

/// Build an ExecutionContext with MVCC + proposal pipeline.
#[allow(clippy::too_many_arguments)]
pub fn make_ctx_with_pipeline<'a>(
    engine: &'a StorageEngine,
    oracle: &'a TimestampOracle,
    read_ts: Timestamp,
    snapshot: Option<StorageSnapshot>,
    pipeline: &'a dyn ProposalPipeline,
    id_gen: &'a ProposalIdGenerator,
    interner: &'a mut FieldInterner,
    allocator: &'a NodeIdAllocator,
) -> ExecutionContext<'a> {
    ExecutionContext {
        engine,
        interner,
        field_registrar: None,
        name_registrar: None,
        id_allocator: allocator,
        shard_id: 0,
        scan_paging: None,
        scan_row_cap: None,
        bound_scans: Vec::new(),
        operations: None,
        transactions: None,
        adaptive: AdaptiveConfig::default(),
        dedup_varlen_targets: None,
        snapshot_ts: None,
        valid_now: coordinode_query::executor::runner::wall_clock_us(),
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
        mvcc_oracle: Some(oracle),
        mvcc_read_ts: read_ts,
        txn: coordinode_storage::engine::transaction::Transaction::new(
            engine,
            None,
            Timestamp::ZERO,
            None,
        ),
        procedures: None,
        advisor: None,
        budget: test_budget(),
        unaccounted_operator: None,
        step: coordinode_query::executor::runner::StatementStep::Whole,
        vector_consistency: VectorConsistencyMode::default(),
        vector_overfetch_factor: 1.2,
        vector_mvcc_stats: None,
        vector_index_health: None,
        proposal_pipeline: Some(pipeline),
        actor: None,
        proposal_id_gen: Some(id_gen),
        text_searches: Default::default(),
        asked_revisions: None,
        read_concern: ReadConcernLevel::Local,
        write_concern: WriteConcern::majority(),
        mvcc_snapshot: snapshot,
        cascade_depth: 0,
        cascade_depth_limit: 10,
        cascade_fire_counts: std::collections::HashMap::new(),
        cascade_fanout_limit: 100,
        cascade_chain: Vec::new(),
        after_commit_generation: 0,
        correlated_row: None,
        foreach_scope: None,
        feedback_cache: None,
        schema_label_cache: HashMap::new(),
        label_schema_cache: Default::default(),
        member_cache: Default::default(),
        final_projection: 0,
        index_scopes: Default::default(),
        labels: Default::default(),
        index_deferred: Default::default(),
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        read_timeout: std::time::Duration::from_millis(2000),
        params: HashMap::new(),
        node_columns: None,
    }
}
