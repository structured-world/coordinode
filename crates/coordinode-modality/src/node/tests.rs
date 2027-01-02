use super::*;
use std::sync::Arc;

use coordinode_core::graph::node::{AssertionId, decode_node_history_key};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::CommitContext;

/// MVCC test database: writes buffer on the transaction and apply at
/// [`commit`]; reads open a fresh transaction at the latest snapshot.
/// A standalone oracle over the shared logic engine is sufficient —
/// reads pin `engine.snapshot()` (latest committed), not `read_ts`.
struct TestDb {
    /// The fixture owning the store, or none for a store in a directory the
    /// test owns.
    _fx: Option<coordinode_test_fixtures::EngineFixture>,
    engine: Arc<StorageEngine>,
    oracle: Arc<TimestampOracle>,
}

fn open() -> TestDb {
    let fx = coordinode_test_fixtures::engine_for_logic();
    let engine = Arc::clone(&fx.engine);
    let db = TestDb {
        _fx: Some(fx),
        engine,
        oracle: Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(1))),
    };
    // A fresh store's copies are counted at once: fills keep copies from
    // the first read on.
    wait_counted(&db);
    db
}

/// A durable store in `dir`, opened again by every call: what survives a
/// reopen. Its clock resumes far past anything an earlier open committed.
fn open_at(dir: &std::path::Path) -> TestDb {
    open_limited(dir, 0)
}

/// [`open_at`] with its endpoint held to `hard_limit` bytes (0: none).
fn open_limited(dir: &std::path::Path, hard_limit: u64) -> TestDb {
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    let mut endpoint =
        EndpointConfig::new("default", dir, Media::Hdd, Durability::Durable, Tier::Warm);
    // A reserve is a part of a hard limit: set only with one, and none then,
    // so the whole limit is what the test holds the store to.
    if hard_limit > 0 {
        endpoint = endpoint
            .with_hard_limit_bytes(hard_limit)
            .with_recovery_reserve_bytes(0);
    }
    let config = StorageConfig::with_endpoints(vec![endpoint]);
    let engine = Arc::new(StorageEngine::open(&config).expect("open the store"));
    // The clock goes on from what the store already committed: a commit
    // after a reopen is never ordered before one made before it.
    let committed = engine.coordinator().current_seqno();
    TestDb {
        _fx: None,
        engine,
        oracle: Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(
            committed.max(1 << 40),
        ))),
    }
}

/// A durable store over three real endpoints, hot, warm and cold (`dirs` in
/// that order), whose bottom levels live on the cold one; opened again by
/// every call, its clock going on from what the store committed.
fn open_tiered(dirs: [&std::path::Path; 3]) -> TestDb {
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };
    let [hot, warm, cold] = dirs;
    let config = StorageConfig::with_endpoints(vec![
        EndpointConfig::new("ep-hot", hot, Media::Nvme, Durability::Durable, Tier::Hot),
        EndpointConfig::new("ep-warm", warm, Media::Ssd, Durability::Durable, Tier::Warm),
        EndpointConfig::new("ep-cold", cold, Media::Hdd, Durability::Durable, Tier::Cold),
    ]);
    let engine = Arc::new(StorageEngine::open(&config).expect("open the store"));
    let committed = engine.coordinator().current_seqno();
    TestDb {
        _fx: None,
        engine,
        oracle: Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(
            committed.max(1 << 40),
        ))),
    }
}

fn mvcc_txn<'a>(engine: &'a StorageEngine, oracle: &'a TimestampOracle) -> Transaction<'a> {
    Transaction::begin(engine, Some(oracle), oracle.next())
}

fn commit(t: &mut Transaction) {
    let wc = WriteConcern::majority();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    t.commit(&ctx).expect("commit");
}

impl TestDb {
    fn write(&self, f: impl FnOnce(&LocalNodeStore, &mut Transaction)) {
        let mut t = mvcc_txn(&self.engine, &self.oracle);
        let store = LocalNodeStore;
        f(&store, &mut t);
        commit(&mut t);
    }

    fn read(&self) -> Transaction<'_> {
        mvcc_txn(&self.engine, &self.oracle)
    }
}

/// A row is told to come from a commit in flight below the view by its own
/// key: a node's current row and one version of a temporal node, and neither
/// another node, another version, nor the current row beside a version.
#[test]
fn a_row_of_a_commit_in_flight_is_told_by_node_and_version() {
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    use coordinode_core::txn::write_concern::Journal;
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };

    let dir = tempfile::tempdir().expect("dir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    // With a journal, as a commit is applied only once it is logged.
    let engine = StorageEngine::open_embedded(&config, Arc::clone(&oracle)).expect("open");
    let (node, versioned) = (NodeId::from_raw(1), NodeId::from_raw(2));

    let (stamped, held) = engine
        .pending_commits()
        .admit_direct(|| oracle.next().as_raw());
    let view = oracle.next();
    let txn = Transaction::new(&engine, Some(oracle.as_ref()), view, Some(view.as_raw()));
    let in_flight = |id: NodeId, version: Option<i64>| {
        LocalNodeStore
            .written_in_flight(&txn, 0, id, version)
            .expect("read")
    };
    assert!(!in_flight(node, None), "it has not landed");
    assert!(!in_flight(versioned, Some(100)), "it has not landed");

    let value = rec("V").to_msgpack().expect("encode");
    let unit = coordinode_storage::engine::scope::store_unit(vec![
        Mutation::Put {
            partition: PartitionId::Node,
            key: encode_node_key(0, node),
            value: value.clone(),
        },
        Mutation::Put {
            partition: PartitionId::NodeHistory,
            key: encode_temporal_node_key(0, versioned, 100),
            value,
        },
    ]);
    engine
        .commit_logged(&unit, stamped, Journal::Cache)
        .expect("land");
    drop(held);
    assert!(in_flight(node, None));
    assert!(in_flight(versioned, Some(100)));
    assert!(!in_flight(versioned, Some(200)), "another version");
    assert!(!in_flight(versioned, None), "no current row of it");
    assert!(!in_flight(node, Some(100)), "no version of it");
}

/// A record whose type label marks it with `marker`, so a test can tell
/// which write it reads back.
fn rec(marker: &str) -> NodeRecord {
    NodeRecord::new(mark(marker))
}

/// The label id a marker is stored as: distinct for the markers the tests
/// name (FNV-1a of the name, never 0).
fn mark(marker: &str) -> coordinode_core::schema::label_id::LabelId {
    let hash = marker.bytes().fold(0x811c_9dc5_u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    });
    coordinode_core::schema::label_id::LabelId::new(hash.max(1)).expect("nonzero")
}

/// Typed stateless reads preserve snapshot selection, absence and decode
/// failure while avoiding an intermediate serialized payload buffer.
#[test]
fn read_record_at_snapshot_keeps_visibility_and_decode_errors() {
    let db = open();
    let id = NodeId::from_raw(53);
    db.write(|store, txn| store.put(txn, 0, id, &rec("Before")).expect("put"));
    let (snapshot, _pin) = db.engine.pin_snapshot();
    db.write(|store, txn| store.put(txn, 0, id, &rec("After")).expect("put"));
    let store = LocalNodeStore;
    let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
    let mut paid = budget.empty_charge();
    let mut key = crate::NodeRecordKey::paid_by(&mut paid).expect("room for a key");
    key.set(0, id);
    let old = store
        .read_record_at_snapshot(&db.engine, Some(snapshot), &key, &mut paid)
        .expect("old");
    assert_eq!(old.expect("record").primary_label(), Some(mark("Before")));
    let current = store
        .read_record_at_snapshot(&db.engine, None, &key, &mut paid)
        .expect("latest");
    assert_eq!(
        current.expect("record").primary_label(),
        Some(mark("After"))
    );
    key.set(0, NodeId::from_raw(54));
    assert!(
        store
            .read_record_at_snapshot(&db.engine, Some(snapshot), &key, &mut paid)
            .expect("absence")
            .is_none()
    );
    // A one-element MessagePack array cut short: no record decodes from it.
    db.engine
        .put(Partition::Node, &encode_node_key(0, id), &[0x91])
        .expect("corrupt fixture");
    key.set(0, id);
    assert!(
        store
            .read_record_at_snapshot(&db.engine, None, &key, &mut paid)
            .is_err()
    );
}

/// The post-state of a node is its stored record with the transaction's
/// pending deltas applied: a nested set makes a document where none stood, a
/// property removal removes it, an overflow-targeted delta reaches the
/// overflow map. Asking stages nothing.
#[test]
fn post_state_applies_pending_deltas_without_staging() {
    use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
    use coordinode_core::graph::types::Value;
    let db = open();
    let id = NodeId::from_raw(9);
    let mut record = rec("Item");
    record.set(2, Value::String("drop me".into()));
    db.write(|s, t| s.put(t, 0, id, &record).expect("put"));

    let mut t = db.read();
    let delta = |d: DocDelta| d.encode().expect("encode");
    LocalNodeStore
        .buffer_node_delta(
            &mut t,
            0,
            id,
            delta(DocDelta::SetPath {
                target: PathTarget::PropField(1),
                path: vec!["unit".into()],
                value: rmpv::Value::from("kg"),
            }),
            None,
        )
        .expect("stage");
    LocalNodeStore
        .buffer_node_delta(
            &mut t,
            0,
            id,
            delta(DocDelta::RemoveProperty {
                target: PathTarget::PropField(2),
                key: None,
            }),
            None,
        )
        .expect("stage");
    LocalNodeStore
        .buffer_node_delta(
            &mut t,
            0,
            id,
            delta(DocDelta::SetPath {
                target: PathTarget::Extra,
                path: vec!["note".into()],
                value: rmpv::Value::from("x"),
            }),
            None,
        )
        .expect("stage");

    let key = encode_node_key(0, id);
    let (state, stored) = LocalNodeStore::post_state(&t, &key, None)
        .expect("post state")
        .expect("the node exists");
    assert_eq!(stored, record.to_msgpack().expect("encode").len());
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let budget = QueryBudget::new(1 << 20);
    let mut paid = budget.empty_charge();
    let (charged, _) = LocalNodeStore::post_state(&t, &key, Some(&mut paid))
        .expect("post state")
        .expect("the node exists");
    assert_eq!(charged, state);
    assert_eq!(
        paid.bytes(),
        charged.held_bytes() - core::mem::size_of::<NodeRecord>() as u64
    );
    drop(paid);
    assert_eq!(budget.memory_used(), 0);
    let narrow = QueryBudget::new(8);
    let mut paid = narrow.empty_charge();
    assert!(matches!(
        LocalNodeStore::post_state(&t, &key, Some(&mut paid)),
        Err(StoreError::Budget(BudgetStop::Memory { .. }))
    ));
    assert_eq!(paid.bytes(), 0, "nothing is held of a refused read");
    let mut paid = budget.empty_charge();
    assert_eq!(
        LocalNodeStore::labels_at(&t, &key, &mut paid).expect("labels"),
        Some(record.labels.clone())
    );
    let listed = core::mem::size_of_val(record.labels.as_slice()) as u64;
    assert!(listed > 0);
    assert_eq!(paid.bytes(), listed, "the list alone is paid for");
    drop(paid);
    // One byte short, the list is refused before it is made.
    let short = QueryBudget::new(listed - 1);
    let mut paid = short.empty_charge();
    assert!(matches!(
        LocalNodeStore::labels_at(&t, &key, &mut paid),
        Err(StoreError::Budget(BudgetStop::Memory { requested, .. })) if requested == listed
    ));
    assert_eq!(paid.bytes(), 0, "nothing is held of a refused list");
    assert!(
        matches!(state.get(1), Some(Value::Document(_))),
        "{state:?}"
    );
    assert!(state.get(2).is_none(), "the removed property is gone");
    assert_eq!(state.get_extra("note"), Some(&Value::String("x".into())));
    assert!(
        t.buffered(Partition::Node, &key).is_none(),
        "asking for the post-state stages nothing"
    );
    assert_eq!(t.node_deltas().len(), 3, "the deltas stay pending");

    let missing = encode_node_key(0, NodeId::from_raw(10));
    assert!(
        LocalNodeStore::post_state(&t, &missing, None)
            .expect("read")
            .is_none()
    );
    let mut paid = budget.empty_charge();
    assert_eq!(
        LocalNodeStore::labels_at(&t, &missing, &mut paid).expect("read"),
        None
    );
    assert_eq!(paid.bytes(), 0);
    assert!(!LocalNodeStore::is_deleted_by(&t, &key));
    assert!(
        !LocalNodeStore::is_deleted_by(&t, &missing),
        "a node that never was is not one deleted here"
    );
    LocalNodeStore.delete(&mut t, 0, id).expect("delete");
    assert!(LocalNodeStore::is_deleted_by(&t, &key));
}

/// Reading a node back inside the transaction that buffered deltas on it
/// sees what the commit will store: a removed property is gone, and an
/// overflow-targeted delta reaches the overflow map.
#[test]
fn materialized_deltas_match_what_the_commit_stores() {
    use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
    use coordinode_core::graph::types::Value;
    let db = open();
    let id = NodeId::from_raw(11);
    let mut record = rec("Item");
    record.set(2, Value::String("drop me".into()));
    db.write(|s, t| s.put(t, 0, id, &record).expect("put"));

    let mut t = db.read();
    let delta = |d: DocDelta| d.encode().expect("encode");
    LocalNodeStore
        .buffer_node_delta(
            &mut t,
            0,
            id,
            delta(DocDelta::RemoveProperty {
                target: PathTarget::PropField(2),
                key: None,
            }),
            None,
        )
        .expect("stage");
    LocalNodeStore
        .buffer_node_delta(
            &mut t,
            0,
            id,
            delta(DocDelta::SetPath {
                target: PathTarget::Extra,
                path: vec!["note".into()],
                value: rmpv::Value::from("x"),
            }),
            None,
        )
        .expect("stage");
    let key = encode_node_key(0, id);
    LocalNodeStore::materialize_pending_deltas(&mut t, &key).expect("materialize");
    let seen = LocalNodeStore.get(&t, 0, id).expect("get").expect("exists");
    assert!(
        seen.get(2).is_none(),
        "the removed property is gone: {seen:?}"
    );
    assert_eq!(seen.get_extra("note"), Some(&Value::String("x".into())));
}

#[test]
fn non_temporal_round_trip() {
    let db = open();
    let id = NodeId::from_raw(7);
    let store = LocalNodeStore;
    assert!(store.get(&db.read(), 0, id).expect("none").is_none());
    db.write(|s, t| s.put(t, 0, id, &rec("User")).expect("put"));
    let got = store.get(&db.read(), 0, id).expect("some").expect("Some");
    assert_eq!(got.primary_label(), Some(mark("User")));
}

#[test]
fn get_many_batches_and_preserves_order() {
    let db = open();
    let store = LocalNodeStore;
    let ids = [
        NodeId::from_raw(1),
        NodeId::from_raw(2),
        NodeId::from_raw(3),
    ];
    db.write(|s, t| {
        s.put(t, 0, ids[0], &rec("A")).expect("put A");
        s.put(t, 0, ids[2], &rec("C")).expect("put C");
        // ids[1] intentionally left absent
    });

    let got = store.get_many(&db.read(), 0, &ids).expect("get_many");
    assert_eq!(got.len(), 3);
    let label = |r: &Option<NodeRecord>| r.as_ref().and_then(NodeRecord::primary_label);
    assert_eq!(label(&got[0]), Some(mark("A")));
    assert!(got[1].is_none(), "absent id must be None in its slot");
    assert_eq!(label(&got[2]), Some(mark("C")));

    // Each batch slot agrees with an individual get.
    for (i, id) in ids.iter().enumerate() {
        let single = store.get(&db.read(), 0, *id).expect("get");
        assert_eq!(label(&got[i]), label(&single));
    }
}

#[test]
fn get_many_sees_read_your_own_writes() {
    let db = open();
    let store = LocalNodeStore;
    let id = NodeId::from_raw(42);
    // A write buffered in an uncommitted transaction must be visible to a
    // get_many on that same transaction (read-your-own-writes).
    let mut t = mvcc_txn(&db.engine, &db.oracle);
    store.put(&mut t, 0, id, &rec("Fresh")).expect("put");
    let got = store.get_many(&t, 0, &[id]).expect("get_many");
    assert_eq!(
        got[0].as_ref().and_then(NodeRecord::primary_label),
        Some(mark("Fresh"))
    );
}

#[test]
fn put_overwrites_existing_record() {
    let db = open();
    let id = NodeId::from_raw(1);
    db.write(|s, t| s.put(t, 0, id, &rec("A")).expect("put A"));
    db.write(|s, t| s.put(t, 0, id, &rec("B")).expect("put B"));
    let got = LocalNodeStore
        .get(&db.read(), 0, id)
        .expect("ok")
        .expect("Some");
    assert_eq!(got.primary_label(), Some(mark("B")));
}

#[test]
fn delete_tombstones_record() {
    let db = open();
    let id = NodeId::from_raw(1);
    db.write(|s, t| s.put(t, 0, id, &rec("X")).expect("put"));
    db.write(|s, t| s.delete(t, 0, id).expect("delete"));
    assert!(LocalNodeStore.get(&db.read(), 0, id).expect("ok").is_none());
}

#[test]
fn delete_missing_is_idempotent() {
    let db = open();
    db.write(|s, t| {
        s.delete(t, 0, NodeId::from_raw(999))
            .expect("delete missing")
    });
}

#[test]
fn shards_isolated_by_key_prefix() {
    // Same node_id under different shards must NOT collide.
    let db = open();
    let id = NodeId::from_raw(42);
    db.write(|s, t| {
        s.put(t, 0, id, &rec("ShardZero")).expect("put");
        s.put(t, 1, id, &rec("ShardOne")).expect("put");
    });
    let store = LocalNodeStore;
    let r = db.read();
    assert_eq!(
        store
            .get(&r, 0, id)
            .expect("ok")
            .expect("Some")
            .primary_label(),
        Some(mark("ShardZero"))
    );
    assert_eq!(
        store
            .get(&r, 1, id)
            .expect("ok")
            .expect("Some")
            .primary_label(),
        Some(mark("ShardOne"))
    );
}

#[test]
fn temporal_versions_round_trip() {
    let db = open();
    let id = NodeId::from_raw(11);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            100,
            VersionState::new(&rec("V1"), open_ended()),
            ENTITY,
        )
        .expect("put v1");
        s.put_temporal(
            t,
            0,
            id,
            200,
            VersionState::new(&rec("V2"), open_ended()),
            ENTITY,
        )
        .expect("put v2");
        s.put_temporal(
            t,
            0,
            id,
            300,
            VersionState::new(&rec("V3"), open_ended()),
            ENTITY,
        )
        .expect("put v3");
    });
    let versions = LocalNodeStore
        .scan_versions(&db.read(), 0, id)
        .expect("scan");
    let labels: Vec<_> = versions.iter().map(|(_, r)| r.primary_label()).collect();
    let times: Vec<i64> = versions.iter().map(|(t, _)| *t).collect();
    assert_eq!(times, vec![100, 200, 300]);
    assert_eq!(
        labels,
        vec![Some(mark("V1")), Some(mark("V2")), Some(mark("V3"))]
    );
}

#[test]
fn get_at_returns_largest_valid_from_le_query() {
    // Versions at t=100, 200, 300. Queries:
    // - at 99 → None (no version exists yet)
    // - at 100 → V1 (exact match)
    // - at 199 → V1 (largest <= 199)
    // - at 200 → V2 (exact match)
    // - at 1_000_000 → V3 (far future picks newest)
    let db = open();
    let id = NodeId::from_raw(11);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            100,
            VersionState::new(&rec("V1"), open_ended()),
            ENTITY,
        )
        .expect("v1");
        s.put_temporal(
            t,
            0,
            id,
            200,
            VersionState::new(&rec("V2"), open_ended()),
            ENTITY,
        )
        .expect("v2");
        s.put_temporal(
            t,
            0,
            id,
            300,
            VersionState::new(&rec("V3"), open_ended()),
            ENTITY,
        )
        .expect("v3");
    });
    let store = LocalNodeStore;
    let r = db.read();

    assert!(store.get_at(&r, 0, id, 99).expect("ok").is_none());
    assert_eq!(
        store
            .get_at(&r, 0, id, 100)
            .expect("ok")
            .expect("Some")
            .primary_label(),
        Some(mark("V1")),
    );
    assert_eq!(
        store
            .get_at(&r, 0, id, 199)
            .expect("ok")
            .expect("Some")
            .primary_label(),
        Some(mark("V1")),
    );
    assert_eq!(
        store
            .get_at(&r, 0, id, 200)
            .expect("ok")
            .expect("Some")
            .primary_label(),
        Some(mark("V2")),
    );
    assert_eq!(
        store
            .get_at(&r, 0, id, 1_000_000)
            .expect("ok")
            .expect("Some")
            .primary_label(),
        Some(mark("V3")),
    );
}

#[test]
fn get_at_isolated_per_node_id() {
    // Two distinct nodes in the same shard each have temporal
    // versions — get_at on one must not bleed into the other.
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            a,
            50,
            VersionState::new(&rec("A50"), open_ended()),
            ENTITY,
        )
        .expect("a");
        s.put_temporal(
            t,
            0,
            b,
            70,
            VersionState::new(&rec("B70"), open_ended()),
            ENTITY,
        )
        .expect("b");
    });
    let store = LocalNodeStore;
    let r = db.read();
    assert_eq!(
        store
            .get_at(&r, 0, a, 100)
            .expect("ok")
            .expect("Some")
            .primary_label(),
        Some(mark("A50")),
    );
    assert_eq!(
        store
            .get_at(&r, 0, b, 100)
            .expect("ok")
            .expect("Some")
            .primary_label(),
        Some(mark("B70")),
    );
}

#[test]
fn put_temporal_same_valid_from_overwrites_body() {
    // Two writes at the same (node_id, valid_from) land at the same
    // key — second wins, no version explosion.
    let db = open();
    let id = NodeId::from_raw(40);
    let mut rec_v1 = rec("A");
    rec_v1.set_extra("v", coordinode_core::graph::types::Value::Int(1));
    let mut rec_v2 = rec("A");
    rec_v2.set_extra("v", coordinode_core::graph::types::Value::Int(2));
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec_v1, open_ended()),
            ENTITY,
        )
        .expect("v1");
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec_v2, open_ended()),
            ENTITY,
        )
        .expect("v2");
    });
    let versions = LocalNodeStore
        .scan_versions(&db.read(), 0, id)
        .expect("scan");
    assert_eq!(versions.len(), 1, "same valid_from = one row");
    assert_eq!(versions[0].0, 1000);
    assert_eq!(
        versions[0].1.get_extra("v"),
        Some(&coordinode_core::graph::types::Value::Int(2)),
    );
}

/// The bounds of a version that holds for good.
fn open_ended() -> VersionBounds {
    VersionBounds::default()
}

/// The history layout the tests of version reads write in: they check what
/// the versions hold, which no layout changes. The layouts themselves are
/// checked by the tests that name each one.
const ENTITY: HistoryLayout = HistoryLayout::Entity;

/// Every assertion the canonical history holds of `id`, in valid start then
/// commit order: its identity and the state it states (`None`: removed).
fn assertions_of(db: &TestDb, id: NodeId) -> Vec<(AssertionId, Option<NodeRecord>)> {
    let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
    let mut blocks = super::history::BlockReader::new(&db.engine, db.engine.snapshot(), &budget);
    db.engine
        .prefix_scan(
            Partition::NodeHistory,
            &coordinode_core::graph::node::node_history_id_prefix(0, id),
        )
        .expect("scan")
        .map(|guard| {
            let (key, value) = guard.into_inner().expect("row");
            let assertion = decode_node_history_key(&key).expect("an assertion key");
            let state = match blocks
                .resolve(
                    assertion.shard_id,
                    assertion.node_id,
                    assertion.valid_from,
                    assertion.commit,
                    &value,
                    &mut budget.empty_charge(),
                )
                .expect("an assertion")
            {
                super::history::Asserted::State(_, record) => Some(record),
                super::history::Asserted::Removed => None,
            };
            (assertion, state)
        })
        .collect()
}

/// A commit writes the states it asserts of one node into blocks of its
/// own, one directory entry per version naming its entry: a node written
/// at many valid starts in one commit is spread over as many blocks as the
/// block bounds need, and every version still resolves to the state the
/// commit gave it.
#[test]
fn a_commit_writes_its_states_of_a_node_into_its_own_blocks() {
    use coordinode_core::graph::node_history::{BlockLimits, decode_block_key};
    let db = open();
    let id = NodeId::from_raw(46);
    let versions = i64::from(BlockLimits::DEFAULT.max_entries) * 2 + 3;
    db.write(|s, t| {
        for i in 0..versions {
            s.put_temporal(
                t,
                0,
                id,
                i * 10,
                VersionState::new(&rec(&format!("v{i}")), open_ended()),
                ENTITY,
            )
            .expect("put");
        }
    });
    let blocks: Vec<_> = db
        .engine
        .prefix_scan(
            Partition::NodeHistory,
            &coordinode_core::graph::node_history::block_key_prefix(0, id),
        )
        .expect("scan")
        .map(|guard| decode_block_key(&guard.into_inner().expect("row").0).expect("a block key"))
        .collect();
    assert_eq!(blocks.len(), 3, "{blocks:?}");
    let generation = blocks[0].3;
    assert!(
        blocks.iter().all(|b| b.3 == generation),
        "one generation, the commit's"
    );
    let asserted = assertions_of(&db, id);
    assert_eq!(asserted.len(), usize::try_from(versions).unwrap());
    for (i, (assertion, state)) in asserted.iter().enumerate() {
        assert_eq!(assertion.valid_from, i64::try_from(i).unwrap() * 10);
        assert_eq!(assertion.commit, generation);
        assert_eq!(
            state.as_ref().and_then(NodeRecord::primary_label),
            Some(mark(&format!("v{i}")))
        );
    }
}

/// The versions of node `id` known at `known_at`, read from its history:
/// valid start, bounds and the label marking the state.
fn known_at(
    db: &TestDb,
    id: NodeId,
    known_at: u64,
) -> Vec<(
    i64,
    VersionBounds,
    Option<coordinode_core::schema::label_id::LabelId>,
)> {
    let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
    let mut out = Vec::new();
    LocalNodeStore::versions_known_at::<StoreError>(
        &db.engine,
        0,
        id,
        Timestamp::from_raw(known_at),
        &budget,
        |valid_from, bounds, record| {
            let record = NodeRecord::from_msgpack(record).expect("a record");
            out.push((valid_from, bounds, record.primary_label()));
            Ok(())
        },
    )
    .expect("history read");
    out
}

/// The timestamp the last commit through `db` committed at: the oracle's
/// latest grant, which the commit took.
fn last_commit(db: &TestDb) -> u64 {
    db.oracle.current().as_raw()
}

/// The history answers what was known at each system time, from the
/// assertions alone: a version appears from the commit that stated it, a
/// correction with the same valid start replaces what was known only from its
/// own commit on, a removal hides the version from then on, and the bounds an
/// assertion states come back with it. Nothing at a later commit changes what
/// an earlier system time knew. The same in every history layout.
#[test]
fn versions_known_at_answer_each_system_time_in_entity_layout() {
    versions_known_at_answer_each_system_time(HistoryLayout::Entity);
}

/// [`versions_known_at_answer_each_system_time_in_entity_layout`], with
/// every assertion an independent time-ordered record.
#[test]
fn versions_known_at_answer_each_system_time_in_time_layout() {
    versions_known_at_answer_each_system_time(HistoryLayout::Time);
}

/// [`versions_known_at_answer_each_system_time_in_entity_layout`], with
/// blocks and the time-ordered index beside them.
#[test]
fn versions_known_at_answer_each_system_time_in_both_layout() {
    versions_known_at_answer_each_system_time(HistoryLayout::Both);
}

fn versions_known_at_answer_each_system_time(layout: HistoryLayout) {
    let db = open();
    let id = NodeId::from_raw(43);
    let ended = VersionBounds {
        valid_to: Some(5000),
        deleted: false,
    };
    db.write(|s, t| {
        s.put_temporal(t, 0, id, 1000, VersionState::new(&rec("a"), ended), layout)
            .expect("v1");
        s.put_temporal(
            t,
            0,
            id,
            5000,
            VersionState::new(&rec("b"), open_ended()),
            layout,
        )
        .expect("v2");
    });
    let first = last_commit(&db);
    db.write(|s, t| {
        s.put_temporal(t, 0, id, 1000, VersionState::new(&rec("a2"), ended), layout)
            .expect("correction");
    });
    let corrected = last_commit(&db);
    db.write(|s, t| s.delete_temporal(t, 0, id, 5000, layout).expect("removal"));
    let removed = last_commit(&db);
    assert!(first < corrected && corrected < removed);

    assert!(known_at(&db, id, first - 1).is_empty(), "before any commit");
    assert_eq!(
        known_at(&db, id, first),
        [
            (1000, ended, Some(mark("a"))),
            (5000, open_ended(), Some(mark("b")))
        ]
    );
    assert_eq!(
        known_at(&db, id, corrected - 1),
        known_at(&db, id, first),
        "a correction is not known before its commit"
    );
    assert_eq!(
        known_at(&db, id, corrected),
        [
            (1000, ended, Some(mark("a2"))),
            (5000, open_ended(), Some(mark("b")))
        ]
    );
    assert_eq!(
        known_at(&db, id, removed),
        [(1000, ended, Some(mark("a2")))],
        "the removal hides the version from its commit on"
    );
    assert_eq!(known_at(&db, id, u64::MAX), known_at(&db, id, removed));
}

/// The history keeps what a version stated after the current version is
/// rewritten and every older storage version is collected: a system time
/// before the rewrite still reads the state then known, in every history
/// layout.
#[test]
fn versions_known_at_survive_collection_of_older_row_versions() {
    for layout in [
        HistoryLayout::Entity,
        HistoryLayout::Time,
        HistoryLayout::Both,
    ] {
        versions_known_at_survive_collection_in(layout);
    }
}

fn versions_known_at_survive_collection_in(layout: HistoryLayout) {
    let db = open();
    let id = NodeId::from_raw(44);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("old"), open_ended()),
            layout,
        )
        .expect("v1");
    });
    let before = last_commit(&db);
    // The storage view that still holds the version as `before` knew it.
    let row_view = db.engine.snapshot();
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("new"), open_ended()),
            layout,
        )
        .expect("rewrite");
    });
    let rewritten = last_commit(&db);
    // Every storage version below now is collectable, and is collected.
    db.engine.set_gc_watermark(db.engine.snapshot());
    db.engine.persist().expect("persist");
    db.engine
        .force_compaction(Partition::Node)
        .expect("compact node rows");
    db.engine
        .force_compaction(Partition::NodeHistory)
        .expect("compact history");
    assert!(
        matches!(
            db.engine.snapshot_get(
                &row_view,
                Partition::NodeHistory,
                &encode_temporal_node_key(0, id, 1000)
            ),
            Err(coordinode_storage::error::StorageError::SnapshotOutsideRetention { .. })
        ),
        "{layout:?}: the version known at `before` is out of storage's reach"
    );
    assert_eq!(
        known_at(&db, id, before),
        [(1000, open_ended(), Some(mark("old")))],
        "{layout:?}: the state known then"
    );
    assert_eq!(
        known_at(&db, id, rewritten),
        [(1000, open_ended(), Some(mark("new")))],
        "{layout:?}: the state known after the rewrite"
    );
}

/// Non-empty table files of the history tree under the endpoint `root`
/// (empty files are the engine's reserve for tables yet to be written).
fn history_tables_in(root: &std::path::Path) -> usize {
    let dir = root
        .join(coordinode_storage::engine::scope::store_tree(Partition::NodeHistory).dir())
        .join("tables");
    if !dir.exists() {
        return 0;
    }
    std::fs::read_dir(&dir)
        .expect("read tables dir")
        .filter(|entry| {
            entry
                .as_ref()
                .expect("entry")
                .metadata()
                .expect("meta")
                .len()
                > 0
        })
        .count()
}

/// A history read once its tables live only on the cold endpoint: after a
/// major compaction and a reopen (nothing held in memory, no copy filled),
/// the history tree's tables are all on cold, none on hot or warm, and each
/// system time still reads the state then known, in every layout.
#[test]
fn a_history_on_the_cold_endpoint_reads_after_a_reopen() {
    for layout in [
        HistoryLayout::Entity,
        HistoryLayout::Time,
        HistoryLayout::Both,
    ] {
        let dirs = [(); 3].map(|()| tempfile::tempdir().expect("tempdir"));
        let paths = [dirs[0].path(), dirs[1].path(), dirs[2].path()];
        let id = NodeId::from_raw(47);
        let (before, rewritten) = {
            let db = open_tiered(paths);
            db.write(|s, t| {
                s.put_temporal(
                    t,
                    0,
                    id,
                    1000,
                    VersionState::new(&rec("old"), open_ended()),
                    layout,
                )
                .expect("v1");
            });
            let before = last_commit(&db);
            db.write(|s, t| {
                s.put_temporal(
                    t,
                    0,
                    id,
                    1000,
                    VersionState::new(&rec("new"), open_ended()),
                    layout,
                )
                .expect("rewrite");
            });
            let rewritten = last_commit(&db);
            db.engine.persist().expect("persist");
            db.engine
                .major_compact(Partition::NodeHistory)
                .expect("major compact history");
            (before, rewritten)
        };
        let db = open_tiered(paths);
        assert_eq!(
            paths.map(history_tables_in)[..2],
            [0, 0],
            "{layout:?}: no history table on hot or warm"
        );
        assert!(
            history_tables_in(paths[2]) > 0,
            "{layout:?}: the history tables are on cold"
        );
        assert_eq!(
            known_at(&db, id, before),
            [(1000, open_ended(), Some(mark("old")))],
            "{layout:?}: the state known then, from cold"
        );
        assert_eq!(
            known_at(&db, id, rewritten),
            [(1000, open_ended(), Some(mark("new")))],
            "{layout:?}: the state known after the rewrite, from cold"
        );
    }
}

/// An assertion that does not decode is refused, not read as no state.
#[test]
fn versions_known_at_refuse_an_undecodable_assertion() {
    let db = open();
    let id = NodeId::from_raw(45);
    let mut key = coordinode_core::graph::node::encode_node_history_prefix(0, id, 1000);
    key.extend_from_slice(&7u64.to_be_bytes());
    db.engine
        .put(Partition::NodeHistory, &key, &[9])
        .expect("put");
    let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
    let read = LocalNodeStore::versions_known_at::<StoreError>(
        &db.engine,
        0,
        id,
        Timestamp::from_raw(u64::MAX),
        &budget,
        |_, _, _| Ok(()),
    );
    assert!(
        matches!(
            read,
            Err(StoreError::Decode {
                kind: "node history",
                ..
            })
        ),
        "{read:?}"
    );
}

/// The stored bases of `id`'s history states: its blocks, or its time
/// records where it has no blocks.
fn stored_bases(db: &TestDb, id: NodeId) -> Vec<(Vec<u8>, Vec<u8>)> {
    use coordinode_core::graph::node_history::{
        TIME_RECORD_PREFIX, block_key_prefix, decode_time_record_key,
    };
    let rows = |prefix: &[u8]| -> Vec<(Vec<u8>, Vec<u8>)> {
        db.engine
            .prefix_scan(Partition::NodeHistory, prefix)
            .expect("scan")
            .map(|guard| {
                let (key, value) = guard.into_inner().expect("row");
                (key.to_vec(), value.to_vec())
            })
            .collect()
    };
    let blocks = rows(&block_key_prefix(0, id));
    if !blocks.is_empty() {
        return blocks;
    }
    rows(TIME_RECORD_PREFIX)
        .into_iter()
        .filter(|(key, _)| decode_time_record_key(key).is_some_and(|(_, _, node, _)| node == id))
        .collect()
}

/// A history whose stored base is damaged or gone is refused with a decode
/// error, never read as no state or as another state, in every layout: the
/// bytes of every block (or time record) cut short, or removed.
#[test]
fn a_damaged_or_missing_history_base_is_refused() {
    for layout in [
        HistoryLayout::Entity,
        HistoryLayout::Time,
        HistoryLayout::Both,
    ] {
        for removed in [false, true] {
            let db = open();
            let id = NodeId::from_raw(46);
            db.write(|s, t| {
                s.put_temporal(
                    t,
                    0,
                    id,
                    1000,
                    VersionState::new(&rec("a"), open_ended()),
                    layout,
                )
                .expect("v1");
            });
            db.write(|s, t| {
                s.put_temporal(
                    t,
                    0,
                    id,
                    1000,
                    VersionState::new(&rec("a2"), open_ended()),
                    layout,
                )
                .expect("correction");
            });
            let bases = stored_bases(&db, id);
            assert!(!bases.is_empty(), "{layout:?}: the states have bases");
            for (key, value) in &bases {
                if removed {
                    db.engine
                        .delete(Partition::NodeHistory, key)
                        .expect("remove base");
                } else {
                    db.engine
                        .put(Partition::NodeHistory, key, &value[..value.len() / 2])
                        .expect("cut base");
                }
            }
            let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
            let read = LocalNodeStore::versions_known_at::<StoreError>(
                &db.engine,
                0,
                id,
                Timestamp::from_raw(u64::MAX),
                &budget,
                |_, _, _| Ok(()),
            );
            assert!(
                matches!(
                    read,
                    Err(StoreError::Decode {
                        kind: "node history",
                        ..
                    })
                ),
                "{layout:?}, removed {removed}: {read:?}"
            );
        }
    }
}

/// Each commit writing a version of a temporal node leaves its own
/// assertion of the version's whole state in the canonical history, under
/// the commit, beside those of the commits before it: a correction with the
/// same valid start does not overwrite the assertion it corrects. A version
/// written twice in one commit is asserted once, as the commit leaves it.
/// The same in every history layout.
#[test]
fn each_commit_writing_a_version_asserts_it() {
    for layout in [
        HistoryLayout::Entity,
        HistoryLayout::Time,
        HistoryLayout::Both,
    ] {
        each_commit_writing_a_version_asserts_it_in(layout);
    }
}

fn each_commit_writing_a_version_asserts_it_in(layout: HistoryLayout) {
    let db = open();
    let id = NodeId::from_raw(41);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("first"), open_ended()),
            layout,
        )
        .expect("v1");
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("second"), open_ended()),
            layout,
        )
        .expect("v1 again");
        s.put_temporal(
            t,
            0,
            id,
            2000,
            VersionState::new(&rec("later"), open_ended()),
            layout,
        )
        .expect("v2");
    });
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("corrected"), open_ended()),
            layout,
        )
        .expect("correction");
    });

    let asserted = assertions_of(&db, id);
    let at = |valid_from: i64| -> Vec<(u64, Option<_>)> {
        asserted
            .iter()
            .filter(|(a, _)| a.valid_from == valid_from && a.node_id == id && a.shard_id == 0)
            .map(|(a, state)| (a.commit, state.as_ref().and_then(NodeRecord::primary_label)))
            .collect()
    };
    let first = at(1000);
    assert_eq!(first.len(), 2, "{layout:?}: {asserted:?}");
    assert!(first[0].0 < first[1].0, "in commit order");
    assert_eq!(
        first[0].1,
        Some(mark("second")),
        "{layout:?}: as the first commit left it"
    );
    assert_eq!(first[1].1, Some(mark("corrected")), "{layout:?}");
    assert_eq!(at(2000).len(), 1, "{layout:?}");
    assert_eq!(at(2000)[0].0, first[0].0, "one commit, one timestamp");
}

/// Removing a version is an assertion too: the history keeps that the
/// commit removed it, after what it stated before. The same in every
/// history layout.
#[test]
fn removing_a_version_asserts_its_removal() {
    for layout in [
        HistoryLayout::Entity,
        HistoryLayout::Time,
        HistoryLayout::Both,
    ] {
        removing_a_version_asserts_its_removal_in(layout);
    }
}

fn removing_a_version_asserts_its_removal_in(layout: HistoryLayout) {
    let db = open();
    let id = NodeId::from_raw(42);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("kept"), open_ended()),
            layout,
        )
        .expect("put");
    });
    db.write(|s, t| {
        s.delete_temporal(t, 0, id, 1000, layout).expect("delete");
    });
    let asserted = assertions_of(&db, id);
    assert_eq!(asserted.len(), 2, "{layout:?}: {asserted:?}");
    assert_eq!(
        asserted[0].1.as_ref().and_then(NodeRecord::primary_label),
        Some(mark("kept"))
    );
    assert!(asserted[1].1.is_none(), "the removal");
    assert!(asserted[0].0.commit < asserted[1].0.commit);
}

/// How the history of `id` lies: how many history blocks, time records and
/// time index entries of it the store holds.
fn physical_form(db: &TestDb, id: NodeId) -> (usize, usize, usize) {
    use coordinode_core::graph::node_history::{
        TIME_INDEX_PREFIX, TIME_RECORD_PREFIX, block_key_prefix, decode_time_index_key,
        decode_time_record_key,
    };
    let count = |prefix: &[u8], of_node: &dyn Fn(&[u8]) -> bool| {
        db.engine
            .prefix_scan(Partition::NodeHistory, prefix)
            .expect("scan")
            .map(|guard| guard.into_inner().expect("row").0)
            .filter(|key| of_node(key))
            .count()
    };
    (
        count(&block_key_prefix(0, id), &|_| true),
        count(TIME_RECORD_PREFIX, &|k| {
            decode_time_record_key(k).is_some_and(|(_, _, node, _)| node == id)
        }),
        count(TIME_INDEX_PREFIX, &|k| {
            decode_time_index_key(k).is_some_and(|(_, _, node, _)| node == id)
        }),
    )
}

/// Move `id`'s history to `target` in one commit; how many assertions moved.
fn relayout(db: &TestDb, id: NodeId, target: HistoryLayout) -> usize {
    let mut moved = 0;
    db.write(|_, t| {
        moved = LocalNodeStore::relayout_history(t, 0, id, target).expect("relayout");
    });
    moved
}

/// A history moved between layouts asserts exactly what it did before, in
/// every system time, whichever layout it started in and moves to: its
/// states lie in the target form only (blocks, independent records, blocks
/// and the time index), a second move finds nothing to move, and a snapshot
/// taken before a move still reads the history as it lay then.
#[test]
fn a_relayout_moves_where_states_live_and_nothing_else() {
    let layouts = [
        HistoryLayout::Entity,
        HistoryLayout::Time,
        HistoryLayout::Both,
    ];
    for from in layouts {
        for to in layouts {
            if from == to {
                continue;
            }
            let db = open();
            let id = NodeId::from_raw(48);
            let ended = VersionBounds {
                valid_to: Some(2000),
                deleted: false,
            };
            db.write(|s, t| {
                s.put_temporal(t, 0, id, 1000, VersionState::new(&rec("a"), ended), from)
                    .expect("v1");
                s.put_temporal(
                    t,
                    0,
                    id,
                    2000,
                    VersionState::new(&rec("b"), open_ended()),
                    from,
                )
                .expect("v2");
            });
            let first = last_commit(&db);
            db.write(|s, t| {
                s.put_temporal(t, 0, id, 1000, VersionState::new(&rec("a2"), ended), from)
                    .expect("correction");
            });
            db.write(|s, t| s.delete_temporal(t, 0, id, 2000, from).expect("removal"));
            let removed = last_commit(&db);
            let before = assertions_of(&db, id);
            let known = [first, removed].map(|at| known_at(&db, id, at));
            // Held, as a reader holds its snapshot, through the move.
            let (old_view, _old_pin) = db.engine.pin_snapshot();

            let moved = relayout(&db, id, to);
            assert_eq!(
                moved,
                before.len(),
                "{from:?} -> {to:?}: every assertion moves"
            );
            assert_eq!(
                assertions_of(&db, id),
                before,
                "{from:?} -> {to:?}: the same assertions"
            );
            assert_eq!(
                [first, removed].map(|at| known_at(&db, id, at)),
                known,
                "{from:?} -> {to:?}: the same answers"
            );
            let (blocks, records, index) = physical_form(&db, id);
            match to {
                HistoryLayout::Entity => assert_eq!((records, index), (0, 0), "{from:?}"),
                HistoryLayout::Time => {
                    assert_eq!((blocks, records, index), (0, before.len(), 0), "{from:?}")
                }
                HistoryLayout::Both => {
                    assert_eq!((records, index), (0, before.len()), "{from:?}")
                }
            }
            if to.uses_blocks() {
                assert!(blocks > 0, "{from:?} -> {to:?}: states in blocks");
            }
            assert_eq!(relayout(&db, id, to), 0, "{from:?} -> {to:?}: nothing left");

            // The view before the move reads the history as it lay then.
            let budget = coordinode_core::budget::QueryBudget::new(u64::MAX);
            let mut old = super::history::BlockReader::new(&db.engine, old_view, &budget);
            for (key, value) in db
                .engine
                .snapshot_prefix_scan(
                    &old_view,
                    Partition::NodeHistory,
                    &coordinode_core::graph::node::node_history_id_prefix(0, id),
                )
                .expect("old scan")
            {
                let a = decode_node_history_key(&key).expect("an assertion key");
                let read = old.resolve(
                    0,
                    id,
                    a.valid_from,
                    a.commit,
                    &value,
                    &mut budget.empty_charge(),
                );
                assert!(
                    read.is_ok(),
                    "{from:?} -> {to:?}: old view reads: {:?}",
                    read.err()
                );
            }
        }
    }
}

/// A supplied plan lands whole in one commit, in each layout: the versions
/// it writes and the one it removes are asserted by the same commit, and the
/// timeline after it is exactly what the plan says, both sides of it kept.
#[test]
fn a_timeline_plan_is_applied_in_one_commit() {
    use super::timeline::{PlanChange, PlanStep, TimelinePlan};
    use coordinode_core::graph::types::Value;
    // States of one type, told apart by a property.
    let state = |v: i64| {
        let mut record = rec("P");
        record.set_extra("v", Value::Int(v));
        record
    };
    let v_of = |record: Option<&NodeRecord>| match record.and_then(|r| r.get_extra("v")) {
        Some(Value::Int(v)) => Some(*v),
        _ => None,
    };
    for layout in [
        HistoryLayout::Entity,
        HistoryLayout::Time,
        HistoryLayout::Both,
    ] {
        let db = open();
        let id = NodeId::from_raw(49);
        db.write(|s, t| {
            s.put_temporal(
                t,
                0,
                id,
                1000,
                VersionState::new(&state(1), open_ended()),
                layout,
            )
            .expect("v1");
            s.put_temporal(
                t,
                0,
                id,
                3000,
                VersionState::new(&state(3), open_ended()),
                layout,
            )
            .expect("v3");
        });
        let ended = |to| VersionBounds {
            valid_to: Some(to),
            deleted: false,
        };
        let plan = TimelinePlan {
            steps: vec![
                PlanStep {
                    valid_from: 3000,
                    change: PlanChange::Remove,
                },
                PlanStep {
                    valid_from: 1000,
                    change: PlanChange::Put {
                        record: state(1),
                        bounds: ended(1500),
                    },
                },
                PlanStep {
                    valid_from: 1500,
                    change: PlanChange::Put {
                        record: state(2),
                        bounds: open_ended(),
                    },
                },
            ],
        };
        db.write(|s, t| {
            s.apply_timeline_plan(t, 0, id, &plan, layout)
                .expect("plan");
        });
        let planned = last_commit(&db);
        let of_plan: Vec<_> = assertions_of(&db, id)
            .iter()
            .filter(|(a, _)| a.commit == planned)
            .map(|(a, state)| (a.valid_from, v_of(state.as_ref())))
            .collect();
        assert_eq!(
            of_plan,
            [(1000, Some(1)), (1500, Some(2)), (3000, None)],
            "{layout:?}: one commit asserts every step"
        );
        let known: Vec<_> = known_at(&db, id, planned)
            .into_iter()
            .map(|(valid_from, bounds, _)| (valid_from, bounds))
            .collect();
        assert_eq!(
            known,
            [(1000, ended(1500)), (1500, open_ended())],
            "{layout:?}: the timeline the plan says"
        );
    }
}

/// A plan the transaction's memory cannot hold is refused partway, and none
/// of it is published: the steps staged before the refusal go with the
/// abandoned transaction, in every layout.
#[test]
fn a_plan_refused_for_memory_publishes_nothing() {
    use super::timeline::{PlanChange, PlanStep, TimelinePlan};
    use coordinode_core::graph::types::Value;
    for layout in [
        HistoryLayout::Entity,
        HistoryLayout::Time,
        HistoryLayout::Both,
    ] {
        let db = open();
        let id = NodeId::from_raw(51);
        // States large enough that a few fill the transaction's allowance.
        let steps = (0..64)
            .map(|i| {
                let mut record = rec("P");
                record.set_extra("payload", Value::String("x".repeat(4096)));
                PlanStep {
                    valid_from: i * 10,
                    change: PlanChange::Put {
                        record,
                        bounds: open_ended(),
                    },
                }
            })
            .collect();
        let plan = TimelinePlan { steps };
        let mut txn = db.read();
        txn.charge_writes_to(Some(std::sync::Arc::new(
            coordinode_core::budget::QueryBudget::new(64 * 1024),
        )));
        let applied = LocalNodeStore.apply_timeline_plan(&mut txn, 0, id, &plan, layout);
        assert!(applied.is_err(), "{layout:?}: refused for memory");
        drop(txn);
        assert!(
            assertions_of(&db, id).is_empty(),
            "{layout:?}: nothing of the plan published"
        );
        assert!(
            LocalNodeStore
                .scan_versions(&db.read(), 0, id)
                .expect("scan")
                .is_empty(),
            "{layout:?}: no version written"
        );
    }
}

/// A plan naming one version twice, or writing states of two types, is
/// refused before anything of it is staged: the transaction commits nothing
/// of it.
#[test]
fn an_invalid_timeline_plan_stages_nothing() {
    use super::timeline::{PlanChange, PlanStep, TimelinePlan};
    let db = open();
    let id = NodeId::from_raw(50);
    let put = |valid_from, marker: &str| PlanStep {
        valid_from,
        change: PlanChange::Put {
            record: rec(marker),
            bounds: open_ended(),
        },
    };
    for plan in [
        TimelinePlan {
            steps: vec![put(1000, "a"), put(1000, "a")],
        },
        TimelinePlan {
            steps: vec![put(1000, "a"), put(2000, "b")],
        },
    ] {
        db.write(|s, t| {
            assert!(
                matches!(
                    s.apply_timeline_plan(t, 0, id, &plan, ENTITY),
                    Err(StoreError::Invariant(_))
                ),
                "{plan:?}"
            );
        });
        assert!(
            assertions_of(&db, id).is_empty(),
            "{plan:?}: nothing staged"
        );
    }
}

/// A history move is published whole or not at all, across a stop on either
/// side of its commit: staged and never committed, the reopened store holds
/// the history as it was, in its old layout; committed, the reopened store
/// holds the same assertions in the new layout, with nothing left to move.
#[test]
fn a_relayout_survives_a_stop_before_and_after_its_commit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let id = NodeId::from_raw(52);
    let before;
    {
        let db = open_at(dir.path());
        db.write(|s, t| {
            s.put_temporal(
                t,
                0,
                id,
                1000,
                VersionState::new(&rec("a"), open_ended()),
                ENTITY,
            )
            .expect("v1");
            s.put_temporal(
                t,
                0,
                id,
                2000,
                VersionState::new(&rec("b"), open_ended()),
                ENTITY,
            )
            .expect("v2");
        });
        db.write(|s, t| s.delete_temporal(t, 0, id, 2000, ENTITY).expect("removal"));
        before = assertions_of(&db, id);
        // Staged, then the store stops with the move never committed.
        let mut txn = db.read();
        let moved =
            LocalNodeStore::relayout_history(&mut txn, 0, id, HistoryLayout::Time).expect("stage");
        assert_eq!(moved, before.len());
        drop(txn);
    }
    {
        let db = open_at(dir.path());
        assert_eq!(assertions_of(&db, id), before, "nothing of the move landed");
        let (blocks, records, _) = physical_form(&db, id);
        assert!(blocks > 0 && records == 0, "still in the old layout");
        assert_eq!(relayout(&db, id, HistoryLayout::Time), before.len());
        // The store stops right after the move's commit.
    }
    let db = open_at(dir.path());
    assert_eq!(
        assertions_of(&db, id),
        before,
        "the same assertions after the stop"
    );
    assert_eq!(
        physical_form(&db, id),
        (0, before.len(), 0),
        "the committed move is all there"
    );
    assert_eq!(
        relayout(&db, id, HistoryLayout::Time),
        0,
        "nothing left to move"
    );
}

/// A transaction's timeline of a node holds the versions it stages over
/// those committed before it, and the end of the state at an instant is read
/// from that same view: a version it adds after the committed one cuts the
/// committed state short.
#[test]
fn the_timeline_holds_the_transactions_own_versions() {
    use super::timeline::{PieceState, StateEnd, TimelineFields};
    let db = open();
    let id = NodeId::from_raw(47);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("first"), open_ended()),
            ENTITY,
        )
        .expect("v1");
    });
    let fields = TimelineFields::default();
    db.write(|s, t| {
        assert_eq!(
            s.state_end_at(t, 0, id, 1500, fields).expect("end"),
            StateEnd::Unbounded
        );
        s.put_temporal(
            t,
            0,
            id,
            2000,
            VersionState::new(&rec("second"), open_ended()),
            ENTITY,
        )
        .expect("v2");
        assert_eq!(
            s.state_end_at(t, 0, id, 1500, fields).expect("end"),
            StateEnd::Ends(2000),
            "the staged version is a boundary"
        );
        let pieces = s
            .timeline(t, 0, id, (None, None), fields)
            .expect("timeline");
        let shape: Vec<_> = pieces
            .iter()
            .map(|p| {
                (
                    p.from,
                    p.until,
                    match &p.state {
                        PieceState::Positive(r) => r.primary_label(),
                        PieceState::Deleted | PieceState::Absent => None,
                    },
                )
            })
            .collect();
        assert_eq!(
            shape,
            [
                (None, Some(1000), None),
                (Some(1000), Some(2000), Some(mark("first"))),
                (Some(2000), None, Some(mark("second")))
            ]
        );
    });
}

#[test]
fn scan_versions_on_empty_node_returns_empty() {
    let db = open();
    let versions = LocalNodeStore
        .scan_versions(&db.read(), 0, NodeId::from_raw(999))
        .expect("ok");
    assert!(versions.is_empty());
}

#[test]
fn get_at_boundary_i64_min_max() {
    // valid_from_ms is i64. Test we can write at the
    // extreme boundaries and the sortable encoding still works.
    let db = open();
    let id = NodeId::from_raw(41);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            i64::MIN,
            VersionState::new(&rec("min"), open_ended()),
            ENTITY,
        )
        .expect("min");
        s.put_temporal(
            t,
            0,
            id,
            i64::MAX,
            VersionState::new(&rec("max"), open_ended()),
            ENTITY,
        )
        .expect("max");
    });
    let store = LocalNodeStore;
    let r = db.read();
    let versions = store.scan_versions(&r, 0, id).expect("scan");
    assert_eq!(versions.len(), 2);
    assert_eq!(versions[0].0, i64::MIN);
    assert_eq!(versions[1].0, i64::MAX);
    // Query at 0 picks the MIN-version (largest valid_from <= 0).
    let active = store.get_at(&r, 0, id, 0).expect("ok").expect("Some");
    assert_eq!(active.primary_label(), Some(mark("min")));
}

#[test]
fn get_at_seqno_returns_version_visible_at_snapshot() {
    let db = open();
    let id = NodeId::from_raw(50);
    db.write(|s, t| s.put(t, 0, id, &rec("v1")).expect("put v1"));
    let snap = db.engine.snapshot();
    db.write(|s, t| s.put(t, 0, id, &rec("v2")).expect("put v2"));
    let store = LocalNodeStore;
    let r = db.read();
    let at_snap = store
        .get_at_seqno(&r, 0, id, snap)
        .expect("ok")
        .expect("Some");
    assert_eq!(at_snap.primary_label(), Some(mark("v1")));
    let latest = store.get(&r, 0, id).expect("ok").expect("Some");
    assert_eq!(latest.primary_label(), Some(mark("v2")));
}

#[test]
fn get_at_seqno_missing_returns_none() {
    let db = open();
    let snap = db.engine.snapshot();
    assert!(
        LocalNodeStore
            .get_at_seqno(&db.read(), 0, NodeId::from_raw(999), snap)
            .expect("ok")
            .is_none()
    );
}

#[test]
fn scan_shard_yields_every_non_temporal_record() {
    let db = open();
    db.write(|s, t| {
        for i in 0u64..5 {
            s.put(t, 0, NodeId::from_raw(i + 100), &rec(&format!("L{i}")))
                .expect("put");
        }
    });
    let all = LocalNodeStore.scan_shard(&db.read(), 0).expect("scan");
    assert_eq!(all.len(), 5);
    let mut ids: Vec<u64> = all.iter().map(|(id, _)| id.as_raw()).collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![100, 101, 102, 103, 104]);
}

#[test]
fn scan_shard_isolated_per_shard() {
    let db = open();
    db.write(|s, t| {
        s.put(t, 0, NodeId::from_raw(1), &rec("s0")).unwrap();
        s.put(t, 1, NodeId::from_raw(2), &rec("s1")).unwrap();
    });
    let store = LocalNodeStore;
    let r = db.read();
    let shard0 = store.scan_shard(&r, 0).unwrap();
    let shard1 = store.scan_shard(&r, 1).unwrap();
    assert_eq!(shard0.len(), 1);
    assert_eq!(shard1.len(), 1);
    assert_eq!(shard0[0].0, NodeId::from_raw(1));
    assert_eq!(shard1[0].0, NodeId::from_raw(2));
}

#[test]
fn scan_shard_skips_temporal_versions() {
    // 25-byte temporal keys must not leak into the non-temporal
    // scan result.
    let db = open();
    db.write(|s, t| {
        s.put(t, 0, NodeId::from_raw(1), &rec("nt")).unwrap();
        s.put_temporal(
            t,
            0,
            NodeId::from_raw(2),
            1000,
            VersionState::new(&rec("t"), open_ended()),
            ENTITY,
        )
        .unwrap();
    });
    let all = LocalNodeStore.scan_shard(&db.read(), 0).unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].0, NodeId::from_raw(1));
}

#[test]
fn for_each_in_shard_visits_every_record() {
    let db = open();
    db.write(|s, t| {
        for i in 0u64..4 {
            s.put(t, 0, NodeId::from_raw(i + 50), &rec(&format!("N{i}")))
                .expect("put");
        }
    });
    let store = LocalNodeStore;
    let r = db.read();
    let mut seen: Vec<u64> = Vec::new();
    store
        .for_each_in_shard(&r, 0, &mut |id, _rec| {
            seen.push(id.as_raw());
            Ok(())
        })
        .expect("walk");
    seen.sort_unstable();
    assert_eq!(seen, vec![50, 51, 52, 53]);
}

#[test]
fn corrupt_node_bytes_surface_as_decode_error() {
    let db = open();
    // Inject garbage directly at the node key.
    db.engine
        .put(
            Partition::Node,
            &encode_node_key(0, NodeId::from_raw(5)),
            &[0xff, 0xff, 0xff],
        )
        .expect("inject");
    let err = LocalNodeStore
        .get(&db.read(), 0, NodeId::from_raw(5))
        .expect_err("must err");
    assert!(matches!(
        err,
        StoreError::Decode {
            kind: "node record",
            ..
        }
    ));
}

#[test]
fn read_raw_at_snapshot_latest_round_trip() {
    let db = open();
    let id = NodeId::from_raw(42);
    let key = encode_node_key(3, id);
    // Absent → None.
    assert!(
        LocalNodeStore
            .read_raw_at_snapshot(&db.engine, None, &key)
            .expect("ok")
            .is_none()
    );
    // After a committed write, the raw bytes decode back to the record.
    db.write(|s, t| s.put(t, 3, id, &rec("User")).expect("put"));
    let bytes = LocalNodeStore
        .read_raw_at_snapshot(&db.engine, None, &key)
        .expect("ok")
        .expect("present");
    assert_eq!(
        NodeRecord::from_msgpack(&bytes)
            .expect("decode")
            .primary_label(),
        Some(mark("User"))
    );
}

/// The nodes written at or after a seqno are those changed, created or
/// deleted since, on the asked shard only; earlier writes are not among them.
#[test]
fn written_since_lists_the_nodes_changed_after_a_seqno() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let db = open();
    db.write(|s, t| {
        s.put(t, 1, NodeId::from_raw(1), &rec("User")).expect("put");
        s.put(t, 1, NodeId::from_raw(2), &rec("User")).expect("put");
        s.put(t, 1, NodeId::from_raw(3), &rec("User")).expect("put");
    });
    // Every write applied so far is below the engine's current seqno and the
    // next one lands at it.
    let since = db.engine.current_seqno();
    db.write(|s, t| {
        s.put(t, 1, NodeId::from_raw(2), &rec("Changed"))
            .expect("change");
        s.delete(t, 1, NodeId::from_raw(3)).expect("delete");
        s.put(t, 1, NodeId::from_raw(4), &rec("New"))
            .expect("create");
        s.put(t, 2, NodeId::from_raw(9), &rec("Other"))
            .expect("other shard");
    });

    let budget = QueryBudget::new(u64::MAX);
    let mut charge = budget.empty_charge();
    let written = LocalNodeStore
        .written_since(&db.engine, 1, since, &mut charge)
        .expect("written since");
    let room = written.capacity() * core::mem::size_of::<NodeId>();
    assert_eq!(charge.bytes(), room as u64);
    // The list is refused before it is made.
    let short = QueryBudget::new(core::mem::size_of::<NodeId>() as u64 - 1);
    let mut unpaid = short.empty_charge();
    let refused = LocalNodeStore.written_since(&db.engine, 1, since, &mut unpaid);
    assert!(
        matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
        "{refused:?}"
    );
    assert_eq!(
        written,
        [
            NodeId::from_raw(2),
            NodeId::from_raw(3),
            NodeId::from_raw(4)
        ]
    );
}

#[test]
fn for_each_in_shard_at_snapshot_visits_in_key_order_and_breaks_early() {
    let db = open();
    // Two shards; only shard 1's nodes should be visited.
    db.write(|s, t| {
        s.put(t, 1, NodeId::from_raw(3), &rec("User")).expect("put");
        s.put(t, 1, NodeId::from_raw(1), &rec("User")).expect("put");
        s.put(t, 1, NodeId::from_raw(2), &rec("User")).expect("put");
        s.put(t, 2, NodeId::from_raw(9), &rec("Other"))
            .expect("put");
    });

    // Full walk: key order (1, 2, 3), shard-isolated, key matches id.
    let mut seen = Vec::new();
    let ended = LocalNodeStore
        .for_each_in_shard_at_snapshot(&db.engine, None, 1, &|| false, &mut |id, key, record| {
            assert_eq!(key, encode_node_key(1, id));
            assert_eq!(record.primary_label(), Some(mark("User")));
            seen.push(id.as_raw());
            Ok(core::ops::ControlFlow::Continue(()))
        })
        .expect("walk");
    assert_eq!(seen, vec![1, 2, 3]);
    assert!(ended.is_continue());

    // Early break stops after the first node.
    let mut count = 0usize;
    let ended = LocalNodeStore
        .for_each_in_shard_at_snapshot(&db.engine, None, 1, &|| false, &mut |_, _, _| {
            count += 1;
            Ok(core::ops::ControlFlow::Break(()))
        })
        .expect("walk");
    assert_eq!(count, 1, "break stops after the first visit");
    assert!(ended.is_continue(), "the visitor's own stop is no other's");
}

/// The walk asks whether to stop along the rows it passes over too: with
/// nothing but the versions of a temporal node ahead, a stop asked for on the
/// way ends it before the row it could not read.
#[test]
fn for_each_in_shard_at_snapshot_stops_among_rows_it_passes_over() {
    let db = open();
    for valid_from in 0..1_500 {
        db.engine
            .put(
                Partition::Node,
                &encode_temporal_node_key(0, NodeId::from_raw(1), valid_from),
                b"version",
            )
            .expect("version");
    }
    db.engine
        .make_unreadable(Partition::Node, &encode_node_key(0, NodeId::from_raw(2)))
        .expect("damage");
    let asked = core::cell::Cell::new(0);
    let stopped = || {
        asked.set(asked.get() + 1);
        asked.get() == 2
    };
    let mut visited = 0;
    let ended = LocalNodeStore
        .for_each_in_shard_at_snapshot(
            &db.engine,
            Some(db.engine.snapshot()),
            0,
            &stopped,
            &mut |_, _, _| {
                visited += 1;
                Ok(core::ops::ControlFlow::Continue(()))
            },
        )
        .expect("the unreadable row is not reached");
    assert!(ended.is_break());
    assert_eq!((asked.get(), visited), (2, 0));
}

/// A record that does not decode ends the walk with an error naming its node:
/// passed over, a walk that missed a node would be taken for a complete one.
#[test]
fn for_each_in_shard_at_snapshot_refuses_a_record_that_does_not_decode() {
    let db = open();
    db.write(|s, t| s.put(t, 0, NodeId::from_raw(1), &rec("User")).expect("put"));
    db.engine
        .put(
            Partition::Node,
            &encode_node_key(0, NodeId::from_raw(2)),
            &[0xff, 0x00],
        )
        .expect("inject");
    for snapshot in [None, Some(db.engine.snapshot())] {
        let mut seen = Vec::new();
        let refused = LocalNodeStore
            .for_each_in_shard_at_snapshot(&db.engine, snapshot, 0, &|| false, &mut |id, _, _| {
                seen.push(id.as_raw());
                Ok(core::ops::ControlFlow::Continue(()))
            })
            .expect_err("the walk is not complete");
        assert!(
            matches!(&refused, StoreError::Decode { message, .. } if message.contains("node 2")),
            "{refused}"
        );
        assert_eq!(seen, [1], "the nodes before it were visited");
    }
}

/// A walk of a snapshot reads each row as it comes to it: stopped at the
/// first, it never meets one further on that cannot be read, where a walk of
/// all of them ends with its error.
#[test]
fn for_each_in_shard_at_snapshot_reads_nothing_past_a_break() {
    use core::ops::ControlFlow;
    let db = open();
    db.write(|s, t| s.put(t, 0, NodeId::from_raw(1), &rec("User")).expect("put"));
    db.engine
        .make_unreadable(Partition::Node, &encode_node_key(0, NodeId::from_raw(2)))
        .expect("damage");
    let walk = |flow: ControlFlow<()>| {
        let mut visited = 0;
        let ended = LocalNodeStore.for_each_in_shard_at_snapshot(
            &db.engine,
            Some(db.engine.snapshot()),
            0,
            &|| false,
            &mut |_, _, _| {
                visited += 1;
                Ok(flow)
            },
        );
        (visited, ended.is_ok())
    };
    assert_eq!(walk(ControlFlow::Break(())), (1, true));
    assert_eq!(walk(ControlFlow::Continue(())), (1, false));
}

/// The state a copy read serves, or `None` for a miss; a stale copy is
/// reported apart.
fn copy_read(db: &TestDb, id: NodeId, at: i64) -> Result<Option<NodeRecord>, &'static str> {
    let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
    let mut paid = budget.empty_charge();
    let read = super::copy::read(&db.read(), 0, id, at, &mut paid).expect("copy read");
    let own = core::mem::size_of::<NodeRecord>() as u64;
    let held = match &read {
        super::copy::CopyRead::Hit { record, .. } => record.held_bytes() - own,
        _ => 0,
    };
    assert_eq!(paid.bytes(), held, "the state alone is paid for");
    match read {
        super::copy::CopyRead::Hit { record, .. } => Ok(Some(record)),
        super::copy::CopyRead::Miss => Ok(None),
        super::copy::CopyRead::Stale => Err("stale"),
    }
}

/// Fill `id`'s copy for the state at `at` the way a reader does: from the
/// version `txn` reads on its own snapshot as holding at `at` (the open-ended
/// test versions hold until the next one starts). Returns whether one was
/// kept; `false` too when no version holds at `at`.
fn fill_from(txn: &Transaction<'_>, id: NodeId, at: i64) -> bool {
    fill_within(txn, id, at, super::copy::COPY_BUDGET)
}

/// [`fill_from`] with the namespace's copies held within `budget` bytes.
fn fill_within(txn: &Transaction<'_>, id: NodeId, at: i64, budget: u64) -> bool {
    let versions = super::timeline::versions(txn, 0, id).expect("versions");
    let Some(held) = versions.iter().rposition(|(vf, _)| *vf <= at) else {
        return false;
    };
    let (base, record) = &versions[held];
    let coverage = super::copy::Coverage {
        from: Some(*base),
        until: versions.get(held + 1).map(|(vf, _)| *vf),
        base: *base,
    };
    let memory = coordinode_core::budget::QueryBudget::new(1 << 30);
    super::copy::fill(txn, 0, id, coverage, record, budget, &memory).expect("fill")
}

/// The namespace's working set of copies, once no one else holds it: the
/// storage maintenance holds it while it counts the stored copies, which a
/// fill may have asked for in the background.
fn copy_book(
    db: &TestDb,
) -> impl std::ops::Deref<Target = coordinode_storage::engine::copy_book::CopyBook> + '_ {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        if let Some(book) = db.engine.try_copy_book().expect("bound") {
            return book;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the working set stayed held"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Wait until the storage maintenance has counted the copies the store
/// held at its open: fills add no copy before that.
fn wait_counted(db: &TestDb) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        {
            // The look and the request under one hold of the book, as a fill
            // makes them: the count cannot finish between them, so a count
            // already done is never asked for again (that would set the
            // maintenance taking the book, and the fills that follow would
            // skip their copies).
            let book = copy_book(db);
            if *book.counting() == coordinode_storage::engine::copy_book::Counting::Done {
                return;
            }
            db.engine.request_copy_count().expect("bound");
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the stored copies were never counted"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// The bytes the namespace's stored copies take, read from the store: each
/// copy's key and encoded value, as the budget counts them.
fn stored_copy_bytes(db: &TestDb) -> u64 {
    db.engine
        .prefix_scan(
            Partition::Node,
            coordinode_core::graph::node::NODE_KEY_PREFIX,
        )
        .expect("scan")
        .map(|guard| guard.into_inner().expect("row"))
        .filter(|(_, value)| coordinode_core::graph::node_history::is_node_copy(value))
        .map(|(key, value)| (key.len() + value.len()) as u64)
        .sum()
}

/// Fill `id`'s copy within `budget` once the storage maintenance has
/// counted the copies stored before the open.
fn fill_once_counted(db: &TestDb, id: NodeId, at: i64, budget: u64) -> bool {
    wait_counted(db);
    fill_within(&db.read(), id, at, budget)
}

/// The namespace's copies stay within their budget while the working set
/// changes: two disjoint sets of nodes read one after the other, with the
/// store reopened between them, never leave more copy bytes than the budget,
/// the second set's reads push the first set's copies out though nobody
/// reads those again, and after the reopen the copies already stored count
/// against the budget rather than being written over a zeroed count: the
/// storage maintenance counts them in, and until it has no new copy is
/// added.
#[test]
fn copies_stay_within_their_budget_across_working_sets_and_a_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ids = |range: core::ops::Range<u64>| range.map(NodeId::from_raw).collect::<Vec<_>>();
    let (first, second) = (ids(100..140), ids(200..240));
    let budget;
    {
        let db = open_at(dir.path());
        db.write(|s, t| {
            for id in first.iter().chain(&second) {
                s.put_temporal(
                    t,
                    0,
                    *id,
                    1000,
                    VersionState::new(&rec("state"), open_ended()),
                    ENTITY,
                )
                .expect("version");
            }
        });
        // Room for about ten copies, measured on the first one kept.
        assert!(fill_once_counted(&db, first[0], 1500, u64::MAX));
        budget = stored_copy_bytes(&db) * 10;
        for id in &first {
            assert!(
                fill_within(&db.read(), *id, 1500, budget),
                "fits after making room"
            );
            assert!(stored_copy_bytes(&db) <= budget, "within the budget");
        }
    }
    let db = open_at(dir.path());
    let carried = stored_copy_bytes(&db);
    assert!(
        carried > 0 && carried <= budget,
        "the first set's copies are still stored"
    );
    // A fill before the count is done adds nothing.
    if !fill_within(&db.read(), second[0], 1500, budget) {
        assert_eq!(
            stored_copy_bytes(&db),
            carried,
            "nothing added while counting"
        );
    }
    wait_counted(&db);
    assert_eq!(
        copy_book(&db).bytes(),
        stored_copy_bytes(&db),
        "the stored copies are counted in, not a zeroed count"
    );
    for id in &second {
        assert!(fill_within(&db.read(), *id, 1500, budget));
        assert!(
            stored_copy_bytes(&db) <= budget,
            "within the budget after the reopen"
        );
    }
    let first_left = first
        .iter()
        .filter(|id| copy_read(&db, **id, 1500).is_ok_and(|r| r.is_some()))
        .count();
    assert_eq!(first_left, 0, "the second set pushed the first one out");
    // A copy larger than the whole budget is not kept, and the read it
    // would have sped up answers from the history all the same.
    assert!(!fill_within(&db.read(), second[0], 1500, 1));
    assert_eq!(
        LocalNodeStore
            .get_at(&db.read(), 0, second[0], 1500)
            .expect("read")
            .and_then(|r| r.primary_label()),
        Some(mark("state"))
    );
}

/// A store closed while the storage maintenance is counting its stored
/// copies closes normally and opens again: the count holds nothing that
/// keeps the store, or its maintenance, alive.
#[test]
fn a_store_closed_while_its_copies_are_counted_closes_and_reopens() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ids: Vec<NodeId> = (1000..4000).map(NodeId::from_raw).collect();
    {
        let db = open_at(dir.path());
        db.write(|s, t| {
            for id in &ids {
                s.put_temporal(
                    t,
                    0,
                    *id,
                    1000,
                    VersionState::new(&rec("state"), open_ended()),
                    ENTITY,
                )
                .expect("version");
            }
        });
        wait_counted(&db);
        let kept = ids
            .iter()
            .filter(|id| fill_within(&db.read(), **id, 1500, super::copy::COPY_BUDGET))
            .count();
        assert_eq!(kept, ids.len(), "every copy kept");
        assert!(
            stored_copy_bytes(&db) > 0,
            "the store holds copies to count"
        );
    }
    for _ in 0..5 {
        // Reopened, asked to count thousands of stored copies, and closed
        // at once, while the count runs.
        let db = open_at(dir.path());
        db.engine.request_copy_count().expect("bound");
        drop(db);
    }
    let db = open_at(dir.path());
    wait_counted(&db);
    let stored = stored_copy_bytes(&db);
    assert!(stored > 0, "the copies survived the reopens");
    assert_eq!(
        copy_book(&db).bytes(),
        stored,
        "every stored copy counted after the reopens"
    );
}

/// One node read again and again over two valid intervals of one revision
/// is refilled each time, and its copy holds one place: the working set
/// stays one copy, its bytes those of the last fill.
#[test]
fn refilling_one_key_keeps_one_copy() {
    let db = open();
    let id = NodeId::from_raw(70);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("one"), open_ended()),
            ENTITY,
        )
        .expect("v1");
        s.put_temporal(
            t,
            0,
            id,
            2000,
            VersionState::new(&rec("two"), open_ended()),
            ENTITY,
        )
        .expect("v2");
    });
    assert!(fill_once_counted(&db, id, 1500, super::copy::COPY_BUDGET));
    for round in 0..200 {
        let at = if round % 2 == 0 { 2500 } else { 1500 };
        assert!(fill_within(&db.read(), id, at, super::copy::COPY_BUDGET));
        let book = copy_book(&db);
        assert_eq!(book.len(), 1, "round {round}: one copy");
        assert_eq!(book.bytes(), stored_copy_bytes(&db), "round {round}");
    }
}

/// A fill that must drop an older copy to make room, when the store has no
/// room for the drop's tombstone, is skipped: the older copy stays, still
/// counted, nothing passes the budget, and the read answers from the
/// history. Once room is back the fill makes its room and keeps its copy.
#[test]
fn a_fill_whose_drop_finds_no_room_is_skipped() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = open_limited(dir.path(), 64 << 20);
    let (a, b) = (NodeId::from_raw(80), NodeId::from_raw(81));
    db.write(|s, t| {
        for id in [a, b] {
            s.put_temporal(
                t,
                0,
                id,
                1000,
                VersionState::new(&rec("state"), open_ended()),
                ENTITY,
            )
            .expect("version");
        }
    });
    assert!(fill_once_counted(&db, a, 1500, u64::MAX));
    // Room for one copy: `b`'s fill must drop `a`'s.
    let budget = stored_copy_bytes(&db);
    // `b`'s copy fits that budget on its own (the same state under a key of
    // the same length): what stops its fill can only be the drop.
    {
        let txn = db.read();
        let versions = super::timeline::versions(&txn, 0, b).expect("versions");
        let (base, record) = &versions[0];
        let revision = db
            .engine
            .prefix_scan(
                Partition::NodeHistory,
                &coordinode_core::graph::node_history::revision_prefix(0, b),
            )
            .expect("scan")
            .last()
            .and_then(|g| g.into_inner().ok())
            .and_then(|(k, _)| coordinode_core::graph::node_history::decode_revision_key(&k))
            .map(|(_, _, c)| c)
            .expect("b's revision");
        let candidate = coordinode_core::graph::node_history::NodeCopyHeader {
            from: Some(*base),
            until: None,
            base: *base,
            revision,
        }
        .encode_bounded(record, usize::MAX, &mut |_| true)
        .expect("encode")
        .expect("unbounded");
        let key = coordinode_core::graph::node::encode_node_key(0, b);
        assert!(
            (key.len() + candidate.len()) as u64 <= budget,
            "b fits the budget"
        );
    }
    let a_key = coordinode_core::graph::node::encode_node_key(0, a);
    let footprint = std::sync::Arc::clone(
        db.engine
            .footprints()
            .get("default")
            .expect("the limited endpoint"),
    );
    // Taken to the last byte: less is left than any tombstone costs.
    let mut held = Vec::new();
    for step in [4096, 64, 1] {
        while let Ok(admission) =
            footprint.admit(step, coordinode_storage::engine::footprint::Admit::Client)
        {
            held.push(admission);
        }
    }
    assert!(
        !fill_within(&db.read(), b, 1500, budget),
        "skipped: the drop it needs has no room"
    );
    assert_eq!(
        copy_book(&db).weight_of(&a_key),
        budget,
        "a's copy is still counted right after the refused drop"
    );
    assert_eq!(
        stored_copy_bytes(&db),
        budget,
        "a's copy stays, within the budget"
    );
    assert_eq!(
        copy_read(&db, a, 1500).map(|r| r.and_then(|r| r.primary_label())),
        Ok(Some(mark("state"))),
        "a's copy still serves"
    );
    assert_eq!(
        LocalNodeStore
            .get_at(&db.read(), 0, b, 1500)
            .expect("read")
            .and_then(|r| r.primary_label()),
        Some(mark("state")),
        "b answers from the history"
    );
    drop(held);
    assert!(fill_within(&db.read(), b, 1500, budget), "room is back");
    assert!(stored_copy_bytes(&db) <= budget);
    assert_eq!(copy_read(&db, a, 1500), Ok(None), "a's copy made room");
}

/// A filled copy serves the state valid at an instant it covers and
/// nothing outside it; a correction committed after the fill makes it stale
/// on the spot, a refill serves the corrected state, and with every copy
/// stale the timeline answers the same state. The same in every
/// history layout: each one marks the commit as a new revision.
#[test]
fn a_copy_serves_while_its_revision_is_the_newest() {
    for layout in [
        HistoryLayout::Entity,
        HistoryLayout::Time,
        HistoryLayout::Both,
    ] {
        a_copy_serves_while_its_revision_is_the_newest_in(layout);
    }
}

fn a_copy_serves_while_its_revision_is_the_newest_in(layout: HistoryLayout) {
    use super::timeline::{StateEnd, TimelineFields};
    let db = open();
    let id = NodeId::from_raw(60);
    let fields = TimelineFields::default();
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("old"), open_ended()),
            layout,
        )
        .expect("v1");
        s.put_temporal(
            t,
            0,
            id,
            2000,
            VersionState::new(&rec("new"), open_ended()),
            layout,
        )
        .expect("v2");
    });
    assert_eq!(copy_read(&db, id, 1500), Ok(None), "nothing filled yet");
    assert!(fill_from(&db.read(), id, 1500));
    assert_eq!(
        copy_read(&db, id, 1500).map(|r| r.and_then(|r| r.primary_label())),
        Ok(Some(mark("old")))
    );
    assert_eq!(copy_read(&db, id, 2500), Ok(None), "outside what it covers");

    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("corrected"), open_ended()),
            layout,
        )
        .expect("correction");
    });
    assert_eq!(copy_read(&db, id, 1500), Err("stale"), "{layout:?}");
    assert_eq!(
        LocalNodeStore
            .state_end_at(&db.read(), 0, id, 1500, fields)
            .expect("timeline"),
        StateEnd::Ends(2000),
        "the timeline answers past the stale copy"
    );
    assert!(fill_from(&db.read(), id, 1500), "a refill replaces it");
    assert_eq!(
        copy_read(&db, id, 1500).map(|r| r.and_then(|r| r.primary_label())),
        Ok(Some(mark("corrected")))
    );
}

/// A reader whose snapshot predates the copy's revision, and a transaction
/// that writes the node's timeline itself, read the timeline, not the copy;
/// that transaction builds no copy from its own uncommitted state either,
/// and a fill from an older snapshot does not replace a copy of a newer
/// revision.
#[test]
fn a_copy_does_not_serve_a_reader_it_was_not_built_for() {
    let db = open();
    let id = NodeId::from_raw(61);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            1000,
            VersionState::new(&rec("a"), open_ended()),
            ENTITY,
        )
        .expect("v1");
    });
    let older = db.read();
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            id,
            3000,
            VersionState::new(&rec("b"), open_ended()),
            ENTITY,
        )
        .expect("v2");
    });
    assert!(fill_from(&db.read(), id, 1500));
    let budget = coordinode_core::budget::QueryBudget::new(1 << 20);
    assert!(matches!(
        super::copy::read(&older, 0, id, 1500, &mut budget.empty_charge()).expect("read"),
        super::copy::CopyRead::Miss
    ));
    assert!(
        !fill_from(&older, id, 1500),
        "an older snapshot does not replace the newer copy"
    );
    assert_eq!(
        copy_read(&db, id, 1500).map(|r| r.and_then(|r| r.primary_label())),
        Ok(Some(mark("a"))),
        "the newer copy still serves"
    );
    let mut writer = db.read();
    LocalNodeStore
        .put_temporal(
            &mut writer,
            0,
            id,
            1200,
            VersionState::new(&rec("c"), open_ended()),
            ENTITY,
        )
        .expect("staged");
    assert!(matches!(
        super::copy::read(&writer, 0, id, 1500, &mut budget.empty_charge()).expect("read"),
        super::copy::CopyRead::Miss
    ));
    assert!(
        !fill_from(&writer, id, 1300),
        "no copy is built from a transaction's own uncommitted state"
    );
    assert_eq!(
        copy_read(&db, id, 1300).map(|r| r.and_then(|r| r.primary_label())),
        Ok(Some(mark("a"))),
        "the committed copy is untouched"
    );
}

/// A fill never writes over an ordinary node's record, and a copy is no
/// ordinary record to the node store's readers.
#[test]
fn a_copy_is_no_ordinary_record() {
    let db = open();
    let plain = NodeId::from_raw(62);
    db.write(|s, t| s.put(t, 0, plain, &rec("plain")).expect("put"));
    let coverage = super::copy::Coverage {
        from: None,
        until: None,
        base: 0,
    };
    assert!(
        !super::copy::fill(
            &db.read(),
            0,
            plain,
            coverage,
            &rec("other"),
            super::copy::COPY_BUDGET,
            &coordinode_core::budget::QueryBudget::new(1 << 30),
        )
        .expect("fill"),
        "no revision of a plain node: nothing to copy"
    );
    assert_eq!(
        LocalNodeStore
            .get(&db.read(), 0, plain)
            .expect("get")
            .and_then(|r| r.primary_label()),
        Some(mark("plain")),
        "the ordinary record is untouched"
    );
    let temporal = NodeId::from_raw(63);
    db.write(|s, t| {
        s.put_temporal(
            t,
            0,
            temporal,
            0,
            VersionState::new(&rec("t"), open_ended()),
            ENTITY,
        )
        .expect("v1");
    });
    assert!(fill_from(&db.read(), temporal, 5));
    let read = db.read();
    assert!(
        LocalNodeStore
            .get(&read, 0, temporal)
            .expect("get")
            .is_none()
    );
    let ids: Vec<u64> = LocalNodeStore
        .scan_shard(&read, 0)
        .expect("scan")
        .into_iter()
        .map(|(id, _)| id.as_raw())
        .collect();
    assert_eq!(
        ids,
        vec![plain.as_raw()],
        "the copy is not a node of its own"
    );
}

/// A peek leaves the transaction's document deltas pending and does not show
/// them; a read shows them and stages the record whole. Both pay for what the
/// record holds, and a record that does not decode is told as such.
#[test]
fn a_peek_leaves_the_pending_deltas_a_read_applies() {
    use coordinode_core::budget::QueryBudget;
    use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
    use coordinode_core::graph::types::Value;
    let db = open();
    let id = NodeId::from_raw(9);
    let key = encode_node_key(0, id);
    let mut record = rec("Item");
    let list = |items: &[i64]| {
        let items = items.iter().map(|n| rmpv::Value::from(*n)).collect();
        let entry = (rmpv::Value::from("list"), rmpv::Value::Array(items));
        Value::Document(rmpv::Value::Map(vec![entry]))
    };
    record.set(1, list(&[1, 2]));
    db.write(|s, t| s.put(t, 0, id, &record).expect("put"));

    let mut t = db.read();
    let push = DocDelta::ArrayPush {
        target: PathTarget::PropField(1),
        path: vec!["list".into()],
        value: 3.into(),
    };
    LocalNodeStore
        .buffer_node_delta(&mut t, 0, id, push.encode().expect("encode"), None)
        .expect("stage");

    let budget = QueryBudget::new(1 << 20);
    let own = core::mem::size_of::<NodeRecord>() as u64;
    let mut paid = budget.empty_charge();
    let peeked = LocalNodeStore::peek_charged(&t, &key, &mut paid)
        .expect("peek")
        .expect("the node exists");
    assert_eq!(peeked.get(1), Some(&list(&[1, 2])));
    assert_eq!(paid.bytes(), peeked.held_bytes() - own);
    assert_eq!(t.node_deltas().len(), 1);

    let mut paid = budget.empty_charge();
    let read = LocalNodeStore::read_charged(&mut t, &key, &mut paid)
        .expect("read")
        .expect("the node exists");
    assert_eq!(read.get(1), Some(&list(&[1, 2, 3])));
    assert_eq!(paid.bytes(), read.held_bytes() - own);
    assert!(t.node_deltas().is_empty());
    assert!(t.buffered(Partition::Node, &key).is_some());

    let missing = encode_node_key(0, NodeId::from_raw(10));
    let mut paid = budget.empty_charge();
    let none = LocalNodeStore::read_charged(&mut t, &missing, &mut paid).expect("read");
    assert_eq!((none, paid.bytes()), (None, 0));

    t.put(Partition::Node, &key, &[0x91]).expect("a broken row");
    let broken = LocalNodeStore::peek_charged(&t, &key, &mut paid);
    assert!(
        matches!(broken, Err(StoreError::Decode { .. })),
        "{broken:?}"
    );
    t.put(Partition::Node, &key, &record.to_msgpack().expect("encode"))
        .expect("a sound row");
    t.push_node_delta(key.clone(), vec![0xff]).expect("stage");
    let broken = LocalNodeStore::read_charged(&mut t, &key, &mut paid);
    assert!(
        matches!(broken, Err(StoreError::Decode { .. })),
        "{broken:?}"
    );
}

/// Every reader of a transaction sees a record with the changes the
/// transaction has pending for it, in the order they were made, and leaves
/// them pending; a change of another record is not looked at. Bug prevented: a
/// reader decoded, changed and staged anew every record with a change
/// pending, whichever it was asked for.
#[test]
fn a_reader_applies_the_pending_deltas_of_what_it_reads() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
    use coordinode_core::graph::types::Value;
    let db = open();
    let [changed, plain, broken] = [9, 10, 11].map(NodeId::from_raw);
    let list = |items: &[i64]| {
        let items = items.iter().map(|n| rmpv::Value::from(*n)).collect();
        let entry = (rmpv::Value::from("list"), rmpv::Value::Array(items));
        Value::Document(rmpv::Value::Map(vec![entry]))
    };
    let mut record = rec("Item");
    record.set(1, list(&[1]));
    db.write(|s, t| {
        for id in [changed, plain, broken] {
            s.put(t, 0, id, &record).expect("put");
        }
    });

    let mut t = db.read();
    for item in [2, 3] {
        let push = DocDelta::ArrayPush {
            target: PathTarget::PropField(1),
            path: vec!["list".into()],
            value: item.into(),
        };
        LocalNodeStore
            .buffer_node_delta(&mut t, 0, changed, push.encode().expect("encode"), None)
            .expect("stage");
    }
    t.push_node_delta(encode_node_key(0, broken), vec![0xff])
        .expect("stage");

    let seen = |record: Option<NodeRecord>| record.and_then(|r| r.get(1).cloned());
    let (new, old) = (Some(list(&[1, 2, 3])), Some(list(&[1])));
    for (id, value) in [(changed, &new), (plain, &old)] {
        let got = LocalNodeStore.get(&t, 0, id).expect("get");
        assert_eq!(&seen(got), value);
    }
    let both = [plain, changed];
    let many = LocalNodeStore.get_many(&t, 0, &both).expect("get many");
    let many: Vec<_> = many.into_iter().map(seen).collect();
    assert_eq!(many, [old.clone(), new.clone()]);
    let budget = QueryBudget::new(1 << 20);
    let (many, charge) = LocalNodeStore
        .get_many_charged(&t, 0, &both, &budget)
        .expect("get many");
    let own = core::mem::size_of::<NodeRecord>() as u64;
    let heap: u64 = many.iter().flatten().map(|r| r.held_bytes() - own).sum();
    let slots = 2 * core::mem::size_of::<Option<NodeRecord>>() as u64;
    assert_eq!(charge.bytes(), slots + heap, "paid as changed");
    let many: Vec<_> = many.into_iter().map(seen).collect();
    assert_eq!(many, [old.clone(), new.clone()]);

    let mut paid = budget.empty_charge();
    let key = encode_node_key(0, changed);
    let mut read = LocalNodeStore::peek_charged(&t, &key, &mut paid)
        .expect("peek")
        .expect("the node exists");
    LocalNodeStore::apply_own_deltas(t.node_deltas(), &key, &mut read, &mut paid).expect("apply");
    assert_eq!(read.get(1), new.as_ref());
    assert_eq!(paid.bytes(), read.held_bytes() - own);
    // A record without changes is left, with its charge, as it is.
    let before = (read.clone(), paid.bytes());
    let other = encode_node_key(0, plain);
    LocalNodeStore::apply_own_deltas(t.node_deltas(), &other, &mut read, &mut paid)
        .expect("nothing to apply");
    assert_eq!((read, paid.bytes()), before);

    // Room for the record as stored, not for the changes.
    let narrow = QueryBudget::new(record.held_bytes() - own);
    let mut paid = narrow.reserve(record.held_bytes() - own).expect("within");
    let refused =
        LocalNodeStore::apply_own_deltas(t.node_deltas(), &key, &mut record.clone(), &mut paid);
    assert!(
        matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
        "{refused:?}"
    );
    assert_eq!(narrow.memory_peak(), narrow.memory_limit());

    let undecodable = LocalNodeStore.get(&t, 0, broken);
    assert!(
        matches!(undecodable, Err(StoreError::Decode { .. })),
        "{undecodable:?}"
    );
    assert_eq!(t.node_deltas().len(), 3, "all are pending still");
    for id in [changed, plain, broken] {
        assert!(
            t.buffered(Partition::Node, &encode_node_key(0, id))
                .is_none()
        );
    }
}

/// Reading an entry pays for the list its block is parsed into while it is
/// read, beside the block it keeps. Bug prevented: a block of many entries
/// was parsed into a list the budget never heard of.
#[test]
fn reading_a_block_pays_for_the_list_of_its_entries() {
    use coordinode_core::budget::QueryBudget;
    use coordinode_core::graph::node_history::{HistoryBlock, block_key_prefix};
    let db = open();
    let id = NodeId::from_raw(61);
    db.write(|s, t| {
        for from in 0..60 {
            let record = rec("v");
            let state = VersionState::new(&record, open_ended());
            s.put_temporal(t, 0, id, from, state, ENTITY).expect("put");
        }
    });
    let blocks: Vec<_> = db
        .engine
        .prefix_scan(Partition::NodeHistory, &block_key_prefix(0, id))
        .expect("scan")
        .map(|guard| guard.into_inner().expect("row").1)
        .collect();
    assert_eq!(blocks.len(), 1);
    let parsing = HistoryBlock::decode_takes(&blocks[0]) as u64;
    assert!(parsing > 60 * 8);

    let (key, value) = db
        .engine
        .prefix_scan(
            Partition::NodeHistory,
            &coordinode_core::graph::node::node_history_id_prefix(0, id),
        )
        .expect("scan")
        .map(|guard| guard.into_inner().expect("row"))
        .next()
        .expect("an assertion");
    let named = decode_node_history_key(&key).expect("an assertion key");
    let read = |budget: &QueryBudget| {
        let mut held = budget.empty_charge();
        let mut reader = super::history::BlockReader::new(&db.engine, db.engine.snapshot(), budget);
        reader
            .resolve(0, id, named.valid_from, named.commit, &value, &mut held)
            .map(|_| budget.memory_used())
    };
    let budget = QueryBudget::new(1 << 20);
    let kept = read(&budget).expect("read");
    assert!(kept > blocks[0].len() as u64);
    assert_eq!(budget.memory_used(), 0, "given back with the reader");
    assert!(budget.memory_peak() >= blocks[0].len() as u64 + parsing);

    // Room for the block, not for the list beside it.
    let refused = read(&QueryBudget::new(budget.memory_peak() - 1)).expect_err("no room");
    assert!(
        matches!(
            refused,
            StoreError::Budget(coordinode_core::budget::BudgetStop::Memory { .. })
        ),
        "{refused:?}"
    );
}

/// The nodes a page names are paid for as long as the caller keeps them, and
/// a page that names none pays nothing.
#[test]
fn a_page_of_nodes_is_paid_for_by_its_reader() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    const PAGE: usize = 256;
    let db = open();
    db.write(|s, t| {
        for node in 1..=3 {
            let record = rec("listed");
            let state = VersionState::new(&record, open_ended());
            s.put_temporal(t, 0, NodeId::from_raw(node), 1, state, ENTITY)
                .expect("put");
        }
    });
    let view = db.engine.snapshot();
    let list = |limit: u64, label: &str| {
        let budget = QueryBudget::new(limit);
        let mut page = budget.empty_charge();
        LocalNodeStore::temporal_nodes_of(&db.engine, view, 0, mark(label), None, PAGE, &mut page)
            .map(|(nodes, _)| {
                assert_eq!(
                    budget.memory_used(),
                    page.bytes(),
                    "the reads are given back"
                );
                (nodes.len(), nodes.capacity(), page.bytes())
            })
    };
    let bytes = (PAGE * core::mem::size_of::<NodeId>()) as u64;
    assert_eq!(list(1 << 20, "listed").expect("listed"), (3, PAGE, bytes));
    assert_eq!(list(1 << 20, "other").expect("none"), (0, 0, 0));
    let refused = list(bytes - 1, "listed").expect_err("no room");
    assert!(
        matches!(refused, StoreError::Budget(BudgetStop::Memory { .. })),
        "{refused:?}"
    );
}

/// A record read to be let go of keeps the bound of its decode charged, and
/// one that is kept settles for what it holds. A bound that does not fit
/// refuses before the decode, and a charge short of the record is reported as
/// the wrong bound it is, with nothing more taken.
#[test]
fn a_bounded_record_settles_for_what_it_holds() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use coordinode_core::graph::types::Value;
    let mut record = rec("Item");
    record.set(1, Value::String("text".repeat(100)));
    record.set(2, Value::Int(7));
    let bytes = record.to_msgpack().expect("encode");
    let bound = NodeRecord::decode_bound(&bytes).expect("bound") as u64;

    let budget = QueryBudget::new(bound);
    let mut paid = budget.empty_charge();
    let read = LocalNodeStore::decode_record_bounded(&bytes, &mut paid).expect("fits");
    assert_eq!(read, record);
    assert_eq!(paid.bytes(), bound);
    LocalNodeStore::settle_record(&read, &mut paid).expect("within the bound");
    let held = read.held_bytes() - core::mem::size_of::<NodeRecord>() as u64;
    assert!(held > 400, "{held}");
    assert_eq!((paid.bytes(), budget.memory_used()), (held, held));

    paid.shrink(1);
    let short = LocalNodeStore::settle_record(&read, &mut paid);
    assert!(matches!(short, Err(StoreError::Invariant(_))), "{short:?}");
    assert_eq!(budget.memory_used(), held - 1);

    let narrow = QueryBudget::new(bound - 1);
    let mut paid = narrow.empty_charge();
    let refused = LocalNodeStore::decode_record_bounded(&bytes, &mut paid);
    assert!(
        matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { requested, .. })) if requested == bound),
        "{refused:?}"
    );
    assert_eq!(paid.bytes(), 0);
}
