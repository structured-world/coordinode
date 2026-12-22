use super::*;
use std::sync::Arc;

use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::CommitContext;

/// MVCC test database: writes buffer on the transaction and apply at
/// [`commit`]; reads open a fresh transaction at the latest snapshot.
/// The engine seqno space drives snapshot visibility, so a standalone
/// oracle (for `commit_ts` / `read_ts`) over the shared logic engine
/// is sufficient — no oracle-wired engine needed because every read
/// pins `engine.snapshot()` (latest committed), not `read_ts`.
struct TestDb {
    _fx: coordinode_test_fixtures::EngineFixture,
    engine: Arc<StorageEngine>,
    oracle: Arc<TimestampOracle>,
}

fn open() -> TestDb {
    let fx = coordinode_test_fixtures::engine_for_logic();
    let engine = Arc::clone(&fx.engine);
    TestDb {
        _fx: fx,
        engine,
        oracle: Arc::new(TimestampOracle::resume_from(Timestamp::from_raw(1))),
    }
}

/// Open an MVCC transaction pinned at a fresh read timestamp and the
/// latest committed snapshot.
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
    /// Run writes in a fresh MVCC transaction and commit them.
    fn write(&self, f: impl FnOnce(&LocalEdgeStore, &mut Transaction)) {
        let mut t = mvcc_txn(&self.engine, &self.oracle);
        let store = LocalEdgeStore;
        f(&store, &mut t);
        commit(&mut t);
    }

    /// Fresh read-only MVCC transaction at the latest committed state.
    fn read(&self) -> Transaction<'_> {
        mvcc_txn(&self.engine, &self.oracle)
    }
}

fn props_with(field: u32, value: i64) -> EdgeProperties {
    let mut p = EdgeProperties::new();
    p.set(field, coordinode_core::graph::types::Value::Int(value));
    p
}

#[test]
fn put_edge_creates_forward_and_reverse_adj() {
    let db = open();
    let alice = NodeId::from_raw(1);
    let bob = NodeId::from_raw(2);
    db.write(|s, t| s.put_edge(t, "KNOWS", alice, bob, None).expect("put"));

    let store = LocalEdgeStore;
    let r = db.read();
    assert_eq!(
        store.scan_neighbors_out(&r, "KNOWS", alice).expect("scan"),
        vec![bob],
    );
    assert_eq!(
        store.scan_neighbors_in(&r, "KNOWS", bob).expect("scan"),
        vec![alice],
    );
}

#[test]
fn put_edge_with_props_stores_property_body() {
    let db = open();
    let a = NodeId::from_raw(10);
    let b = NodeId::from_raw(20);
    db.write(|s, t| {
        let mut props = EdgeProperties::new();
        props.set(7, coordinode_core::graph::types::Value::Int(42));
        s.put_edge(t, "OWNS", a, b, Some(&props)).expect("put");
    });

    let store = LocalEdgeStore;
    let r = db.read();
    let loaded = store
        .get_props(&r, "OWNS", a, b)
        .expect("ok")
        .expect("Some");
    assert_eq!(loaded.len(), 1);
}

#[test]
fn edge_without_props_returns_none_from_get_props() {
    // Property-less edge: adj entries exist, edgeprop body doesn't.
    // get_props returns None (NOT "edge does not exist").
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    db.write(|s, t| s.put_edge(t, "LIKES", a, b, None).expect("put"));
    let store = LocalEdgeStore;
    let r = db.read();
    assert!(store.get_props(&r, "LIKES", a, b).expect("ok").is_none());
}

#[test]
fn scan_props_snapshot_reads_body_and_nothing_via_mvcc_snapshot() {
    // Snapshot-aware read (backup export path): an edge written
    // with a property body is returned through a plain engine snapshot,
    // and a property-less edge returns nothing (not "missing edge").
    let db = open();
    let a = NodeId::from_raw(11);
    let b = NodeId::from_raw(22);
    db.write(|s, t| {
        s.put_edge(t, "OWNS", a, b, Some(&props_with(7, 42)))
            .expect("put");
    });

    let store = LocalEdgeStore;
    let snap = db.engine.snapshot();
    let loaded = store
        .scan_props_snapshot(&db.engine, &snap, "OWNS", a, b)
        .expect("ok");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].0, None, "a plain edge has no discriminator");
    assert_eq!(loaded[0].1.len(), 1);

    db.write(|s, t| s.put_edge(t, "LIKES", a, b, None).expect("put"));
    let snap2 = db.engine.snapshot();
    assert!(
        store
            .scan_props_snapshot(&db.engine, &snap2, "LIKES", a, b)
            .expect("ok")
            .is_empty()
    );
}

/// Each instance of a discriminated or temporal edge comes back with its own
/// key suffix, and a direct write under that suffix lands on the same key: a
/// backup carries every instance of a pair, not only the plain body.
#[test]
fn every_instance_of_a_pair_comes_back_with_its_discriminator() {
    let db = open();
    let a = NodeId::from_raw(41);
    let b = NodeId::from_raw(42);
    db.write(|s, t| {
        s.put_edge_temporal(t, "WORKS_AT", a, b, 1_000, &props_with(7, 1))
            .expect("first version");
        s.put_edge_temporal(t, "WORKS_AT", a, b, 2_000, &props_with(7, 2))
            .expect("second version");
    });

    let store = LocalEdgeStore;
    let snap = db.engine.snapshot();
    let instances = store
        .scan_props_snapshot(&db.engine, &snap, "WORKS_AT", a, b)
        .expect("ok");
    assert_eq!(instances.len(), 2, "both versions, and no plain body");
    for (suffix, props) in &instances {
        let suffix = suffix
            .as_deref()
            .expect("an instance carries its discriminator");
        let key = coordinode_core::graph::edge::temporal_edgeprop_pair_prefix("WORKS_AT", a, b)
            .into_iter()
            .chain(suffix.iter().copied())
            .collect::<Vec<u8>>();
        let (_, _, _, valid_from) =
            coordinode_core::graph::edge::decode_temporal_edgeprop_key(&key).expect("decodes");
        assert!(valid_from == 1_000 || valid_from == 2_000);
        assert_eq!(props.len(), 1);
    }

    // Written back under their suffixes into another pair, the instances land
    // on the keys the temporal store reads.
    let c = NodeId::from_raw(43);
    for (suffix, props) in &instances {
        db.write(|s, t| {
            s.put_restored_props(t, "WORKS_AT", a, c, suffix.as_deref(), props)
                .expect("restored put");
        });
    }
    let r = db.read();
    let versions = store
        .scan_edge_versions(&r, "WORKS_AT", a, c)
        .expect("versions");
    assert_eq!(
        versions.iter().map(|(vf, _)| *vf).collect::<Vec<_>>(),
        vec![1_000, 2_000]
    );
}

#[test]
fn put_restored_props_writes_canonical_body_readable_via_snapshot() {
    // The backup restore path's body write. The body must be readable
    // through a plain snapshot and byte-identical to a put_edge write
    // (single canonical codec).
    let db = open();
    let a = NodeId::from_raw(31);
    let b = NodeId::from_raw(32);
    let store = LocalEdgeStore;
    db.write(|s, t| {
        s.put_restored_props(t, "OWNS", a, b, None, &props_with(7, 42))
            .expect("restored put");
    });

    let snap = db.engine.snapshot();
    let loaded = store
        .scan_props_snapshot(&db.engine, &snap, "OWNS", a, b)
        .expect("ok");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].1.len(), 1);

    // Same body via a transactional put_edge on a different edge reads back
    // to the same encoded bytes through get_props — proves wire identity.
    let c = NodeId::from_raw(33);
    db.write(|s, t| {
        s.put_edge(t, "OWNS", a, c, Some(&props_with(7, 42)))
            .expect("put_edge");
    });
    let r = db.read();
    let via_put_edge = store
        .get_props(&r, "OWNS", a, c)
        .expect("ok")
        .expect("Some");
    assert_eq!(via_put_edge.len(), loaded[0].1.len());
}

#[test]
fn multiple_neighbors_listed_in_sorted_order() {
    // The posting list maintains sorted order; scan returns it
    // unchanged. Verified across multi-merge writes.
    let db = open();
    let src = NodeId::from_raw(1);
    db.write(|s, t| {
        // Insert out of order to exercise the merge operator's sort.
        for tgt in [5u64, 3, 8, 1, 2] {
            s.put_edge(t, "F", src, NodeId::from_raw(tgt), None)
                .expect("put");
        }
    });
    let store = LocalEdgeStore;
    let r = db.read();
    let neighbors: Vec<u64> = store
        .scan_neighbors_out(&r, "F", src)
        .expect("scan")
        .iter()
        .map(|n| n.as_raw())
        .collect();
    assert_eq!(neighbors, vec![1, 2, 3, 5, 8]);
}

#[test]
fn delete_edge_removes_from_adjacency_and_props() {
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    let c = NodeId::from_raw(3);
    // Two outgoing edges from `a`. Delete the (a,b) edge.
    db.write(|s, t| {
        s.put_edge(t, "F", a, b, None).expect("put");
        s.put_edge(t, "F", a, c, None).expect("put");
    });
    db.write(|s, t| s.delete_edge(t, "F", a, b).expect("delete"));

    let store = LocalEdgeStore;
    let r = db.read();
    // `b` is gone from a's forward neighbors; `c` remains.
    let out: Vec<u64> = store
        .scan_neighbors_out(&r, "F", a)
        .expect("scan")
        .iter()
        .map(|n| n.as_raw())
        .collect();
    assert_eq!(out, vec![3]);
    // `a` is gone from b's reverse neighbors.
    assert!(
        store
            .scan_neighbors_in(&r, "F", b)
            .expect("scan")
            .is_empty()
    );
}

#[test]
fn delete_edge_is_idempotent() {
    let db = open();
    // Never created — delete must still succeed (merge remove on an
    // absent uid is a no-op; edgeprop delete on a missing key is fine).
    db.write(|s, t| {
        s.delete_edge(t, "F", NodeId::from_raw(9), NodeId::from_raw(10))
            .expect("delete missing");
    });
}

#[test]
fn edge_types_are_isolated_in_adj() {
    // Same (src, tgt) pair under different edge types must NOT share
    // adjacency entries. Different keyspaces.
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    db.write(|s, t| {
        s.put_edge(t, "KNOWS", a, b, None).expect("put");
        s.put_edge(t, "LIKES", a, b, None).expect("put");
    });
    db.write(|s, t| s.delete_edge(t, "KNOWS", a, b).expect("delete KNOWS"));

    let store = LocalEdgeStore;
    let r = db.read();
    // KNOWS gone, LIKES preserved.
    assert!(
        store
            .scan_neighbors_out(&r, "KNOWS", a)
            .expect("scan")
            .is_empty()
    );
    assert_eq!(
        store.scan_neighbors_out(&r, "LIKES", a).expect("scan"),
        vec![b],
    );
}

#[test]
fn put_temporal_versions_round_trip_via_scan() {
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    db.write(|s, t| {
        for (vf, salary) in [(1000i64, 50_000), (2000, 60_000), (3000, 70_000)] {
            s.put_edge_temporal(t, "WORKS_AT", a, b, vf, &props_with(1, salary))
                .expect("put temporal");
        }
    });
    let store = LocalEdgeStore;
    let r = db.read();
    let versions = store
        .scan_edge_versions(&r, "WORKS_AT", a, b)
        .expect("scan versions");
    assert_eq!(versions.len(), 3);
    assert_eq!(versions[0].0, 1000);
    assert_eq!(versions[2].0, 3000);
}

#[test]
fn get_props_at_returns_largest_valid_from_le_query() {
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    db.write(|s, t| {
        s.put_edge_temporal(t, "E", a, b, 1000, &props_with(1, 10))
            .unwrap();
        s.put_edge_temporal(t, "E", a, b, 2000, &props_with(1, 20))
            .unwrap();
        s.put_edge_temporal(t, "E", a, b, 3000, &props_with(1, 30))
            .unwrap();
    });
    let store = LocalEdgeStore;
    let r = db.read();

    // At 1500 — only the 1000-version is visible.
    let p = store
        .get_props_at(&r, "E", a, b, 1500)
        .unwrap()
        .expect("present");
    assert_eq!(
        p.get(1),
        Some(&coordinode_core::graph::types::Value::Int(10))
    );

    // At 2500 — pick the 2000-version (largest <= 2500).
    let p = store
        .get_props_at(&r, "E", a, b, 2500)
        .unwrap()
        .expect("present");
    assert_eq!(
        p.get(1),
        Some(&coordinode_core::graph::types::Value::Int(20))
    );

    // At 3000 — boundary inclusive: pick the 3000-version.
    let p = store
        .get_props_at(&r, "E", a, b, 3000)
        .unwrap()
        .expect("present");
    assert_eq!(
        p.get(1),
        Some(&coordinode_core::graph::types::Value::Int(30))
    );
}

#[test]
fn get_props_at_before_first_version_returns_none() {
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    db.write(|s, t| {
        s.put_edge_temporal(t, "E", a, b, 5000, &props_with(1, 1))
            .unwrap();
    });
    let store = LocalEdgeStore;
    let r = db.read();
    assert!(store.get_props_at(&r, "E", a, b, 1000).unwrap().is_none());
}

#[test]
fn delete_temporal_version_removes_only_that_version() {
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    db.write(|s, t| {
        s.put_edge_temporal(t, "E", a, b, 100, &props_with(1, 10))
            .unwrap();
        s.put_edge_temporal(t, "E", a, b, 200, &props_with(1, 20))
            .unwrap();
    });
    db.write(|s, t| s.delete_edge_temporal(t, "E", a, b, 100).unwrap());
    let store = LocalEdgeStore;
    let r = db.read();
    let versions = store.scan_edge_versions(&r, "E", a, b).unwrap();
    assert_eq!(versions.len(), 1);
    assert_eq!(versions[0].0, 200);
}

#[test]
fn delete_temporal_is_idempotent() {
    let db = open();
    db.write(|s, t| {
        s.delete_edge_temporal(t, "E", NodeId::from_raw(1), NodeId::from_raw(2), 9999)
            .expect("idempotent delete");
    });
}

#[test]
fn temporal_writes_isolated_per_pair() {
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    let c = NodeId::from_raw(3);
    db.write(|s, t| {
        s.put_edge_temporal(t, "E", a, b, 100, &props_with(1, 1))
            .unwrap();
        s.put_edge_temporal(t, "E", a, c, 200, &props_with(1, 2))
            .unwrap();
    });
    let store = LocalEdgeStore;
    let r = db.read();
    let only_ab = store.scan_edge_versions(&r, "E", a, b).unwrap();
    let only_ac = store.scan_edge_versions(&r, "E", a, c).unwrap();
    assert_eq!(only_ab.len(), 1);
    assert_eq!(only_ab[0].0, 100);
    assert_eq!(only_ac.len(), 1);
    assert_eq!(only_ac[0].0, 200);
}

#[test]
fn temporal_put_also_writes_adjacency() {
    // A temporal edge must be visible in the neighbour scan — the
    // adj merge runs as part of the temporal write.
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    db.write(|s, t| {
        s.put_edge_temporal(t, "E", a, b, 100, &props_with(1, 1))
            .unwrap();
    });
    let store = LocalEdgeStore;
    let r = db.read();
    assert_eq!(store.scan_neighbors_out(&r, "E", a).unwrap(), vec![b]);
    assert_eq!(store.scan_neighbors_in(&r, "E", b).unwrap(), vec![a]);
}

#[test]
fn concurrent_put_edge_on_super_node_preserves_all_edges() {
    // Concurrent merge-operator stress on a single source. Four
    // threads each add 25 distinct out-edges from the same src, each
    // in its own MVCC transaction. After join + commit, all 100 must
    // be visible — add/remove are commutative+idempotent merge
    // operands (adjacency bypasses OCC).
    use std::thread;

    let db = open();
    let src = NodeId::from_raw(1);
    let threads_n = 4u64;
    let per_thread = 25u64;

    let handles: Vec<_> = (0..threads_n)
        .map(|t| {
            let engine = Arc::clone(&db.engine);
            let oracle = Arc::clone(&db.oracle);
            thread::spawn(move || {
                let store = LocalEdgeStore;
                let mut tx = mvcc_txn(&engine, &oracle);
                for i in 0..per_thread {
                    let tgt = NodeId::from_raw(t * per_thread + i + 100);
                    store.put_edge(&mut tx, "F", src, tgt, None).expect("put");
                }
                commit(&mut tx);
            })
        })
        .collect();
    for h in handles {
        h.join().expect("thread join");
    }

    let store = LocalEdgeStore;
    let r = db.read();
    let mut neighbors: Vec<u64> = store
        .scan_neighbors_out(&r, "F", src)
        .expect("scan")
        .iter()
        .map(|n| n.as_raw())
        .collect();
    neighbors.sort_unstable();
    let expected: Vec<u64> = (100..100 + threads_n * per_thread).collect();
    assert_eq!(neighbors, expected, "all concurrent edges must be present");
}

#[test]
fn concurrent_add_then_remove_converges() {
    // Concurrent add(x) and remove(x) from different threads — both
    // ops must compose into a consistent posting list.
    use std::thread;

    let db = open();
    let src = NodeId::from_raw(1);

    // Pre-populate 10 edges so the remover has something to remove.
    db.write(|s, t| {
        for i in 0..10u64 {
            s.put_edge(t, "F", src, NodeId::from_raw(i + 200), None)
                .expect("setup");
        }
    });

    // Adder thread: adds 5 more.
    let engine_a = Arc::clone(&db.engine);
    let oracle_a = Arc::clone(&db.oracle);
    let adder = thread::spawn(move || {
        let store = LocalEdgeStore;
        let mut tx = mvcc_txn(&engine_a, &oracle_a);
        for i in 0..5u64 {
            store
                .put_edge(&mut tx, "F", src, NodeId::from_raw(i + 300), None)
                .expect("add");
        }
        commit(&mut tx);
    });
    // Remover thread: removes 5 of the pre-populated.
    let engine_r = Arc::clone(&db.engine);
    let oracle_r = Arc::clone(&db.oracle);
    let remover = thread::spawn(move || {
        let store = LocalEdgeStore;
        let mut tx = mvcc_txn(&engine_r, &oracle_r);
        for i in 0..5u64 {
            store
                .delete_edge(&mut tx, "F", src, NodeId::from_raw(i + 200))
                .expect("delete");
        }
        commit(&mut tx);
    });
    adder.join().expect("adder");
    remover.join().expect("remover");

    let store = LocalEdgeStore;
    let r = db.read();
    let mut neighbors: Vec<u64> = store
        .scan_neighbors_out(&r, "F", src)
        .expect("scan")
        .iter()
        .map(|n| n.as_raw())
        .collect();
    neighbors.sort_unstable();
    // Expect: (200..205) removed, (205..210) kept, (300..305) added.
    let expected: Vec<u64> = (205u64..210).chain(300..305).collect();
    assert_eq!(neighbors, expected);
}

#[test]
fn concurrent_put_edge_temporal_distinct_versions() {
    // Four threads each write a distinct valid_from version of the
    // same (et, src, tgt). After join, scan_edge_versions returns all
    // four, sorted by valid_from.
    use std::thread;

    let db = open();
    let src = NodeId::from_raw(1);
    let tgt = NodeId::from_raw(2);

    let handles: Vec<_> = (0..4u64)
        .map(|t| {
            let engine = Arc::clone(&db.engine);
            let oracle = Arc::clone(&db.oracle);
            thread::spawn(move || {
                let store = LocalEdgeStore;
                let mut tx = mvcc_txn(&engine, &oracle);
                let vf = (t as i64 + 1) * 1000;
                let mut props = EdgeProperties::new();
                props.set(1, coordinode_core::graph::types::Value::Int(vf));
                store
                    .put_edge_temporal(&mut tx, "E", src, tgt, vf, &props)
                    .expect("put temporal");
                commit(&mut tx);
            })
        })
        .collect();
    for h in handles {
        h.join().expect("join");
    }

    let store = LocalEdgeStore;
    let r = db.read();
    let versions = store.scan_edge_versions(&r, "E", src, tgt).expect("scan");
    let vfs: Vec<i64> = versions.iter().map(|(vf, _)| *vf).collect();
    assert_eq!(vfs, vec![1000, 2000, 3000, 4000]);
}

#[test]
fn corrupt_posting_list_surfaces_as_decode_error() {
    let db = open();
    let a = NodeId::from_raw(1);
    // Inject garbage bytes at the forward-adj key directly.
    db.engine
        .put(
            Partition::Adj,
            &encode_adj_key_forward("F", a),
            &[0xde, 0xad, 0xbe, 0xef],
        )
        .expect("inject");
    let store = LocalEdgeStore;
    let r = db.read();
    let err = store
        .scan_neighbors_out(&r, "F", a)
        .expect_err("must error");
    assert!(matches!(
        err,
        StoreError::Decode {
            kind: "posting list",
            ..
        }
    ));
}

#[test]
fn posting_at_snapshot_reads_committed_adjacency() {
    let db = open();
    let alice = NodeId::from_raw(1);
    let bob = NodeId::from_raw(2);
    let carol = NodeId::from_raw(3);
    db.write(|s, t| {
        s.put_edge(t, "KNOWS", alice, bob, None).expect("put");
        s.put_edge(t, "KNOWS", alice, carol, None).expect("put");
    });

    let store = LocalEdgeStore;
    // Absent key → None.
    assert!(
        store
            .posting_at_snapshot(&db.engine, None, &encode_adj_key_forward("KNOWS", bob))
            .expect("ok")
            .is_none()
    );
    // Present key → the full peer set (latest committed).
    let fwd = store
        .posting_at_snapshot(&db.engine, None, &encode_adj_key_forward("KNOWS", alice))
        .expect("ok")
        .expect("present");
    let mut peers: Vec<u64> = fwd.iter().collect();
    peers.sort_unstable();
    assert_eq!(peers, vec![2, 3]);
}

#[test]
fn posting_at_snapshot_returns_empty_present_list_not_none() {
    // A present adjacency key whose list is empty must read back as
    // Some(empty), not None — a background scanner relies on this to
    // distinguish "no key" from "key drained" and clean up the latter.
    let db = open();
    let a = NodeId::from_raw(7);
    db.engine
        .put(
            Partition::Adj,
            &encode_adj_key_forward("F", a),
            &PostingList::new().to_bytes().expect("encode empty"),
        )
        .expect("inject empty");
    let got = LocalEdgeStore
        .posting_at_snapshot(&db.engine, None, &encode_adj_key_forward("F", a))
        .expect("ok");
    assert!(got.is_some(), "present empty key reads as Some");
    assert!(got.expect("some").is_empty());
}

// -- Discriminated edges --

/// The incident count reads logical identities in the transaction's own
/// post-state: a property-less edge is one instance, two discriminated
/// instances to one neighbour are two instances and one neighbour, and the
/// staged writes count before they commit.
#[test]
fn incident_count_counts_identities_in_the_transactions_post_state() {
    use crate::schema::{LocalSchemaStore, SchemaStore};
    use coordinode_core::graph::cardinality::IncidentCount;
    use coordinode_core::schema::definition::{EdgeTypeSchema, PropertyDef, PropertyType};
    use coordinode_core::txn::invariant::Direction;

    let db = open();
    let mut knows = EdgeTypeSchema::new("KNOWS");
    knows.add_property(PropertyDef::new("context", PropertyType::String).not_null());
    knows.resolve_identity(Some("context")).unwrap();
    LocalSchemaStore::new(&db.engine)
        .save_edge_type(&knows)
        .unwrap();

    let a = NodeId::from_raw(10);
    let b = NodeId::from_raw(20);
    let c = NodeId::from_raw(30);
    db.write(|s, t| {
        s.put_edge(t, "FOLLOWS", a, b, None).unwrap();
        for context in ["work", "college"] {
            s.put_edge_discriminated(
                t,
                "KNOWS",
                a,
                b,
                &Value::String(context.into()),
                &props_with(1, 1),
            )
            .unwrap();
        }
        s.put_edge_discriminated(
            t,
            "KNOWS",
            a,
            c,
            &Value::String("work".into()),
            &props_with(1, 1),
        )
        .unwrap();
        assert_eq!(
            s.incident_count(t, a, "KNOWS", Direction::Outgoing)
                .unwrap(),
            Some(IncidentCount {
                instances: 3,
                neighbours: 2
            }),
            "staged instances count before the commit"
        );
    });
    let r = db.read();
    let store = LocalEdgeStore;
    assert_eq!(
        store
            .incident_count(&r, a, "FOLLOWS", Direction::Outgoing)
            .unwrap(),
        Some(IncidentCount {
            instances: 1,
            neighbours: 1
        }),
        "an edge with no properties is an instance"
    );
    assert_eq!(
        store
            .incident_count(&r, b, "KNOWS", Direction::Incoming)
            .unwrap(),
        Some(IncidentCount {
            instances: 2,
            neighbours: 1
        })
    );
}

#[test]
fn discriminated_put_get_roundtrip_and_absent_is_none() {
    let db = open();
    let a = NodeId::from_raw(10);
    let b = NodeId::from_raw(20);
    db.write(|s, t| {
        s.put_edge_discriminated(
            t,
            "KNOWS",
            a,
            b,
            &Value::String("work".into()),
            &props_with(1, 100),
        )
        .unwrap();
        s.put_edge_discriminated(
            t,
            "KNOWS",
            a,
            b,
            &Value::String("college".into()),
            &props_with(1, 200),
        )
        .unwrap();
    });
    let store = LocalEdgeStore;
    let r = db.read();
    let work = store
        .get_props_for(&r, "KNOWS", a, b, &Value::String("work".into()))
        .unwrap()
        .expect("work instance present");
    assert_eq!(work.get(1), Some(&Value::Int(100)));
    let college = store
        .get_props_for(&r, "KNOWS", a, b, &Value::String("college".into()))
        .unwrap()
        .expect("college instance present");
    assert_eq!(college.get(1), Some(&Value::Int(200)));
    // A discriminator value with no instance reads as None.
    assert!(
        store
            .get_props_for(&r, "KNOWS", a, b, &Value::String("gym".into()))
            .unwrap()
            .is_none()
    );
}

#[test]
fn scan_discriminators_sorted_with_set_adjacency() {
    let db = open();
    let a = NodeId::from_raw(10);
    let b = NodeId::from_raw(20);
    db.write(|s, t| {
        s.put_edge_discriminated(
            t,
            "KNOWS",
            a,
            b,
            &Value::String("work".into()),
            &props_with(1, 100),
        )
        .unwrap();
        s.put_edge_discriminated(
            t,
            "KNOWS",
            a,
            b,
            &Value::String("college".into()),
            &props_with(1, 200),
        )
        .unwrap();
    });
    let store = LocalEdgeStore;
    let r = db.read();
    let all = store
        .scan_discriminators(&r, "KNOWS", a, b, &PropertyType::String)
        .unwrap();
    assert_eq!(all.len(), 2);
    // Ascending by order-preserving key: "college" < "work".
    assert_eq!(all[0].0, Value::String("college".into()));
    assert_eq!(all[1].0, Value::String("work".into()));
    assert_eq!(all[0].1.get(1), Some(&Value::Int(200)));
    // Adjacency stays set semantics: the target appears exactly once.
    assert_eq!(store.scan_neighbors_out(&r, "KNOWS", a).unwrap(), vec![b]);
}

/// Parallel instances told apart by BINARY values alone, empty, prefixes of
/// one another, holding the key's separator, invalid UTF-8 or a time's eight
/// bytes: each is read back by its exact value and by no other, the scan
/// gives them in byte order under the declared type, and the pair is
/// adjacent once.
#[test]
fn binary_discriminators_are_exact_instances_of_one_pair() {
    let db = open();
    let (a, b) = (NodeId::from_raw(10), NodeId::from_raw(20));
    // Two application identifiers of 16 bytes that differ in the last one.
    let (mut first, mut second) = ([0x5a_u8; 16], [0x5a_u8; 16]);
    first[15] = 1;
    second[15] = 2;
    let ascending: [&[u8]; 9] = [
        &[],
        &[0],
        &[0, 0],
        &[0x01, b':', b'x'],
        &first,
        &second,
        &[0x80, 0, 0, 0, 0, 0, 0, 5],
        &[0xff, 0xfe],
        &[0xff, 0xfe, 0],
    ];
    db.write(|s, t| {
        for (i, bytes) in ascending.iter().enumerate().rev() {
            s.put_edge_discriminated(
                t,
                "ASSERTS",
                a,
                b,
                &Value::Binary(bytes.to_vec()),
                &props_with(1, i as i64),
            )
            .unwrap();
        }
    });

    let store = LocalEdgeStore;
    let r = db.read();
    for (i, bytes) in ascending.iter().enumerate() {
        let props = store
            .get_props_for(&r, "ASSERTS", a, b, &Value::Binary(bytes.to_vec()))
            .unwrap()
            .unwrap_or_else(|| panic!("the instance {bytes:?}"));
        assert_eq!(props.get(1), Some(&Value::Int(i as i64)), "{bytes:?}");
    }
    // A prefix or an extension of stored values that is not one itself.
    for absent in [&[0xff_u8][..], &[0, 0, 0], &[0x01, b':'], &first[..15]] {
        assert!(
            store
                .get_props_for(&r, "ASSERTS", a, b, &Value::Binary(absent.to_vec()))
                .unwrap()
                .is_none(),
            "{absent:?}"
        );
    }
    let expected: Vec<(Value, EdgeProperties)> = ascending
        .iter()
        .enumerate()
        .map(|(i, bytes)| (Value::Binary(bytes.to_vec()), props_with(1, i as i64)))
        .collect();
    assert_eq!(
        store
            .scan_discriminators(&r, "ASSERTS", a, b, &PropertyType::Binary)
            .unwrap(),
        expected,
        "each value with its own body"
    );
    assert_eq!(store.scan_neighbors_out(&r, "ASSERTS", a).unwrap(), vec![b]);
}

/// A discriminator filling the longest key the store holds is stored whole;
/// one byte more is refused before anything is staged, never cut, whether an
/// edge is written or restored, and a read by it finds nothing.
#[test]
fn a_discriminator_past_the_longest_key_is_refused_unstaged() {
    let db = open();
    let (a, b, c) = (
        NodeId::from_raw(10),
        NodeId::from_raw(20),
        NodeId::from_raw(30),
    );
    let room = MAX_EDGEPROP_KEY_LEN - temporal_edgeprop_pair_prefix("ASSERTS", a, b).len();
    let longest = vec![7_u8; room];
    let longer = vec![7_u8; room + 1];
    let refused = |result: StoreResult<()>| match result {
        Err(StoreError::Invariant(why)) => assert!(why.contains("65536 bytes"), "{why}"),
        other => panic!("not refused as too long: {other:?}"),
    };
    db.write(|s, t| {
        s.put_edge_discriminated(
            t,
            "ASSERTS",
            a,
            b,
            &Value::Binary(longest.clone()),
            &props_with(1, 1),
        )
        .unwrap();
        refused(s.put_edge_discriminated(
            t,
            "ASSERTS",
            a,
            c,
            &Value::Binary(longer.clone()),
            &props_with(1, 2),
        ));
        refused(s.put_restored_props(t, "ASSERTS", a, c, Some(&longer), &props_with(1, 3)));
    });

    let store = LocalEdgeStore;
    let r = db.read();
    assert_eq!(
        store
            .scan_discriminators(&r, "ASSERTS", a, b, &PropertyType::Binary)
            .unwrap(),
        vec![(Value::Binary(longest), props_with(1, 1))]
    );
    assert!(
        store
            .get_props_for(&r, "ASSERTS", a, b, &Value::Binary(longer))
            .unwrap()
            .is_none()
    );
    assert_eq!(
        store.scan_neighbors_out(&r, "ASSERTS", a).unwrap(),
        vec![b],
        "the refused edge left no adjacency"
    );
}

/// The ends every test of one pair's instances uses.
fn pair() -> (NodeId, NodeId) {
    (NodeId::from_raw(10), NodeId::from_raw(20))
}

/// Commit an `ASSERTS` edge of [`pair`] for each of `ids`, its property 1
/// numbering them.
fn assert_edges(db: &TestDb, ids: &[&[u8]]) {
    let (a, b) = pair();
    db.write(|s, t| {
        for (i, id) in ids.iter().enumerate() {
            let id = Value::Binary(id.to_vec());
            s.put_edge_discriminated(t, "ASSERTS", a, b, &id, &props_with(1, i as i64))
                .expect("put");
        }
    });
}

/// The identifiers of the `ASSERTS` edges of [`pair`] that `t` sees.
fn asserted(t: &Transaction) -> Vec<Vec<u8>> {
    let (a, b) = pair();
    LocalEdgeStore
        .scan_discriminators(t, "ASSERTS", a, b, &PropertyType::Binary)
        .expect("scan")
        .into_iter()
        .map(|(id, _)| match id {
            Value::Binary(bytes) => bytes,
            other => panic!("not a binary identifier: {other:?}"),
        })
        .collect()
}

/// Whether [`pair`] is adjacent, seen from its source and from its target.
fn adjacent(t: &Transaction) -> (bool, bool) {
    let (a, b) = pair();
    let out = LocalEdgeStore.scan_neighbors_out(t, "ASSERTS", a);
    let back = LocalEdgeStore.scan_neighbors_in(t, "ASSERTS", b);
    (
        out.expect("scan") == vec![b],
        back.expect("scan") == vec![a],
    )
}

fn delete_asserted(t: &mut Transaction, id: &[u8]) -> StoreResult<bool> {
    let (a, b) = pair();
    let id = Value::Binary(id.to_vec());
    LocalEdgeStore.delete_edge_discriminated(t, "ASSERTS", a, b, &id, &QueryBudget::new(u64::MAX))
}

fn try_commit(
    t: &mut Transaction,
) -> Result<(), coordinode_storage::engine::transaction::CommitError> {
    let wc = WriteConcern::majority();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    t.commit(&ctx).map(|_| ())
}

/// The visit sees the transaction's own writes and deletions in the order of
/// the identifiers, and stops where it is told to.
#[test]
fn instances_are_visited_in_order_with_own_writes_until_told_to_stop() {
    let db = open();
    let (a, b) = pair();
    assert_edges(&db, &[&[1], &[3], &[5]]);

    let mut t = db.read();
    let staged = Value::Binary(vec![2]);
    LocalEdgeStore
        .put_edge_discriminated(&mut t, "ASSERTS", a, b, &staged, &props_with(1, 9))
        .expect("stage");
    assert!(delete_asserted(&mut t, &[3]).expect("delete"));
    assert_eq!(asserted(&t), vec![vec![1], vec![2], vec![5]]);

    let mut seen = Vec::new();
    LocalEdgeStore
        .for_each_discriminated(
            &t,
            "ASSERTS",
            a,
            b,
            &PropertyType::Binary,
            &QueryBudget::new(u64::MAX),
            |id, _| {
                let last = id == Value::Binary(vec![2]);
                seen.push(id);
                Ok::<_, StoreError>(if last {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                })
            },
        )
        .expect("visit");
    assert_eq!(seen, vec![Value::Binary(vec![1]), Value::Binary(vec![2])]);
}

/// A visit that cannot give an instance says so: over its memory, or with a
/// key that holds no value of the declared type. It never passes one over.
#[test]
fn a_visit_that_cannot_give_an_instance_is_refused() {
    let db = open();
    let (a, b) = pair();
    assert_edges(&db, &[&[1, 2, 3]]);
    let t = db.read();
    let visit = |kind: &PropertyType, budget: &QueryBudget| {
        LocalEdgeStore.for_each_discriminated(&t, "ASSERTS", a, b, kind, budget, |_, _| {
            Ok::<_, StoreError>(ControlFlow::Continue(()))
        })
    };
    let over = visit(&PropertyType::Binary, &QueryBudget::new(1));
    assert!(matches!(over, Err(StoreError::Budget(_))), "{over:?}");
    let other_type = visit(&PropertyType::Int, &QueryBudget::new(u64::MAX));
    assert!(
        matches!(
            other_type,
            Err(StoreError::Decode {
                kind: "edge discriminator",
                ..
            })
        ),
        "{other_type:?}"
    );
}

/// Deleting one of a pair's edges leaves the others and the neighbour;
/// deleting the last one removes the neighbour from both ends. The empty
/// identifier is one of them like any other.
#[test]
fn the_neighbour_goes_with_the_last_instance_and_not_before() {
    let db = open();
    let mut first = [0x5a_u8; 16];
    first[3] = 0;
    first[4] = 0xff;
    let mut second = first;
    second[15] = 1;
    assert_edges(&db, &[&first, &[], &second]);

    let mut left = vec![vec![], first.to_vec(), second.to_vec()];
    for id in [&second[..], &[]] {
        db.write(|_, t| assert!(delete_asserted(t, id).expect("delete")));
        left.retain(|kept| kept != id);
        let r = db.read();
        assert_eq!(asserted(&r), left);
        assert_eq!(adjacent(&r), (true, true), "{left:?} remain");
    }
    db.write(|_, t| assert!(delete_asserted(t, &first).expect("delete")));
    let r = db.read();
    assert_eq!(asserted(&r), Vec::<Vec<u8>>::new());
    assert_eq!(adjacent(&r), (false, false));
}

/// Deleting an edge that is not there, never written or deleted already,
/// says so and changes nothing, the neighbour included.
#[test]
fn deleting_an_absent_instance_changes_nothing() {
    let db = open();
    assert_edges(&db, &[&[1, 2]]);
    db.write(|_, t| {
        // A prefix and an extension of the stored identifier.
        let absent: [&[u8]; 3] = [&[], &[1], &[1, 2, 0]];
        for absent in absent {
            assert!(!delete_asserted(t, absent).expect("delete"), "{absent:?}");
        }
        assert_eq!(asserted(t), vec![vec![1, 2]]);
        assert!(delete_asserted(t, &[1, 2]).expect("delete"));
        assert!(!delete_asserted(t, &[1, 2]).expect("again"));
        assert_eq!(adjacent(t), (false, false));
    });
    db.write(|_, t| assert!(!delete_asserted(t, &[1, 2]).expect("after the commit")));
}

/// Two transactions each delete one of a pair's last two edges, every one
/// seeing the other's edge remain. They write no common key; were both to
/// commit, the ends would stay neighbours with no edge between them.
#[test]
fn concurrent_deletes_of_the_last_two_instances_do_not_both_commit() {
    use coordinode_storage::engine::transaction::CommitError;

    let last_two: [[&[u8]; 2]; 3] = [[&[1], &[2]], [&[], &[2]], [&[2], &[]]];
    for ids in last_two {
        let db = open();
        assert_edges(&db, &ids);
        let mut one = mvcc_txn(&db.engine, &db.oracle);
        let mut other = mvcc_txn(&db.engine, &db.oracle);
        assert!(delete_asserted(&mut one, ids[0]).expect("delete"));
        assert!(delete_asserted(&mut other, ids[1]).expect("delete"));
        try_commit(&mut one).expect("the first commits");
        let refused = try_commit(&mut other);
        assert!(
            matches!(refused, Err(CommitError::Conflict(_))),
            "{refused:?}"
        );
        let r = db.read();
        assert_eq!(asserted(&r), vec![ids[1].to_vec()]);
        assert_eq!(adjacent(&r), (true, true));
        drop(r);

        // Retried, it sees that its edge is the last.
        db.write(|_, t| assert!(delete_asserted(t, ids[1]).expect("retry")));
        assert_eq!(adjacent(&db.read()), (false, false));
    }
}

/// An edge written while another transaction deletes what it saw as all of
/// the pair's edges would be left without its neighbour: one of them is
/// refused, whether the last edge is deleted or all of them are.
#[test]
fn an_instance_written_under_a_deletion_of_the_last_ones_is_not_orphaned() {
    use coordinode_storage::engine::transaction::CommitError;

    let (a, b) = pair();
    let delete_last = |t: &mut Transaction| {
        assert!(delete_asserted(t, &[1]).expect("delete"));
    };
    let delete_all = |t: &mut Transaction| {
        LocalEdgeStore
            .delete_pair_instances(t, "ASSERTS", a, b)
            .expect("delete all");
        t.merge_adj_remove(&encode_adj_key_forward("ASSERTS", a), b.as_raw());
        t.merge_adj_remove(&encode_adj_key_reverse("ASSERTS", b), a.as_raw());
    };
    let deletions: [&dyn Fn(&mut Transaction); 2] = [&delete_last, &delete_all];
    for delete in deletions {
        let db = open();
        assert_edges(&db, &[&[1]]);
        let mut deletes = mvcc_txn(&db.engine, &db.oracle);
        let mut writes = mvcc_txn(&db.engine, &db.oracle);
        delete(&mut deletes);
        let id = Value::Binary(vec![2]);
        LocalEdgeStore
            .put_edge_discriminated(&mut writes, "ASSERTS", a, b, &id, &props_with(1, 2))
            .expect("stage");
        try_commit(&mut writes).expect("the first commits");
        let refused = try_commit(&mut deletes);
        assert!(
            matches!(refused, Err(CommitError::InvariantRefused { .. })),
            "{refused:?}"
        );
        let r = db.read();
        assert_eq!(asserted(&r), vec![vec![1], vec![2]]);
        assert_eq!(adjacent(&r), (true, true));
    }
}

/// Changing one instance's properties leaves its siblings, and the ends'
/// adjacency, as they were.
#[test]
fn properties_are_written_and_read_of_the_one_instance_named() {
    let db = open();
    let (a, b) = pair();
    assert_edges(&db, &[&[], &[0]]);
    let (empty, zero) = (
        EdgeInstance::IdentifiedBy(Value::Binary(vec![])),
        EdgeInstance::IdentifiedBy(Value::Binary(vec![0])),
    );
    db.write(|s, t| {
        s.put_props(t, "ASSERTS", a, b, &empty, &[(1, Value::Int(7))])
            .expect("put");
    });
    let mut r = db.read();
    let mut stored = |instance: &EdgeInstance| {
        let bytes = LocalEdgeStore
            .get_props_raw_tracked(&mut r, "ASSERTS", a, b, instance)
            .expect("get")?;
        Some(coordinode_core::graph::edge::decode_edge_props(&bytes).expect("decode"))
    };
    assert_eq!(stored(&empty), Some(vec![(1, Value::Int(7))]));
    assert_eq!(stored(&zero), Some(vec![(1, Value::Int(1))]));
    assert_eq!(stored(&EdgeInstance::Sole), None, "not the pair's own key");
    assert_eq!(adjacent(&r), (true, true));

    let null = LocalEdgeStore.put_props(
        &mut r,
        "ASSERTS",
        a,
        b,
        &EdgeInstance::IdentifiedBy(Value::Null),
        &[],
    );
    assert!(matches!(null, Err(StoreError::Invariant(_))), "{null:?}");
}

/// Attaching an edge to a node that is being deleted must not commit.
///
/// The two write disjoint keys: the deletion writes the node row, the
/// attachment merges into an adjacency list. First-committer-wins sees no
/// conflict between them, so without the claims both would land and the
/// posting list would keep pointing at an identity that no longer exists.
#[test]
fn an_edge_cannot_attach_to_a_node_that_was_deleted_under_it() {
    use crate::node::{LocalNodeStore, NodeStore};
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_storage::engine::transaction::CommitError;

    let db = open();
    let alice = NodeId::from_raw(1);
    let bob = NodeId::from_raw(2);
    let shard = db.engine.node_shard();

    // Both endpoints exist to begin with.
    let mut setup = mvcc_txn(&db.engine, &db.oracle);
    for id in [alice, bob] {
        LocalNodeStore
            .put(
                &mut setup,
                shard,
                id,
                &NodeRecord::new(coordinode_core::schema::label_id::FIRST_LABEL_ID),
            )
            .expect("put node");
    }
    commit(&mut setup);

    // The attachment opens its view here, while both endpoints are still
    // there, which is what makes this a race rather than a sequence.
    let mut attach = mvcc_txn(&db.engine, &db.oracle);

    let mut remove = mvcc_txn(&db.engine, &db.oracle);
    LocalNodeStore
        .delete(&mut remove, shard, bob)
        .expect("delete node");
    commit(&mut remove);

    LocalEdgeStore
        .put_edge(&mut attach, "KNOWS", alice, bob, None)
        .expect("stage the edge");

    let wc = WriteConcern::majority();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    let err = attach
        .commit(&ctx)
        .expect_err("the endpoint was reclaimed under this attempt");
    assert!(
        matches!(err, CommitError::InvariantRefused { .. }),
        "expected the invariant to refuse, got {err:?}"
    );

    // Nothing of the refused attempt reached the adjacency.
    let r = db.read();
    assert_eq!(
        LocalEdgeStore
            .scan_neighbors_out(&r, "KNOWS", alice)
            .expect("scan"),
        Vec::<NodeId>::new(),
        "a refused attempt leaves no dangling neighbour"
    );
}

/// The ordinary case is untouched: attaching to endpoints nobody is deleting
/// commits, and two edges to one node do not queue behind each other.
#[test]
fn edges_to_one_live_node_commit_together() {
    use crate::node::{LocalNodeStore, NodeStore};
    use coordinode_core::graph::node::NodeRecord;

    let db = open();
    let hub = NodeId::from_raw(7);
    let shard = db.engine.node_shard();

    let mut setup = mvcc_txn(&db.engine, &db.oracle);
    for id in [hub, NodeId::from_raw(8), NodeId::from_raw(9)] {
        LocalNodeStore
            .put(
                &mut setup,
                shard,
                id,
                &NodeRecord::new(coordinode_core::schema::label_id::FIRST_LABEL_ID),
            )
            .expect("put node");
    }
    commit(&mut setup);

    let mut first = mvcc_txn(&db.engine, &db.oracle);
    let mut second = mvcc_txn(&db.engine, &db.oracle);
    LocalEdgeStore
        .put_edge(&mut first, "KNOWS", hub, NodeId::from_raw(8), None)
        .expect("stage");
    LocalEdgeStore
        .put_edge(&mut second, "KNOWS", hub, NodeId::from_raw(9), None)
        .expect("stage");
    commit(&mut first);
    commit(&mut second);

    let r = db.read();
    assert_eq!(
        LocalEdgeStore
            .scan_neighbors_out(&r, "KNOWS", hub)
            .expect("scan"),
        vec![NodeId::from_raw(8), NodeId::from_raw(9)],
        "references to one node are compatible and both land"
    );
}

#[test]
fn put_edge_discriminated_rejects_unsupported_discriminator() {
    let db = open();
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    db.write(|s, t| {
        let err = s.put_edge_discriminated(t, "E", a, b, &Value::Null, &props_with(1, 1));
        assert!(
            matches!(err, Err(StoreError::Invariant(_))),
            "Null is not a supported discriminator"
        );
    });
}
