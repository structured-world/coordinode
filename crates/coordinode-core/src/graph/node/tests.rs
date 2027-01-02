use super::*;

// -- NodeId tests --

#[test]
fn node_id_roundtrip() {
    let id = NodeId::from_raw(42);
    assert_eq!(id.as_raw(), 42);
}

#[test]
fn node_id_ordering() {
    let a = NodeId::from_raw(1);
    let b = NodeId::from_raw(2);
    assert!(a < b);
}

#[test]
fn node_id_display() {
    let id = NodeId::from_raw(99);
    assert_eq!(format!("{id}"), "node:99");
}

// -- NodeIdAllocator tests --

#[test]
fn allocator_starts_from_one() {
    let alloc = NodeIdAllocator::new(0);
    assert_eq!(alloc.next(None).expect("id").as_raw(), 1);
    assert_eq!(alloc.next(None).expect("id").as_raw(), 2);
}

#[test]
fn allocator_resume() {
    let alloc = NodeIdAllocator::resume_from(NodeId::from_raw(100));
    assert_eq!(alloc.next(None).expect("id").as_raw(), 101);
}

#[test]
fn allocator_concurrent() {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    let alloc = Arc::new(NodeIdAllocator::new(0));
    let mut handles = Vec::new();

    for _ in 0..8 {
        let alloc = Arc::clone(&alloc);
        handles.push(std::thread::spawn(move || {
            (0..500)
                .map(|_| alloc.next(None).expect("id").as_raw())
                .collect::<Vec<_>>()
        }));
    }

    let mut all: BTreeSet<u64> = BTreeSet::new();
    for h in handles {
        for id in h.join().expect("thread panicked") {
            assert!(all.insert(id), "duplicate ID: {id}");
        }
    }
    assert_eq!(all.len(), 4000);
}

/// Grants leases of `size` sequences, each `gap` past the previous one's
/// ceiling (as if other members had taken the ranges in between), and records
/// them; refuses once `refuse` is set.
struct TestReserver {
    size: u64,
    gap: u64,
    next_base: std::sync::Mutex<u64>,
    granted: std::sync::Mutex<Vec<IdLease>>,
    refuse: std::sync::atomic::AtomicBool,
}

impl TestReserver {
    fn new(size: u64, gap: u64) -> Self {
        Self {
            size,
            gap,
            next_base: std::sync::Mutex::new(0),
            granted: std::sync::Mutex::new(Vec::new()),
            refuse: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn granted(&self) -> Vec<IdLease> {
        self.granted.lock().expect("lock").clone()
    }
}

impl IdLeaseReserver for TestReserver {
    fn reserve(&self, _stop: Option<&crate::budget::QueryBudget>) -> Result<IdLease, IdLeaseError> {
        if self.refuse.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(IdLeaseError::NotGranted("not the leader".into()));
        }
        let mut next_base = self.next_base.lock().expect("lock");
        let lease = IdLease {
            base: *next_base,
            ceiling: *next_base + self.size,
        };
        *next_base = lease.ceiling + self.gap;
        self.granted.lock().expect("lock").push(lease);
        Ok(lease)
    }
}

/// A leased allocator holds nothing until the first draw, which takes a lease
/// and hands out its sequences in order; the next lease need not follow the
/// previous one, and draws continue from its base.
#[test]
fn leased_allocator_draws_only_inside_granted_leases() {
    let reserver = std::sync::Arc::new(TestReserver::new(3, 100));
    let alloc = NodeIdAllocator::leased(0, reserver.clone());
    assert!(reserver.granted().is_empty(), "no lease before a draw");

    let ids: Vec<u64> = (0..7)
        .map(|_| alloc.next(None).expect("id").sequence())
        .collect();
    assert_eq!(ids, [1, 2, 3, 104, 105, 106, 207]);
    assert_eq!(reserver.granted().len(), 3);
}

/// The hint of a leased allocator is carried in every identifier.
#[test]
fn leased_allocator_carries_its_hint() {
    let reserver = std::sync::Arc::new(TestReserver::new(10, 0));
    let alloc = NodeIdAllocator::leased(7, reserver);
    let id = alloc.next(None).expect("id");
    assert_eq!(id.origin_shard_hint(), 7);
    assert_eq!(id.sequence(), 1);
}

/// A lease the log does not grant fails the draw instead of handing out a
/// sequence no lease covers.
#[test]
fn leased_allocator_fails_when_no_lease_is_granted() {
    let reserver = std::sync::Arc::new(TestReserver::new(2, 0));
    let alloc = NodeIdAllocator::leased(0, reserver.clone());
    reserver
        .refuse
        .store(true, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        alloc.next(None),
        Err(IdLeaseError::NotGranted("not the leader".into()))
    );

    // Once a lease is granted again the draws resume inside it.
    reserver
        .refuse
        .store(false, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(alloc.next(None).expect("id").sequence(), 1);
}

/// A reserver answering with an empty or out-of-space range is refused.
#[test]
fn leased_allocator_rejects_an_invalid_lease() {
    struct Broken(IdLease);
    impl IdLeaseReserver for Broken {
        fn reserve(
            &self,
            _stop: Option<&crate::budget::QueryBudget>,
        ) -> Result<IdLease, IdLeaseError> {
            Ok(self.0)
        }
    }
    for lease in [
        IdLease {
            base: 5,
            ceiling: 5,
        },
        IdLease {
            base: 0,
            ceiling: NODE_ID_MAX_SEQUENCE + 1,
        },
    ] {
        let alloc = NodeIdAllocator::leased(0, std::sync::Arc::new(Broken(lease)));
        assert_eq!(
            alloc.next(None),
            Err(IdLeaseError::InvalidLease {
                base: lease.base,
                ceiling: lease.ceiling,
            })
        );
    }
}

/// Many threads drawing through many lease changes never share an
/// identifier, and every identifier lies inside a lease that was granted.
/// Small leases force the changes to race with the draws.
#[test]
fn leased_allocator_concurrent_draws_across_lease_changes() {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    let reserver = Arc::new(TestReserver::new(7, 13));
    let alloc = Arc::new(NodeIdAllocator::leased(0, reserver.clone()));
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let alloc = Arc::clone(&alloc);
            std::thread::spawn(move || {
                (0..2_000)
                    .map(|_| alloc.next(None).expect("id").sequence())
                    .collect::<Vec<_>>()
            })
        })
        .collect();

    let mut all = BTreeSet::new();
    for handle in handles {
        for id in handle.join().expect("thread panicked") {
            assert!(all.insert(id), "duplicate id {id}");
        }
    }
    assert_eq!(all.len(), 16_000);
    let granted = reserver.granted();
    for id in &all {
        assert!(
            granted
                .iter()
                .any(|lease| lease.base < *id && *id <= lease.ceiling),
            "id {id} lies in no granted lease"
        );
    }
}

// -- u20/u44 layout tests --

#[test]
fn node_id_compose_extracts_hint_and_sequence() {
    let id = NodeId::compose(42, 1_000_000);
    assert_eq!(id.origin_shard_hint(), 42);
    assert_eq!(id.sequence(), 1_000_000);
}

#[test]
fn node_id_compose_handles_max_hint() {
    let id = NodeId::compose(NODE_ID_MAX_HINT, 1);
    assert_eq!(id.origin_shard_hint(), NODE_ID_MAX_HINT);
    assert_eq!(id.sequence(), 1);
}

#[test]
fn node_id_compose_handles_max_sequence() {
    let id = NodeId::compose(0, NODE_ID_MAX_SEQUENCE);
    assert_eq!(id.origin_shard_hint(), 0);
    assert_eq!(id.sequence(), NODE_ID_MAX_SEQUENCE);
}

#[test]
#[should_panic(expected = "shard_hint")]
fn node_id_compose_panics_on_oversized_hint() {
    NodeId::compose(NODE_ID_MAX_HINT + 1, 0);
}

#[test]
#[should_panic(expected = "sequence")]
fn node_id_compose_panics_on_oversized_sequence() {
    NodeId::compose(0, NODE_ID_MAX_SEQUENCE + 1);
}

#[test]
fn allocator_ce_default_uses_hint_zero() {
    let alloc = NodeIdAllocator::new(0);
    assert_eq!(alloc.shard_hint(), 0);
    let id = alloc.next(None).expect("id");
    assert_eq!(id.origin_shard_hint(), 0);
    assert_eq!(id.sequence(), 1);
}

#[test]
fn allocator_ee_hint_carried_in_emitted_ids() {
    let alloc = NodeIdAllocator::new(42);
    let id1 = alloc.next(None).expect("id");
    let id2 = alloc.next(None).expect("id");
    assert_eq!(id1.origin_shard_hint(), 42);
    assert_eq!(id2.origin_shard_hint(), 42);
    assert_eq!(id1.sequence(), 1);
    assert_eq!(id2.sequence(), 2);
}

#[test]
fn allocator_resume_from_preserves_hint() {
    let persisted = NodeId::compose(7, 1000);
    let alloc = NodeIdAllocator::resume_from(persisted);
    assert_eq!(alloc.shard_hint(), 7);
    let next = alloc.next(None).expect("id");
    assert_eq!(next.origin_shard_hint(), 7);
    assert_eq!(next.sequence(), 1001);
}

/// The last sequence of the space is handed out; past it the allocator
/// refuses rather than let sequence bits leak into the hint and route the
/// node to a phantom shard. It keeps refusing: a draw that overran the space
/// must not come back as a small sequence.
#[test]
fn allocator_refuses_past_the_end_of_the_sequence_space() {
    let alloc = NodeIdAllocator::resume_from(NodeId::compose(3, NODE_ID_MAX_SEQUENCE - 1));
    assert_eq!(
        alloc.next(None).expect("the last sequence").sequence(),
        NODE_ID_MAX_SEQUENCE
    );
    for _ in 0..3 {
        assert_eq!(
            alloc.next(None),
            Err(IdLeaseError::Exhausted { shard_hint: 3 })
        );
    }
}

#[test]
fn element_id_rejects_too_long_string() {
    // 14 chars — must be rejected (canonical is exactly 13).
    assert!(NodeId::from_element_id("0000000000000X").is_none());
}

#[test]
fn element_id_rejects_one_char_short() {
    // 12 chars — must be rejected.
    assert!(NodeId::from_element_id("000000000000").is_none());
}

#[test]
fn element_id_roundtrips_extreme_combined() {
    // Both fields at their respective maxima — exercises the bit-packing
    // boundary between sequence and hint windows simultaneously.
    let id = NodeId::compose(NODE_ID_MAX_HINT, NODE_ID_MAX_SEQUENCE);
    let s = id.to_element_id();
    assert_eq!(s.len(), 13);
    assert_eq!(NodeId::from_element_id(&s), Some(id));
    assert_eq!(id.origin_shard_hint(), NODE_ID_MAX_HINT);
    assert_eq!(id.sequence(), NODE_ID_MAX_SEQUENCE);
}

// -- elementId base32 encoding tests --

#[test]
fn element_id_roundtrips_zero() {
    let id = NodeId::from_raw(0);
    let s = id.to_element_id();
    assert_eq!(s.len(), 13);
    assert_eq!(NodeId::from_element_id(&s), Some(id));
}

#[test]
fn element_id_roundtrips_max() {
    let id = NodeId::from_raw(u64::MAX);
    let s = id.to_element_id();
    assert_eq!(s.len(), 13);
    assert_eq!(NodeId::from_element_id(&s), Some(id));
}

#[test]
fn element_id_roundtrips_composed_id() {
    let id = NodeId::compose(NODE_ID_MAX_HINT, NODE_ID_MAX_SEQUENCE);
    let s = id.to_element_id();
    let decoded = NodeId::from_element_id(&s).expect("decode");
    assert_eq!(decoded.origin_shard_hint(), NODE_ID_MAX_HINT);
    assert_eq!(decoded.sequence(), NODE_ID_MAX_SEQUENCE);
}

#[test]
fn element_id_within_shard_is_time_sortable() {
    // Within one shard, growing sequence ⇒ growing elementId string.
    let early = NodeId::compose(5, 1).to_element_id();
    let later = NodeId::compose(5, 1_000_000).to_element_id();
    assert!(early < later, "expected {early} < {later}");
}

#[test]
fn element_id_rejects_invalid_input() {
    assert!(NodeId::from_element_id("").is_none());
    assert!(NodeId::from_element_id("TOO_SHORT").is_none());
    assert!(NodeId::from_element_id("INVALID!CHARS").is_none()); // 13 chars but '!' invalid
}

#[test]
fn element_id_normalises_crockford_aliases() {
    // I/L → 1 and O → 0 per Crockford spec.
    let canonical = NodeId::compose(0, 1).to_element_id();
    let with_alias_l = canonical.replace('1', "L");
    let with_alias_i = canonical.replace('1', "I");
    let with_alias_o = canonical.replace('0', "O");
    assert_eq!(
        NodeId::from_element_id(&with_alias_l),
        Some(NodeId::compose(0, 1))
    );
    assert_eq!(
        NodeId::from_element_id(&with_alias_i),
        Some(NodeId::compose(0, 1))
    );
    assert_eq!(
        NodeId::from_element_id(&with_alias_o),
        Some(NodeId::compose(0, 1))
    );
}

// -- Key encoding tests --

#[test]
fn encode_decode_key_roundtrip() {
    let shard = 42u16;
    let id = NodeId::from_raw(12345);
    let key = encode_node_key(shard, id);
    let (dec_shard, dec_id) = decode_node_key(&key).expect("decode failed");
    assert_eq!(dec_shard, shard);
    assert_eq!(dec_id, id);
}

#[test]
fn key_ordering_within_shard() {
    let k1 = encode_node_key(1, NodeId::from_raw(100));
    let k2 = encode_node_key(1, NodeId::from_raw(200));
    assert!(k1 < k2, "keys should sort by node_id within shard");
}

#[test]
fn key_ordering_across_shards() {
    let k1 = encode_node_key(1, NodeId::from_raw(999));
    let k2 = encode_node_key(2, NodeId::from_raw(1));
    assert!(k1 < k2, "shard 1 keys should sort before shard 2");
}

#[test]
fn decode_invalid_key() {
    assert!(decode_node_key(b"").is_none());
    assert!(decode_node_key(b"short").is_none());
    assert!(decode_node_key(b"wrong:prefix12345678").is_none());
}

#[test]
fn key_starts_with_prefix() {
    let key = encode_node_key(0, NodeId::from_raw(1));
    assert!(key.starts_with(b"node:"));
}

// -- NodeRecord tests --

/// Label ids the tests below store; their names live in a catalog these
/// tests do not need.
const USER: LabelId = label(1);
const ADMIN: LabelId = label(2);
const GUEST: LabelId = label(3);

/// The id `raw`, evaluated at compile time: every `raw` used is nonzero.
const fn label(raw: u32) -> LabelId {
    match LabelId::new(raw) {
        Some(id) => id,
        None => unreachable!(),
    }
}

#[test]
fn record_new() {
    let rec = NodeRecord::new(USER);
    assert_eq!(rec.primary_label(), Some(USER));
    assert_eq!(rec.labels, vec![USER]);
    assert!(rec.props.is_empty());
}

#[test]
fn record_with_labels() {
    let rec = NodeRecord::with_labels(vec![USER, ADMIN]);
    assert_eq!(rec.primary_label(), Some(USER));
    assert!(rec.stores_label(USER));
    assert!(rec.stores_label(ADMIN));
    assert!(!rec.stores_label(GUEST));
}

#[test]
fn record_add_remove_label() {
    let mut rec = NodeRecord::new(USER);
    rec.add_label(ADMIN);
    assert!(rec.stores_label(ADMIN));
    assert_eq!(rec.labels.len(), 2);

    // Duplicate add is no-op
    rec.add_label(ADMIN);
    assert_eq!(rec.labels.len(), 2);

    // Remove label
    assert!(rec.remove_label(ADMIN));
    assert!(!rec.stores_label(ADMIN));
    assert_eq!(rec.labels.len(), 1);

    // Remove non-existent label
    assert!(!rec.remove_label(GUEST));
}

#[test]
fn record_without_labels() {
    let rec = NodeRecord::with_labels(Vec::new());
    assert!(rec.labels.is_empty());
    assert_eq!(rec.primary_label(), None);
}

/// A record stores label ids, not names: a label renamed or dropped and
/// recreated in the catalog never changes what an existing record means,
/// and each label costs a byte or two whatever its name.
#[test]
fn record_stores_label_ids() {
    let rec = NodeRecord::with_labels(vec![USER, label(300)]);
    let decoded: rmpv::Value =
        rmpv::decode::read_value(&mut rec.to_msgpack().expect("encode").as_slice())
            .expect("valid msgpack");
    let fields = decoded.as_array().expect("record is an array of fields");
    assert_eq!(
        fields[0],
        rmpv::Value::Array(vec![rmpv::Value::from(1u32), rmpv::Value::from(300u32)])
    );
}

#[test]
fn record_set_get_remove() {
    let mut rec = NodeRecord::new(USER);
    rec.set(1, PropertyValue::String("Alice".into()));
    rec.set(2, PropertyValue::Int(30));

    assert_eq!(rec.get(1), Some(&PropertyValue::String("Alice".into())));
    assert_eq!(rec.get(2), Some(&PropertyValue::Int(30)));
    assert_eq!(rec.get(99), None);

    let removed = rec.remove(1);
    assert_eq!(removed, Some(PropertyValue::String("Alice".into())));
    assert_eq!(rec.get(1), None);
}

#[test]
fn record_msgpack_roundtrip() {
    let mut rec = NodeRecord::new(USER);
    rec.set(1, PropertyValue::String("Inception".into()));
    rec.set(2, PropertyValue::Int(2010));
    rec.set(3, PropertyValue::Float(8.8));
    rec.set(4, PropertyValue::Bool(true));
    rec.set(5, PropertyValue::Null);
    rec.set(6, PropertyValue::Binary(vec![0xDE, 0xAD]));
    rec.set(
        7,
        PropertyValue::Array(vec![
            PropertyValue::Int(1),
            PropertyValue::String("two".into()),
        ]),
    );

    let bytes = rec.to_msgpack().expect("serialize failed");
    let restored = NodeRecord::from_msgpack(&bytes).expect("deserialize failed");
    assert_eq!(rec, restored);
}

#[test]
fn record_empty_props_roundtrip() {
    let rec = NodeRecord::new(USER);
    let bytes = rec.to_msgpack().expect("serialize");
    let restored = NodeRecord::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(rec, restored);
}

#[test]
fn record_msgpack_is_compact() {
    let mut rec = NodeRecord::new(USER);
    // With interned IDs (u32 keys), the MessagePack output should be
    // significantly smaller than using string field names
    rec.set(1, PropertyValue::String("Alice".into()));
    rec.set(2, PropertyValue::Int(30));

    let bytes = rec.to_msgpack().expect("serialize");
    // MessagePack with integer keys should be quite compact
    assert!(
        bytes.len() < 50,
        "encoded size {} should be < 50",
        bytes.len()
    );
}

// -- extra overflow map --

#[test]
fn extra_set_and_get() {
    let mut rec = NodeRecord::new(USER);
    rec.set_extra("ad_hoc", PropertyValue::String("value".into()));
    assert_eq!(
        rec.get_extra("ad_hoc"),
        Some(&PropertyValue::String("value".into()))
    );
    assert!(rec.get_extra("missing").is_none());
}

#[test]
fn extra_none_by_default() {
    let rec = NodeRecord::new(USER);
    assert!(rec.extra.is_none());
    assert!(rec.get_extra("anything").is_none());
}

#[test]
fn extra_roundtrip_msgpack() {
    let mut rec = NodeRecord::new(USER);
    rec.set(1, PropertyValue::String("declared".into()));
    rec.set_extra("dynamic_key", PropertyValue::Int(42));
    rec.set_extra("another", PropertyValue::Bool(true));

    let bytes = rec.to_msgpack().expect("serialize");
    let decoded = NodeRecord::from_msgpack(&bytes).expect("deserialize");

    assert_eq!(
        decoded.props.get(&1),
        Some(&PropertyValue::String("declared".into()))
    );
    assert_eq!(
        decoded.get_extra("dynamic_key"),
        Some(&PropertyValue::Int(42))
    );
    assert_eq!(
        decoded.get_extra("another"),
        Some(&PropertyValue::Bool(true))
    );
}

#[test]
fn extra_none_skipped_in_serialization() {
    // NodeRecord without extra should be backward compatible
    let mut rec = NodeRecord::new(USER);
    rec.set(1, PropertyValue::String("Alice".into()));
    let bytes = rec.to_msgpack().expect("serialize");

    // Should deserialize even without extra field (serde default)
    let decoded = NodeRecord::from_msgpack(&bytes).expect("deserialize");
    assert!(decoded.extra.is_none());
}

#[test]
fn backward_compat_roundtrip_without_extra() {
    // NodeRecord without extra should roundtrip cleanly.
    // This verifies backward compat with old format (no extra field).
    let rec = NodeRecord::new(USER);
    let bytes = rec.to_msgpack().expect("serialize");
    let decoded = NodeRecord::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(rec, decoded);
}

// ─── temporal node key encoding ──────────────────────────────────────

#[test]
fn temporal_node_key_roundtrip() {
    let nid = NodeId(0x0123_4567_89ab_cdef);
    let key = encode_temporal_node_key(42, nid, 1577836800000);
    // 5 + 2 + 1 + 8 + 1 + 8 = 25
    assert_eq!(key.len(), 25);
    let (shard, decoded_nid, vf) =
        decode_temporal_node_key(&key).expect("temporal key must decode");
    assert_eq!(shard, 42);
    assert_eq!(decoded_nid, nid);
    assert_eq!(vf, 1577836800000);
}

#[test]
fn temporal_node_key_versions_sort_chronologically() {
    // Two versions of the same node, different valid_from. Lexicographic
    // byte order over keys must match numeric order over valid_from.
    let nid = NodeId(100);
    let k_early = encode_temporal_node_key(0, nid, 1000);
    let k_late = encode_temporal_node_key(0, nid, 2000);
    assert!(
        k_early < k_late,
        "earlier valid_from must sort before later"
    );

    // Negative valid_from (pre-epoch) must sort before positive.
    let k_neg = encode_temporal_node_key(0, nid, -1);
    let k_zero = encode_temporal_node_key(0, nid, 0);
    assert!(k_neg < k_zero, "negative valid_from must sort first");
    assert!(k_zero < k_early);
}

#[test]
fn temporal_node_id_prefix_is_proper_prefix() {
    // The prefix must be a strict prefix of every per-version key for
    // the same (shard, node_id), and not match any other node_id's keys.
    let prefix = temporal_node_id_prefix(7, NodeId(42));
    // 5 + 2 + 1 + 8 + 1 = 17
    assert_eq!(prefix.len(), 17);

    let k_v1 = encode_temporal_node_key(7, NodeId(42), 100);
    let k_v2 = encode_temporal_node_key(7, NodeId(42), 200);
    let k_other = encode_temporal_node_key(7, NodeId(43), 100);

    assert!(k_v1.starts_with(&prefix));
    assert!(k_v2.starts_with(&prefix));
    assert!(!k_other.starts_with(&prefix));
}

#[test]
fn temporal_node_key_disjoint_from_non_temporal() {
    // The 16-byte non-temporal key and the 25-byte temporal key must
    // never alias — `decode_node_key` rejects the temporal form and
    // `decode_temporal_node_key` rejects the non-temporal form.
    let nid = NodeId(99);
    let non_temp = encode_node_key(5, nid);
    let temp = encode_temporal_node_key(5, nid, 100);

    assert_eq!(non_temp.len(), 16);
    assert_eq!(temp.len(), 25);
    assert!(decode_node_key(&non_temp).is_some());
    assert!(
        decode_node_key(&temp).is_none(),
        "decode_node_key must reject temporal key"
    );
    assert!(decode_temporal_node_key(&temp).is_some());
    assert!(
        decode_temporal_node_key(&non_temp).is_none(),
        "decode_temporal_node_key must reject non-temporal key"
    );
}

/// A write to either key form names its node: a reader that follows writes
/// by key misses no temporal version.
#[test]
fn either_key_form_names_its_node() {
    let nid = NodeId(99);
    assert_eq!(
        decode_written_node(&encode_node_key(5, nid)),
        Some((5, nid))
    );
    assert_eq!(
        decode_written_node(&encode_temporal_node_key(5, nid, -100)),
        Some((5, nid))
    );
    assert_eq!(decode_written_node(b"node:xx"), None);
    assert_eq!(decode_written_node(&encode_node_key(5, nid)[..15]), None);
}

/// An assertion's key decodes to the identity it was written with, sorts
/// assertions of one node by valid start (negative ones first) then commit,
/// and no other key, a node row's included, decodes as one.
#[test]
fn assertion_keys_identify_and_order_assertions() {
    let nid = NodeId(7);
    let key = |valid_from: i64, commit: u64| {
        let mut key = encode_node_history_prefix(3, nid, valid_from);
        key.extend_from_slice(&commit.to_be_bytes());
        key
    };
    assert_eq!(
        decode_node_history_key(&key(-5, 9)),
        Some(AssertionId {
            shard_id: 3,
            node_id: nid,
            valid_from: -5,
            commit: 9,
        })
    );
    let mut keys = [key(10, 2), key(-5, 9), key(10, 1), key(-5, 3)];
    keys.sort();
    let order: Vec<_> = keys
        .iter()
        .map(|k| decode_node_history_key(k).map(|a| (a.valid_from, a.commit)))
        .collect();
    assert_eq!(
        order,
        [Some((-5, 3)), Some((-5, 9)), Some((10, 1)), Some((10, 2))]
    );
    assert!(key(0, 1).starts_with(&node_history_id_prefix(3, nid)));
    assert!(key(0, 1).starts_with(&node_history_shard_prefix(3)));
    assert_eq!(decode_node_history_key(&key(0, 1)[..28]), None);
    assert_eq!(
        decode_node_history_key(&encode_temporal_node_key(3, nid, 0)),
        None
    );
}

/// The bounds a record carries come from the fields named for them: an
/// integer or timestamp end, and a deletion mark only when it is `true`.
#[test]
fn version_bounds_read_the_named_fields() {
    let mut record = NodeRecord::new(crate::schema::label_id::FIRST_LABEL_ID);
    assert_eq!(
        VersionBounds::of(&record, Some(1), Some(2)),
        VersionBounds::default()
    );
    record.set(1, PropertyValue::Timestamp(40));
    record.set(2, PropertyValue::Bool(true));
    assert_eq!(
        VersionBounds::of(&record, Some(1), Some(2)),
        VersionBounds {
            valid_to: Some(40),
            deleted: true,
        }
    );
    assert_eq!(
        VersionBounds::of(&record, None, None),
        VersionBounds::default(),
        "fields no record carries"
    );
    record.set(1, PropertyValue::String("soon".into()));
    record.set(2, PropertyValue::Bool(false));
    assert_eq!(
        VersionBounds::of(&record, Some(1), Some(2)),
        VersionBounds::default()
    );
}

/// Valid spans are half open: `[a, b)` and `[b, c)` share no instant, one
/// instant more does, an ordinary owner's span meets every nonempty one,
/// an empty span meets none, and a deletion holds no span at all.
#[test]
fn valid_spans_meet_only_where_an_instant_is_shared() {
    let span = |from, to| ValidSpan { from, to };
    let (a, b, c) = (10, 20, 30);
    assert!(!span(Some(a), Some(b)).overlaps(&span(Some(b), Some(c))));
    assert!(!span(Some(b), None).overlaps(&span(Some(a), Some(b))));
    assert!(span(Some(a), Some(b + 1)).overlaps(&span(Some(b), Some(c))));
    assert!(
        span(Some(c), None).overlaps(&span(Some(a), None)),
        "two open ends"
    );
    assert!(ValidSpan::ALWAYS.overlaps(&span(Some(c), Some(c + 1))));
    assert!(
        !ValidSpan::ALWAYS.overlaps(&span(Some(b), Some(b))),
        "an empty span holds no instant"
    );
    assert_eq!(
        ValidSpan::of_version(
            a,
            VersionBounds {
                valid_to: Some(b),
                deleted: false
            }
        ),
        Some(span(Some(a), Some(b)))
    );
    assert_eq!(
        ValidSpan::of_version(
            a,
            VersionBounds {
                valid_to: None,
                deleted: true
            }
        ),
        None,
        "a deletion holds nothing"
    );
}

#[test]
fn node_write_key_picks_correct_form() {
    let nid = NodeId(42);
    let non_temp = node_write_key(3, nid, None);
    let temp = node_write_key(3, nid, Some(1234));
    assert_eq!(non_temp, encode_node_key(3, nid));
    assert_eq!(temp, encode_temporal_node_key(3, nid, 1234));
}

/// Equal records must encode to equal bytes. Properties live in hash maps
/// whose iteration order differs between instances, so an encoder that walks
/// the map as it lies makes two members compacting the same data disagree by
/// checksum, and a byte scrub between replicas report damage that is not
/// there. Here the same properties are inserted in opposite orders into maps
/// of different capacity, which gives them different iteration orders.
#[test]
fn equal_records_encode_to_equal_bytes() {
    let mut forward = NodeRecord::new(USER);
    let mut backward = NodeRecord::new(USER);
    backward.props.reserve(256);
    for id in 0..32u32 {
        forward.set(id, PropertyValue::Int(i64::from(id)));
        forward.set_extra(format!("extra_{id}"), PropertyValue::Int(i64::from(id)));
    }
    for id in (0..32u32).rev() {
        backward.set(id, PropertyValue::Int(i64::from(id)));
        backward.set_extra(format!("extra_{id}"), PropertyValue::Int(i64::from(id)));
    }
    assert_eq!(forward, backward);

    let bytes = forward.to_msgpack().expect("encode");
    assert_eq!(bytes, backward.to_msgpack().expect("encode"));
    // Canonical and still an ordinary map: it decodes to the same record.
    assert_eq!(NodeRecord::from_msgpack(&bytes).expect("decode"), forward);
}

/// The canonical order is ascending field id for interned properties and
/// ascending name for the overflow map, the same rule the edge property
/// codec uses, so the bytes are fixed and not merely stable per build.
#[test]
fn record_properties_encode_in_ascending_key_order() {
    let mut record = NodeRecord::new(USER);
    for id in [7u32, 1, 300, 42] {
        record.set(id, PropertyValue::Bool(true));
    }
    for name in ["zeta", "alpha", "mid"] {
        record.set_extra(name, PropertyValue::Bool(true));
    }

    let decoded: rmpv::Value =
        rmpv::decode::read_value(&mut record.to_msgpack().expect("encode").as_slice())
            .expect("valid msgpack");
    // Compact struct encoding: [labels, props, extra].
    let fields = decoded.as_array().expect("record is an array of fields");
    let keys_of = |index: usize| -> Vec<rmpv::Value> {
        fields[index]
            .as_map()
            .expect("a property map")
            .iter()
            .map(|(k, _)| k.clone())
            .collect()
    };
    assert_eq!(
        keys_of(1),
        [1u32, 7, 42, 300].map(rmpv::Value::from).to_vec()
    );
    assert_eq!(
        keys_of(2),
        ["alpha", "mid", "zeta"].map(rmpv::Value::from).to_vec()
    );
}

/// The labels of a stored record read without its properties, in every
/// stored form: bare, behind the full-record prefix, with or without the
/// overflow map. A document delta is no record and is refused.
#[test]
fn labels_read_without_the_properties() {
    let mut record = NodeRecord::with_labels(vec![USER, ADMIN]);
    record.set(1, crate::graph::types::Value::Blob(vec![7; 100_000]));
    let bare = record.to_msgpack().expect("encode");
    assert_eq!(
        NodeRecord::labels_from_msgpack(&bare).expect("labels"),
        [USER, ADMIN]
    );
    let mut prefixed = vec![crate::graph::doc_delta::PREFIX_NODE_RECORD];
    prefixed.extend_from_slice(&bare);
    assert_eq!(
        NodeRecord::labels_from_msgpack(&prefixed).expect("labels"),
        [USER, ADMIN]
    );
    record.set_extra("note", crate::graph::types::Value::Int(1));
    let with_extra = record.to_msgpack().expect("encode");
    assert_eq!(
        NodeRecord::labels_from_msgpack(&with_extra).expect("labels"),
        [USER, ADMIN]
    );
    assert!(
        NodeRecord::labels_from_msgpack(&[crate::graph::doc_delta::PREFIX_DOC_DELTA, 0x90])
            .is_err()
    );
}

/// A list of numbers is bounded by the size of its numbers, a list of values
/// by the size of a value, whatever names a user's keys and documents have:
/// a document that looks like a vector holds a whole value for each number.
/// Bug prevented: reading a binary asked for a hundred times its size.
#[test]
fn a_list_of_numbers_is_bounded_by_their_size() {
    use std::collections::BTreeMap;
    const MANY: usize = 100_000;
    let bound = |value: &PropertyValue| {
        let bytes = rmp_serde::to_vec(value).expect("encode");
        let mut rest = bytes.as_slice();
        let bound = super::skip_property_value(&mut rest).expect("bound");
        assert!(rest.is_empty());
        bound as u64
    };
    let floats = || PropertyValue::Vector(vec![0.5; MANY]);
    let numbers = [
        floats(),
        PropertyValue::Binary(vec![7; MANY]),
        PropertyValue::Blob(vec![200; MANY]),
        PropertyValue::MultiVector(vec![vec![0.5; 128]; MANY / 128]),
        PropertyValue::MultiVector(vec![Vec::new(); MANY / 10]),
        PropertyValue::Array(vec![floats(), PropertyValue::Int(1), floats()]),
        PropertyValue::Map(BTreeMap::from([("Vector".to_owned(), floats())])),
    ];
    for value in &numbers {
        let (held, bound) = (value.allocated_bytes(), bound(value));
        assert!(bound >= held, "{bound} of {held} held");
        assert!(bound <= held + held / 2 + (8 << 10), "{bound} for {held}");
    }

    // The same names where they tell nothing of what is held.
    let list = || rmpv::Value::Array(vec![rmpv::Value::F32(0.5); MANY]);
    let whole = |n| PropertyValue::Array(vec![PropertyValue::Int(1); n]);
    let values = [
        PropertyValue::Document(rmpv::Value::Map(vec![("Vector".into(), list())])),
        PropertyValue::Document(rmpv::Value::Map(vec![(
            "Document".into(),
            rmpv::Value::Map(vec![("Binary".into(), list())]),
        )])),
        PropertyValue::Map(BTreeMap::from([("Binary".to_owned(), whole(MANY))])),
        // After one that is over.
        PropertyValue::Array(vec![floats(), whole(MANY)]),
        PropertyValue::Array(vec![PropertyValue::Document(rmpv::Value::Nil), whole(MANY)]),
    ];
    for value in &values {
        let (held, bound) = (value.allocated_bytes(), bound(value));
        assert!(bound >= held, "{bound} of {held} held");
    }

    // What a value is written as beside itself is not held.
    let text = || PropertyValue::String("x".repeat(20));
    let one = |name: &str, value| PropertyValue::Map(BTreeMap::from([(name.to_owned(), value)]));
    let list = PropertyValue::Array(vec![text(); 1_000]);
    let (held, all) = (list.allocated_bytes(), bound(&list));
    assert!(all >= held && all <= 2 * held, "{all} for {held}");
    // A map is one whatever its only key is called, and one inside it too.
    for name in ["k", "Map", "String", "Path", "Document"] {
        for value in [
            one(name, text()),
            one(name, one(name, one(name, text()))),
            PropertyValue::Array(vec![one(name, text()); 100]),
            PropertyValue::Array(vec![PropertyValue::Map(BTreeMap::new()), one(name, text())]),
        ] {
            let (held, bound) = (value.allocated_bytes(), bound(&value));
            assert!(bound >= held, "{name}: {bound} of {held} held");
        }
    }
    // A path keeps its relationships whole.
    let rel = crate::graph::types::PathRel {
        edge_type: "KNOWS".into(),
        source: 1,
        target: 2,
        discriminator: Some(text()),
    };
    let path = PropertyValue::Path(crate::graph::types::PathValue {
        nodes: vec![1; 101],
        rels: vec![rel; 100],
    });
    let (held, all) = (path.allocated_bytes(), bound(&path));
    assert!(all >= held, "{all} of {held} held");
}

/// Skipping a value lands exactly past it for every MessagePack form and
/// width, nested containers included; a value cut short or a reserved
/// marker is an error, never a skip into the next value.
#[test]
fn a_skipped_value_ends_where_its_encoding_ends() {
    use rmpv::Value as Mp;

    let long = |n: usize| "s".repeat(n);
    let values = vec![
        Mp::Nil,
        Mp::Boolean(true),
        Mp::from(7u8),
        Mp::from(-3i8),
        Mp::from(200u8),
        Mp::from(-100i8),
        Mp::from(60_000u16),
        Mp::from(-30_000i16),
        Mp::from(4_000_000_000u32),
        Mp::from(-2_000_000_000i32),
        Mp::from(u64::MAX),
        Mp::from(i64::MIN),
        Mp::F32(1.5),
        Mp::F64(2.5),
        Mp::from(long(5).as_str()),
        Mp::from(long(200).as_str()),
        Mp::from(long(60_000).as_str()),
        Mp::from(long(70_000).as_str()),
        Mp::Binary(vec![1; 10]),
        Mp::Binary(vec![1; 300]),
        Mp::Binary(vec![1; 70_000]),
        Mp::Array((0..3).map(Mp::from).collect()),
        Mp::Array((0..20).map(Mp::from).collect()),
        Mp::Array((0..70_000).map(|_| Mp::Nil).collect()),
        Mp::Map(vec![(Mp::from("k"), Mp::from(1))]),
        Mp::Map((0..20).map(|i| (Mp::from(i), Mp::Nil)).collect()),
        Mp::Map((0..70_000).map(|i| (Mp::from(i), Mp::Nil)).collect()),
        Mp::Ext(1, vec![0; 1]),
        Mp::Ext(1, vec![0; 2]),
        Mp::Ext(1, vec![0; 4]),
        Mp::Ext(1, vec![0; 8]),
        Mp::Ext(1, vec![0; 16]),
        Mp::Ext(1, vec![0; 3]),
        Mp::Ext(1, vec![0; 300]),
        Mp::Ext(1, vec![0; 70_000]),
        Mp::Array(vec![Mp::Map(vec![(
            Mp::from("deep"),
            Mp::Array(vec![Mp::Binary(vec![2; 40]), Mp::Ext(3, vec![0; 5])]),
        )])]),
    ];
    for value in &values {
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, value).expect("encode");
        let encoded = bytes.len();
        bytes.push(0xc3);
        let mut rest = bytes.as_slice();
        super::skip_msgpack_value(&mut rest).expect("skip");
        assert_eq!(rest, &[0xc3], "past exactly {encoded} bytes of {value:?}");
        let mut rest = bytes.as_slice();
        super::skip_property_value(&mut rest).expect("skip");
        assert_eq!(rest, &[0xc3], "past exactly {encoded} bytes of {value:?}");

        for skip in [super::skip_msgpack_value, super::skip_property_value] {
            let mut cut = &bytes[..encoded - 1];
            assert!(skip(&mut cut).is_err(), "a value cut short is an error");
        }
    }
    let mut reserved: &[u8] = &[0xc1];
    assert!(super::skip_msgpack_value(&mut reserved).is_err());
}

/// A projection of a stored record holds exactly the asked properties, by id
/// and by name, with the values a whole decode gives them, and none of the
/// others; a property the record lacks stays absent. Every stored form is
/// read, and a document delta is refused.
#[test]
fn a_projection_holds_the_asked_properties_only() {
    use crate::graph::types::Value;

    let mut record = NodeRecord::new(USER);
    record.set(1, Value::String("a@x".into()));
    record.set(2, Value::Blob(vec![7; 100_000]));
    record.set(3, Value::Array(vec![Value::Int(1), Value::Int(2)]));
    record.set_extra("nick", Value::String("al".into()));
    record.set_extra("bio", Value::Blob(vec![9; 50_000]));
    let bare = record.to_msgpack().expect("encode");
    let mut prefixed = vec![crate::graph::doc_delta::PREFIX_NODE_RECORD];
    prefixed.extend_from_slice(&bare);

    for stored in [&bare, &prefixed] {
        let projected = NodeRecord::project_from_msgpack(stored, &[1, 3, 9], &["nick", "absent"])
            .expect("project");
        assert_eq!(projected.get(1), record.get(1));
        assert_eq!(projected.get(3), record.get(3));
        assert_eq!(projected.get(2), None, "a property not asked for");
        assert_eq!(projected.get(9), None, "a property the record lacks");
        assert_eq!(projected.props.len(), 2);
        assert_eq!(projected.get_extra("nick"), record.get_extra("nick"));
        assert_eq!(projected.get_extra("bio"), None);
        assert_eq!(projected.extra.as_ref().map(HashMap::len), Some(1));
        assert!(projected.labels.is_empty(), "labels are not read");
    }

    // The ids it holds are told without a value being read, a null among them.
    let mut with_null = record.clone();
    with_null.set(4, Value::Null);
    let with_null = with_null.to_msgpack().expect("encode");
    for (id, held) in [(1, true), (2, true), (3, true), (4, true), (9, false)] {
        let found = NodeRecord::holds_field(&with_null, |field| field == id);
        assert_eq!(found.expect("read"), held, "id {id}");
    }
    let half = &bare[..bare.len() / 2];
    assert!(NodeRecord::holds_field(half, |_| false).is_err());

    // No overflow map at all, and no undeclared name asked for.
    let plain = NodeRecord::new(USER);
    let projected =
        NodeRecord::project_from_msgpack(&plain.to_msgpack().expect("encode"), &[1], &["nick"])
            .expect("project");
    assert!(projected.props.is_empty());
    assert!(projected.extra.is_none());
    let projected = NodeRecord::project_from_msgpack(&bare, &[1], &[]).expect("project");
    assert!(projected.extra.is_none(), "no name asked for");

    assert!(
        NodeRecord::project_from_msgpack(
            &[crate::graph::doc_delta::PREFIX_DOC_DELTA, 0x90],
            &[1],
            &[]
        )
        .is_err()
    );
}

/// The length of an encoded record is told before it is encoded, and a buffer
/// of that length holds the same bytes without growing.
#[test]
fn a_record_is_encoded_into_the_length_told_before() {
    let label = |raw| LabelId::new(raw).expect("nonzero");
    let mut rec = NodeRecord::with_labels(vec![label(1), label(70_000)]);
    let check = |rec: &NodeRecord| {
        let bytes = rec.to_msgpack().expect("encode");
        let len = rec.encoded_len().expect("a length");
        assert_eq!(len, bytes.len(), "{rec:?}");
        let sized = rec.to_msgpack_sized(len).expect("encode");
        assert_eq!(sized, bytes);
        assert_eq!(sized.capacity(), len);
    };
    check(&rec);
    rec.set(1, PropertyValue::String("x".repeat(70_000)));
    rec.set(300, PropertyValue::Vector(vec![0.5; 20]));
    check(&rec);
    rec.set_extra("note", PropertyValue::Document(rmpv::Value::from("d")));
    check(&rec);
}
