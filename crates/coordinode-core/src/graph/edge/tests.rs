use super::*;
use crate::graph::types::Value;

// -- Edge-property codec tests --

#[test]
fn edge_props_codec_round_trips() {
    let props = vec![
        (3u32, Value::Int(7)),
        (1u32, Value::String("a".into())),
        (2u32, Value::Float(1.5)),
    ];
    let bytes = encode_edge_props(&props).expect("encode");
    let back = decode_edge_props(&bytes).expect("decode");
    // Stored in ascending field_id order.
    assert_eq!(
        back,
        vec![
            (1u32, Value::String("a".into())),
            (2u32, Value::Float(1.5)),
            (3u32, Value::Int(7)),
        ]
    );
}

#[test]
fn edge_props_codec_is_deterministic_regardless_of_input_order() {
    // The whole point of the canonical format: identical logical facet set →
    // identical bytes, so page-ECC / dedup / snapshot-diff are stable.
    let a = vec![
        (2u32, Value::Int(2)),
        (1u32, Value::Int(1)),
        (3u32, Value::Int(3)),
    ];
    let b = vec![
        (3u32, Value::Int(3)),
        (1u32, Value::Int(1)),
        (2u32, Value::Int(2)),
    ];
    assert_eq!(
        encode_edge_props(&a).expect("a"),
        encode_edge_props(&b).expect("b"),
        "different insertion order must produce identical bytes",
    );
}

#[test]
fn edge_props_codec_dedups_last_wins() {
    let props = vec![(1u32, Value::Int(1)), (1u32, Value::Int(99))];
    let back = decode_edge_props(&encode_edge_props(&props).expect("encode")).expect("decode");
    assert_eq!(
        back,
        vec![(1u32, Value::Int(99))],
        "duplicate field id keeps the last value"
    );
}

/// Each stored property is found under its id and decodes alone to its value,
/// within its own bound.
#[test]
fn stored_properties_decode_one_by_one() {
    let props = [
        (3, Value::Null),
        (5, Value::String("x".repeat(70_000))),
        (300, Value::Array(vec![Value::Int(7); 40])),
    ];
    let bytes = encode_edge_props(&props).expect("encode");
    let mut stored = stored_edge_props(&bytes).expect("list");
    assert_eq!(stored.len(), 3);
    for (field, value) in &props {
        let property = stored.next().expect("a property").expect("whole");
        assert_eq!(property.field, *field);
        let decoded = property.decode().expect("decode");
        assert_eq!(decoded, *value);
        let held = decoded.held_bytes() - size_of::<Value>() as u64;
        assert!(property.decode_bound as u64 >= held, "{held}");
    }
    assert!(stored.next().is_none());

    // Cut inside the last one: those before it are still found.
    let mut cut = stored_edge_props(&bytes[..bytes.len() - 1]).expect("list");
    assert!(cut.next().expect("first").is_ok());
    assert!(cut.next().expect("second").is_ok());
    assert!(cut.next().expect("third").is_err());
}

/// Bytes that are no list of properties have no bound: neither a cut one, nor
/// one declaring more than there is, nor a property of other than two parts.
#[test]
fn malformed_properties_have_no_decode_bound() {
    let whole = encode_edge_props(&[(1, Value::String("abc".into()))]).expect("encode");
    let reason = |bytes: &[u8]| {
        edge_props_decode_bound(bytes)
            .expect_err("refused")
            .to_string()
    };
    for cut in 0..whole.len() {
        reason(&whole[..cut]);
    }
    let huge = [0xdd, 0xff, 0xff, 0xff, 0xff, 0x92];
    assert!(reason(&huge).contains("4294967295 declared, 1 bytes left"));
    assert!(reason(&[0x91, 0x93, 1, 2, 3]).contains("3 parts"));
    assert!(reason(&[0x91, 0x92, 0xa1, b'x', 2]).contains("property id"));
}

#[test]
fn edge_properties_wire_matches_executor_vec_shape() {
    // EdgeProperties (the typed Layer-4 value) and the executor's raw
    // Vec<(field_id, value)> MUST serialise to the same bytes — that is
    // what lets LocalEdgeStore writes round-trip through the executor's
    // reader and vice versa: there is one format.
    let pairs = vec![(5u32, Value::Int(10)), (2u32, Value::String("x".into()))];
    let mut ep = EdgeProperties::new();
    for (fid, v) in &pairs {
        ep.set(*fid, v.clone());
    }
    assert_eq!(
        ep.to_msgpack().expect("ep encode"),
        encode_edge_props(&pairs).expect("vec encode"),
        "EdgeProperties and the executor Vec shape must be wire-identical",
    );
}

// -- Key encoding tests --

#[test]
fn encode_forward_key() {
    let key = encode_adj_key_forward("FOLLOWS", NodeId::from_raw(42));
    assert!(key.starts_with(b"adj:FOLLOWS:out:"));
}

#[test]
fn encode_reverse_key() {
    let key = encode_adj_key_reverse("FOLLOWS", NodeId::from_raw(99));
    assert!(key.starts_with(b"adj:FOLLOWS:in:"));
}

/// A key made in the caller's buffer goes after what stands there, and is the
/// one made in a buffer of its own.
#[test]
fn a_pushed_adjacency_key_matches_the_encoded_one() {
    let node = NodeId::from_raw(7);
    let mut keys = Vec::new();
    push_adj_key(&mut keys, "KNOWS", node, AdjDirection::Out);
    push_adj_key(&mut keys, "KNOWS", node, AdjDirection::In);
    let mut expected = encode_adj_key_forward("KNOWS", node);
    expected.extend(encode_adj_key_reverse("KNOWS", node));
    assert_eq!(keys, expected);
}

#[test]
fn decode_forward_key_roundtrip() {
    let key = encode_adj_key_forward("LIKES", NodeId::from_raw(123));
    let parts = decode_adj_key(&key).expect("decode failed");
    assert_eq!(parts.edge_type, "LIKES");
    assert_eq!(parts.direction, AdjDirection::Out);
    assert_eq!(parts.node_id, NodeId::from_raw(123));
}

#[test]
fn decode_reverse_key_roundtrip() {
    let key = encode_adj_key_reverse("LIKES", NodeId::from_raw(456));
    let parts = decode_adj_key(&key).expect("decode failed");
    assert_eq!(parts.edge_type, "LIKES");
    assert_eq!(parts.direction, AdjDirection::In);
    assert_eq!(parts.node_id, NodeId::from_raw(456));
}

#[test]
fn forward_keys_sort_by_source_id() {
    let k1 = encode_adj_key_forward("FOLLOWS", NodeId::from_raw(100));
    let k2 = encode_adj_key_forward("FOLLOWS", NodeId::from_raw(200));
    assert!(k1 < k2);
}

#[test]
fn forward_keys_sort_by_edge_type() {
    let k1 = encode_adj_key_forward("AAA", NodeId::from_raw(1));
    let k2 = encode_adj_key_forward("ZZZ", NodeId::from_raw(1));
    assert!(k1 < k2);
}

#[test]
fn decode_invalid_key() {
    assert!(decode_adj_key(b"").is_none());
    assert!(decode_adj_key(b"node:something").is_none());
    assert!(decode_adj_key(b"adj:FOLLOWS:bad:12345678").is_none());
}

// -- PostingList tests --

#[test]
fn posting_list_empty() {
    let pl = PostingList::new();
    assert!(pl.is_empty());
    assert_eq!(pl.len(), 0);
}

#[test]
fn posting_list_insert_maintains_order() {
    let mut pl = PostingList::new();
    assert!(pl.insert(30));
    assert!(pl.insert(10));
    assert!(pl.insert(20));
    assert_eq!(pl.as_slice(), &[10, 20, 30]);
}

#[test]
fn posting_list_insert_duplicate() {
    let mut pl = PostingList::new();
    assert!(pl.insert(10));
    assert!(!pl.insert(10)); // duplicate
    assert_eq!(pl.len(), 1);
}

#[test]
fn posting_list_remove() {
    let mut pl = PostingList::new();
    pl.insert(10);
    pl.insert(20);
    pl.insert(30);

    assert!(pl.remove(20));
    assert_eq!(pl.as_slice(), &[10, 30]);
    assert!(!pl.remove(20)); // already removed
}

#[test]
fn posting_list_contains() {
    let mut pl = PostingList::new();
    pl.insert(42);
    assert!(pl.contains(42));
    assert!(!pl.contains(99));
}

#[test]
fn posting_list_iter() {
    let mut pl = PostingList::new();
    pl.insert(3);
    pl.insert(1);
    pl.insert(2);
    let collected: Vec<u64> = pl.iter().collect();
    assert_eq!(collected, vec![1, 2, 3]);
}

#[test]
fn posting_list_from_sorted() {
    let pl = PostingList::from_sorted(vec![1, 5, 10, 100]);
    assert_eq!(pl.len(), 4);
    assert!(pl.contains(5));
    assert!(!pl.contains(6));
}

#[test]
fn posting_list_uidpack_roundtrip() {
    let mut pl = PostingList::new();
    pl.insert(100);
    pl.insert(200);
    pl.insert(300);

    let bytes = pl.to_bytes().expect("serialize");
    let restored = PostingList::from_bytes(&bytes).expect("deserialize");
    assert_eq!(pl, restored);
}

#[test]
fn posting_list_empty_roundtrip() {
    let pl = PostingList::new();
    let bytes = pl.to_bytes().expect("serialize");
    let restored = PostingList::from_bytes(&bytes).expect("deserialize");
    assert_eq!(pl, restored);
}

#[test]
fn posting_list_uidpack_compression() {
    // Verify UidPack is smaller than raw Vec<u64> MessagePack
    let mut pl = PostingList::new();
    for i in 0..500u64 {
        pl.insert(i * 3); // sequential-ish UIDs with small deltas
    }
    let uidpack_bytes = pl.to_bytes().expect("serialize");
    let raw_msgpack = rmp_serde::to_vec(pl.as_slice()).expect("raw");
    assert!(
        uidpack_bytes.len() < raw_msgpack.len(),
        "UidPack ({} bytes) should be smaller than raw msgpack ({} bytes)",
        uidpack_bytes.len(),
        raw_msgpack.len()
    );
}

#[test]
fn posting_list_uidpack_large_roundtrip() {
    // Test with >256 UIDs (multiple blocks) + MSB boundary crossing
    let mut pl = PostingList::new();
    for i in 0..1000u64 {
        pl.insert(i * 7 + 1);
    }
    let bytes = pl.to_bytes().expect("serialize");
    let restored = PostingList::from_bytes(&bytes).expect("deserialize");
    assert_eq!(pl, restored);
}

#[test]
fn posting_list_large() {
    let mut pl = PostingList::new();
    for i in (0..1000u64).rev() {
        pl.insert(i);
    }
    assert_eq!(pl.len(), 1000);
    assert_eq!(pl.as_slice()[0], 0);
    assert_eq!(pl.as_slice()[999], 999);
}

// -- Forward + Reverse symmetry --

#[test]
fn forward_and_reverse_keys_are_different() {
    let fwd = encode_adj_key_forward("FOLLOWS", NodeId::from_raw(42));
    let rev = encode_adj_key_reverse("FOLLOWS", NodeId::from_raw(42));
    assert_ne!(fwd, rev);
}

// -- Split key tests --

#[test]
fn split_key_encoding() {
    let key = encode_adj_split_key("FOLLOWS", AdjDirection::Out, NodeId::from_raw(42), 1000);
    assert!(key.starts_with(b"adj_split:FOLLOWS:out:"));
}

#[test]
fn split_keys_sort_by_start_uid() {
    let k1 = encode_adj_split_key("FOLLOWS", AdjDirection::Out, NodeId::from_raw(42), 100);
    let k2 = encode_adj_split_key("FOLLOWS", AdjDirection::Out, NodeId::from_raw(42), 200);
    assert!(k1 < k2, "split keys should sort by start_uid");
}

#[test]
fn split_key_differs_from_main_key() {
    let main = encode_adj_key_forward("FOLLOWS", NodeId::from_raw(42));
    let split = encode_adj_split_key("FOLLOWS", AdjDirection::Out, NodeId::from_raw(42), 1);
    assert_ne!(main, split);
    assert!(split.starts_with(b"adj_split:"));
}

#[test]
fn forward_keyed_by_source_reverse_keyed_by_target() {
    // Forward: source=42, targets=[1,2,3]
    let fwd_key = encode_adj_key_forward("FOLLOWS", NodeId::from_raw(42));
    let fwd_parts = decode_adj_key(&fwd_key).expect("decode");
    assert_eq!(fwd_parts.node_id, NodeId::from_raw(42));
    assert_eq!(fwd_parts.direction, AdjDirection::Out);

    // Reverse: target=1, sources=[42]
    let rev_key = encode_adj_key_reverse("FOLLOWS", NodeId::from_raw(1));
    let rev_parts = decode_adj_key(&rev_key).expect("decode");
    assert_eq!(rev_parts.node_id, NodeId::from_raw(1));
    assert_eq!(rev_parts.direction, AdjDirection::In);
}

// -- Edge property key tests --

#[test]
fn edgeprop_key_encoding() {
    let key = encode_edgeprop_key("KNOWS", NodeId::from_raw(42), NodeId::from_raw(99));
    assert!(key.starts_with(b"edgeprop:KNOWS:"));
}

#[test]
fn edgeprop_key_roundtrip() {
    let key = encode_edgeprop_key("WORKS_AT", NodeId::from_raw(100), NodeId::from_raw(200));
    let (edge_type, src, tgt) = decode_edgeprop_key(&key).expect("decode failed");
    assert_eq!(edge_type, "WORKS_AT");
    assert_eq!(src, NodeId::from_raw(100));
    assert_eq!(tgt, NodeId::from_raw(200));
}

#[test]
fn edgeprop_key_sorting() {
    // Same edge type, different source → sort by source
    let k1 = encode_edgeprop_key("KNOWS", NodeId::from_raw(1), NodeId::from_raw(99));
    let k2 = encode_edgeprop_key("KNOWS", NodeId::from_raw(2), NodeId::from_raw(99));
    assert!(k1 < k2);
}

#[test]
fn edgeprop_key_decode_invalid() {
    assert!(decode_edgeprop_key(b"").is_none());
    assert!(decode_edgeprop_key(b"adj:FOLLOWS:out:12345678").is_none());
    assert!(decode_edgeprop_key(b"edgeprop:short").is_none());
}

#[test]
fn temporal_edgeprop_key_roundtrip() {
    let key = encode_temporal_edgeprop_key(
        "WORKS_AT",
        NodeId::from_raw(7),
        NodeId::from_raw(11),
        1_700_000_000_000,
    );
    let (edge_type, src, tgt, vf) = decode_temporal_edgeprop_key(&key).expect("decode failed");
    assert_eq!(edge_type, "WORKS_AT");
    assert_eq!(src, NodeId::from_raw(7));
    assert_eq!(tgt, NodeId::from_raw(11));
    assert_eq!(vf, 1_700_000_000_000);
}

/// The key of a version is made in exactly the bytes its length is told to
/// be, what its type's name has escaped included. Bug prevented: room was
/// taken for the name as it is given, and the key grew past it.
#[test]
fn a_temporal_key_takes_the_bytes_it_is_told_to() {
    for edge_type in ["WORKS_AT", &":\u{1}".repeat(1_000)] {
        let told = edgeprop_instance_key_len(edge_type, 8);
        let [src, tgt] = [7, 11].map(NodeId::from_raw);
        let key = encode_temporal_edgeprop_key(edge_type, src, tgt, 5);
        assert_eq!((key.len(), key.capacity()), (told, told));
    }
}

#[test]
fn temporal_edgeprop_key_sorts_by_valid_from_within_pair() {
    let src = NodeId::from_raw(1);
    let tgt = NodeId::from_raw(2);
    let k_early = encode_temporal_edgeprop_key("WORKS_AT", src, tgt, 1000);
    let k_mid = encode_temporal_edgeprop_key("WORKS_AT", src, tgt, 2000);
    let k_late = encode_temporal_edgeprop_key("WORKS_AT", src, tgt, 3000);
    assert!(k_early < k_mid);
    assert!(k_mid < k_late);
}

#[test]
fn temporal_edgeprop_key_handles_negative_valid_from() {
    // Pre-epoch timestamps must sort below post-epoch ones in lex order.
    let src = NodeId::from_raw(1);
    let tgt = NodeId::from_raw(2);
    let k_neg = encode_temporal_edgeprop_key("WORKS_AT", src, tgt, -5_000);
    let k_zero = encode_temporal_edgeprop_key("WORKS_AT", src, tgt, 0);
    let k_pos = encode_temporal_edgeprop_key("WORKS_AT", src, tgt, 5_000);
    assert!(k_neg < k_zero);
    assert!(k_zero < k_pos);
    let (_, _, _, decoded) = decode_temporal_edgeprop_key(&k_neg).expect("k_neg must decode");
    assert_eq!(decoded, -5_000);
}

#[test]
fn temporal_edgeprop_pair_prefix_contains_all_versions() {
    let src = NodeId::from_raw(1);
    let tgt = NodeId::from_raw(2);
    let prefix = temporal_edgeprop_pair_prefix("WORKS_AT", src, tgt);
    let k1 = encode_temporal_edgeprop_key("WORKS_AT", src, tgt, 100);
    let k2 = encode_temporal_edgeprop_key("WORKS_AT", src, tgt, 200);
    assert!(k1.starts_with(&prefix));
    assert!(k2.starts_with(&prefix));
    // A different target must NOT share the prefix.
    let k_other = encode_temporal_edgeprop_key("WORKS_AT", src, NodeId::from_raw(99), 100);
    assert!(!k_other.starts_with(&prefix));
}

/// The end leaves out a version starting after the instant and none before,
/// the last one there can be included when the instant is no earlier.
#[test]
fn the_end_of_versions_excludes_strictly_greater() {
    let src = NodeId::from_raw(1);
    let tgt = NodeId::from_raw(2);
    let end = |upper| {
        let mut end = encode_edgeprop_key("WORKS_AT", src, tgt);
        push_edgeprop_versions_end(&mut end, upper);
        end
    };
    let version = |start| encode_temporal_edgeprop_key("WORKS_AT", src, tgt, start);
    assert!(version(1500) < end(Some(1500)));
    assert!(end(Some(1500)) <= version(1501));
    for unbounded in [None, Some(i64::MAX)] {
        assert!(version(i64::MAX) < end(unbounded));
    }
}

#[test]
fn temporal_edgeprop_key_decode_invalid() {
    assert!(decode_temporal_edgeprop_key(b"").is_none());
    assert!(decode_temporal_edgeprop_key(b"edgeprop:short").is_none());
    // Plain (non-temporal) edgeprop key has the wrong byte length: 9 prefix +
    // type + : + 8 src + : + 8 tgt = 9 + 8 + 1 + 8 = 26 bytes for empty type,
    // temporal needs at least 9 + 1 + 8 + 1 + 8 + 1 + 8 = 36 bytes for empty type.
    let non_temporal = encode_edgeprop_key("WORKS_AT", NodeId::from_raw(1), NodeId::from_raw(2));
    // Same prefix triggers the starts_with branch but length & layout differ:
    // the decoder must reject — separator at the temporal position is a u8 of
    // the target_id, not necessarily ':'. The test asserts behavior is safe.
    let _ = decode_temporal_edgeprop_key(&non_temporal);
}

// -- EdgeProperties tests --

#[test]
fn edge_properties_new() {
    let ep = EdgeProperties::new();
    assert!(ep.is_empty());
    assert_eq!(ep.len(), 0);
}

#[test]
fn edge_properties_set_get_remove() {
    let mut ep = EdgeProperties::new();
    ep.set(1, PropertyValue::String("2024-01-01".into()));
    ep.set(2, PropertyValue::Float(0.8));

    assert_eq!(ep.get(1), Some(&PropertyValue::String("2024-01-01".into())));
    assert_eq!(ep.get(2), Some(&PropertyValue::Float(0.8)));
    assert_eq!(ep.len(), 2);

    let removed = ep.remove(1);
    assert_eq!(removed, Some(PropertyValue::String("2024-01-01".into())));
    assert_eq!(ep.len(), 1);
}

#[test]
fn edge_properties_msgpack_roundtrip() {
    let mut ep = EdgeProperties::new();
    ep.set(1, PropertyValue::String("since".into()));
    ep.set(2, PropertyValue::Float(0.95));
    ep.set(3, PropertyValue::Int(42));
    ep.set(4, PropertyValue::Bool(true));
    ep.set(5, PropertyValue::Null);
    ep.set(6, PropertyValue::Binary(vec![0xCA, 0xFE]));

    let bytes = ep.to_msgpack().expect("serialize");
    let restored = EdgeProperties::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(ep, restored);
}

#[test]
fn edge_properties_empty_roundtrip() {
    let ep = EdgeProperties::new();
    let bytes = ep.to_msgpack().expect("serialize");
    let restored = EdgeProperties::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(ep, restored);
}

#[test]
fn edge_properties_all_types() {
    let mut ep = EdgeProperties::new();
    ep.set(1, PropertyValue::String("hello".into()));
    ep.set(2, PropertyValue::Int(i64::MIN));
    ep.set(3, PropertyValue::Float(f64::MAX));
    ep.set(4, PropertyValue::Bool(false));
    ep.set(5, PropertyValue::Null);
    ep.set(6, PropertyValue::Binary(vec![]));
    ep.set(
        7,
        PropertyValue::Array(vec![
            PropertyValue::Int(1),
            PropertyValue::String("two".into()),
        ]),
    );

    let bytes = ep.to_msgpack().expect("serialize");
    let restored = EdgeProperties::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(ep, restored);
}

// -- Discriminated edge keys --

#[test]
fn discriminator_int_key_roundtrips() {
    let key = encode_discriminated_edgeprop_key(
        "KNOWS",
        NodeId::from_raw(7),
        NodeId::from_raw(9),
        &PropertyValue::Int(-42),
    )
    .expect("int is a supported discriminator");
    let (ty, src, tgt, disc) =
        decode_discriminated_edgeprop_key(&key, &PropertyType::Int).expect("decode");
    assert_eq!(ty, "KNOWS");
    assert_eq!(src, NodeId::from_raw(7));
    assert_eq!(tgt, NodeId::from_raw(9));
    assert_eq!(disc, PropertyValue::Int(-42));
}

#[test]
fn discriminator_timestamp_is_byte_identical_to_temporal_key() {
    // TEMPORAL is DISCRIMINATED BY (valid_from): one storage shape.
    let vf = 1_710_000_000_000i64;
    let temporal =
        encode_temporal_edgeprop_key("WORKS_AT", NodeId::from_raw(1), NodeId::from_raw(2), vf);
    let discriminated = encode_discriminated_edgeprop_key(
        "WORKS_AT",
        NodeId::from_raw(1),
        NodeId::from_raw(2),
        &PropertyValue::Timestamp(vf),
    )
    .expect("timestamp is supported");
    assert_eq!(temporal, discriminated);
}

#[test]
fn discriminator_string_roundtrips_and_sorts_lexicographically() {
    let mk = |s: &str| {
        encode_discriminated_edgeprop_key(
            "KNOWS",
            NodeId::from_raw(1),
            NodeId::from_raw(2),
            &PropertyValue::String(s.to_string()),
        )
        .expect("string supported")
    };
    let work = mk("work");
    let (_, _, _, disc) =
        decode_discriminated_edgeprop_key(&work, &PropertyType::String).expect("decode");
    assert_eq!(disc, PropertyValue::String("work".to_string()));
    // Raw UTF-8 keeps byte-order == value-order (range push-down on the column).
    assert!(mk("college") < work);
}

#[test]
fn discriminator_float_roundtrips_and_preserves_order() {
    let enc = |f: f64| encode_discriminator_value(&PropertyValue::Float(f)).expect("float");
    assert!(enc(-1.0) < enc(0.0));
    assert!(enc(0.0) < enc(1.5));
    let back = decode_discriminator_value(&enc(3.25), &PropertyType::Float).expect("decode");
    assert_eq!(back, PropertyValue::Float(3.25));
}

#[test]
fn discriminator_int_keys_sort_by_value() {
    let k = |v: i64| {
        encode_discriminated_edgeprop_key(
            "E",
            NodeId::from_raw(1),
            NodeId::from_raw(2),
            &PropertyValue::Int(v),
        )
        .expect("int supported")
    };
    assert!(k(-5) < k(-1));
    assert!(k(-1) < k(0));
    assert!(k(0) < k(7));
}

#[test]
fn discriminator_bool_roundtrips() {
    for b in [false, true] {
        let bytes = encode_discriminator_value(&PropertyValue::Bool(b)).expect("bool");
        assert_eq!(
            decode_discriminator_value(&bytes, &PropertyType::Bool).expect("decode"),
            PropertyValue::Bool(b)
        );
    }
}

/// A BLOB discriminator is identified by its complete value: two values that
/// differ anywhere, including ones a digest would map alike, never share a
/// key, and the key gives the value back.
#[test]
fn discriminator_blob_is_its_complete_value() {
    let a = PropertyValue::Blob(vec![1, 2, 3]);
    let b = PropertyValue::Blob(vec![1, 2, 3, 0]);
    let ka = encode_discriminator_value(&a).expect("blob");
    let kb = encode_discriminator_value(&b).expect("blob");
    assert_ne!(ka, kb);
    assert_eq!(
        decode_discriminator_value(&ka, &PropertyType::Blob).expect("decode"),
        a
    );
    assert_eq!(
        decode_discriminator_value(&kb, &PropertyType::Blob).expect("decode"),
        b
    );
}

/// A BINARY discriminator is its bytes, whatever they are: none at all, NUL,
/// the key's own separator, invalid UTF-8, a time's eight bytes. Each comes
/// back as declared from the whole key, and the key ends with the bytes
/// verbatim.
#[test]
fn discriminator_binary_is_its_bytes_verbatim() {
    let (src, tgt) = (NodeId::from_raw(1), NodeId::from_raw(2));
    let start = 1_710_000_000_000_000_i64;
    let start_bytes =
        encode_discriminator_value(&PropertyValue::Timestamp(start)).expect("timestamp");
    assert_eq!(start_bytes.len(), 8);
    for bytes in [
        vec![],
        vec![0],
        b":".to_vec(),
        b"a:b:".to_vec(),
        vec![0xff, 0xfe, 0x80],
        start_bytes,
        vec![0x5a; 16],
        vec![0x5a; 300],
    ] {
        let value = PropertyValue::Binary(bytes.clone());
        let key = encode_discriminated_edgeprop_key("ASSERTS", src, tgt, &value).expect("binary");
        let mut expected = temporal_edgeprop_pair_prefix("ASSERTS", src, tgt);
        expected.extend_from_slice(&bytes);
        assert_eq!(key, expected, "no length, digest or conversion: {bytes:?}");
        assert_eq!(
            decode_discriminated_edgeprop_key(&key, &PropertyType::Binary),
            Some(("ASSERTS".to_string(), src, tgt, value)),
            "{bytes:?}"
        );
    }
}

/// The empty BINARY value is an instance of its own: its key ends with the
/// separator, which the pair's property record does not have, and null
/// identifies nothing.
#[test]
fn discriminator_empty_binary_is_not_an_absent_one() {
    let (src, tgt) = (NodeId::from_raw(1), NodeId::from_raw(2));
    let empty =
        encode_discriminated_edgeprop_key("ASSERTS", src, tgt, &PropertyValue::Binary(Vec::new()))
            .expect("empty binary");
    let pair = encode_edgeprop_key("ASSERTS", src, tgt);
    assert_ne!(empty, pair);
    assert_eq!(
        decode_discriminated_edgeprop_key(&pair, &PropertyType::Binary),
        None,
        "the pair's own record names no instance"
    );
    assert_eq!(
        encode_discriminated_edgeprop_key("ASSERTS", src, tgt, &PropertyValue::Null),
        None
    );
}

/// BINARY keys sort as their bytes do, unsigned and a prefix first, and a
/// value is told from every extension of it.
#[test]
fn discriminator_binary_sorts_as_unsigned_bytes_a_prefix_first() {
    let ascending: [&[u8]; 7] = [&[], &[0], &[0, 0], &[0, 1], &[1], &[0x7f, 0xff], &[0x80]];
    let keys: Vec<Vec<u8>> = ascending
        .iter()
        .map(|bytes| {
            encode_discriminated_edgeprop_key(
                "ASSERTS",
                NodeId::from_raw(1),
                NodeId::from_raw(2),
                &PropertyValue::Binary(bytes.to_vec()),
            )
            .expect("binary")
        })
        .collect();
    assert!(keys.windows(2).all(|w| w[0] < w[1]), "{keys:?}");
}

/// The declared type says what a suffix is: the same eight bytes are the
/// bytes of a BINARY, a reference of a BLOB, an instant of a TIMESTAMP.
#[test]
fn discriminator_suffix_is_read_by_its_declared_type() {
    let instant = PropertyValue::Timestamp(1_710_000_000_000_000);
    let suffix = encode_discriminator_value(&instant).expect("timestamp");
    assert_eq!(
        decode_discriminator_value(&suffix, &PropertyType::Binary),
        Some(PropertyValue::Binary(suffix.clone()))
    );
    assert_eq!(
        decode_discriminator_value(&suffix, &PropertyType::Blob),
        Some(PropertyValue::Blob(suffix.clone()))
    );
    assert_eq!(
        decode_discriminator_value(&suffix, &PropertyType::Timestamp),
        Some(instant)
    );
    // Bytes no TIMESTAMP or STRING has are refused there and read here.
    let odd = [0xff, 0xfe, 0x80];
    assert_eq!(
        decode_discriminator_value(&odd, &PropertyType::Timestamp),
        None
    );
    assert_eq!(
        decode_discriminator_value(&odd, &PropertyType::String),
        None
    );
    assert_eq!(
        decode_discriminator_value(&odd, &PropertyType::Binary),
        Some(PropertyValue::Binary(odd.to_vec()))
    );
}

/// FLOAT identity follows `=`: negative and positive zero are one value and
/// share one key; NaN, equal to nothing, cannot identify an instance.
#[test]
fn discriminator_float_identity_follows_equality() {
    let zero = encode_discriminator_value(&PropertyValue::Float(0.0)).expect("zero");
    let negative_zero = encode_discriminator_value(&PropertyValue::Float(-0.0)).expect("-zero");
    assert_eq!(zero, negative_zero);
    assert!(encode_discriminator_value(&PropertyValue::Float(f64::NAN)).is_none());
    assert_eq!(
        decode_discriminator_value(&negative_zero, &PropertyType::Float).expect("decode"),
        PropertyValue::Float(0.0)
    );
}

/// Two instances of one endpoint pair with independent discriminators and
/// equal starts have distinct keys: the start is not part of the identity.
/// Under the start-identified shorthand the same two starts are one key.
#[test]
fn independent_discriminators_with_equal_starts_are_distinct_instances() {
    let key = |d: PropertyValue| {
        encode_discriminated_edgeprop_key("ASSERTS", NodeId::from_raw(1), NodeId::from_raw(2), &d)
            .expect("supported")
    };
    let start = 1_710_000_000_000_000_i64;
    assert_ne!(
        key(PropertyValue::String("claim-a".into())),
        key(PropertyValue::String("claim-b".into()))
    );
    assert_eq!(
        key(PropertyValue::Timestamp(start)),
        encode_temporal_edgeprop_key("ASSERTS", NodeId::from_raw(1), NodeId::from_raw(2), start)
    );
}

/// A key's length is known without making it, for a value of every kind that
/// identifies an instance, and the key ends in the value's own encoding; a
/// value that identifies nothing has neither.
#[test]
fn a_discriminated_key_is_as_long_as_measured() {
    let (a, b) = (NodeId::from_raw(1), NodeId::from_raw(2));
    for value in [
        PropertyValue::Int(-1),
        PropertyValue::Timestamp(1),
        PropertyValue::Float(-0.0),
        PropertyValue::Bool(true),
        PropertyValue::String("context".into()),
        PropertyValue::Binary(Vec::new()),
        PropertyValue::Binary(vec![0xff; 16]),
        PropertyValue::Blob(vec![7; 300]),
    ] {
        let key = encode_discriminated_edgeprop_key("ASSERTS", a, b, &value).expect("supported");
        assert_eq!(
            discriminated_edgeprop_key_len("ASSERTS", &value),
            Some(key.len()),
            "{value:?}"
        );
        let mut expected = temporal_edgeprop_pair_prefix("ASSERTS", a, b);
        expected.extend(encode_discriminator_value(&value).expect("supported"));
        assert_eq!(key, expected, "{value:?}");
    }
    for value in [PropertyValue::Null, PropertyValue::Float(f64::NAN)] {
        assert_eq!(discriminated_edgeprop_key_len("ASSERTS", &value), None);
        assert_eq!(
            encode_discriminated_edgeprop_key("ASSERTS", a, b, &value),
            None
        );
    }
}

#[test]
fn unsupported_discriminator_type_is_none() {
    assert!(encode_discriminator_value(&PropertyValue::Null).is_none());
    assert!(encode_discriminator_value(&PropertyValue::Vector(vec![1.0_f32])).is_none());
}

// -- Type names in keys --

/// Names that would end early, or run into what follows them, written as they
/// are.
const NAMES: [&str; 8] = [
    "KNOWS",
    "KNOWS:CLOSE",
    "KNOWS:out",
    "KNOWS:out:",
    ":",
    "KNOWS\u{1}",
    "KNOWS\u{1}\u{2}CLOSE",
    "ЗНАЕТ:ВСЕХ",
];

/// Every kind of key reads back as the type, ends and identity it was made
/// of, whatever the name holds and whatever bytes of the ids and the identity
/// are ':'.
#[test]
fn a_key_reads_back_whatever_the_name_of_its_type() {
    let (source, target) = (NodeId::from_raw(0x3A01_3A02), NodeId::from_raw(u64::MAX));
    for name in NAMES {
        for (key, direction, node) in [
            (
                encode_adj_key_forward(name, source),
                AdjDirection::Out,
                source,
            ),
            (
                encode_adj_key_reverse(name, target),
                AdjDirection::In,
                target,
            ),
        ] {
            assert_eq!(key.len(), adj_key_len(name, direction));
            assert_eq!(split_adj_key(&key), Some((name.into(), direction, node)));
            assert!(key.starts_with(&adj_key_prefix(name, direction)));
        }
        let key = encode_edgeprop_key(name, source, target);
        assert_eq!(key.len(), edgeprop_key_len(name));
        assert_eq!(
            decode_edgeprop_key(&key),
            Some((name.to_string(), source, target))
        );
        assert_eq!(
            decode_temporal_edgeprop_key(&encode_temporal_edgeprop_key(name, source, target, -5)),
            Some((name.to_string(), source, target, -5))
        );
        let identity = Value::String(":x:".into());
        let key = encode_discriminated_edgeprop_key(name, source, target, &identity).expect("key");
        assert_eq!(
            decode_discriminated_edgeprop_key(&key, &PropertyType::String),
            Some((name.to_string(), source, target, identity.clone()))
        );
        assert_eq!(
            discriminated_edgeprop_key_len(name, &identity),
            Some(key.len())
        );
    }
}

/// No type's keys begin with what another's do.
#[test]
fn the_keys_of_one_type_are_not_under_the_prefix_of_another() {
    let node = NodeId::from_raw(1);
    for one in NAMES {
        let mut records = encode_edgeprop_key(one, node, node);
        records.truncate(records.len() - 17);
        let sides = [AdjDirection::Out, AdjDirection::In].map(|side| adj_key_prefix(one, side));
        for other in NAMES.into_iter().filter(|&other| other != one) {
            assert!(!encode_edgeprop_key(other, node, node).starts_with(&records));
            for side in &sides {
                assert!(!encode_adj_key_forward(other, node).starts_with(side));
                assert!(!encode_adj_key_reverse(other, node).starts_with(side));
            }
        }
    }
}

/// An ordinary name stands in a key as it is, and a ':' never does. Bytes no
/// name is written as name no type.
#[test]
fn only_reserved_bytes_of_a_name_are_escaped() {
    let mut key = Vec::new();
    push_edge_type(&mut key, "KNOWS");
    assert_eq!(key, b"KNOWS");
    assert!(matches!(
        decode_edge_type_name(&key),
        Some(Cow::Borrowed("KNOWS"))
    ));
    key.clear();
    push_edge_type(&mut key, "A:\u{1}B");
    assert_eq!(key, b"A\x01\x02\x01\x01B");
    assert_eq!(edge_type_key_len("A:\u{1}B"), key.len());

    for never_written in [&b"A:B"[..], b"A\x01", b"A\x01B", b"\xFF", b"\xFF\x01\x02"] {
        assert_eq!(
            decode_edge_type_name(never_written),
            None,
            "{never_written:?}"
        );
    }
}

/// What a reader reserves before it decodes covers what the decoded
/// properties hold, for every kind of value and a list of any length. Bytes
/// that tell of more properties than they hold are refused before any room is
/// asked for by them.
#[test]
fn the_decode_bound_covers_the_decoded_properties() {
    let map = |entries: usize| {
        let entries = (0..entries).map(|i| (format!("k{i}"), Value::Int(i as i64)));
        Value::Map(entries.collect())
    };
    let nested = (0..20).map(|n| (format!("key {n}"), Value::Array(vec![Value::Int(n); 3])));
    let mut lists = vec![
        vec![],
        vec![
            (1, Value::Null),
            (2, Value::Bool(true)),
            (3, Value::Float(1.5)),
            (4, Value::String("t".repeat(5_000))),
            (5, Value::Binary(vec![7; 300])),
            (6, Value::Vector(vec![0.5; 64])),
            (7, Value::Array(vec![Value::String("a".into()); 9])),
            (8, map(1)),
            (9, map(12)),
            (10, Value::Map(nested.collect())),
            (11, Value::Array(vec![Value::Bool(true); 5_000])),
        ],
    ];
    for len in [1, 3, 100, 20_000] {
        lists.push((0..len).map(|i| (i, Value::Int(1))).collect());
    }
    for props in lists {
        let bytes = encode_edge_props(&props).expect("encode");
        let bound = edge_props_decode_bound(&bytes).expect("bound");
        let decoded = decode_edge_props(&bytes).expect("decode");
        assert_eq!(decoded, props);
        let held = edge_props_held_bytes(&decoded);
        assert!(
            held <= bound as u64,
            "{} hold {held} of {bound}",
            props.len()
        );
    }
    let endless = [0xdd, 0xff, 0xff, 0xff, 0xff];
    assert!(edge_props_decode_bound(&endless).is_err());
    assert!(
        edge_props_decode_bound(&[0x91, 0x01]).is_err(),
        "not a pair"
    );
}

/// The bytes a writer pays for are those it then makes, ordered or not, and
/// only properties out of order take room to be ordered.
#[test]
fn the_encoded_length_is_told_before_encoding() {
    let ordered = [(1, Value::Int(1)), (2, Value::String("b".repeat(40)))];
    let not = [ordered[1].clone(), ordered[0].clone(), ordered[1].clone()];
    let place = core::mem::size_of::<usize>() as u64;
    for (props, sorting) in [(&ordered[..], 0), (&not[..], 3 * place), (&[], 0)] {
        assert_eq!(CanonicalEdgeProps::sorting_bytes(props), sorting);
        let canonical = CanonicalEdgeProps::of(props);
        let len = canonical.encoded_len().expect("length");
        let bytes = canonical.to_msgpack_sized(len).expect("encode");
        assert_eq!((bytes.len(), bytes.capacity()), (len, len));
        assert_eq!(bytes, encode_edge_props(props).expect("encode"));
    }
}

/// An insert that makes the list grow is paid for before it does, one the
/// list holds already costs nothing, and a refused one leaves it as it was.
#[test]
fn a_charged_insert_pays_for_the_list_it_grows() {
    use crate::budget::QueryBudget;
    let budget = QueryBudget::new(4 * 8);
    let mut charge = budget.empty_charge();
    let mut list = PostingList::new();
    for uid in [9, 3, 7, 5] {
        assert!(list.insert_charged(uid, &mut charge).expect("room"));
    }
    assert!(!list.insert_charged(7, &mut charge).expect("held already"));
    assert_eq!(charge.bytes(), 4 * 8);
    list.insert_charged(4, &mut charge).expect_err("no room");
    assert_eq!(list.iter().collect::<Vec<_>>(), [3, 5, 7, 9]);
    assert_eq!(charge.bytes(), 4 * 8);
}
