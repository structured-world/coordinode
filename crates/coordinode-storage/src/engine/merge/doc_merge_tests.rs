use super::{DocumentMerge, decode_node_record};
use coordinode_core::graph::doc_delta::{
    DocDelta, PREFIX_DOC_DELTA, PREFIX_DOC_DELTA_0_10, PREFIX_NODE_RECORD, PathTarget,
};
use coordinode_core::graph::node::NodeRecord;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::label_id::LabelId;
use lsm_tree::MergeOperator;

/// The labels the records below store: the merge carries them through
/// untouched, whatever they name.
const TYPE: LabelId = label(1);
const OTHER: LabelId = label(2);

/// The id `raw`, evaluated at compile time: every `raw` used is nonzero.
const fn label(raw: u32) -> LabelId {
    match LabelId::new(raw) {
        Some(id) => id,
        None => unreachable!(),
    }
}

/// Helper: create a NodeRecord with a Document property in extra.
fn make_record_with_doc(key: &str, doc: rmpv::Value) -> NodeRecord {
    let mut rec = NodeRecord::new(TYPE);
    rec.set_extra(key, Value::Document(doc));
    rec
}

/// Helper: encode a NodeRecord as a storage value (with 0x00 prefix).
fn encode_rec(rec: &NodeRecord) -> Vec<u8> {
    let msgpack = rec.to_msgpack().expect("encode");
    let mut buf = Vec::with_capacity(1 + msgpack.len());
    buf.push(PREFIX_NODE_RECORD);
    buf.extend_from_slice(&msgpack);
    buf
}

fn make_rmpv_map(entries: Vec<(&str, rmpv::Value)>) -> rmpv::Value {
    rmpv::Value::Map(
        entries
            .into_iter()
            .map(|(k, v)| (rmpv::Value::String(k.into()), v))
            .collect(),
    )
}

#[test]
fn doc_merge_set_path_on_empty_base() {
    let op = DocumentMerge;
    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["config".into(), "ssid".into()],
        value: rmpv::Value::String("home".into()),
    };
    let operand = delta.encode().expect("encode delta");

    let result = op.fold(None, &[&operand]).expect("merge");
    let rec = decode_node_record(&result).expect("decode result");

    // The extra map should contain config.ssid = "home".
    let doc_val = rec.get_extra("config").expect("config key");
    if let Value::Document(doc) = doc_val {
        let ssid = coordinode_core::graph::document::extract_at_path(doc, &["ssid"]);
        assert_eq!(ssid, rmpv::Value::String("home".into()));
    } else {
        panic!("expected Document, got {doc_val:?}");
    }
}

#[test]
fn doc_merge_set_path_on_existing_record() {
    let op = DocumentMerge;

    let initial_doc = make_rmpv_map(vec![("ssid", rmpv::Value::String("old".into()))]);
    let rec = make_record_with_doc("config", initial_doc);
    let base = encode_rec(&rec);

    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["config".into(), "ssid".into()],
        value: rmpv::Value::String("new".into()),
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    let doc_val = merged.get_extra("config").expect("config key");
    if let Value::Document(doc) = doc_val {
        let ssid = coordinode_core::graph::document::extract_at_path(doc, &["ssid"]);
        assert_eq!(ssid, rmpv::Value::String("new".into()));
    } else {
        panic!("expected Document, got {doc_val:?}");
    }
}

#[test]
fn doc_merge_multiple_deltas_different_paths() {
    let op = DocumentMerge;

    let delta1 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["a".into()],
        value: rmpv::Value::Integer(1.into()),
    };
    let delta2 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["b".into()],
        value: rmpv::Value::Integer(2.into()),
    };
    let op1 = delta1.encode().expect("encode");
    let op2 = delta2.encode().expect("encode");

    let result = op.fold(None, &[&op1, &op2]).expect("merge");
    let rec = decode_node_record(&result).expect("decode");

    let a = rec.get_extra("a").expect("key a");
    assert_eq!(a, &Value::Int(1));
    let b = rec.get_extra("b").expect("key b");
    assert_eq!(b, &Value::Int(2));
}

#[test]
fn doc_merge_increment() {
    let op = DocumentMerge;

    let initial_doc = rmpv::Value::Integer(10.into());
    let rec = make_record_with_doc("counter", initial_doc);
    let base = encode_rec(&rec);

    let delta = DocDelta::Increment {
        target: PathTarget::Extra,
        path: vec!["counter".into()],
        amount: 5.0,
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    let val = merged.get_extra("counter").expect("counter key");
    assert_eq!(val, &Value::Int(15));
}

#[test]
fn doc_merge_array_push() {
    let op = DocumentMerge;

    let initial_doc = rmpv::Value::Array(vec![rmpv::Value::String("a".into())]);
    let rec = make_record_with_doc("tags", initial_doc);
    let base = encode_rec(&rec);

    let delta = DocDelta::ArrayPush {
        target: PathTarget::Extra,
        path: vec!["tags".into()],
        value: rmpv::Value::String("b".into()),
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    let val = merged.get_extra("tags").expect("tags key");
    if let Value::Document(rmpv::Value::Array(arr)) = val {
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0], rmpv::Value::String("a".into()));
        assert_eq!(arr[1], rmpv::Value::String("b".into()));
    } else {
        panic!("expected Document(Array), got {val:?}");
    }
}

#[test]
fn doc_merge_add_to_set_dedup() {
    let op = DocumentMerge;

    let initial_doc = rmpv::Value::Array(vec![rmpv::Value::String("a".into())]);
    let rec = make_record_with_doc("tags", initial_doc);
    let base = encode_rec(&rec);

    // Add "a" again (duplicate) and "b" (new).
    let delta1 = DocDelta::ArrayAddToSet {
        target: PathTarget::Extra,
        path: vec!["tags".into()],
        value: rmpv::Value::String("a".into()),
    };
    let delta2 = DocDelta::ArrayAddToSet {
        target: PathTarget::Extra,
        path: vec!["tags".into()],
        value: rmpv::Value::String("b".into()),
    };
    let op1 = delta1.encode().expect("encode");
    let op2 = delta2.encode().expect("encode");

    let result = op.fold(Some(&base), &[&op1, &op2]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    let val = merged.get_extra("tags").expect("tags key");
    if let Value::Document(rmpv::Value::Array(arr)) = val {
        assert_eq!(arr.len(), 2, "dedup should prevent duplicate 'a'");
        assert_eq!(arr[0], rmpv::Value::String("a".into()));
        assert_eq!(arr[1], rmpv::Value::String("b".into()));
    } else {
        panic!("expected Document(Array), got {val:?}");
    }
}

#[test]
fn doc_merge_delete_path() {
    let op = DocumentMerge;

    let rec = {
        let mut r = NodeRecord::new(TYPE);
        r.set_extra("keep", Value::Int(1));
        r.set_extra("remove", Value::Int(2));
        r
    };
    let base = encode_rec(&rec);

    let delta = DocDelta::DeletePath {
        target: PathTarget::Extra,
        path: vec!["remove".into()],
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    assert!(merged.get_extra("keep").is_some());
    assert!(merged.get_extra("remove").is_none());
}

#[test]
fn doc_merge_re_merge_stability() {
    // Re-merging a merged result with no operands must be stable.
    let op = DocumentMerge;

    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["x".into()],
        value: rmpv::Value::Integer(42.into()),
    };
    let operand = delta.encode().expect("encode");

    let first = op.fold(None, &[&operand]).expect("first merge");
    let second = op.fold(Some(&first), &[]).expect("second merge");

    // Both should decode to equivalent NodeRecords.
    let rec1 = decode_node_record(&first).expect("decode 1");
    let rec2 = decode_node_record(&second).expect("decode 2");
    assert_eq!(rec1, rec2, "re-merge must be stable");
}

#[test]
fn doc_merge_pre_merged_record_as_operand() {
    // A previously merged NodeRecord appears as an operand in subsequent
    // compaction. The merge function should detect the 0x00 prefix and
    // use it as the new base.
    let op = DocumentMerge;

    let delta1 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["a".into()],
        value: rmpv::Value::Integer(1.into()),
    };
    let op1 = delta1.encode().expect("encode");

    // First merge produces a NodeRecord.
    let partial = op.fold(None, &[&op1]).expect("partial merge");

    // Subsequent compaction: partial result as operand + new delta.
    let delta2 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["b".into()],
        value: rmpv::Value::Integer(2.into()),
    };
    let op2 = delta2.encode().expect("encode");

    let result = op.fold(None, &[&partial, &op2]).expect("re-merge");
    let rec = decode_node_record(&result).expect("decode");

    assert_eq!(rec.get_extra("a"), Some(&Value::Int(1)));
    assert_eq!(rec.get_extra("b"), Some(&Value::Int(2)));
}

#[test]
fn doc_merge_preserves_labels_and_props() {
    // Merge must preserve existing labels and interned props.
    let op = DocumentMerge;

    let mut rec = NodeRecord::new(TYPE);
    rec.add_label(OTHER);
    rec.set(1, Value::String("Alice".into())); // interned prop
    rec.set_extra("doc_field", Value::Document(make_rmpv_map(vec![])));
    let base = encode_rec(&rec);

    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["doc_field".into(), "nested".into()],
        value: rmpv::Value::Boolean(true),
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    // Labels preserved.
    assert_eq!(merged.labels, [TYPE, OTHER]);
    // Interned prop preserved.
    assert_eq!(merged.get(1), Some(&Value::String("Alice".into())));
    // Doc field updated.
    let doc_val = merged.get_extra("doc_field").expect("doc_field");
    if let Value::Document(doc) = doc_val {
        let nested = coordinode_core::graph::document::extract_at_path(doc, &["nested"]);
        assert_eq!(nested, rmpv::Value::Boolean(true));
    } else {
        panic!("expected Document, got {doc_val:?}");
    }
}

#[test]
fn doc_merge_empty_operand_returns_error() {
    let op = DocumentMerge;
    let empty: &[u8] = &[];
    assert!(op.fold(None, &[empty]).is_err());
    // As stored: a stamp on an empty operand.
    let stamped = crate::engine::revision::stamp(empty, 7);
    assert!(op.merge(b"node:0:1", None, &[&stamped]).is_err());
}

/// The merged record carries the revision of the last write applied: the
/// last operand's, or the base's when there is none.
#[test]
fn doc_merge_carries_the_last_writes_revision() {
    use crate::engine::revision::{split, stamp};
    let op = DocumentMerge;
    let base = stamp(&encode_rec(&NodeRecord::new(TYPE)), 10);
    let set = |value: i64| {
        DocDelta::SetPath {
            target: PathTarget::Extra,
            path: vec!["x".into()],
            value: rmpv::Value::Integer(value.into()),
        }
        .encode()
        .expect("encode")
    };
    let first = stamp(&set(1), 20);
    let second = stamp(&set(2), 30);

    let merged = op
        .merge(b"node:0:1", Some(&base), &[&first, &second])
        .expect("merge");
    let (payload, revision) = split(&merged).expect("stamped");
    assert_eq!(revision, 30, "the last operand's write");
    let rec = decode_node_record(payload).expect("decode");
    assert_eq!(rec.get_extra("x"), Some(&Value::Int(2)));

    let alone = op.merge(b"node:0:1", Some(&base), &[]).expect("merge");
    assert_eq!(
        split(&alone).map(|(_, at)| at),
        Some(10),
        "the base's write"
    );

    // A fold of operands only (a partial compaction) keeps the last one's,
    // and folding it again with a later operand moves on to that one's.
    let partial = op.merge(b"node:0:1", None, &[&first]).expect("partial");
    assert_eq!(split(&partial).map(|(_, at)| at), Some(20));
    let again = op
        .merge(b"node:0:1", Some(&partial), &[&second])
        .expect("again");
    assert_eq!(split(&again).map(|(_, at)| at), Some(30));

    // A value without a stamp is not one this engine wrote.
    assert!(op.merge(b"node:0:1", Some(b"1234567"), &[]).is_err());
}

// --- PropField tests ---

#[test]
fn doc_merge_prop_field_set_path() {
    // SetPath targeting props[42] creates nested document in interned props.
    let op = DocumentMerge;
    let mut base = NodeRecord::new(TYPE);
    base.set(42, Value::Document(rmpv::Value::Map(vec![])));
    let base_bytes = encode_rec(&base);

    let delta = DocDelta::SetPath {
        target: PathTarget::PropField(42),
        path: vec!["network".into(), "ssid".into()],
        value: rmpv::Value::String("home".into()),
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base_bytes), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    if let Some(Value::Document(doc)) = merged.props.get(&42) {
        let val = coordinode_core::graph::document::extract_at_path(doc, &["network", "ssid"]);
        assert_eq!(val, rmpv::Value::String("home".into()));
    } else {
        panic!("expected Document at props[42]");
    }
}

#[test]
fn doc_merge_prop_field_creates_doc_from_nothing() {
    // PropField delta on non-existent base creates empty record with doc in props.
    let op = DocumentMerge;

    let delta = DocDelta::SetPath {
        target: PathTarget::PropField(10),
        path: vec!["key".into()],
        value: rmpv::Value::Integer(99.into()),
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(None, &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    if let Some(Value::Document(doc)) = merged.props.get(&10) {
        let val = coordinode_core::graph::document::extract_at_path(doc, &["key"]);
        assert_eq!(val, rmpv::Value::Integer(99.into()));
    } else {
        panic!("expected Document at props[10]");
    }
}

#[test]
fn doc_merge_prop_field_delete_path() {
    // DeletePath removes a nested key from a Document in props.
    let op = DocumentMerge;
    let doc = make_rmpv_map(vec![
        ("a", rmpv::Value::Integer(1.into())),
        ("b", rmpv::Value::Integer(2.into())),
    ]);
    let mut base = NodeRecord::new(TYPE);
    base.set(7, Value::Document(doc));
    let base_bytes = encode_rec(&base);

    let delta = DocDelta::DeletePath {
        target: PathTarget::PropField(7),
        path: vec!["a".into()],
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base_bytes), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    if let Some(Value::Document(doc)) = merged.props.get(&7) {
        assert_eq!(
            coordinode_core::graph::document::extract_at_path(doc, &["a"]),
            rmpv::Value::Nil
        );
        assert_eq!(
            coordinode_core::graph::document::extract_at_path(doc, &["b"]),
            rmpv::Value::Integer(2.into())
        );
    } else {
        panic!("expected Document at props[7]");
    }
}

#[test]
fn doc_merge_prop_field_increment() {
    // Increment on a numeric field inside a Document in props.
    let op = DocumentMerge;
    let doc = make_rmpv_map(vec![("views", rmpv::Value::Integer(10.into()))]);
    let mut base = NodeRecord::new(TYPE);
    base.set(5, Value::Document(doc));
    let base_bytes = encode_rec(&base);

    let delta = DocDelta::Increment {
        target: PathTarget::PropField(5),
        path: vec!["views".into()],
        amount: 3.0,
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base_bytes), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    if let Some(Value::Document(doc)) = merged.props.get(&5) {
        assert_eq!(
            coordinode_core::graph::document::extract_at_path(doc, &["views"]),
            rmpv::Value::Integer(13.into())
        );
    } else {
        panic!("expected Document at props[5]");
    }
}

#[test]
fn doc_merge_prop_field_preserves_extra_and_other_props() {
    // PropField delta only touches its target field, not extra or other props.
    let op = DocumentMerge;
    let mut base = NodeRecord::new(TYPE);
    base.set(1, Value::String("name_val".into()));
    base.set(2, Value::Document(rmpv::Value::Map(vec![])));
    base.set_extra("overflow_key", Value::Int(42));
    let base_bytes = encode_rec(&base);

    let delta = DocDelta::SetPath {
        target: PathTarget::PropField(2),
        path: vec!["nested".into()],
        value: rmpv::Value::String("val".into()),
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base_bytes), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    // Other prop untouched.
    assert_eq!(merged.get(1), Some(&Value::String("name_val".into())));
    // Extra untouched.
    assert_eq!(merged.get_extra("overflow_key"), Some(&Value::Int(42)));
    // Target prop updated.
    if let Some(Value::Document(doc)) = merged.props.get(&2) {
        assert_eq!(
            coordinode_core::graph::document::extract_at_path(doc, &["nested"]),
            rmpv::Value::String("val".into())
        );
    } else {
        panic!("expected Document at props[2]");
    }
}

#[test]
fn doc_merge_mixed_extra_and_prop_field() {
    // Extra delta and PropField delta in same merge call.
    let op = DocumentMerge;
    let mut base = NodeRecord::new(TYPE);
    base.set(3, Value::Document(rmpv::Value::Map(vec![])));
    let base_bytes = encode_rec(&base);

    let d1 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["overflow".into()],
        value: rmpv::Value::String("extra_val".into()),
    };
    let d2 = DocDelta::SetPath {
        target: PathTarget::PropField(3),
        path: vec!["nested".into()],
        value: rmpv::Value::String("prop_val".into()),
    };
    let op1 = d1.encode().expect("encode");
    let op2 = d2.encode().expect("encode");

    let result = op.fold(Some(&base_bytes), &[&op1, &op2]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    assert_eq!(
        merged.get_extra("overflow"),
        Some(&Value::String("extra_val".into()))
    );
    if let Some(Value::Document(doc)) = merged.props.get(&3) {
        assert_eq!(
            coordinode_core::graph::document::extract_at_path(doc, &["nested"]),
            rmpv::Value::String("prop_val".into())
        );
    } else {
        panic!("expected Document at props[3]");
    }
}

#[test]
fn doc_merge_legacy_bare_record_as_base() {
    // Legacy NodeRecord without the 0x00 prefix.
    let op = DocumentMerge;

    let rec = NodeRecord::new(TYPE);
    let bare_msgpack = rec.to_msgpack().expect("encode");

    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["x".into()],
        value: rmpv::Value::Integer(1.into()),
    };
    let operand = delta.encode().expect("encode");

    let result = op
        .fold(Some(&bare_msgpack), &[&operand])
        .expect("merge with legacy base");
    let merged = decode_node_record(&result).expect("decode");

    assert!(merged.stores_label(TYPE));
    assert_eq!(merged.get_extra("x"), Some(&Value::Int(1)));
}

// ── RemoveProperty (TTL reaper) ──────────────────────────────────

#[test]
fn doc_merge_remove_property_prop_field() {
    // RemoveProperty with PropField removes entire props[field_id].
    let op = DocumentMerge;
    let mut base = NodeRecord::new(TYPE);
    base.set(3, Value::Timestamp(1_000_000));
    base.set(5, Value::String("keep me".into()));
    let base_bytes = encode_rec(&base);

    let delta = DocDelta::RemoveProperty {
        target: PathTarget::PropField(3),
        key: None,
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base_bytes), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    assert!(!merged.props.contains_key(&3), "field 3 should be removed");
    assert_eq!(
        merged.props.get(&5),
        Some(&Value::String("keep me".into())),
        "field 5 should be preserved"
    );
}

#[test]
fn doc_merge_remove_property_extra_key() {
    // RemoveProperty with Extra target removes a key from the extra map.
    let op = DocumentMerge;
    let mut base = NodeRecord::new(TYPE);
    base.set_extra("temp_field", Value::Int(42));
    base.set_extra("keep_field", Value::Int(99));
    let base_bytes = encode_rec(&base);

    let delta = DocDelta::RemoveProperty {
        target: PathTarget::Extra,
        key: Some("temp_field".into()),
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base_bytes), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    assert!(
        merged.get_extra("temp_field").is_none(),
        "temp_field should be removed"
    );
    assert_eq!(
        merged.get_extra("keep_field"),
        Some(&Value::Int(99)),
        "keep_field should be preserved"
    );
}

#[test]
fn doc_merge_remove_property_idempotent() {
    // Removing a non-existent property is a no-op.
    let op = DocumentMerge;
    let mut base = NodeRecord::new(TYPE);
    base.set(1, Value::Int(100));
    let base_bytes = encode_rec(&base);

    let delta = DocDelta::RemoveProperty {
        target: PathTarget::PropField(999), // doesn't exist
        key: None,
    };
    let operand = delta.encode().expect("encode");

    let result = op.fold(Some(&base_bytes), &[&operand]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    assert_eq!(merged.props.get(&1), Some(&Value::Int(100)));
}

// ── Extra-delta batching (batch rmpv round-trips) ────────────────────────

#[test]
fn doc_merge_consecutive_deltas_of_one_extra_property_add_up() {
    // Each of several deltas in a row changes what the one before it left.
    let op = DocumentMerge;

    let initial = make_rmpv_map(vec![("x", rmpv::Value::Integer(0.into()))]);
    let rec = make_record_with_doc("counters", initial);
    let base = encode_rec(&rec);

    // Three consecutive SetPath deltas, all targeting PathTarget::Extra.
    let d1 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["counters".into(), "x".into()],
        value: rmpv::Value::Integer(1.into()),
    };
    let d2 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["counters".into(), "y".into()],
        value: rmpv::Value::Integer(2.into()),
    };
    let d3 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["counters".into(), "z".into()],
        value: rmpv::Value::Integer(3.into()),
    };

    let op1 = d1.encode().expect("encode d1");
    let op2 = d2.encode().expect("encode d2");
    let op3 = d3.encode().expect("encode d3");

    let result = op.fold(Some(&base), &[&op1, &op2, &op3]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    let doc_val = merged.get_extra("counters").expect("counters key");
    let Value::Document(doc) = doc_val else {
        panic!("expected Document, got {doc_val:?}");
    };
    use coordinode_core::graph::document::extract_at_path;
    assert_eq!(
        extract_at_path(doc, &["x"]),
        rmpv::Value::Integer(1.into()),
        "x should be 1"
    );
    assert_eq!(
        extract_at_path(doc, &["y"]),
        rmpv::Value::Integer(2.into()),
        "y should be 2"
    );
    assert_eq!(
        extract_at_path(doc, &["z"]),
        rmpv::Value::Integer(3.into()),
        "z should be 3"
    );
}

#[test]
fn doc_merge_mixed_extra_and_propfield_deltas() {
    // Deltas of declared and undeclared properties in turn: neither kind
    // loses what the other wrote.
    let op = DocumentMerge;

    // Field 7 stores a Document-typed property (PropField target requires Document).
    let field7_doc = make_rmpv_map(vec![("inner", rmpv::Value::Integer(10.into()))]);
    let mut base_rec = NodeRecord::new(TYPE);
    base_rec.set(7, Value::Document(field7_doc));
    let initial_meta = make_rmpv_map(vec![("a", rmpv::Value::Integer(0.into()))]);
    base_rec.set_extra("meta", Value::Document(initial_meta));
    let base = encode_rec(&base_rec);

    // Extra delta — sets meta.a = 42.
    let d_extra = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["meta".into(), "a".into()],
        value: rmpv::Value::Integer(42.into()),
    };
    // PropField delta — sets field 7's "inner" key to 99.
    let d_prop = DocDelta::SetPath {
        target: PathTarget::PropField(7),
        path: vec!["inner".into()],
        value: rmpv::Value::Integer(99.into()),
    };
    // Another Extra delta — sets meta.b = 7.
    let d_extra2 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["meta".into(), "b".into()],
        value: rmpv::Value::Integer(7.into()),
    };

    let op1 = d_extra.encode().expect("encode d_extra");
    let op2 = d_prop.encode().expect("encode d_prop");
    let op3 = d_extra2.encode().expect("encode d_extra2");

    let result = op.fold(Some(&base), &[&op1, &op2, &op3]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    // PropField 7's "inner" key should be updated to 99.
    let field7 = merged.props.get(&7).expect("field 7 must exist");
    let Value::Document(f7_doc) = field7 else {
        panic!("expected Document for field 7, got {field7:?}");
    };
    use coordinode_core::graph::document::extract_at_path;
    assert_eq!(
        extract_at_path(f7_doc, &["inner"]),
        rmpv::Value::Integer(99.into()),
        "field7.inner = 99"
    );

    // Extra "meta" should have both changes from d_extra and d_extra2.
    let doc_val = merged.get_extra("meta").expect("meta key");
    let Value::Document(doc) = doc_val else {
        panic!("expected Document, got {doc_val:?}");
    };
    assert_eq!(
        extract_at_path(doc, &["a"]),
        rmpv::Value::Integer(42.into()),
        "meta.a = 42"
    );
    assert_eq!(
        extract_at_path(doc, &["b"]),
        rmpv::Value::Integer(7.into()),
        "meta.b = 7"
    );
}

#[test]
fn doc_merge_setpath_then_remove_property_extra() {
    // A path set in a property that the next delta removes: the removal comes
    // after the set, and the property is gone.
    let op = DocumentMerge;

    let initial = make_rmpv_map(vec![
        ("keep", rmpv::Value::Integer(1.into())),
        ("drop", rmpv::Value::Integer(2.into())),
    ]);
    let rec = make_record_with_doc("data", initial);
    let base = encode_rec(&rec);

    // Set "data.new_field" first.
    let d_set = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["data".into(), "new_field".into()],
        value: rmpv::Value::Boolean(true),
    };
    // Then remove the entire "drop" top-level extra key.
    let d_remove = DocDelta::RemoveProperty {
        target: PathTarget::Extra,
        key: Some("drop".into()),
    };

    let op1 = d_set.encode().expect("encode d_set");
    let op2 = d_remove.encode().expect("encode d_remove");

    let result = op.fold(Some(&base), &[&op1, &op2]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    // "drop" was a top-level extra key and should be gone.
    assert!(
        merged.get_extra("drop").is_none(),
        "'drop' key should have been removed"
    );

    // "data" with its nested values (keep + new_field) should remain.
    let doc_val = merged.get_extra("data").expect("data key");
    let Value::Document(doc) = doc_val else {
        panic!("expected Document, got {doc_val:?}");
    };
    use coordinode_core::graph::document::extract_at_path;
    assert_eq!(
        extract_at_path(doc, &["new_field"]),
        rmpv::Value::Boolean(true),
        "data.new_field should be true"
    );
    assert_eq!(
        extract_at_path(doc, &["keep"]),
        rmpv::Value::Integer(1.into()),
        "data.keep should be 1"
    );
}

/// A whole-property set keeps the value's type (a timestamp, a vector, a
/// blob stay what they are, unlike a document path set), replaces what the
/// property held, and leaves every other property as it was.
#[test]
fn doc_merge_set_property_keeps_the_value_type() {
    let op = DocumentMerge;
    let mut base = NodeRecord::new(TYPE);
    base.set(1, Value::Timestamp(100));
    base.set(2, Value::Blob(vec![7; 64]));
    base.set_extra("note", Value::Timestamp(5));
    let base_bytes = encode_rec(&base);

    let set_ts = DocDelta::SetProperty {
        target: PathTarget::PropField(1),
        key: None,
        value: Value::Timestamp(200),
    };
    let set_vec = DocDelta::SetProperty {
        target: PathTarget::PropField(3),
        key: None,
        value: Value::Vector(vec![0.5, 1.5]),
    };
    let set_extra = DocDelta::SetProperty {
        target: PathTarget::Extra,
        key: Some("seen".into()),
        value: Value::Timestamp(300),
    };
    let ops: Vec<Vec<u8>> = [set_ts, set_vec, set_extra]
        .iter()
        .map(|d| d.encode().expect("encode"))
        .collect();
    let refs: Vec<&[u8]> = ops.iter().map(Vec::as_slice).collect();

    let result = op.fold(Some(&base_bytes), &refs).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    assert_eq!(merged.props.get(&1), Some(&Value::Timestamp(200)));
    assert_eq!(merged.props.get(&2), Some(&Value::Blob(vec![7; 64])));
    assert_eq!(merged.props.get(&3), Some(&Value::Vector(vec![0.5, 1.5])));
    assert_eq!(merged.get_extra("seen"), Some(&Value::Timestamp(300)));
    assert_eq!(merged.get_extra("note"), Some(&Value::Timestamp(5)));
}

/// A whole-property set ordered after a path set on the overflow map is
/// applied after it: the pending overflow document is folded first, so
/// neither change is lost and the set's value keeps its type.
#[test]
fn doc_merge_set_property_after_an_extra_path_set() {
    let op = DocumentMerge;
    let rec = make_record_with_doc("meta", make_rmpv_map(vec![]));
    let base = encode_rec(&rec);

    let path = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["meta".into(), "a".into()],
        value: rmpv::Value::Integer(1.into()),
    };
    let set = DocDelta::SetProperty {
        target: PathTarget::Extra,
        key: Some("seen".into()),
        value: Value::Timestamp(9),
    };
    let op1 = path.encode().expect("encode");
    let op2 = set.encode().expect("encode");

    let result = op.fold(Some(&base), &[&op1, &op2]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    assert_eq!(merged.get_extra("seen"), Some(&Value::Timestamp(9)));
    let Some(Value::Document(meta)) = merged.get_extra("meta") else {
        panic!("meta must stay a document");
    };
    assert_eq!(
        coordinode_core::graph::document::extract_at_path(meta, &["a"]),
        rmpv::Value::Integer(1.into())
    );
}

/// A path set in one undeclared property leaves the others as they are stored,
/// whether they were there before or set by an earlier delta, and a property
/// set twice is what the last of the two that applies makes it. Bug
/// prevented: the path took every undeclared property through a document that
/// has no timestamp, and `seen` came back null.
#[test]
fn doc_merge_extra_path_set_keeps_the_types_of_other_properties() {
    use coordinode_core::budget::QueryBudget;
    let path_set = |value: i64| DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["meta".into(), "a".into()],
        value: value.into(),
    };
    let set = |name: &str, value: Value| DocDelta::SetProperty {
        target: PathTarget::Extra,
        key: Some(name.into()),
        value,
    };
    let empty = make_record_with_doc("meta", make_rmpv_map(vec![]));
    let mut typed = empty.clone();
    let others = [
        ("seen", Value::Timestamp(9)),
        ("place", Value::Vector(vec![0.5; 3])),
        ("raw", Value::Blob(vec![1, 2])),
        ("list", Value::Array(vec![Value::Timestamp(1)])),
        (
            "map",
            Value::Map([("t".into(), Value::Timestamp(2))].into()),
        ),
    ];
    for (name, value) in &others {
        typed.set_extra(*name, value.clone());
    }
    let sets: Vec<DocDelta> = others
        .iter()
        .map(|(name, value)| set(name, value.clone()))
        .collect();
    let after = |last: DocDelta| [sets.as_slice(), &[last]].concat();
    let before = [&[path_set(1)], sets.as_slice()].concat();
    let one = Value::Document(make_rmpv_map(vec![("a", 1.into())]));
    for (what, base, deltas, meta) in [
        ("stored", &typed, vec![path_set(1)], &one),
        ("set before", &empty, after(path_set(1)), &one),
        ("set after", &empty, before, &one),
        // Nothing is written below a value that is no document.
        (
            "set whole, then below",
            &typed,
            vec![set("meta", Value::Timestamp(5)), path_set(1)],
            &Value::Timestamp(5),
        ),
        (
            "set below, then whole",
            &typed,
            vec![path_set(1), set("meta", Value::Int(7))],
            &Value::Int(7),
        ),
    ] {
        let operands: Vec<Vec<u8>> = deltas.iter().map(|d| d.encode().expect("encode")).collect();
        let operands: Vec<&[u8]> = operands.iter().map(Vec::as_slice).collect();
        let folded = DocumentMerge
            .fold(Some(&encode_rec(base)), &operands)
            .expect("merge");
        let folded = decode_node_record(&folded).expect("decode");
        let budget = QueryBudget::new(1 << 20);
        let mut charge = budget.reserve(base.held_bytes()).expect("room");
        let mut rebuilt = base.clone();
        super::apply_doc_deltas_charged(&mut rebuilt, &deltas, &mut charge).expect("room");
        for (how, record) in [("folded", folded), ("rebuilt", rebuilt)] {
            assert_eq!(record.get_extra("meta"), Some(meta), "{what}, {how}");
            for (name, value) in &others {
                assert_eq!(record.get_extra(name), Some(value), "{what}, {how}");
            }
        }
    }
}

#[test]
fn doc_merge_a_whole_record_replaces_what_deltas_before_it_made() {
    // A record among the operands is the new base: nothing of the one before
    // it, or of the deltas applied to that one, is left.
    let op = DocumentMerge;

    // First base: node with "score" = 0 in extra.
    let initial = make_rmpv_map(vec![("value", rmpv::Value::Integer(0.into()))]);
    let base1_rec = make_record_with_doc("score", initial);
    let base1 = encode_rec(&base1_rec);

    // Delta applied to base1 (sets score.value = 10).
    let d1 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["score".into(), "value".into()],
        value: rmpv::Value::Integer(10.into()),
    };

    // Second base reset (new full NodeRecord with different label).
    let mut base2_rec = NodeRecord::new(OTHER);
    base2_rec.set_extra("flag", Value::Bool(true));
    let base2 = encode_rec(&base2_rec);

    // Delta applied to base2 (sets a new extra key).
    let d2 = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["note".into()],
        value: rmpv::Value::String("after reset".into()),
    };

    let op1 = d1.encode().expect("encode d1");
    let op2 = d2.encode().expect("encode d2");

    // Operands: delta1, then a full NodeRecord (base reset), then delta2.
    let result = op.fold(Some(&base1), &[&op1, &base2, &op2]).expect("merge");
    let merged = decode_node_record(&result).expect("decode");

    // Final state should be base2 + d2 applied (base2's label, flag=true, note="after reset").
    // d1's effect should be gone (applied to base1 which was replaced).
    assert_eq!(merged.labels, [OTHER], "label should be from base2");
    assert_eq!(
        merged.get_extra("flag"),
        Some(&Value::Bool(true)),
        "flag from base2 should be present"
    );
    assert_eq!(
        merged.get_extra("note"),
        Some(&Value::String("after reset".into())),
        "note from d2 should be set"
    );
    // score from base1 is gone — the reset wiped it.
    assert!(
        merged.get_extra("score").is_none(),
        "score from base1 should be gone after reset"
    );
}

/// An operand under the mark of release 0.10 is never applied: its path was
/// written for other rules, so the merge refuses it whatever it holds, over
/// a record and without one, and a record cannot be read from it.
#[test]
fn an_operand_of_release_0_10_is_refused_not_applied() {
    let op = DocumentMerge;
    let delta = DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["config".into(), "ssid".into()],
        value: rmpv::Value::String("home".into()),
    };
    let now = delta.encode().expect("encode delta");
    assert_eq!(now[0], PREFIX_DOC_DELTA);
    let mut old = now.clone();
    old[0] = PREFIX_DOC_DELTA_0_10;

    assert!(op.fold(None, &[&old]).is_err());
    let base = encode_rec(&make_record_with_doc("config", make_rmpv_map(vec![])));
    assert!(op.fold(Some(&base), &[&old]).is_err());
    assert!(op.fold(Some(&base), &[&now, &old]).is_err());
    assert!(NodeRecord::from_msgpack(&old).is_err());
    assert!(NodeRecord::labels_from_msgpack(&old).is_err());
    // The same bytes under this build's mark are applied.
    op.fold(Some(&base), &[&now]).expect("merge");
}

/// A list of `len` numbers with room for no more.
fn full_list(len: i64) -> rmpv::Value {
    rmpv::Value::Array((0..len).map(rmpv::Value::from).collect())
}

fn list_room(rec: &NodeRecord) -> usize {
    match rec.get(1) {
        Some(Value::Document(rmpv::Value::Map(entries))) => match &entries[0].1 {
            rmpv::Value::Array(items) => items.capacity(),
            other => panic!("{other:?}"),
        },
        other => panic!("{other:?}"),
    }
}

/// Deltas applied under a charge make the record they make without one, and
/// the charge ends at what the record holds: every kind of delta, on what
/// stands there and where nothing does, declared and by name.
#[test]
fn deltas_applied_under_a_charge_make_the_same_record() {
    use coordinode_core::budget::QueryBudget;
    let path = |fields: &[&str]| -> Vec<String> { fields.iter().map(|f| (*f).into()).collect() };
    let mut deltas = Vec::new();
    for (target, below) in [
        (PathTarget::PropField(1), path(&[])),
        (PathTarget::PropField(2), path(&[])),
        (PathTarget::PropField(9), path(&[])),
        (PathTarget::Extra, path(&["doc"])),
        (PathTarget::Extra, path(&["fresh"])),
    ] {
        let at = |field: &str| [below.clone(), path(&[field])].concat();
        for value in [
            rmpv::Value::from(1),
            rmpv::Value::from("some text"),
            full_list(9),
        ] {
            deltas.extend([
                DocDelta::SetPath {
                    target: target.clone(),
                    path: at("made"),
                    value: value.clone(),
                },
                DocDelta::ArrayPush {
                    target: target.clone(),
                    path: at("list"),
                    value: value.clone(),
                },
                DocDelta::ArrayAddToSet {
                    target: target.clone(),
                    path: at("list"),
                    value: value.clone(),
                },
                DocDelta::ArrayPull {
                    target: target.clone(),
                    path: at("list"),
                    value,
                },
            ]);
        }
        deltas.push(DocDelta::Increment {
            target: target.clone(),
            path: at("count"),
            amount: 1.5,
        });
        deltas.push(DocDelta::DeletePath {
            target: target.clone(),
            path: at("made"),
        });
        deltas.push(DocDelta::SetPath {
            target,
            path: below,
            value: rmpv::Value::from("plain"),
        });
    }
    for field in 10..30 {
        deltas.push(DocDelta::SetProperty {
            target: PathTarget::PropField(field),
            key: None,
            value: Value::String("whole".into()),
        });
        deltas.push(DocDelta::SetProperty {
            target: PathTarget::Extra,
            key: Some(format!("name{field}")),
            value: Value::Int(1),
        });
    }
    deltas.push(DocDelta::RemoveProperty {
        target: PathTarget::PropField(12),
        key: None,
    });
    deltas.push(DocDelta::RemoveProperty {
        target: PathTarget::Extra,
        key: Some("name12".into()),
    });

    let mut base = make_record_with_doc("doc", make_rmpv_map(vec![("list", full_list(8))]));
    base.set(
        1,
        Value::Document(make_rmpv_map(vec![("list", full_list(8))])),
    );
    base.set(2, Value::Vector(vec![0.5; 9]));
    let apply = |deltas: &[DocDelta]| {
        let mut plain = base.clone();
        super::apply_doc_deltas_to_record(&mut plain, deltas);
        let budget = QueryBudget::new(1 << 20);
        let mut charge = budget.empty_charge();
        let mut paid = base.clone();
        charge.grow(paid.held_bytes()).expect("room");
        super::apply_doc_deltas_charged(&mut paid, deltas, &mut charge).expect("room");
        assert_eq!(paid, plain, "{deltas:?}");
        assert_eq!(charge.bytes(), paid.held_bytes(), "{deltas:?}");
        drop(charge);
        assert_eq!(budget.memory_used(), 0);
    };
    for delta in &deltas {
        apply(core::slice::from_ref(delta));
    }
    apply(&deltas);
}

/// Room for the value and not for the list it is pushed to is a refusal
/// before the list grows, not after. Bug prevented: the value alone was
/// charged first, and the doubled list once it had been made.
#[test]
fn a_full_list_is_not_grown_without_room_for_it() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let mut rec = NodeRecord::new(TYPE);
    rec.set(
        1,
        Value::Document(make_rmpv_map(vec![("list", full_list(64))])),
    );
    let push = [DocDelta::ArrayPush {
        target: PathTarget::PropField(1),
        path: vec!["list".into()],
        value: rmpv::Value::from("z"),
    }];
    let held = rec.held_bytes();
    let doubled = 128 * core::mem::size_of::<rmpv::Value>() as u64;
    let value = push[0].value_bytes();

    let short = QueryBudget::new(held + value + doubled - 1);
    let mut charge = short.empty_charge();
    charge.grow(held).expect("room for the record");
    let refused = super::apply_doc_deltas_charged(&mut rec, &push, &mut charge);
    assert!(
        matches!(refused, Err(BudgetStop::Memory { .. })),
        "{refused:?}"
    );
    assert_eq!(list_room(&rec), 64, "the list grew before it was refused");
    assert_eq!(rec.held_bytes(), held);

    let enough = QueryBudget::new(held + value + doubled);
    let mut charge = enough.empty_charge();
    charge.grow(held).expect("room for the record");
    super::apply_doc_deltas_charged(&mut rec, &push, &mut charge).expect("room to grow");
    assert_eq!(list_room(&rec), 128);
    assert_eq!(charge.bytes(), rec.held_bytes());
}

/// The table of a record's properties is paid for before it doubles too.
#[test]
fn a_full_table_of_properties_is_not_grown_without_room_for_it() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let mut rec = NodeRecord::new(TYPE);
    let mut field = 0;
    while field == 0 || rec.props.len() < rec.props.capacity() {
        field += 1;
        rec.set(field, Value::Int(1));
    }
    let room = rec.props.capacity();
    let budget = QueryBudget::new(rec.held_bytes() + 64);
    let mut charge = budget.empty_charge();
    charge.grow(rec.held_bytes()).expect("room for the record");
    let set = [DocDelta::SetProperty {
        target: PathTarget::PropField(field + 1),
        key: None,
        value: Value::Int(2),
    }];
    let refused = super::apply_doc_deltas_charged(&mut rec, &set, &mut charge);
    assert!(
        matches!(refused, Err(BudgetStop::Memory { .. })),
        "{refused:?}"
    );
    assert_eq!((rec.props.len(), rec.props.capacity()), (room, room));
}

/// Bytes a table with room for `room` entries of `T` takes at least: its
/// slots, a power of two of them, and their control bytes.
fn table_at_least<T>(room: usize) -> u64 {
    let slots = match room {
        0 => 0,
        1..4 => 4,
        4..8 => 8,
        _ => (room * 8 / 7).next_power_of_two(),
    };
    (slots * (core::mem::size_of::<T>() + 1)) as u64
}

/// The deltas that give a record its property number `at`, declared and by
/// name.
fn new_property(at: u32) -> [DocDelta; 2] {
    [
        DocDelta::SetProperty {
            target: PathTarget::PropField(at),
            key: None,
            value: Value::Int(1),
        },
        DocDelta::SetProperty {
            target: PathTarget::Extra,
            key: Some(format!("{at:04}")),
            value: Value::Int(1),
        },
    ]
}

/// The first property of a record is refused where the three entries its
/// table is said to have room for fit, and the four slots it allocates do
/// not. Bug prevented: slots were counted by the room they give, and a key
/// beside its value without the padding between them.
#[test]
fn the_first_property_is_not_set_without_room_for_its_table() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    let slots = [
        table_at_least::<(u32, Value)>(1),
        table_at_least::<(String, Value)>(1) + 4,
    ];
    for (delta, table) in new_property(1).into_iter().zip(slots) {
        let mut rec = NodeRecord::new(TYPE);
        let limit = rec.held_bytes() + delta.value_bytes() + table - 1;
        let budget = QueryBudget::new(limit);
        let mut charge = budget.empty_charge();
        charge.grow(rec.held_bytes()).expect("room for the record");
        let delta = core::slice::from_ref(&delta);
        let refused = super::apply_doc_deltas_charged(&mut rec, delta, &mut charge);
        assert!(
            matches!(refused, Err(BudgetStop::Memory { .. })),
            "{delta:?}: {refused:?}"
        );
        assert_eq!(rec.props.capacity(), 0);
        assert!(rec.extra.is_none());
    }
}

/// At every size a table of properties moves to a larger one, both are paid
/// for while they are both there, and the larger one for as long as it is.
#[test]
fn both_tables_of_properties_are_paid_for_while_one_moves() {
    use coordinode_core::budget::QueryBudget;
    let mut rec = NodeRecord::new(TYPE);
    for at in 0..120 {
        for delta in new_property(at) {
            let tables = |rec: &NodeRecord| {
                let extra = rec.extra.as_ref().map_or(0, |extra| extra.capacity());
                (
                    table_at_least::<(u32, Value)>(rec.props.capacity()),
                    table_at_least::<(String, Value)>(extra),
                )
            };
            let budget = QueryBudget::new(1 << 30);
            let mut charge = budget.empty_charge();
            charge.grow(rec.held_bytes()).expect("room");
            let before = tables(&rec);
            super::apply_doc_deltas_charged(&mut rec, &[delta], &mut charge).expect("room");
            let after = tables(&rec);
            let mut both = after.0 + after.1;
            for (old, new) in [(before.0, after.0), (before.1, after.1)] {
                if old != new {
                    both += old;
                }
            }
            assert!(budget.memory_peak() >= both, "property {at}");
            assert!(charge.bytes() >= after.0 + after.1, "property {at}");
        }
    }
}

/// A path set in one undeclared property takes what that property needs,
/// however large the others are.
#[test]
fn one_undeclared_property_is_changed_without_a_copy_of_the_others() {
    use coordinode_core::budget::QueryBudget;
    let mut rec = make_record_with_doc("meta", make_rmpv_map(vec![("a", 1.into())]));
    rec.set_extra("text", Value::String("t".repeat(1 << 20)));
    let held = rec.held_bytes();
    let change = [DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec!["meta".into(), "a".into()],
        value: rmpv::Value::from(2),
    }];
    let budget = QueryBudget::new(held + 1024);
    let mut charge = budget.reserve(held).expect("room");
    super::apply_doc_deltas_charged(&mut rec, &change, &mut charge).expect("room");
    let meta = Value::Document(make_rmpv_map(vec![("a", 2.into())]));
    assert_eq!(rec.get_extra("meta"), Some(&meta));
    assert_eq!(charge.bytes(), rec.held_bytes());
}

/// Many deltas of one record are left where the query is stopped. Bug
/// prevented: they were applied to the last one, whatever became of it.
#[test]
fn deltas_of_one_record_stop_midway() {
    use coordinode_core::budget::{BudgetStop, QueryBudget};
    use core::sync::atomic::{AtomicU64, Ordering};
    // The time is how often it was asked for.
    static CHECKS: AtomicU64 = AtomicU64::new(0);
    fn clock() -> u64 {
        CHECKS.fetch_add(1, Ordering::Relaxed)
    }
    const DELTAS: u32 = 5000;
    let deltas: Vec<DocDelta> = (0..DELTAS).map(|at| new_property(at)[0].clone()).collect();
    let mut rec = NodeRecord::new(TYPE);
    let budget = QueryBudget::new(1 << 30).with_deadline(1, clock);
    let mut charge = budget.reserve(rec.held_bytes()).expect("room");
    let stopped = super::apply_doc_deltas_charged(&mut rec, &deltas, &mut charge);
    assert_eq!(stopped, Err(BudgetStop::Deadline));
    let applied = rec.props.len();
    assert!(0 < applied && applied < DELTAS as usize, "{applied}");
}

/// A projected record is the whole one, folded, seen through the properties
/// asked for. A large property beside them costs nothing, in the record or in
/// a delta; one asked for is paid for, and refused past the budget.
#[test]
fn a_projection_under_deltas_is_the_folded_record_without_the_rest() {
    use super::{DeltaOperandError, project_node_charged};
    use coordinode_core::budget::QueryBudget;
    let big = || Value::String("b".repeat(1 << 20));
    let mut record = NodeRecord::new(TYPE);
    record.set(1, Value::Int(10));
    record.set(2, big());
    record.set_extra("name", Value::String("ada".into()));
    record.set_extra("body", big());
    let set = |target, key: Option<&str>, value| {
        let key = key.map(str::to_string);
        DocDelta::SetProperty { target, key, value }
            .encode()
            .expect("encode")
    };
    let deltas = [
        set(PathTarget::PropField(1), None, Value::Int(20)),
        set(PathTarget::PropField(2), None, big()),
        set(PathTarget::Extra, Some("body"), big()),
        set(
            PathTarget::Extra,
            Some("name"),
            Value::String("grace".into()),
        ),
    ];
    let project = |fields: &[u32], names: &[&str], limit: u64| {
        let budget = QueryBudget::new(limit);
        let mut charge = budget.empty_charge();
        let operands = deltas.iter().map(Vec::as_slice);
        project_node_charged(&encode_rec(&record), operands, (fields, names), &mut charge)
    };
    let seen = project(&[1], &["name"], 16 << 10).expect("within the budget");
    assert_eq!(seen.props.get(&1), Some(&Value::Int(20)));
    assert_eq!(seen.props.len(), 1);
    let extra = seen.extra.expect("the name");
    assert_eq!(extra.get("name"), Some(&Value::String("grace".into())));
    assert_eq!(extra.len(), 1);
    assert!(matches!(
        project(&[2], &[], 16 << 10),
        Err(DeltaOperandError::Budget(_))
    ));
}
