use super::*;

/// `value` through the text a dump holds.
fn through_text(value: &Value) -> Value {
    let text = encode(value).to_string();
    decode(&serde_json::from_str(&text).unwrap()).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn map(fields: &[(&str, Value)]) -> Value {
    Value::Map(
        fields
            .iter()
            .map(|(name, value)| ((*name).to_owned(), value.clone()))
            .collect(),
    )
}

fn text(s: &str) -> rmpv::Value {
    rmpv::Value::from(s)
}

/// Every kind of value is read back as it was, and one inside another too.
#[test]
fn every_value_is_read_back_as_it_was() {
    let kinds = [
        Value::Null,
        Value::Bool(true),
        Value::Int(i64::MIN),
        Value::Float(2.0),
        Value::Float(f64::MIN_POSITIVE),
        Value::Float(f64::INFINITY),
        Value::Float(f64::NEG_INFINITY),
        Value::String("_binary".into()),
        Value::Timestamp(i64::MAX),
        Value::Vector(Vec::new()),
        Value::Vector(vec![0.1, f32::MIN_POSITIVE, f32::INFINITY]),
        Value::MultiVector(vec![vec![0.1, 1.0], vec![-0.3, 2.0]]),
        Value::Binary(Vec::new()),
        Value::Binary(vec![0x00, 0x80, 0xff, 0x3a]),
        Value::Blob(vec![0xff]),
        Value::Geo(GeoValue::Point {
            lat: 0.1,
            lon: -180.0,
        }),
        Value::Path(PathValue {
            nodes: vec![1, u64::MAX],
            rels: vec![PathRel {
                edge_type: "A:B".into(),
                source: 1,
                target: u64::MAX,
                discriminator: Some(Value::Binary(vec![1])),
            }],
        }),
        map(&[]),
    ];
    for value in &kinds {
        assert_eq!(&through_text(value), value);
        let within = Value::Array(vec![map(&[("a", value.clone()), ("b", Value::Null)])]);
        assert_eq!(through_text(&within), within);
    }
    // No NaN equals another.
    let nan = through_text(&Value::Array(vec![
        Value::Float(f64::NAN),
        Value::Vector(vec![f32::NAN]),
    ]));
    assert!(
        matches!(&nan, Value::Array(items)
            if matches!(&items[..], [Value::Float(f), Value::Vector(v)]
                if f.is_nan() && v.len() == 1 && v[0].is_nan())),
        "{nan:?}"
    );
}

/// A map stays the map it is when its one field is called as a type is, when
/// it holds such a map, and when it was wrapped for that already.
#[test]
fn a_map_that_looks_like_another_value_stays_a_map() {
    let mut value = Value::String("ff".into());
    for name in ["_binary", "_map", "_map", "_document", "_", "_unknown"] {
        value = map(&[(name, value)]);
        assert_eq!(through_text(&value), value);
    }
    // Two fields are no value of a type, whatever they are called.
    let beside = map(&[
        ("_binary", Value::String("ff".into())),
        ("_map", Value::Null),
    ]);
    assert_eq!(
        encode(&beside),
        serde_json::json!({"_binary": "ff", "_map": null})
    );
    assert_eq!(through_text(&beside), beside);
}

/// A document keeps what JSON has no form for: the width of its numbers, a
/// string that is not UTF-8, extension types, and keys that are no text, not
/// in order or there twice.
#[test]
fn a_document_is_read_back_as_it_was() {
    use rmpv::Value as Doc;
    let not_text = string_of(vec![0x66, 0xff]).unwrap();
    assert!(matches!(&not_text, Doc::String(s) if s.is_err() && s.as_bytes() == [0x66, 0xff]));
    let one = |key: Doc, value: Doc| Doc::Map(vec![(key, value)]);
    let documents = [
        Doc::Nil,
        Doc::from(-1),
        Doc::from(u64::MAX),
        Doc::F32(0.1),
        Doc::F32(f32::INFINITY),
        Doc::F64(0.1),
        Doc::F64(f64::NEG_INFINITY),
        Doc::Binary(vec![0, 0x80]),
        Doc::Ext(-1, vec![1, 2]),
        not_text.clone(),
        Doc::Map(Vec::new()),
        Doc::Map(vec![(text("a"), Doc::Nil), (text("b"), Doc::Nil)]),
        Doc::Map(vec![(text("b"), Doc::Nil), (text("a"), Doc::Nil)]),
        Doc::Map(vec![(text("a"), Doc::from(1)), (text("a"), Doc::from(2))]),
        one(Doc::from(1), Doc::Nil),
        one(text("1"), Doc::Nil),
        one(not_text, Doc::Nil),
        one(Doc::Binary(vec![1]), Doc::Nil),
        one(text("_binary"), text("ff")),
        one(text("_entries"), Doc::Array(Vec::new())),
    ];
    for document in documents {
        let value = Value::Document(document.clone());
        assert_eq!(through_text(&value), value);
        let nested = Value::Document(Doc::Array(vec![one(text("in"), document)]));
        assert_eq!(through_text(&nested), nested);
    }
}

/// Maps of one field called as a type is, one within another over bytes, are
/// read back as they were, and each is encoded once.
/// Bug prevented: such a map was encoded as an object and then again as a list
/// of entries, so every level doubled the work: 60 of them never ended.
#[test]
fn nested_maps_that_look_like_values_are_encoded_once() {
    let bytes = vec![0x00, 0x80, 0xff];
    let mut document = rmpv::Value::Binary(bytes.clone());
    let mut value = Value::Binary(bytes);
    for _ in 0..60 {
        document = rmpv::Value::Map(vec![(text("_x"), document)]);
        value = map(&[("_x", value)]);
    }
    // Not through a line of text: its reader goes 128 levels deep, and each
    // of these takes several.
    for value in [Value::Document(document), value] {
        assert_eq!(decode(&encode(&value)).unwrap(), value);
    }
}

/// What names a type and is no value of it is refused by that name.
#[test]
fn a_malformed_value_is_refused() {
    for (json, name) in [
        (serde_json::json!({"_geo": {"Point": {"lat": 1}}}), "_geo"),
        (serde_json::json!({"_path": {"nodes": [1]}}), "_path"),
        (
            serde_json::json!({"_path": {"nodes": [1], "rels": [{"type": "T"}]}}),
            "_path",
        ),
        (
            serde_json::json!({"_document": {"_ext": {"type": 300, "data": ""}}}),
            "_ext",
        ),
        (
            serde_json::json!({"_document": {"_entries": [[1]]}}),
            "_entries",
        ),
        (serde_json::json!({"_document": {"_string": 1}}), "_string"),
        (serde_json::json!({"_document": {"_f32": "1"}}), "_f32"),
        // A type of values alone is none of a document's.
        (
            serde_json::json!({"_document": {"_vector": [1]}}),
            "_vector",
        ),
        (serde_json::json!({"a": [{"_float": 1.0}]}), "_float"),
    ] {
        let refused = decode(&json);
        assert!(
            matches!(&refused, Err(RestoreError::InvalidFormat(m)) if m.contains(name)),
            "{json}: {refused:?}"
        );
    }
}
