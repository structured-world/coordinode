use super::*;

fn equal_hash(value: &Value) -> u64 {
    use core::hash::Hasher as _;
    let mut state = rustc_hash::FxHasher::default();
    value.hash_equal(&mut state);
    state.finish()
}

/// The path of one relationship `R` from node 1 to node 2, identified by
/// `discriminator`.
fn path_over(discriminator: Option<Value>) -> Value {
    Value::Path(PathValue {
        nodes: vec![1, 2],
        rels: vec![PathRel {
            edge_type: "R".into(),
            source: 1,
            target: 2,
            discriminator,
        }],
    })
}

/// Paths over different relationships of one pair are different paths, one
/// identified by an empty value and one not identified by any among them:
/// they compare and hash apart, and each keeps its identifier as a document.
#[test]
fn a_path_is_told_from_another_by_the_identifiers_of_its_relationships() {
    let ids = [
        None,
        Some(Value::Binary(vec![])),
        Some(Value::Binary(vec![0; 16])),
        Some(Value::String(String::new())),
    ];
    for (i, one) in ids.iter().enumerate() {
        for (j, other) in ids.iter().enumerate() {
            let (a, b) = (path_over(one.clone()), path_over(other.clone()));
            assert_eq!(a == b, i == j, "{one:?} and {other:?}");
            assert_eq!(
                equal_hash(&a) == equal_hash(&b),
                i == j,
                "{one:?} and {other:?}"
            );
        }
        let document = path_over(one.clone()).to_rmpv();
        let stored = document["rels"][0]
            .as_map()
            .expect("a relationship is a map")
            .iter()
            .find(|(key, _)| key.as_str() == Some("discriminator"))
            .map(|(_, value)| value.clone());
        assert_eq!(stored, one.as_ref().map(Value::to_rmpv));
    }
    // What the identifier allocated is held by the path.
    let without = path_over(None).held_bytes();
    let with = path_over(Some(Value::Binary(vec![0; 10_000]))).held_bytes();
    assert!(with >= without + 10_000, "{with} over {without}");
}

/// Exact deduplication buckets by `hash_equal` and then compares: equal
/// values hashing apart would keep both copies of one value. Signed zeros
/// are equal, so they must hash alike, inside lists, maps and vectors too.
#[test]
fn equal_values_hash_equal() {
    let pairs = [
        (Value::Float(0.0), Value::Float(-0.0)),
        (
            Value::Vector(vec![0.0, 1.5]),
            Value::Vector(vec![-0.0, 1.5]),
        ),
        (
            Value::Array(vec![Value::Float(-0.0), Value::String("a".into())]),
            Value::Array(vec![Value::Float(0.0), Value::String("a".into())]),
        ),
        (
            Value::Map([("k".to_string(), Value::Float(-0.0))].into()),
            Value::Map([("k".to_string(), Value::Float(0.0))].into()),
        ),
        (
            Value::MultiVector(vec![vec![-0.0]]),
            Value::MultiVector(vec![vec![0.0]]),
        ),
        (
            Value::Geo(GeoValue::Point {
                lat: -0.0,
                lon: 2.0,
            }),
            Value::Geo(GeoValue::Point { lat: 0.0, lon: 2.0 }),
        ),
        (
            Value::Document(rmpv::Value::Map(vec![(
                rmpv::Value::from("k"),
                rmpv::Value::Array(vec![rmpv::Value::F64(-0.0), rmpv::Value::from(7)]),
            )])),
            Value::Document(rmpv::Value::Map(vec![(
                rmpv::Value::from("k"),
                rmpv::Value::Array(vec![rmpv::Value::F64(0.0), rmpv::Value::from(7)]),
            )])),
        ),
        (path_over(None), path_over(None)),
        (
            path_over(Some(Value::Float(0.0))),
            path_over(Some(Value::Float(-0.0))),
        ),
    ];
    for (a, b) in &pairs {
        assert_eq!(a, b);
        assert_eq!(equal_hash(a), equal_hash(b), "{a:?} and {b:?}");
    }
    // Kinds hash apart even where the payload bits coincide.
    assert_ne!(equal_hash(&Value::Int(5)), equal_hash(&Value::Timestamp(5)));
    assert_ne!(
        equal_hash(&Value::String("a".into())),
        equal_hash(&Value::String("b".into()))
    );
    // Content-bearing kinds hash by content, not only by kind: different
    // documents, points and paths do not all share one bucket.
    assert_ne!(
        equal_hash(&Value::Document(rmpv::Value::from(1))),
        equal_hash(&Value::Document(rmpv::Value::from(2)))
    );
    assert_ne!(
        equal_hash(&Value::Geo(GeoValue::Point { lat: 1.0, lon: 2.0 })),
        equal_hash(&Value::Geo(GeoValue::Point { lat: 2.0, lon: 1.0 }))
    );
    assert_ne!(
        equal_hash(&Value::Path(PathValue {
            nodes: vec![1],
            rels: vec![]
        })),
        equal_hash(&Value::Path(PathValue {
            nodes: vec![2],
            rels: vec![]
        }))
    );
}

/// What a value holds grows with what it allocated, through nesting: a
/// budget charging a scalar's size for a long string or a deep document
/// would let a query keep far more than its limit.
#[test]
fn held_bytes_counts_what_a_value_allocated() {
    let inline = core::mem::size_of::<Value>() as u64;
    assert_eq!(Value::Int(7).held_bytes(), inline);
    let text = "x".repeat(10_000);
    assert!(Value::String(text.clone()).held_bytes() >= inline + 10_000);
    let nested = Value::Array(vec![Value::String(text.clone()); 3]);
    assert!(nested.held_bytes() >= 3 * (inline + 10_000));
    let map = Value::Map([("k".to_string(), Value::String(text))].into());
    assert!(map.held_bytes() >= inline + 10_000);
    let doc = Value::Document(rmpv::Value::Array(vec![
        rmpv::Value::Binary(vec![0; 5_000]);
        2
    ]));
    assert!(doc.held_bytes() >= 10_000);
    assert!(Value::Vector(vec![0.0; 1_000]).held_bytes() >= inline + 4_000);
}

#[test]
fn type_names() {
    assert_eq!(Value::Null.type_name(), "NULL");
    assert_eq!(Value::Bool(true).type_name(), "BOOL");
    assert_eq!(Value::Int(42).type_name(), "INT");
    assert_eq!(Value::Float(2.72).type_name(), "FLOAT");
    assert_eq!(Value::String("hi".into()).type_name(), "STRING");
    assert_eq!(Value::Timestamp(1000000).type_name(), "TIMESTAMP");
    assert_eq!(Value::Vector(vec![1.0, 2.0]).type_name(), "VECTOR");
    assert_eq!(Value::Blob(vec![]).type_name(), "BLOB");
    assert_eq!(Value::Array(vec![]).type_name(), "ARRAY");
    assert_eq!(Value::Map(BTreeMap::new()).type_name(), "MAP");
    assert_eq!(
        Value::Geo(GeoValue::Point { lat: 0.0, lon: 0.0 }).type_name(),
        "GEO"
    );
    assert_eq!(Value::Binary(vec![]).type_name(), "BINARY");
    assert_eq!(
        Value::MultiVector(vec![vec![0.0], vec![1.0]]).type_name(),
        "MULTIVECTOR"
    );
}

#[test]
fn multi_vector_rejects_mixed_dim() {
    assert!(Value::try_multi_vector(vec![vec![0.0, 1.0], vec![2.0]]).is_none());
    assert!(Value::try_multi_vector(vec![]).is_none());
    assert!(Value::try_multi_vector(vec![vec![]]).is_none());
    let ok = Value::try_multi_vector(vec![vec![0.0, 1.0], vec![2.0, 3.0]]);
    assert!(matches!(ok, Some(Value::MultiVector(_))));
}

#[test]
fn multi_vector_to_rmpv_shape() {
    let mv = Value::MultiVector(vec![vec![0.5, 1.5], vec![2.5, 3.5]]);
    let rmp = mv.to_rmpv();
    let rmpv::Value::Array(outer) = rmp else {
        unreachable!("MultiVector::to_rmpv must produce outer Array");
    };
    assert_eq!(outer.len(), 2);
    for row in &outer {
        let rmpv::Value::Array(inner) = row else {
            unreachable!("MultiVector::to_rmpv must produce inner Array");
        };
        assert_eq!(inner.len(), 2);
    }
}

#[test]
fn multi_vector_accessor() {
    let mv = Value::MultiVector(vec![vec![1.0, 2.0]]);
    assert_eq!(mv.as_multi_vector().map(|r| r.len()), Some(1));
    assert_eq!(Value::Int(1).as_multi_vector(), None);
}

#[test]
fn is_null() {
    assert!(Value::Null.is_null());
    assert!(!Value::Int(0).is_null());
}

#[test]
fn accessor_methods() {
    assert_eq!(Value::Int(42).as_int(), Some(42));
    assert_eq!(Value::Float(2.72).as_float(), Some(2.72));
    assert_eq!(Value::String("hi".into()).as_str(), Some("hi"));
    assert_eq!(Value::Bool(true).as_bool(), Some(true));
    assert_eq!(
        Value::Vector(vec![1.0, 2.0]).as_vector(),
        Some([1.0f32, 2.0].as_slice())
    );
    assert_eq!(
        Value::Timestamp(1234567890).as_timestamp(),
        Some(1234567890)
    );

    // Wrong type returns None
    assert_eq!(Value::String("hi".into()).as_int(), None);
    assert_eq!(Value::Int(42).as_str(), None);
}

#[test]
fn msgpack_roundtrip_all_types() {
    let values = vec![
        Value::Null,
        Value::Bool(false),
        Value::Int(i64::MAX),
        Value::Float(f64::MIN),
        Value::String("hello world".into()),
        Value::Timestamp(1_700_000_000_000_000),
        Value::Vector(vec![0.1, 0.2, 0.3, 0.4]),
        Value::Blob(vec![0xCA, 0xFE, 0xBA, 0xBE]),
        Value::Array(vec![Value::Int(1), Value::String("two".into())]),
        Value::Map({
            let mut m = BTreeMap::new();
            m.insert("key".into(), Value::Int(42));
            m
        }),
        Value::Geo(GeoValue::Point {
            lat: 48.8566,
            lon: 2.3522,
        }),
        Value::Binary(vec![0xFF, 0x00]),
        Value::Document(rmpv::Value::Map(vec![(
            rmpv::Value::String("nested".into()),
            rmpv::Value::Map(vec![(
                rmpv::Value::String("key".into()),
                rmpv::Value::Integer(42.into()),
            )]),
        )])),
        Value::MultiVector(vec![
            vec![0.1, 0.2, 0.3],
            vec![0.4, 0.5, 0.6],
            vec![0.7, 0.8, 0.9],
        ]),
    ];

    for val in &values {
        let bytes = rmp_serde::to_vec(val).expect("serialize");
        let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
        assert_eq!(val, &restored, "roundtrip failed for {}", val.type_name());
    }
}

#[test]
fn vector_metric_roundtrip() {
    let metrics = vec![
        VectorMetric::Cosine,
        VectorMetric::L2,
        VectorMetric::DotProduct,
        VectorMetric::L1,
    ];
    for m in &metrics {
        let bytes = rmp_serde::to_vec(m).expect("serialize");
        let restored: VectorMetric = rmp_serde::from_slice(&bytes).expect("deserialize");
        assert_eq!(m, &restored);
    }
}

#[test]
fn geo_point_roundtrip() {
    let geo = GeoValue::Point {
        lat: 55.7558,
        lon: 37.6173,
    };
    let bytes = rmp_serde::to_vec(&geo).expect("serialize");
    let restored: GeoValue = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(geo, restored);
}

#[test]
fn nested_array() {
    let val = Value::Array(vec![
        Value::Array(vec![Value::Int(1), Value::Int(2)]),
        Value::String("flat".into()),
    ]);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn nested_map() {
    let mut inner = BTreeMap::new();
    inner.insert("nested".into(), Value::Bool(true));
    let mut outer = BTreeMap::new();
    outer.insert("child".into(), Value::Map(inner));
    outer.insert("name".into(), Value::String("test".into()));

    let val = Value::Map(outer);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn large_vector() {
    let vec = vec![0.5f32; 384]; // typical embedding size
    let val = Value::Vector(vec);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn empty_values() {
    let empties = vec![
        Value::String(String::new()),
        Value::Vector(vec![]),
        Value::Blob(vec![]),
        Value::Array(vec![]),
        Value::Map(BTreeMap::new()),
        Value::Binary(vec![]),
    ];
    for val in &empties {
        let bytes = rmp_serde::to_vec(val).expect("serialize");
        let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
        assert_eq!(val, &restored);
    }
}

#[test]
fn document_type_name() {
    let doc = Value::Document(rmpv::Value::Map(vec![]));
    assert_eq!(doc.type_name(), "DOCUMENT");
}

#[test]
fn document_null_is_null() {
    let doc = Value::Document(rmpv::Value::Nil);
    assert!(!doc.is_null()); // Document(Nil) is NOT Value::Null
}

#[test]
fn document_accessor() {
    let inner = rmpv::Value::String("hello".into());
    let doc = Value::Document(inner.clone());
    assert_eq!(doc.as_document(), Some(&inner));
    assert_eq!(Value::Int(42).as_document(), None);
}

#[test]
fn document_roundtrip_nested_5_levels() {
    // Build 5-level nested document: {a: {b: {c: {d: {e: "deep"}}}}}
    let level5 = rmpv::Value::Map(vec![(
        rmpv::Value::String("e".into()),
        rmpv::Value::String("deep".into()),
    )]);
    let level4 = rmpv::Value::Map(vec![(rmpv::Value::String("d".into()), level5)]);
    let level3 = rmpv::Value::Map(vec![(rmpv::Value::String("c".into()), level4)]);
    let level2 = rmpv::Value::Map(vec![(rmpv::Value::String("b".into()), level3)]);
    let level1 = rmpv::Value::Map(vec![(rmpv::Value::String("a".into()), level2)]);

    let val = Value::Document(level1);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn document_heterogeneous_array() {
    // Document can contain heterogeneous arrays (unlike Value::Array which is homogeneous)
    let doc = rmpv::Value::Map(vec![(
        rmpv::Value::String("mixed".into()),
        rmpv::Value::Array(vec![
            rmpv::Value::Integer(42.into()),
            rmpv::Value::String("hello".into()),
            rmpv::Value::Boolean(true),
            rmpv::Value::Nil,
            rmpv::Value::F64(9.81),
            rmpv::Value::Array(vec![rmpv::Value::Integer(1.into())]),
        ]),
    )]);
    let val = Value::Document(doc);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn document_empty_map() {
    let val = Value::Document(rmpv::Value::Map(vec![]));
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn document_serialized_size() {
    let small = Value::Document(rmpv::Value::Map(vec![(
        rmpv::Value::String("key".into()),
        rmpv::Value::String("val".into()),
    )]));
    let size = small.document_serialized_size();
    assert!(size.is_some());
    assert!(size.expect("size") > 0);
    assert!(size.expect("size") < 100);

    // Non-document returns None
    assert!(Value::Int(42).document_serialized_size().is_none());
}

#[test]
fn document_complex_realistic() {
    // Realistic IoT device config document
    let config = rmpv::Value::Map(vec![
        (
            rmpv::Value::String("device_id".into()),
            rmpv::Value::String("sensor-001".into()),
        ),
        (
            rmpv::Value::String("firmware".into()),
            rmpv::Value::String("2.1.3".into()),
        ),
        (
            rmpv::Value::String("enabled".into()),
            rmpv::Value::Boolean(true),
        ),
        (
            rmpv::Value::String("sample_rate_hz".into()),
            rmpv::Value::Integer(100.into()),
        ),
        (
            rmpv::Value::String("thresholds".into()),
            rmpv::Value::Map(vec![
                (
                    rmpv::Value::String("temp_min".into()),
                    rmpv::Value::F64(-40.0),
                ),
                (
                    rmpv::Value::String("temp_max".into()),
                    rmpv::Value::F64(85.0),
                ),
                (
                    rmpv::Value::String("humidity_max".into()),
                    rmpv::Value::F64(95.0),
                ),
            ]),
        ),
        (
            rmpv::Value::String("tags".into()),
            rmpv::Value::Array(vec![
                rmpv::Value::String("production".into()),
                rmpv::Value::String("outdoor".into()),
            ]),
        ),
        (
            rmpv::Value::String("calibration".into()),
            rmpv::Value::Map(vec![
                (
                    rmpv::Value::String("last_date".into()),
                    rmpv::Value::String("2026-01-15".into()),
                ),
                (
                    rmpv::Value::String("offsets".into()),
                    rmpv::Value::Array(vec![
                        rmpv::Value::F64(0.01),
                        rmpv::Value::F64(-0.03),
                        rmpv::Value::F64(0.005),
                    ]),
                ),
            ]),
        ),
    ]);
    let val = Value::Document(config);
    let bytes = rmp_serde::to_vec(&val).expect("serialize");
    let restored: Value = rmp_serde::from_slice(&bytes).expect("deserialize");
    assert_eq!(val, restored);
}

#[test]
fn vector_consistency_mode_default_is_current() {
    assert_eq!(
        VectorConsistencyMode::default(),
        VectorConsistencyMode::Current
    );
}

#[test]
fn vector_consistency_mode_from_str() {
    assert_eq!(
        VectorConsistencyMode::from_str_opt("current"),
        Some(VectorConsistencyMode::Current)
    );
    assert_eq!(
        VectorConsistencyMode::from_str_opt("SNAPSHOT"),
        Some(VectorConsistencyMode::Snapshot)
    );
    assert_eq!(
        VectorConsistencyMode::from_str_opt("Exact"),
        Some(VectorConsistencyMode::Exact)
    );
    assert_eq!(VectorConsistencyMode::from_str_opt("invalid"), None);
    assert_eq!(VectorConsistencyMode::from_str_opt(""), None);
}

#[test]
fn vector_consistency_mode_as_str() {
    assert_eq!(VectorConsistencyMode::Current.as_str(), "current");
    assert_eq!(VectorConsistencyMode::Snapshot.as_str(), "snapshot");
    assert_eq!(VectorConsistencyMode::Exact.as_str(), "exact");
}

#[test]
fn vector_mvcc_stats_default() {
    let stats = VectorMvccStats::default();
    assert_eq!(stats.candidates_fetched, 0);
    assert_eq!(stats.candidates_visible, 0);
    assert_eq!(stats.candidates_filtered, 0);
    assert_eq!(stats.expansion_rounds, 0);
    assert!((stats.overfetch_factor - 0.0).abs() < f64::EPSILON);
}
