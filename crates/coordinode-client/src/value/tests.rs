use super::*;

/// Round-trip: proto → Value → proto preserves scalar types.
#[test]
fn round_trip_scalars() {
    let cases: Vec<PropertyValue> = vec![
        PropertyValue {
            value: Some(property_value::Value::IntValue(42)),
        },
        PropertyValue {
            value: Some(property_value::Value::FloatValue(1.5)),
        },
        PropertyValue {
            value: Some(property_value::Value::StringValue("hello".into())),
        },
        PropertyValue {
            value: Some(property_value::Value::BoolValue(true)),
        },
        PropertyValue { value: None },
        // A timestamp stays a timestamp, including one before 1970.
        PropertyValue {
            value: Some(property_value::Value::TimestampValue(
                crate::proto::common::Timestamp {
                    unix_micros: -86_400_000_000,
                },
            )),
        },
    ];

    for pv in cases {
        let v = from_proto(pv.clone()).expect("a well-formed value");
        let back = to_proto(v);
        assert_eq!(pv, back);
    }
}

/// The row of one column `version` holding `value`.
fn versioned(value: Value) -> Row {
    Row::from([("version".to_owned(), value)])
}

/// Every bit of a version survives from the wire to the number a condition on
/// it sends, one past `i64::MAX` too: decoded as the answer's column is, never
/// through a signed integer.
#[test]
fn a_version_keeps_all_its_bits() {
    for version in [1, 0x0102_0304_0506_0708, 1 << 63 | 1, u64::MAX] {
        let answered = from_proto(PropertyValue {
            value: Some(property_value::Value::BytesValue(
                version.to_be_bytes().to_vec(),
            )),
        })
        .expect("a well-formed value");
        let read = record_version(&versioned(answered), "version").expect("a version");
        assert_eq!(read, Some(version));
    }
}

/// A null node has no version, which is not the same as asking for a column
/// the query did not return.
#[test]
fn a_null_version_is_not_a_missing_column() {
    let row = versioned(Value::Null);
    assert_eq!(record_version(&row, "version").expect("null"), None);
    let missing = record_version(&row, "verson").expect_err("no such column");
    assert!(
        matches!(&missing, ClientError::InvalidArgument(m) if m.contains("verson")),
        "{missing}"
    );
}

/// Nothing but a version becomes one: a zero, which no write has, a BINARY
/// value of another length and a number are refused, so none of them can
/// stand for a condition.
#[test]
fn what_is_no_version_is_refused() {
    for value in [
        Value::Bytes(vec![0; 8]),
        Value::Bytes(Vec::new()),
        Value::Bytes(vec![1; 7]),
        Value::Bytes(vec![1; 9]),
        Value::Int(1),
        Value::String("00000001".to_owned()),
        Value::List(vec![Value::Bytes(vec![1; 8])]),
    ] {
        let refused = record_version(&versioned(value.clone()), "version").expect_err("no version");
        assert!(
            matches!(&refused, ClientError::InvalidArgument(m) if m.contains("version")),
            "{value:?}: {refused}"
        );
    }
}

/// A document holding nested binary, `u64::MAX` and an ordered array.
fn document() -> rmpv::Value {
    rmpv::Value::Map(vec![
        (
            rmpv::Value::from("blob"),
            rmpv::Value::Binary(vec![0x92, 0x01, 0x02]),
        ),
        (rmpv::Value::from("big"), rmpv::Value::from(u64::MAX)),
        (
            rmpv::Value::from("order"),
            rmpv::Value::Array(vec![3.into(), 1.into(), 2.into()]),
        ),
    ])
}

/// A document travels as a document: sent, it is `document_value` holding
/// its MessagePack encoding, and read back it is the same nested value, with
/// its binary, unsigned integer and array order intact.
#[test]
fn a_document_round_trips_as_a_document() {
    let sent = to_proto(Value::Document(document()));
    assert!(
        matches!(sent.value, Some(property_value::Value::DocumentValue(_))),
        "{sent:?}"
    );
    assert_eq!(
        from_proto(sent).expect("a document"),
        Value::Document(document())
    );
}

/// BINARY stays opaque even when its bytes are a valid MessagePack value.
#[test]
fn binary_that_decodes_as_messagepack_stays_binary() {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &document()).expect("encode");
    let sent = to_proto(Value::Bytes(bytes.clone()));
    assert_eq!(
        sent.value,
        Some(property_value::Value::BytesValue(bytes.clone()))
    );
    assert_eq!(from_proto(sent).expect("bytes"), Value::Bytes(bytes));
}

/// A document is exactly one MessagePack value: bytes that are not one, or
/// carry more after it, are an unexpected answer rather than a guess.
#[test]
fn a_malformed_document_is_refused() {
    // A two-element array cut after its first element; then a value with
    // another one after it.
    for bytes in [vec![0x92, 0x01], vec![0x01, 0x02]] {
        let refused = from_proto(PropertyValue {
            value: Some(property_value::Value::DocumentValue(bytes.clone())),
        });
        assert!(
            matches!(refused, Err(ClientError::UnexpectedAnswer(_))),
            "{bytes:?}: {refused:?}"
        );
    }
}

/// Byte 0xc1 begins no MessagePack value: a document with it where a value
/// begins, itself or inside an array, a map or beside a payload, is refused
/// and not read as null.
#[test]
fn a_document_with_the_never_used_marker_is_refused() {
    for bytes in NEVER_USED_AS_A_MARKER {
        let refused = from_proto(PropertyValue {
            value: Some(property_value::Value::DocumentValue(bytes.to_vec())),
        });
        assert!(
            matches!(refused, Err(ClientError::UnexpectedAnswer(_))),
            "{bytes:02x?}: {refused:?}"
        );
    }
}

/// 0xc1 as a value begins: alone, in an array, as a map's value and key, and
/// after a binary payload that holds the same byte.
const NEVER_USED_AS_A_MARKER: [&[u8]; 5] = [
    &[0xc1],
    &[0x92, 0x01, 0xc1],
    &[0x81, 0xa1, b'k', 0xc1],
    &[0x81, 0xc1, 0x01],
    &[0x92, 0xc4, 0x01, 0xc1, 0xc1],
];

/// The byte 0xc1 inside a value is data: of a binary, a number, an
/// extension's type and body, a string that is no UTF-8, or a length.
#[test]
fn the_byte_0xc1_inside_a_value_is_kept() {
    let held = rmpv::Value::Array(vec![
        rmpv::Value::Binary(vec![0xc1, 0x00, 0xc1]),
        rmpv::Value::Binary(vec![7; 0xc1]),
        rmpv::Value::from(0xc1u8),
        rmpv::Value::from(0xc1c1_c1c1_c1c1_c1c1_u64),
        rmpv::Value::Ext(-63, vec![0xc1; 3]),
        rmpv::Value::Nil,
    ]);
    let sent = to_proto(Value::Document(held.clone()));
    assert_eq!(from_proto(sent).expect("a document"), Value::Document(held));

    let not_utf8 = from_proto(PropertyValue {
        value: Some(property_value::Value::DocumentValue(vec![0xa1, 0xc1])),
    });
    let Ok(Value::Document(rmpv::Value::String(text))) = &not_utf8 else {
        unreachable!("a string that is no UTF-8 stays a string: {not_utf8:?}");
    };
    assert_eq!(text.as_bytes(), [0xc1]);
}

/// The value that identifies a path's relationship travels in its own type,
/// and an empty one stays apart from none.
#[test]
fn a_path_keeps_the_identifier_of_each_relationship() {
    let ids = [
        None,
        Some(Value::Bytes(Vec::new())),
        Some(Value::Bytes(vec![
            0, 0xff, 0xfe, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        ])),
        Some(Value::String("work".into())),
    ];
    let path = Value::Path(Path {
        nodes: vec![1, 2, 1, 2, 1],
        rels: ids
            .into_iter()
            .map(|discriminator| PathRel {
                edge_type: "KNOWS".into(),
                source: 1,
                target: 2,
                discriminator,
            })
            .collect(),
    });
    let sent = to_proto(path.clone());
    let wire = match &sent.value {
        Some(property_value::Value::PathValue(wire)) => Some(wire),
        _ => None,
    }
    .expect("a path on the wire");
    assert_eq!(wire.rels[0].discriminator, None);
    assert_eq!(
        wire.rels[1].discriminator,
        Some(PropertyValue {
            value: Some(property_value::Value::BytesValue(Vec::new())),
        })
    );
    assert_eq!(from_proto(sent).expect("a path"), path);
}

/// Display impl produces readable output.
#[test]
fn display_values() {
    assert_eq!(Value::Null.to_string(), "null");
    assert_eq!(Value::Bool(false).to_string(), "false");
    assert_eq!(Value::Int(-7).to_string(), "-7");
    assert_eq!(Value::String("hi".into()).to_string(), "hi");
    assert_eq!(
        Value::Timestamp(1_700_000_000_123_456).to_string(),
        "2023-11-14T22:13:20.123456Z"
    );
    assert_eq!(
        Value::Timestamp(-1).to_string(),
        "1969-12-31T23:59:59.999999Z"
    );
    assert_eq!(
        Value::Timestamp(951_782_400_000_000).to_string(),
        "2000-02-29T00:00:00.000000Z"
    );
    assert_eq!(
        Value::Timestamp(-62_135_596_800_000_000).to_string(),
        "0001-01-01T00:00:00.000000Z"
    );
    // The extremes of the range format without overflow, in expanded years.
    assert!(
        Value::Timestamp(i64::MIN)
            .to_string()
            .starts_with("-290308-")
    );
    assert!(
        Value::Timestamp(i64::MAX)
            .to_string()
            .starts_with("+294247-")
    );
    assert_eq!(
        Value::List(vec![Value::Int(1), Value::Int(2)]).to_string(),
        "[1, 2]"
    );
}
