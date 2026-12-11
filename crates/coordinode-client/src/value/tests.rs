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
