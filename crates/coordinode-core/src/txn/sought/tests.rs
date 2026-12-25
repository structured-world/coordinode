use super::*;

fn property(name: &str, value: Value) -> SoughtProperty {
    SoughtProperty {
        name: name.to_string(),
        field: None,
        value,
    }
}

fn sought(labels: &[&str], properties: &[(&str, Value)]) -> SoughtNode {
    SoughtNode::new(
        labels.iter().map(|l| (*l).to_string()).collect(),
        properties
            .iter()
            .map(|(name, value)| property(name, value.clone()))
            .collect(),
    )
    .expect("a pattern a node can match")
}

fn key(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    SoughtNode::append_value_key(value, &mut out);
    out
}

fn document(value: rmpv::Value) -> Value {
    Value::Document(value)
}

/// The order a pattern is written in is no part of it: two statements that
/// name the same labels and properties look for one node.
#[test]
fn a_pattern_has_one_key_in_any_order() {
    let (mail, tenant) = (Value::String("a@x".into()), Value::Int(1));
    let one = sought(
        &["User", "Person"],
        &[("email", mail.clone()), ("tenant", tenant.clone())],
    );
    let other = sought(
        &["Person", "User", "User"],
        &[("tenant", tenant), ("email", mail)],
    );
    assert_eq!(one.pattern_key(), other.pattern_key());
}

/// A different value, property, label or set of properties is another
/// pattern, a name moved from one place to another included.
#[test]
fn different_patterns_have_different_keys() {
    let a = || Value::String("a".into());
    let keys = [
        sought(&["User"], &[("email", a())]),
        sought(&["User"], &[("email", Value::String("b".into()))]),
        sought(&["User"], &[("name", a())]),
        sought(&["Person"], &[("email", a())]),
        sought(&["User"], &[("email", a()), ("tenant", Value::Int(1))]),
        sought(&["User", "email"], &[]),
        sought(&["User"], &[]),
    ]
    .map(|s| s.pattern_key());
    for (at, one) in keys.iter().enumerate() {
        assert!(!keys[at + 1..].contains(one), "pattern {at} is not unique");
    }
}

/// Nothing equals NULL or NaN, so no node could have been found and none can
/// appear.
#[test]
fn a_pattern_nothing_equals_is_not_sought() {
    for value in [Value::Null, Value::Float(f64::NAN)] {
        let pattern = SoughtNode::new(vec!["User".into()], vec![property("k", value.clone())]);
        assert!(pattern.is_none(), "{value:?}");
    }
}

/// Values the language calls equal share a key in whatever form they are
/// held, or two statements looking for one node would pass each other by.
#[test]
fn equal_values_share_a_key() {
    use rmpv::Value as Doc;
    let field = |name: &str, value: Doc| (Doc::from(name), value);
    let map = |fields: Vec<(Doc, Doc)>| document(Doc::Map(fields));
    let literal = Value::Map(
        [
            ("a".to_string(), Value::Int(1)),
            ("b".to_string(), Value::Bool(true)),
        ]
        .into(),
    );
    let pairs = [
        (Value::Float(0.0), Value::Float(-0.0)),
        (
            map(vec![field("a", 1.into()), field("b", true.into())]),
            map(vec![field("b", true.into()), field("a", 1.into())]),
        ),
        (
            literal,
            map(vec![field("b", true.into()), field("a", 1.into())]),
        ),
        (document(Doc::from(1)), document(Doc::F64(1.0))),
        (document(Doc::F32(0.5)), document(Doc::F64(0.5))),
        (document(Doc::from(0)), document(Doc::F64(-0.0))),
        (
            document(Doc::from(u64::MAX - 2047)),
            document(Doc::F64((u64::MAX - 2047) as f64)),
        ),
        (
            Value::Array(vec![Value::Int(1)]),
            document(Doc::Array(vec![Doc::F64(1.0)])),
        ),
    ];
    for (a, b) in &pairs {
        assert!(a.same_value(b), "{a:?} equals {b:?}");
        assert_eq!(key(a), key(b), "{a:?} and {b:?}");
    }
}

/// A list a definition may declare unordered is keyed without its order.
#[test]
fn a_list_is_keyed_by_its_members() {
    let list = |items: [i64; 2]| Value::Array(items.map(Value::Int).to_vec());
    assert_eq!(key(&list([1, 2])), key(&list([2, 1])));
    assert_ne!(key(&list([1, 2])), key(&list([1, 1])));
}

/// An integer and a float property are different values, as `=` has it, and
/// so are a number and its text.
#[test]
fn values_of_different_types_have_different_keys() {
    let keys = [
        Value::Int(1),
        Value::Float(1.0),
        Value::Timestamp(1),
        Value::Bool(true),
        Value::String("1".into()),
        Value::Binary(b"1".to_vec()),
        document(rmpv::Value::from(1)),
        document(rmpv::Value::F64(0.5)),
        document(rmpv::Value::F64(f64::INFINITY)),
    ]
    .map(|value| key(&value));
    for (at, one) in keys.iter().enumerate() {
        assert!(!keys[at + 1..].contains(one), "value {at} is not unique");
    }
}
