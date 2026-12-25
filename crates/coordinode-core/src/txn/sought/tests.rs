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

/// The key `value` is looked up by.
fn key(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    SoughtNode::append_lookup_key(value, &mut out);
    out
}

/// The key claimed for `sought`, none of its lists declared unordered.
fn claimed(sought: &SoughtMatch) -> Vec<u8> {
    let key = sought.claim_key(|_, _| Vec::new());
    assert!(key.len() as u64 <= sought.claim_key_bytes(), "{sought:?}");
    key
}

fn node_key(node: SoughtNode) -> Vec<u8> {
    claimed(&SoughtMatch::Node(node))
}

/// The key claimed for a node holding `value`.
fn value_key(value: &Value) -> Vec<u8> {
    node_key(sought(&["T"], &[("v", value.clone())]))
}

fn relationship(
    edge_type: &str,
    crossing: Crossing,
    properties: &[(&str, Value)],
) -> SoughtRelationship {
    let properties = properties
        .iter()
        .map(|(name, value)| property(name, value.clone()))
        .collect();
    SoughtRelationship::new(vec![edge_type.into()], crossing, properties, Vec::new())
        .expect("a relationship there can be")
}

fn path(start: SoughtNode, hops: Vec<(SoughtRelationship, SoughtNode)>) -> SoughtMatch {
    SoughtMatch::Path(SoughtPath {
        shard_id: 0,
        start,
        hops: hops
            .into_iter()
            .map(|(relationship, end)| SoughtHop {
                relationship,
                length: 1..=1,
                end,
            })
            .collect(),
        conditions: Vec::new(),
    })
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
    assert_eq!(one.lookup_key(), other.lookup_key());
    assert_eq!(node_key(one), node_key(other));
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
        sought(&["User"], &[("email", a())]).depending_on_match(vec!["tenant".into()]),
        SoughtNode::in_hand(NodeId::from_raw(1)),
        SoughtNode::in_hand(NodeId::from_raw(2)),
    ]
    .map(node_key);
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
        assert_eq!(value_key(a), value_key(b), "{a:?} and {b:?}");
    }
}

/// The order of a list is part of its value unless the definition declares
/// that very list unordered. Where to look tells less than that: a list and
/// the same one reordered are looked up together and told apart by the
/// comparison, but claimed as one they would keep each other out.
#[test]
fn a_reordered_list_is_another_key_unless_declared_unordered() {
    use rmpv::Value as Doc;
    let list = |items: [i64; 2]| Value::Array(items.map(Value::Int).to_vec());
    assert_eq!(key(&list([1, 2])), key(&list([2, 1])));
    assert_ne!(key(&list([1, 2])), key(&list([1, 1])));
    assert_ne!(value_key(&list([1, 2])), value_key(&list([2, 1])));

    let tagged = |items: [i64; 2]| {
        let tags = Doc::Array(items.map(Doc::from).to_vec());
        let value = document(Doc::Map(vec![(Doc::from("tags"), tags)]));
        SoughtMatch::Node(sought(&["T"], &[("v", value)]))
    };
    let (one, other) = (tagged([1, 2]), tagged([2, 1]));
    assert_ne!(claimed(&one), claimed(&other));
    let tags = ["tags".to_string()];
    let declared = |labels: &[String], name: &str| {
        assert_eq!((labels, name), (&["T".to_string()][..], "v"));
        vec![&tags[..]]
    };
    assert_eq!(one.claim_key(declared), other.claim_key(declared));
    assert_ne!(
        one.claim_key(declared),
        tagged([1, 1]).claim_key(declared),
        "one member twice is another list"
    );
    let elsewhere = ["labels".to_string()];
    let undeclared = |_: &[String], _: &str| vec![&elsewhere[..]];
    assert_ne!(one.claim_key(undeclared), other.claim_key(undeclared));
}

/// Vectors are looked up by their kind alone, and claimed by what they hold.
#[test]
fn vectors_are_claimed_by_their_content() {
    let vector = |x: f32| Value::Vector(vec![x, 0.5]);
    assert_eq!(key(&vector(1.0)), key(&vector(2.0)));
    assert_ne!(value_key(&vector(1.0)), value_key(&vector(2.0)));
    assert_eq!(value_key(&vector(1.0)), value_key(&vector(1.0)));
}

/// A path read from its other end is the same path; one with a relationship
/// turned round, of another type or property, or longer, is not.
#[test]
fn a_path_has_one_key_from_either_end() {
    let a = || sought(&["A"], &[]);
    let b = || sought(&["B"], &[]);
    let r = |crossing| relationship("R", crossing, &[]);
    let along = claimed(&path(a(), vec![(r(Crossing::Along), b())]));
    assert_eq!(
        along,
        claimed(&path(b(), vec![(r(Crossing::Against), a())]))
    );
    let either = claimed(&path(a(), vec![(r(Crossing::Either), b())]));
    assert_eq!(
        either,
        claimed(&path(b(), vec![(r(Crossing::Either), a())]))
    );
    let weighted = relationship("R", Crossing::Along, &[("w", Value::Int(1))]);
    let others = [
        along,
        either,
        claimed(&path(a(), vec![(r(Crossing::Against), b())])),
        claimed(&path(a(), vec![(weighted, b())])),
        claimed(&path(
            a(),
            vec![(relationship("S", Crossing::Along, &[]), b())],
        )),
        claimed(&path(
            a(),
            vec![(r(Crossing::Along), b()), (r(Crossing::Along), b())],
        )),
    ];
    for (at, one) in others.iter().enumerate() {
        assert!(!others[at + 1..].contains(one), "path {at} is not unique");
    }
}

/// A path back to the node it left is another pattern than one to any node
/// of the kind, from whichever end it is read.
#[test]
fn a_path_back_to_its_start_is_a_pattern_of_its_own() {
    let a = || sought(&["A"], &[]);
    let r = |crossing| relationship("R", crossing, &[]);
    let back = claimed(&path(a(), vec![(r(Crossing::Along), a().same_as(0))]));
    assert_ne!(back, claimed(&path(a(), vec![(r(Crossing::Along), a())])));
    assert_eq!(
        back,
        claimed(&path(a(), vec![(r(Crossing::Against), a().same_as(0))]))
    );
}

/// No stored value equals NULL or NaN: one lacking the property is asked for
/// by a condition.
#[test]
fn a_relationship_nothing_equals_is_not_sought() {
    for value in [Value::Null, Value::Float(f64::NAN)] {
        let properties = vec![property("w", value.clone())];
        let sought =
            SoughtRelationship::new(vec!["R".into()], Crossing::Along, properties, Vec::new());
        assert_eq!(sought, None, "{value:?}");
    }
}

/// A condition goes with a node sought alone only when it reads nothing but
/// that node, which is then at the start.
#[test]
fn a_condition_of_one_node_goes_with_it() {
    let of = |place, name: &str| SoughtRead::OfNode {
        place,
        name: name.into(),
        field: None,
    };
    let equal =
        |reads| SoughtCondition::new(of(1, "n"), reads, 0, |read: &[Value]| read.first().cloned());
    let own = equal(vec![of(1, "m"), SoughtRead::NodeId { place: 1 }]);
    assert!(own.clone().of_node_alone(0).is_none());
    let alone = own.of_node_alone(1).expect("it reads the node alone");
    assert_eq!(alone.property, of(0, "n"));
    assert_eq!(alone.reads, [of(0, "m"), SoughtRead::NodeId { place: 0 }]);
    assert_eq!(alone.asked(&[Value::Int(3)]), Some(Value::Int(3)));
    assert!(equal(vec![of(0, "n")]).of_node_alone(1).is_none());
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
    .map(|value| (key(&value), value_key(&value)));
    for (at, (looked_up, claimed)) in keys.iter().enumerate() {
        let others = &keys[at + 1..];
        assert!(!others.iter().any(|(l, _)| l == looked_up), "value {at}");
        assert!(!others.iter().any(|(_, c)| c == claimed), "value {at}");
    }
}
