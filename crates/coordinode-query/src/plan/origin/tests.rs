use super::*;

fn map(entries: &[(&str, Origin)]) -> Origin {
    let owned = entries.iter().map(|(k, v)| ((*k).to_string(), v.clone()));
    Origin::Map(owned.collect())
}

/// Two origins that differ are not taken for a plain value where either holds
/// a node or a relationship: that would lose the entity's parts. Without one
/// there is nothing to lose, and nothing to tell while evaluating.
#[test]
fn an_entity_is_not_lost_beside_a_value() {
    use Origin::{BoundNode, Differs, Node, Nothing, Relationship, Value};
    for (one, other, expected) in [
        (Node, Node, Node),
        (Node, BoundNode, BoundNode),
        (BoundNode, Nothing, BoundNode),
        (BoundNode, Value, Differs),
        (Node, Nothing, Node),
        (Node, Value, Differs),
        (Node, Relationship, Differs),
        (Value, Value, Value),
        (Value, Origin::list_of(Value), Value),
        (Value, Origin::list_of(Node), Differs),
        (
            Origin::list_of(Node),
            Origin::list_of(Nothing),
            Origin::list_of(Node),
        ),
        (
            Origin::list_of(Node),
            Origin::list_of(Value),
            Origin::list_of(Differs),
        ),
        (
            map(&[("a", Value)]),
            map(&[("a", Value), ("b", Value)]),
            Value,
        ),
        (map(&[("a", Value)]), map(&[("a", Node)]), Differs),
        (Differs, Value, Differs),
    ] {
        assert_eq!(one.clone().or(other.clone()), expected, "{one:?} {other:?}");
        assert_eq!(other.clone().or(one.clone()), expected, "{other:?} {one:?}");
    }
}

/// What is taken out of a value is what was put in: the last of equal keys,
/// nothing for a key a map lacks, and a plain value out of a plain value.
#[test]
fn parts_are_what_was_put_in() {
    let given = map(&[
        ("a", Origin::Value),
        ("a", Origin::Node),
        ("l", Origin::list_of(Origin::Differs)),
    ]);
    assert_eq!(given.entry("a"), Origin::Node);
    assert_eq!(given.entry("z"), Origin::Nothing);
    assert_eq!(given.entry("l").element(), Origin::Differs);
    assert_eq!(given.element(), Origin::Value);
    assert_eq!(Origin::Node.entry("a"), Origin::Value);
    assert_eq!(Origin::Differs.entry("a"), Origin::Differs);
    assert!(!given.is_settled() && given.holds_entity());
    assert!(!given.is_known());
}

/// A node taken out of a row is known for a node, and still has to be looked
/// at for its version, however deep it lies.
#[test]
fn a_bound_node_is_known_but_for_its_version() {
    for origin in [
        Origin::BoundNode,
        Origin::list_of(Origin::BoundNode),
        map(&[("a", Origin::Value), ("b", Origin::BoundNode)]),
    ] {
        assert!(origin.is_known() && !origin.is_settled(), "{origin:?}");
        assert!(origin.holds_entity(), "{origin:?}");
    }
}
