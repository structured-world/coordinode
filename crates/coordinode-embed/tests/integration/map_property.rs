//! A property declared MAP takes a map passed as a parameter, keeps it
//! across a reopen, and equals the same map whatever order its fields were
//! given in; a DOCUMENT property keeps taking the same value.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::{BTreeMap, HashMap};

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

/// `{a: 1, b: "x"}` as a parameter map.
fn fields() -> Value {
    Value::Map(BTreeMap::from([
        ("a".to_string(), Value::Int(1)),
        ("b".to_string(), Value::String("x".to_string())),
    ]))
}

fn params(value: Value) -> HashMap<String, Value> {
    HashMap::from([("m".to_string(), value)])
}

/// How many nodes of `label` hold `value` in `property`, by equality with
/// the parameter.
fn holding(db: &mut Database, label: &str, property: &str, value: Value) -> usize {
    db.execute_cypher_with_params(
        &format!("MATCH (n:{label}) WHERE n.{property} = $m RETURN n"),
        params(value),
    )
    .expect("match")
    .len()
}

/// A map parameter is stored in a MAP property and found again by equality
/// with a map parameter, before and after a reopen; a map of other fields
/// is not found.
#[test]
fn a_map_property_takes_a_map_parameter_and_equals_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE NODE TYPE Holder WITH (meta: MAP)")
            .expect("declare");
        db.execute_cypher_with_params("CREATE (:Holder {meta: $m})", params(fields()))
            .expect("a MAP property takes a map parameter");
        assert_eq!(holding(&mut db, "Holder", "meta", fields()), 1);
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(
        holding(&mut db, "Holder", "meta", fields()),
        1,
        "after reopen"
    );
    let other = Value::Map(BTreeMap::from([("a".to_string(), Value::Int(2))]));
    assert_eq!(holding(&mut db, "Holder", "meta", other), 0, "other fields");
    // A value that is no map is still refused.
    let refused =
        db.execute_cypher_with_params("CREATE (:Holder {meta: $m})", params(Value::Int(1)));
    assert!(refused.is_err(), "an INT in a MAP property: {refused:?}");
}

/// A MAP property written from a literal whose fields come in another order
/// reads back with its fields, and equals the parameter map after a reopen:
/// `=` matches it, `<>` does not, and a map differing in one field is told
/// apart either way.
#[test]
fn a_map_written_in_another_field_order_reads_back_and_equals_the_parameter() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE NODE TYPE Holder WITH (meta: MAP)")
            .expect("declare");
        db.execute_cypher("CREATE (:Holder {meta: {b: 'x', a: 1}})")
            .expect("a MAP property takes a map literal");
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    let rows = db
        .execute_cypher("MATCH (n:Holder) RETURN n.meta AS meta")
        .expect("read back");
    assert_eq!(rows.len(), 1);
    let stored = rows[0].get("meta").expect("meta column");
    assert!(
        stored.same_value(&fields()),
        "the stored map holds a = 1 and b = 'x': {stored:?}"
    );
    assert_eq!(holding(&mut db, "Holder", "meta", fields()), 1, "=");
    let unequal = db
        .execute_cypher_with_params(
            "MATCH (n:Holder) WHERE n.meta <> $m RETURN n",
            params(fields()),
        )
        .expect("match")
        .len();
    assert_eq!(unequal, 0, "<> of an equal map");
    let changed = Value::Map(BTreeMap::from([
        ("a".to_string(), Value::Int(1)),
        ("b".to_string(), Value::String("y".to_string())),
    ]));
    assert_eq!(
        holding(&mut db, "Holder", "meta", changed.clone()),
        0,
        "one field differs"
    );
    let differing = db
        .execute_cypher_with_params(
            "MATCH (n:Holder) WHERE n.meta <> $m RETURN n",
            params(changed),
        )
        .expect("match")
        .len();
    assert_eq!(differing, 1, "<> of a map differing in one field");
}

/// `{a: 1, list: [{x: 1, y: 2}, {z: 3}]}` as a parameter map.
fn nested(x: i64, inner: &[(&str, i64)], swapped: bool) -> Value {
    let first = Value::Map(
        inner
            .iter()
            .map(|(key, value)| (key.to_string(), Value::Int(*value)))
            .chain(std::iter::once(("x".to_string(), Value::Int(x))))
            .collect(),
    );
    let second = Value::Map(BTreeMap::from([("z".to_string(), Value::Int(3))]));
    let list = if swapped {
        vec![second, first]
    } else {
        vec![first, second]
    };
    Value::Map(BTreeMap::from([
        ("a".to_string(), Value::Int(1)),
        ("list".to_string(), Value::Array(list)),
    ]))
}

/// How many `Holder` nodes `meta <> $m` selects.
fn differing(db: &mut Database, value: Value) -> usize {
    db.execute_cypher_with_params(
        "MATCH (n:Holder) WHERE n.meta <> $m RETURN n",
        params(value),
    )
    .expect("match")
    .len()
}

/// Two maps are equal when they hold the same keys with values equal in turn,
/// whatever order the keys come in, at the top and inside a map that is an
/// element of a list; a list keeps its length and order. After a reopen, the
/// map written with its keys permuted at both levels equals the parameter
/// under `=` and not under `<>`, and changing one nested value, adding or
/// removing a nested key, or swapping the two different list elements makes
/// it unequal under both.
#[test]
fn map_equality_ignores_key_order_inside_listed_maps_and_keeps_list_order() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE NODE TYPE Holder WITH (meta: MAP)")
            .expect("declare");
        db.execute_cypher("CREATE (:Holder {meta: {list: [{y: 2, x: 1}, {z: 3}], a: 1}})")
            .expect("a MAP property takes a nested map literal");
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    let same = nested(1, &[("y", 2)], false);
    assert_eq!(holding(&mut db, "Holder", "meta", same.clone()), 1, "=");
    assert_eq!(differing(&mut db, same), 0, "<>");

    for (why, value) in [
        ("a nested value changed", nested(1, &[("y", 3)], false)),
        (
            "a nested key added",
            nested(1, &[("y", 2), ("w", 0)], false),
        ),
        ("a nested key removed", nested(1, &[], false)),
        ("the list elements swapped", nested(1, &[("y", 2)], true)),
    ] {
        assert_eq!(
            holding(&mut db, "Holder", "meta", value.clone()),
            0,
            "= with {why}"
        );
        assert_eq!(differing(&mut db, value), 1, "<> with {why}");
    }
}

/// A stored map equals the parameter map inside a list or a map built around
/// both as it does on its own, after a reopen: under `=` and not under `<>`,
/// as a member asked for with `IN` and as the value a CASE looks for, the
/// parameter given as a map or as a document with its keys the other way
/// round. Another map, and the list around it in another order, are unequal
/// everywhere. Bug prevented: `n.meta = $m` held while `[n.meta] = [$m]` and
/// `n.meta IN [$m]` did not.
#[test]
fn a_stored_map_equals_the_parameter_inside_a_new_list_or_map() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE NODE TYPE Holder WITH (meta: MAP)")
            .expect("declare");
        db.execute_cypher("CREATE (:Holder {meta: {b: 'x', a: 1}})")
            .expect("create");
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    let mut answers = |value: Value| -> Vec<Option<Value>> {
        [
            "n.meta = $m",
            "[n.meta] = [$m]",
            "{v: n.meta} = {v: $m}",
            "[{v: n.meta}] = [{v: $m}]",
            "[n.meta, 1] = [$m, 1]",
            "n.meta IN [0, $m]",
            "CASE n.meta WHEN $m THEN true ELSE false END",
            "NOT n.meta <> $m",
            "NOT [n.meta] <> [$m]",
            "NOT {v: n.meta} <> {v: $m}",
        ]
        .into_iter()
        .map(|asked| {
            let statement = format!("MATCH (n:Holder) RETURN {asked} AS same");
            let mut rows = db
                .execute_cypher_with_params(&statement, params(value.clone()))
                .expect("compare");
            assert_eq!(rows.len(), 1, "{asked}");
            rows.remove(0).remove("same")
        })
        .collect()
    };
    let document = |a: i64| {
        Value::Document(rmpv::Value::Map(vec![
            ("b".into(), "x".into()),
            ("a".into(), a.into()),
        ]))
    };
    for equal in [fields(), document(1)] {
        let same = answers(equal.clone());
        assert_eq!(same, vec![Some(Value::Bool(true)); same.len()], "{equal:?}");
    }
    let other = Value::Map(BTreeMap::from([("a".to_string(), Value::Int(1))]));
    for unequal in [other, document(2)] {
        let same = answers(unequal.clone());
        assert_eq!(
            same,
            vec![Some(Value::Bool(false)); same.len()],
            "{unequal:?}"
        );
    }
    // The list built around them goes by position.
    let rows = db
        .execute_cypher_with_params(
            "MATCH (n:Holder) RETURN [n.meta, 1] = [1, $m] AS same",
            params(fields()),
        )
        .expect("compare");
    assert_eq!(rows[0].get("same"), Some(&Value::Bool(false)));
}

/// A DOCUMENT property takes the same map and equals it as a parameter.
#[test]
fn a_document_property_equals_the_map_it_was_written_from() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE NODE TYPE Doc WITH (body: DOCUMENT)")
        .expect("declare");
    db.execute_cypher_with_params("CREATE (:Doc {body: $m})", params(fields()))
        .expect("create");
    assert_eq!(holding(&mut db, "Doc", "body", fields()), 1);
}
