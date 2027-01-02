//! A document compares by what it holds: its named fields in any order,
//! and the members of a list its property declares unordered in any order.
//! A member such a list would hold twice is refused, at the first write and
//! at every later one; a list that is not declared, and a binary payload,
//! compare as they always did.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::time::Duration;

use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};
use coordinode_embed::changes::{ChangeCursor, ChangeEvent, ChangeInterest};
use coordinode_embed::{
    Database, DatabaseError, Intent, LabelDeclaration, Readiness, SchemaPackage,
};
use rmpv::Value as Doc;

fn s(text: &str) -> Doc {
    Doc::from(text)
}

fn map(fields: Vec<(&str, Doc)>) -> Doc {
    Doc::Map(fields.into_iter().map(|(k, v)| (s(k), v)).collect())
}

/// The same map with its pairs in the opposite order, at every depth: built
/// pair by pair, so no sorted container can undo it.
fn reversed(doc: &Doc) -> Doc {
    match doc {
        Doc::Map(fields) => Doc::Map(
            fields
                .iter()
                .rev()
                .map(|(k, v)| (k.clone(), reversed(v)))
                .collect(),
        ),
        Doc::Array(items) => Doc::Array(items.iter().map(reversed).collect()),
        other => other.clone(),
    }
}

/// One member of the declared list.
fn member(node: u64, revision: u64, operation: &str, result: Option<i64>, kind: &str) -> Doc {
    let mut fields = vec![
        ("node", Doc::from(node)),
        ("revision", Doc::from(revision)),
        ("operation", map(vec![("name", s(operation))])),
        ("kind", s(kind)),
    ];
    if let Some(result) = result {
        fields.push(("result", Doc::from(result)));
    }
    map(fields)
}

/// A document holding `ops`, the declared list, beside an ordinary list and
/// a binary payload.
fn body(ops: Vec<Doc>) -> Doc {
    map(vec![
        ("ops", Doc::Array(ops)),
        ("tags", Doc::Array(vec![s("a"), s("b")])),
        ("payload", Doc::Binary(vec![3, 1, 2])),
    ])
}

fn members() -> Vec<Doc> {
    vec![
        member(1, u64::MAX, "put", Some(7), "A"),
        member(2, 5, "del", None, "B"),
        member(3, 5, "put", Some(0), "A"),
    ]
}

/// The label `Fact`: a key and a document whose `ops` are unordered.
fn fact(mode: SchemaMode) -> LabelSchema {
    let mut schema = LabelSchema::new_node_id("Fact");
    schema.set_mode(mode);
    schema.add_property(PropertyDef::new("key", PropertyType::String));
    schema.add_property(
        PropertyDef::new("body", PropertyType::Document).with_unordered_members(["ops"]),
    );
    schema
}

fn publish(
    db: &Database,
    schema: LabelSchema,
    intent: Intent,
) -> coordinode_embed::SchemaReadiness {
    let published = db
        .publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration { schema, intent }],
            ..SchemaPackage::default()
        })
        .expect("publish");
    db.await_schema(&published, Duration::from_secs(30))
        .expect("await")
}

fn open_declared(dir: &std::path::Path) -> Database {
    let db = Database::open(dir).expect("open");
    assert!(publish(&db, fact(SchemaMode::Strict), Intent::Ensure).all_ready());
    db
}

fn params(pairs: Vec<(&str, Value)>) -> HashMap<String, Value> {
    pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

fn create(db: &mut Database, key: &str, doc: Doc) -> Result<(), DatabaseError> {
    db.execute_cypher_with_params(
        "CREATE (:Fact {key: $key, body: $body})",
        params(vec![
            ("key", Value::String(key.to_string())),
            ("body", Value::Document(doc)),
        ]),
    )
    .map(drop)
}

/// Whether the fact under `key` holds `candidate`, asked the three ways a
/// statement compares a property: a projected `=`, a WHERE, an inline map.
fn holds(db: &mut Database, key: &str, candidate: &Doc) -> bool {
    let with = || {
        params(vec![
            ("key", Value::String(key.to_string())),
            ("c", Value::Document(candidate.clone())),
        ])
    };
    let projected = db
        .execute_cypher_with_params(
            "MATCH (n:Fact) WHERE n.key = $key RETURN n.body = $c AS same, n.body <> $c AS other",
            with(),
        )
        .expect("projected");
    assert_eq!(projected.len(), 1, "one fact under {key}");
    let same = projected[0].get("same") == Some(&Value::Bool(true));
    assert_eq!(
        projected[0].get("other"),
        Some(&Value::Bool(!same)),
        "<> is the opposite of ="
    );
    let filtered = db
        .execute_cypher_with_params(
            "MATCH (n:Fact) WHERE n.key = $key AND n.body = $c RETURN n",
            with(),
        )
        .expect("filtered")
        .len();
    let inline = db
        .execute_cypher_with_params("MATCH (n:Fact {key: $key, body: $c}) RETURN n", with())
        .expect("inline")
        .len();
    assert_eq!(filtered, usize::from(same), "WHERE agrees");
    assert_eq!(inline, usize::from(same), "the inline map agrees");
    same
}

/// The document stored under `key`, as it is read back.
fn stored(db: &mut Database, key: &str) -> Value {
    db.execute_cypher_with_params(
        "MATCH (n:Fact) WHERE n.key = $key RETURN n.body AS body",
        params(vec![("key", Value::String(key.to_string()))]),
    )
    .expect("read")
    .pop()
    .and_then(|mut row| row.remove("body"))
    .expect("a body")
}

/// A LIMIT ends its scan at the row the filter keeps, and the filter compares
/// unordered members as such: a document it finds equal in another order is
/// not that row, whether the property is read of the node or was projected.
#[test]
fn a_limit_counts_rows_by_what_their_unordered_members_hold() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    let written = body(members());
    let mut turned = members();
    turned.reverse();
    let turned = body(turned);
    create(&mut db, "same", written).expect("same");
    create(&mut db, "other", body(Vec::new())).expect("other");
    for query in [
        "MATCH (n:Fact) WHERE n.body <> $c RETURN n.key AS key",
        "MATCH (n:Fact) WITH n.key AS key, n.body AS b WHERE b <> $c RETURN key",
    ] {
        for query in [query.to_owned(), format!("{query} LIMIT 1")] {
            let rows = db
                .execute_cypher_with_params(
                    &query,
                    params(vec![("c", Value::Document(turned.clone()))]),
                )
                .expect(&query);
            let keys: Vec<_> = rows.iter().map(|row| row.get("key")).collect();
            assert_eq!(keys, [Some(&Value::String("other".into()))], "{query}");
        }
    }
}

/// The fields of a document compare by name with nothing declared: a
/// document written in one order of its pairs equals, after a reopen, the
/// same document supplied with its pairs reversed, whichever order was
/// written first.
#[test]
fn named_fields_compare_in_any_order_after_a_reopen() {
    let doc = map(vec![
        ("a", Doc::from(1)),
        ("b", map(vec![("x", s("p")), ("y", s("q"))])),
        ("c", Doc::Array(vec![Doc::from(1), Doc::from(2)])),
    ]);
    for (written, candidate) in [(doc.clone(), reversed(&doc)), (reversed(&doc), doc.clone())] {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let mut db = Database::open(dir.path()).expect("open");
            db.execute_cypher("CREATE NODE TYPE Plain WITH (body: DOCUMENT)")
                .expect("declare");
            db.execute_cypher_with_params(
                "CREATE (:Plain {body: $body})",
                params(vec![("body", Value::Document(written))]),
            )
            .expect("create");
        }
        let mut db = Database::open(dir.path()).expect("reopen");
        let rows = db
            .execute_cypher_with_params(
                "MATCH (n:Plain) RETURN n.body = $candidate AS same",
                params(vec![("candidate", Value::Document(candidate.clone()))]),
            )
            .expect("compare");
        assert_eq!(rows[0].get("same"), Some(&Value::Bool(true)));
        // A list keeps its order with nothing declared.
        let Doc::Map(mut fields) = candidate else {
            panic!("a map")
        };
        for (key, value) in &mut fields {
            if key.as_str() == Some("c") {
                *value = Doc::Array(vec![Doc::from(2), Doc::from(1)]);
            }
        }
        let rows = db
            .execute_cypher_with_params(
                "MATCH (n:Plain) RETURN n.body = $candidate AS same",
                params(vec![("candidate", Value::Document(Doc::Map(fields)))]),
            )
            .expect("compare");
        assert_eq!(rows[0].get("same"), Some(&Value::Bool(false)));
    }
}

/// Two databases first written with different orders of one value's members
/// and fields hold the same value after a reopen: each equals the other's
/// order, a retry in another order finds the stored fact and writes
/// nothing, and what is stored stays as first written.
#[test]
fn a_value_written_in_any_order_of_its_members_is_one_value() {
    let first = body(members());
    let mut permuted = members();
    permuted.rotate_left(1);
    permuted.swap(0, 1);
    let second = reversed(&body(permuted));
    for (written, other) in [(first.clone(), second.clone()), (second, first)] {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let mut db = open_declared(dir.path());
            create(&mut db, "k", written.clone()).expect("first write");
        }
        let mut db = Database::open(dir.path()).expect("reopen");
        assert!(holds(&mut db, "k", &written), "its own order");
        assert!(holds(&mut db, "k", &other), "the other order");
        // The retry of the same immutable fact reads it by its key, finds it
        // holds the value, and so writes nothing: it is as first written.
        assert_eq!(stored(&mut db, "k"), Value::Document(written));
        // The declared list read on its own compares the same way.
        let Doc::Map(fields) = &other else {
            panic!("a map")
        };
        let ops = fields
            .iter()
            .find(|(k, _)| k.as_str() == Some("ops"))
            .map(|(_, v)| v.clone())
            .expect("ops");
        let rows = db
            .execute_cypher_with_params(
                "MATCH (n:Fact) RETURN n.body.ops = $ops AS same",
                params(vec![("ops", Value::Document(ops))]),
            )
            .expect("compare the list");
        assert_eq!(rows[0].get("same"), Some(&Value::Bool(true)));
    }
}

/// A list or a map built around the property is another value, with no
/// declaration of its own: the fields inside still compare by name, but the
/// members stand in their order there. The property itself goes on comparing
/// by its members.
#[test]
fn a_new_list_or_map_around_the_property_does_not_take_its_declaration() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    create(&mut db, "k", body(members())).expect("write");
    let mut turned = members();
    turned.reverse();
    let mut answers = |candidate: Doc| {
        let mut rows = db
            .execute_cypher_with_params(
                "MATCH (n:Fact) RETURN n.body = $c AS alone, \
                 [n.body] = [$c] AS listed, {v: n.body} = {v: $c} AS mapped",
                params(vec![("c", Value::Document(candidate))]),
            )
            .expect("compare");
        assert_eq!(rows.len(), 1);
        let row = rows.remove(0);
        ["alone", "listed", "mapped"].map(|column| row.get(column) == Some(&Value::Bool(true)))
    };
    assert_eq!(answers(reversed(&body(members()))), [true, true, true]);
    assert_eq!(answers(body(turned)), [true, false, false]);
}

/// A member differing in any one of its fields is another member, and so
/// the value another value: its node, its revision, its nested operation,
/// its result present or absent, its kind.
#[test]
fn a_change_of_any_one_field_of_a_member_makes_another_value() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    create(&mut db, "k", body(members())).expect("write");
    let with_first = |first: Doc| {
        let mut ops = members();
        ops[0] = first;
        ops.reverse();
        body(ops)
    };
    assert!(holds(
        &mut db,
        "k",
        &with_first(member(1, u64::MAX, "put", Some(7), "A"))
    ));
    for changed in [
        member(9, u64::MAX, "put", Some(7), "A"),
        member(1, u64::MAX - 1, "put", Some(7), "A"),
        member(1, u64::MAX, "del", Some(7), "A"),
        member(1, u64::MAX, "put", Some(8), "A"),
        member(1, u64::MAX, "put", None, "A"),
        member(1, u64::MAX, "put", Some(7), "B"),
    ] {
        assert!(
            !holds(&mut db, "k", &with_first(changed.clone())),
            "{changed}"
        );
    }
    // One member fewer is another value too.
    let mut fewer = members();
    fewer.pop();
    assert!(!holds(&mut db, "k", &body(fewer)));
}

/// A list the property does not declare still differs by order, and a
/// binary payload by its bytes.
#[test]
fn an_undeclared_list_and_a_binary_payload_compare_as_before() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    create(&mut db, "k", body(members())).expect("write");
    let with = |tags: Vec<Doc>, payload: Vec<u8>| {
        map(vec![
            ("ops", Doc::Array(members())),
            ("tags", Doc::Array(tags)),
            ("payload", Doc::Binary(payload)),
        ])
    };
    assert!(holds(
        &mut db,
        "k",
        &with(vec![s("a"), s("b")], vec![3, 1, 2])
    ));
    assert!(
        !holds(&mut db, "k", &with(vec![s("b"), s("a")], vec![3, 1, 2])),
        "an ordinary list in another order"
    );
    assert!(
        !holds(&mut db, "k", &with(vec![s("a"), s("b")], vec![1, 2, 3])),
        "the same bytes in another order"
    );
}

/// A member held twice is refused with the property and the path of its
/// list, whatever the order of the fields of its two copies: at the first
/// write, which stores nothing, and at a later one, which leaves the stored
/// version as it was. The declaration holds after a reopen.
#[test]
fn a_repeated_member_is_refused_and_the_stored_version_stays() {
    let dir = tempfile::tempdir().expect("tempdir");
    let twice = || {
        let mut ops = members();
        ops.push(reversed(&ops[1]));
        body(ops)
    };
    let refused = |e: Result<(), DatabaseError>| match e {
        Err(DatabaseError::DuplicateMember { property, path }) => {
            assert_eq!((property.as_str(), path.as_str()), ("body", "ops"));
        }
        other => panic!("expected a duplicate member refusal, got {other:?}"),
    };
    {
        let mut db = open_declared(dir.path());
        refused(create(&mut db, "k", twice()));
        let none = db
            .execute_cypher("MATCH (n:Fact) RETURN n")
            .expect("scan")
            .len();
        assert_eq!(none, 0, "the refused write stored nothing");
        create(&mut db, "k", body(members())).expect("a valid first version");
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    let set = db
        .execute_cypher_with_params(
            "MATCH (n:Fact) WHERE n.key = 'k' SET n.body = $body",
            params(vec![("body", Value::Document(twice()))]),
        )
        .map(drop);
    refused(set);
    assert_eq!(stored(&mut db, "k"), Value::Document(body(members())));
    // A whole value without a repeat replaces the stored one.
    let mut fewer = members();
    fewer.pop();
    db.execute_cypher_with_params(
        "MATCH (n:Fact) WHERE n.key = 'k' SET n.body = $body",
        params(vec![("body", Value::Document(body(fewer.clone())))]),
    )
    .expect("a valid later version");
    assert!(holds(&mut db, "k", &body(fewer)));
    // What stands where the list is declared is a list.
    let not_a_list = create(&mut db, "x", map(vec![("ops", s("no"))]));
    assert!(
        matches!(not_a_list, Err(DatabaseError::SchemaViolation(_))),
        "{not_a_list:?}"
    );
}

/// Whether `refused` is the refusal of a member repeated in `body.ops`.
fn repeats_a_member<T: std::fmt::Debug>(refused: Result<T, DatabaseError>) {
    match refused {
        Err(DatabaseError::DuplicateMember { property, path }) => {
            assert_eq!((property.as_str(), path.as_str()), ("body", "ops"));
        }
        other => panic!("expected a duplicate member refusal, got {other:?}"),
    }
}

/// A small member, by its two fields.
fn pair(node: i64, x: Option<i64>) -> Doc {
    let mut fields = vec![("node", Doc::from(node))];
    if let Some(x) = x {
        fields.push(("x", Doc::from(x)));
    }
    map(fields)
}

/// A write below the property that touches no declared list goes through
/// as it always did; one that touches a declared list is judged by the
/// document it leaves: a valid one lands, one that would repeat a member is
/// refused and changes nothing.
#[test]
fn a_write_below_the_property_is_judged_by_what_it_leaves() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    let ops = || vec![pair(1, Some(1)), pair(1, None), pair(2, None)];
    create(&mut db, "k", body(ops())).expect("write");
    let run = |db: &mut Database, statement: &str, value: Option<Doc>| {
        db.execute_cypher_with_params(
            statement,
            value.map_or_else(HashMap::new, |v| params(vec![("v", Value::Document(v))])),
        )
    };

    // Beside the declared list: nothing of it is read or judged.
    run(&mut db, "MATCH (n:Fact) SET n.body.tags = ['z', 'z']", None).expect("an ordinary list");
    run(
        &mut db,
        "MATCH (n:Fact) SET doc_push(n.body.tags, 'z')",
        None,
    )
    .expect("push beside");
    run(&mut db, "MATCH (n:Fact) REMOVE n.body.payload", None).expect("remove beside");

    // The declared list itself: a new member lands, a held one does not.
    run(
        &mut db,
        "MATCH (n:Fact) SET doc_push(n.body.ops, $v)",
        Some(pair(3, None)),
    )
    .expect("a new member");
    repeats_a_member(run(
        &mut db,
        "MATCH (n:Fact) SET doc_push(n.body.ops, $v)",
        Some(reversed(&pair(1, Some(1)))),
    ));
    // The transaction's own earlier change is part of what is judged.
    repeats_a_member(run(
        &mut db,
        "MATCH (n:Fact) SET doc_push(n.body.ops, $v), doc_push(n.body.ops, $v)",
        Some(pair(4, None)),
    ));
    // A part of one member, judged with the other members: a change that
    // makes it another's equal is refused, one that keeps it its own lands.
    repeats_a_member(run(
        &mut db,
        "MATCH (n:Fact) SET n.body.ops.`2`.node = 3",
        None,
    ));
    repeats_a_member(run(&mut db, "MATCH (n:Fact) REMOVE n.body.ops.`0`.x", None));
    run(&mut db, "MATCH (n:Fact) SET n.body.ops.`2`.node = 9", None).expect("a member of its own");
    // A write through a scalar names nothing there and is refused.
    let through = run(
        &mut db,
        "MATCH (n:Fact) SET n.body.ops.`0`.node.deep = 1",
        None,
    );
    assert!(
        matches!(&through, Err(DatabaseError::PathNotTraversable { path }) if path == "body.ops.0.node.deep"),
        "{through:?}"
    );
    // The list replaced whole, and the document above it.
    repeats_a_member(run(
        &mut db,
        "MATCH (n:Fact) SET n.body.ops = $v",
        Some(Doc::Array(vec![pair(5, None), pair(5, None)])),
    ));

    let expected = map(vec![
        (
            "ops",
            Doc::Array(vec![
                pair(1, Some(1)),
                pair(1, None),
                pair(9, None),
                pair(3, None),
            ]),
        ),
        ("tags", Doc::Array(vec![s("z"), s("z"), s("z")])),
    ]);
    assert!(holds(&mut db, "k", &expected), "{:?}", stored(&mut db, "k"));

    run(
        &mut db,
        "MATCH (n:Fact) SET n.body.ops = $v",
        Some(Doc::Array(vec![pair(6, None), pair(5, None)])),
    )
    .expect("a valid list");
    let replaced = map(vec![
        ("ops", Doc::Array(vec![pair(5, None), pair(6, None)])),
        ("tags", Doc::Array(vec![s("z"), s("z"), s("z")])),
    ]);
    assert!(holds(&mut db, "k", &replaced), "{:?}", stored(&mut db, "k"));
}

/// Two transactions each add the same member, each valid alone: the one
/// that commits second is refused, and the list holds the member once.
#[test]
fn two_writers_cannot_land_one_member_twice() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    create(&mut db, "k", body(vec![pair(1, None)])).expect("write");
    let push = |db: &mut Database, tx| {
        db.execute_in_transaction(
            tx,
            "MATCH (n:Fact) SET doc_push(n.body.ops, $v)",
            Some(params(vec![("v", Value::Document(pair(2, None)))])),
        )
    };
    let first = db.begin_transaction().expect("begin");
    let second = db.begin_transaction().expect("begin");
    push(&mut db, first).expect("valid alone");
    push(&mut db, second).expect("valid alone");
    db.commit_transaction(first).expect("the first commits");
    let refused = db.commit_transaction(second);
    assert!(refused.is_err(), "the second commit landed: {refused:?}");

    let expected = map(vec![
        ("ops", Doc::Array(vec![pair(1, None), pair(2, None)])),
        ("tags", Doc::Array(vec![s("a"), s("b")])),
        ("payload", Doc::Binary(vec![3, 1, 2])),
    ]);
    assert!(holds(&mut db, "k", &expected), "{:?}", stored(&mut db, "k"));
}

/// The declaration holds on a FLEXIBLE label, which enforces nothing else
/// of its definition.
#[test]
fn the_declaration_holds_on_a_flexible_label() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    assert!(publish(&db, fact(SchemaMode::Flexible), Intent::Ensure).all_ready());
    let mut ops = members();
    ops.push(ops[0].clone());
    assert!(matches!(
        create(&mut db, "k", body(ops)),
        Err(DatabaseError::DuplicateMember { .. })
    ));
    create(&mut db, "k", body(members())).expect("write");
    let mut permuted = members();
    permuted.reverse();
    assert!(holds(&mut db, "k", &body(permuted)));
}

/// A declaration made over stored documents is proved against them: one
/// holding a member twice refuses it, and the label keeps the definition it
/// had.
#[test]
fn a_declaration_is_proved_over_the_stored_documents() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let mut plain = LabelSchema::new_node_id("Fact");
    plain.add_property(PropertyDef::new("key", PropertyType::String));
    plain.add_property(PropertyDef::new("body", PropertyType::Document));
    assert!(publish(&db, plain, Intent::Ensure).all_ready());
    let mut ops = members();
    ops.push(ops[0].clone());
    create(&mut db, "k", body(ops.clone())).expect("nothing declared yet");

    let revision = db
        .label_schemas()
        .expect("read")
        .into_iter()
        .find(|schema| schema.name == "Fact")
        .expect("defined")
        .schema_revision;
    let readiness = publish(
        &db,
        fact(SchemaMode::Strict),
        Intent::Change {
            expected_revision: revision,
        },
    );
    assert!(
        matches!(
            readiness.of(coordinode_embed::CatalogObject::Label, "Fact"),
            Some(Readiness::Failed(_))
        ),
        "{readiness:?}"
    );
    // The definition in force declares nothing: the list is still ordered.
    let mut permuted = ops;
    permuted.reverse();
    assert!(!holds(&mut db, "k", &body(permuted)));
}

/// Only a DOCUMENT property of a label declares unordered members, by
/// paths that name fields.
#[test]
fn a_declaration_out_of_place_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    let declare = |property: PropertyDef| {
        let mut schema = LabelSchema::new_node_id("Wrong");
        schema.add_property(property);
        db.publish_schema(SchemaPackage {
            labels: vec![LabelDeclaration {
                schema,
                intent: Intent::Ensure,
            }],
            ..SchemaPackage::default()
        })
    };
    for wrong in [
        PropertyDef::new("p", PropertyType::String).with_unordered_members(["a"]),
        PropertyDef::new("p", PropertyType::Document).with_unordered_members([""]),
        PropertyDef::new("p", PropertyType::Document)
            .with_unordered_members(["a"])
            .with_unordered_members(["a"]),
    ] {
        let refused = declare(wrong.clone());
        assert!(
            matches!(refused, Err(DatabaseError::CatalogRefused(_))),
            "{wrong:?}: {refused:?}"
        );
    }
}

/// A MERGE naming the value in another order of its members finds the node
/// the first one made, and makes no second.
#[test]
fn a_merge_in_another_order_finds_the_same_node() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    let merge = |db: &mut Database, doc: Doc| {
        db.execute_cypher_with_params(
            "MERGE (n:Fact {key: 'k', body: $body}) RETURN n",
            params(vec![("body", Value::Document(doc))]),
        )
        .expect("merge");
    };
    merge(&mut db, body(members()));
    let mut permuted = members();
    permuted.reverse();
    merge(&mut db, reversed(&body(permuted)));
    let nodes = db
        .execute_cypher("MATCH (n:Fact) RETURN n")
        .expect("scan")
        .len();
    assert_eq!(nodes, 1);
    assert_eq!(stored(&mut db, "k"), Value::Document(body(members())));
}

/// The end of the database's log of committed changes, and the events
/// committed after `from` up to it. A write lands in the log as a unit with
/// its events even when it stores a value equal to the one there, so this
/// sees a rewrite a read of the value cannot.
fn log_since(db: &Database, from: &ChangeCursor) -> (u64, Vec<ChangeEvent>) {
    let end = db
        .change_cursor(&ChangeInterest::default())
        .expect("log end");
    let budget = coordinode_core::budget::QueryBudget::new(1 << 24);
    let mut cursor = from.clone();
    let mut events = Vec::new();
    while cursor.position() < end.position() {
        let page = db.read_changes(&cursor, 64, &budget, None).expect("read");
        for unit in &page.batch().units {
            events.extend(unit.events.iter().cloned());
        }
        assert!(
            page.batch().cursor.position() > cursor.position(),
            "the read moved on"
        );
        cursor = page.batch().cursor.clone();
    }
    (end.position(), events)
}

/// A retry of an immutable revision after a reopen, with the same key and the
/// same typed value supplied with its fields reversed at every depth and the
/// members of its declared set in another order, finds the stored revision
/// and writes nothing: the log of committed changes does not move and carries
/// no event, and the value stays as first written. The same log does move,
/// with the node's event, when the same value is stored over it again, so it
/// is a measure that sees a rewrite of an equal value.
#[test]
fn a_permuted_retry_of_an_immutable_revision_writes_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let first = body(members());
    {
        let mut db = open_declared(dir.path());
        db.execute_cypher_with_params(
            "MERGE (n:Fact {key: $key, body: $body}) RETURN n",
            params(vec![
                ("key", Value::String("rev-1".into())),
                ("body", Value::Document(first.clone())),
            ]),
        )
        .expect("first submission");
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    let mut permuted = members();
    permuted.reverse();
    permuted.swap(0, 1);
    let retry = reversed(&body(permuted));
    assert_ne!(retry, first, "the retry is supplied in another order");

    let before = db
        .change_cursor(&ChangeInterest::default())
        .expect("log end before");
    let rows = db
        .execute_cypher_with_params(
            "MERGE (n:Fact {key: $key, body: $body}) RETURN n",
            params(vec![
                ("key", Value::String("rev-1".into())),
                ("body", Value::Document(retry.clone())),
            ]),
        )
        .expect("retry");
    assert_eq!(rows.len(), 1, "the retry answers with the stored revision");
    let (after, events) = log_since(&db, &before);
    assert_eq!(after, before.position(), "the retry appended to the log");
    assert!(events.is_empty(), "the retry committed events: {events:?}");
    let nodes = db
        .execute_cypher("MATCH (n:Fact) RETURN n")
        .expect("scan")
        .len();
    assert_eq!(nodes, 1, "the retry made a second revision");
    assert_eq!(stored(&mut db, "rev-1"), Value::Document(first.clone()));

    // The measure sees a write of an equal value: storing the same value
    // over the revision moves the log and carries the node's event.
    let control = db
        .change_cursor(&ChangeInterest::default())
        .expect("log end before the control");
    db.execute_cypher_with_params(
        "MATCH (n:Fact {key: $key}) SET n.body = $body",
        params(vec![
            ("key", Value::String("rev-1".into())),
            ("body", Value::Document(first.clone())),
        ]),
    )
    .expect("rewrite");
    let (moved, events) = log_since(&db, &control);
    assert!(moved > control.position(), "an equal rewrite left the log");
    assert!(!events.is_empty(), "an equal rewrite carried no event");
}

/// One parameter compares with each property under that property's own
/// declaration: rows of a type that declares the list equal a permuted
/// value, rows of a type that does not differ by order, in one statement;
/// and a node bound under another name keeps its type's declaration.
#[test]
fn one_parameter_follows_the_declaration_of_each_row() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    let mut plain = LabelSchema::new_node_id("Loose");
    plain.add_property(PropertyDef::new("key", PropertyType::String));
    plain.add_property(PropertyDef::new("body", PropertyType::Document));
    assert!(publish(&db, plain, Intent::Ensure).all_ready());
    create(&mut db, "k", body(members())).expect("declared");
    db.execute_cypher_with_params(
        "CREATE (:Loose {key: 'k', body: $body})",
        params(vec![("body", Value::Document(body(members())))]),
    )
    .expect("undeclared");

    let mut permuted = members();
    permuted.reverse();
    let candidate = || params(vec![("c", Value::Document(body(permuted.clone())))]);
    let mut matched: Vec<String> = db
        .execute_cypher_with_params(
            "MATCH (n) WHERE n.body = $c RETURN labels(n) AS labels",
            candidate(),
        )
        .expect("both types")
        .into_iter()
        .map(|row| format!("{:?}", row.get("labels")))
        .collect();
    matched.sort();
    assert_eq!(matched.len(), 1, "{matched:?}");
    assert!(matched[0].contains("Fact"), "{matched:?}");

    let renamed = db
        .execute_cypher_with_params(
            "MATCH (n:Fact) WITH n AS m WHERE m.body = $c RETURN m.body = $c AS same",
            candidate(),
        )
        .expect("another name");
    assert_eq!(renamed.len(), 1);
    assert_eq!(renamed[0].get("same"), Some(&Value::Bool(true)));
}

/// A number in a member is the value it represents: an integer and the
/// float of the same value are one member, in a comparison and as a repeat.
#[test]
fn a_number_in_a_member_is_its_value() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    let of = |values: Vec<Doc>| map(vec![("ops", Doc::Array(values))]);
    create(&mut db, "k", of(vec![Doc::from(1), Doc::from(2)])).expect("write");
    assert!(holds(&mut db, "k", &of(vec![Doc::F64(2.0), Doc::F64(1.0)])));
    assert!(!holds(
        &mut db,
        "k",
        &of(vec![Doc::F64(2.5), Doc::F64(1.0)])
    ));
    repeats_a_member(create(&mut db, "x", of(vec![Doc::from(1), Doc::F64(1.0)])));
    // 2^53 + 1 is no float: it is not the float beside it.
    let exact = 1_i64 << 53;
    create(
        &mut db,
        "big",
        of(vec![Doc::from(exact + 1), Doc::F64(exact as f64)]),
    )
    .expect("two numbers");
}

/// A path reaches an element of an ordinary list by its position, and the
/// result is what is stored: read back after a reopen, the list holds the
/// element changed, the one removed gone, and is still a list.
#[test]
fn a_path_reaches_the_elements_of_an_ordinary_list() {
    let dir = tempfile::tempdir().expect("tempdir");
    let item = |a: i64| map(vec![("a", Doc::from(a))]);
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE NODE TYPE Plain WITH (body: DOCUMENT)")
            .expect("declare");
        db.execute_cypher_with_params(
            "CREATE (:Plain {body: $body})",
            params(vec![(
                "body",
                Value::Document(map(vec![(
                    "list",
                    Doc::Array(vec![item(1), item(2), item(3)]),
                )])),
            )]),
        )
        .expect("create");
        db.execute_cypher("MATCH (n:Plain) SET n.body.list.`1`.a = 5")
            .expect("set inside an element");
        db.execute_cypher("MATCH (n:Plain) REMOVE n.body.list.`0`")
            .expect("remove an element");
        // A position past the list names nothing: the write is refused
        // and the list stays a list.
        let past = db.execute_cypher("MATCH (n:Plain) SET n.body.list.`9`.a = 1");
        assert!(
            matches!(&past, Err(DatabaseError::PathNotTraversable { path }) if path == "body.list.9.a"),
            "{past:?}"
        );
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    let rows = db
        .execute_cypher_with_params(
            "MATCH (n:Plain) RETURN n.body = $expected AS same, n.body AS body",
            params(vec![(
                "expected",
                Value::Document(map(vec![("list", Doc::Array(vec![item(5), item(3)]))])),
            )]),
        )
        .expect("read");
    assert_eq!(
        rows[0].get("same"),
        Some(&Value::Bool(true)),
        "{:?}",
        rows[0].get("body")
    );
}

/// A numeric field of a path is a position where it stands in a list and a
/// name where it stands in a map: a declaration through a map field named
/// by a number is met by a write that reaches it through a list position.
#[test]
fn a_numeric_map_field_after_a_list_position_is_still_declared() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let mut schema = LabelSchema::new_node_id("Grouped");
    schema.add_property(
        PropertyDef::new("body", PropertyType::Document)
            .with_unordered_members(["groups", "7", "ops"]),
    );
    assert!(publish(&db, schema, Intent::Ensure).all_ready());
    let body = map(vec![(
        "groups",
        Doc::Array(vec![map(vec![(
            "7",
            map(vec![("ops", Doc::Array(vec![Doc::from(1)]))]),
        )])]),
    )]);
    db.execute_cypher_with_params(
        "CREATE (:Grouped {body: $body})",
        params(vec![("body", Value::Document(body.clone()))]),
    )
    .expect("create");
    let push = |db: &mut Database, value: i64| {
        db.execute_cypher_with_params(
            "MATCH (n:Grouped) SET doc_push(n.body.groups.`0`.`7`.ops, $v)",
            params(vec![("v", Value::Int(value))]),
        )
    };
    match push(&mut db, 1) {
        Err(DatabaseError::DuplicateMember { property, path }) => {
            assert_eq!((property.as_str(), path.as_str()), ("body", "groups.7.ops"));
        }
        other => panic!("expected a duplicate member refusal, got {other:?}"),
    }
    let unchanged = db
        .execute_cypher_with_params(
            "MATCH (n:Grouped) RETURN n.body = $body AS same",
            params(vec![("body", Value::Document(body))]),
        )
        .expect("read");
    assert_eq!(unchanged[0].get("same"), Some(&Value::Bool(true)));
    push(&mut db, 2).expect("a new member");
}

/// A node attached as the document of a property is judged as any other
/// write of it: a list declared unordered that would hold one member twice
/// refuses the ATTACH, which leaves both nodes and their relationship, and
/// the same node without the repeated member is attached.
#[test]
fn attaching_a_node_that_repeats_a_member_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    for statement in [
        "CREATE (:Fact {key: 'k'})",
        "CREATE (:Draft {ops: [1, 1]})",
        "MATCH (d:Draft), (f:Fact) CREATE (d)-[:FILLS]->(f)",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    let attach = "ATTACH (d:Draft)-[:FILLS]->(f:Fact) INTO f.body";

    match db.execute_cypher(attach) {
        Err(DatabaseError::DuplicateMember { property, path }) => {
            assert_eq!((property.as_str(), path.as_str()), ("body", "ops"));
        }
        other => panic!("expected a duplicate member refusal, got {other:?}"),
    }
    let kept = db
        .execute_cypher("MATCH (d:Draft)-[:FILLS]->(f:Fact) RETURN f.key AS key, f.body AS body")
        .expect("read");
    assert_eq!(kept.len(), 1, "{kept:?}");
    assert_eq!(kept[0].get("key"), Some(&Value::String("k".into())));
    assert!(
        matches!(kept[0].get("body"), None | Some(Value::Null)),
        "{kept:?}"
    );

    db.execute_cypher("MATCH (d:Draft) SET d.ops = [1, 2]")
        .expect("distinct members");
    db.execute_cypher(attach).expect("attach");
    assert_eq!(
        stored(&mut db, "k"),
        Value::Document(map(vec![(
            "ops",
            Doc::Array(vec![Doc::from(1), Doc::from(2)])
        )]))
    );
    let drafts = db
        .execute_cypher("MATCH (d:Draft) RETURN d")
        .expect("read the source label");
    assert!(drafts.is_empty(), "{drafts:?}");
}

/// A value taken out of its node compares as the property it was taken
/// from: `WITH n.body AS b WHERE b = $c` selects the rows `n.body = $c`
/// selects, over rows of a type that declares the list and one that does
/// not, renamed again or read below, and the rows answered carry values
/// only.
#[test]
fn a_projected_value_compares_as_its_property() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    let mut plain = LabelSchema::new_node_id("Loose");
    plain.add_property(PropertyDef::new("key", PropertyType::String));
    plain.add_property(PropertyDef::new("body", PropertyType::Document));
    assert!(publish(&db, plain, Intent::Ensure).all_ready());
    create(&mut db, "fact", body(members())).expect("declared");
    db.execute_cypher_with_params(
        "CREATE (:Loose {key: 'loose', body: $body})",
        params(vec![("body", Value::Document(body(members())))]),
    )
    .expect("undeclared");

    let mut permuted = members();
    permuted.reverse();
    let candidate = body(permuted.clone());
    let keys = |db: &mut Database, statement: &str, value: Doc| -> Vec<String> {
        let mut keys: Vec<String> = db
            .execute_cypher_with_params(statement, params(vec![("c", Value::Document(value))]))
            .unwrap_or_else(|e| panic!("{statement}: {e}"))
            .into_iter()
            .map(|row| {
                assert!(
                    row.keys().all(|column| !column.starts_with('\u{0}')),
                    "{statement}: {:?}",
                    row.keys().collect::<Vec<_>>()
                );
                format!("{:?}", row.get("key"))
            })
            .collect();
        keys.sort();
        keys
    };
    let direct = keys(
        &mut db,
        "MATCH (n) WHERE n.body = $c RETURN n.key AS key",
        candidate.clone(),
    );
    assert_eq!(direct.len(), 1, "{direct:?}");
    for statement in [
        "MATCH (n) WITH n.key AS key, n.body AS b WHERE b = $c RETURN key, b",
        "MATCH (n) WITH n.key AS key, n.body AS b WITH key, b AS again WHERE again = $c RETURN key",
        "MATCH (n) WITH n.key AS key, n.body AS b WHERE NOT (b <> $c) RETURN key",
    ] {
        assert_eq!(
            keys(&mut db, statement, candidate.clone()),
            direct,
            "{statement}"
        );
    }
    // The list read out of the projected value keeps its declaration too.
    assert_eq!(
        keys(
            &mut db,
            "MATCH (n) WITH n.key AS key, n.body AS b WHERE b.ops = $c RETURN key",
            Doc::Array(permuted.clone()),
        ),
        direct
    );
    assert_eq!(
        keys(
            &mut db,
            "MATCH (n) WITH n.key AS key, n.body.ops AS ops WHERE ops = $c RETURN key",
            Doc::Array(permuted),
        ),
        direct
    );
    // Values merged by DISTINCT are one row whatever they were taken from.
    let distinct = db
        .execute_cypher("MATCH (n) WITH DISTINCT n.body AS b RETURN b")
        .expect("distinct");
    assert_eq!(distinct.len(), 1, "{distinct:?}");
}

/// Adding and removing a member of a list whose members hold declared lists
/// of their own finds the member by those declarations: the same member with
/// its inner list in another order is the member held, so adding it changes
/// nothing and removing it removes the one stored. A member whose ordinary
/// inner list is in another order is another member.
#[test]
fn add_and_pull_find_a_member_by_its_own_declared_lists() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let mut schema = LabelSchema::new_node_id("Batch");
    schema.add_property(
        PropertyDef::new("body", PropertyType::Document).with_unordered_members(["ops", "reads"]),
    );
    assert!(publish(&db, schema, Intent::Ensure).all_ready());
    let op = |id: i64, reads: Vec<i64>, steps: Vec<i64>| {
        map(vec![
            ("id", Doc::from(id)),
            (
                "reads",
                Doc::Array(reads.into_iter().map(Doc::from).collect()),
            ),
            (
                "steps",
                Doc::Array(steps.into_iter().map(Doc::from).collect()),
            ),
        ])
    };
    let of = |ops: Vec<Doc>| map(vec![("ops", Doc::Array(ops))]);
    db.execute_cypher_with_params(
        "CREATE (:Batch {body: $body})",
        params(vec![(
            "body",
            Value::Document(of(vec![op(1, vec![1, 2], vec![1, 2])])),
        )]),
    )
    .expect("create");
    let holds = |db: &mut Database, expected: Doc| {
        let rows = db
            .execute_cypher_with_params(
                "MATCH (n:Batch) RETURN n.body = $c AS same, n.body AS body",
                params(vec![("c", Value::Document(expected))]),
            )
            .expect("read");
        assert_eq!(
            rows[0].get("same"),
            Some(&Value::Bool(true)),
            "{:?}",
            rows[0].get("body")
        );
    };
    let run = |db: &mut Database, function: &str, value: Doc| {
        db.execute_cypher_with_params(
            &format!("MATCH (n:Batch) SET {function}(n.body.ops, $v)"),
            params(vec![("v", Value::Document(value))]),
        )
        .unwrap_or_else(|e| panic!("{function}: {e}"));
    };
    // Held already: its declared inner list stands in another order.
    run(&mut db, "doc_add_to_set", op(1, vec![2, 1], vec![1, 2]));
    holds(&mut db, of(vec![op(1, vec![1, 2], vec![1, 2])]));
    // Another member: its ordinary inner list differs by order.
    run(&mut db, "doc_add_to_set", op(1, vec![1, 2], vec![2, 1]));
    holds(
        &mut db,
        of(vec![
            op(1, vec![1, 2], vec![1, 2]),
            op(1, vec![1, 2], vec![2, 1]),
        ]),
    );
    // Removed by the same finding, the other member staying.
    run(&mut db, "doc_pull", op(1, vec![2, 1], vec![1, 2]));
    holds(&mut db, of(vec![op(1, vec![1, 2], vec![2, 1])]));
    run(&mut db, "doc_pull", op(1, vec![2, 1], vec![1, 2]));
    holds(&mut db, of(vec![op(1, vec![1, 2], vec![2, 1])]));
}

/// A name a statement gives a column is its own, whatever it is made of:
/// what a projection keeps beside a value shares no name with it, and the
/// final projection keeps nothing beside its values.
#[test]
fn a_statement_s_own_names_are_untouched() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open_declared(dir.path());
    create(&mut db, "fact", body(members())).expect("write");
    let mut permuted = members();
    permuted.reverse();
    let odd = "\u{0}origin\u{0}b";
    let rows = db
        .execute_cypher_with_params(
            &format!(
                "MATCH (n:Fact) WITH n.body AS b, n.key AS `{odd}`, n.key AS `b.x` \
                 WHERE b = $c RETURN b, `{odd}`, `b.x` ORDER BY `b.x`"
            ),
            params(vec![("c", Value::Document(body(permuted)))]),
        )
        .expect("named columns");
    assert_eq!(rows.len(), 1);
    let columns: Vec<&str> = rows[0].keys().map(String::as_str).collect();
    assert_eq!(columns, vec![odd, "b", "b.x"], "{columns:?}");
    assert_eq!(rows[0].get(odd), Some(&Value::String("fact".into())));
    // The answer of a plain read of the property holds the value alone.
    let plain = db
        .execute_cypher("MATCH (n:Fact) RETURN n.body")
        .expect("plain");
    assert_eq!(
        plain[0].len(),
        1,
        "{:?}",
        plain[0].keys().collect::<Vec<_>>()
    );
}

/// What a number in a path is, a position or a key, is read off the
/// container it meets, when members are compared too. The declaration
/// names a list under the key `1`; in one document the same number is a
/// position in a list in one place and that key in another. Reached by
/// position the members hold no declared list and compare in order: a
/// member with its tags the other way round is another member, added beside
/// the first and removed alone. Reached by the key they compare by the
/// declaration: the same member is found, not added, and removed.
#[test]
fn a_number_met_in_a_list_is_never_the_key_a_declaration_names() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let mut schema = LabelSchema::new_node_id("Grouped");
    schema.add_property(
        PropertyDef::new("body", PropertyType::Document)
            .with_unordered_members(["groups", "1", "ops", "tags"]),
    );
    assert!(publish(&db, schema, Intent::Ensure).all_ready());
    let tagged = |tags: [i64; 2]| {
        map(vec![(
            "tags",
            Doc::Array(tags.into_iter().map(Doc::from).collect()),
        )])
    };
    // `by_key`: what the list under the key `1` holds; `by_position`: what
    // the list of the element at position 1 holds.
    let body = |by_key: Vec<Doc>, by_position: Vec<Doc>| {
        map(vec![(
            "groups",
            Doc::Array(vec![
                map(vec![("1", map(vec![("ops", Doc::Array(by_key))]))]),
                map(vec![("ops", Doc::Array(by_position))]),
            ]),
        )])
    };
    db.execute_cypher_with_params(
        "CREATE (:Grouped {body: $body})",
        params(vec![(
            "body",
            Value::Document(body(vec![tagged([1, 2])], vec![tagged([1, 2])])),
        )]),
    )
    .expect("create");
    let mut write = |statement: &str, leaves: Doc| {
        db.execute_cypher_with_params(
            statement,
            params(vec![("m", Value::Document(tagged([2, 1])))]),
        )
        .unwrap_or_else(|e| panic!("{statement}: {e:?}"));
        let read = db
            .execute_cypher("MATCH (n:Grouped) RETURN n.body AS body")
            .expect("read")
            .pop()
            .and_then(|mut row| row.remove("body"));
        assert_eq!(read, Some(Value::Document(leaves)), "{statement}");
    };
    // By position: an ordinary list of ordinary members.
    write(
        "MATCH (n:Grouped) SET doc_add_to_set(n.body.groups.`1`.ops, $m)",
        body(vec![tagged([1, 2])], vec![tagged([1, 2]), tagged([2, 1])]),
    );
    write(
        "MATCH (n:Grouped) SET doc_pull(n.body.groups.`1`.ops, $m)",
        body(vec![tagged([1, 2])], vec![tagged([1, 2])]),
    );
    // By the key the declaration names: the member is the same one.
    write(
        "MATCH (n:Grouped) SET doc_add_to_set(n.body.groups.`0`.`1`.ops, $m)",
        body(vec![tagged([1, 2])], vec![tagged([1, 2])]),
    );
    write(
        "MATCH (n:Grouped) SET doc_pull(n.body.groups.`0`.`1`.ops, $m)",
        body(vec![], vec![tagged([1, 2])]),
    );
}

/// A removal from a list and an increment are refused by what stands where
/// their path leads, each as what it is: a scalar where a list is removed
/// from and a stored null where a number is incremented are values of
/// another kind, a scalar or a null on the way cannot be passed, and only a
/// field nothing stands at is absent. A refused write changes nothing. The
/// same for a property the label declares and for one it stores undeclared.
#[test]
fn a_removal_and_an_increment_meet_what_stands_there() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    let mut declared = LabelSchema::new_node_id("Declared");
    declared.add_property(PropertyDef::new("body", PropertyType::Document));
    assert!(publish(&db, declared, Intent::Ensure).all_ready());
    let mut open = LabelSchema::new_node_id("Open");
    open.set_mode(SchemaMode::Validated);
    open.add_property(PropertyDef::new("key", PropertyType::String));
    assert!(publish(&db, open, Intent::Ensure).all_ready());

    let body = |more: Vec<(&str, Doc)>| {
        let mut fields = vec![
            ("qty", Doc::from(3)),
            ("counter", Doc::Nil),
            ("tags", Doc::Array(vec![Doc::from(3)])),
        ];
        fields.extend(more);
        map(fields)
    };
    for label in ["Declared", "Open"] {
        db.execute_cypher_with_params(
            &format!("CREATE (:{label} {{body: $body}})"),
            params(vec![("body", Value::Document(body(vec![])))]),
        )
        .expect("create");
        let mut run = |write: &str| {
            let outcome = db
                .execute_cypher(&format!("MATCH (n:{label}) SET {write}"))
                .map(drop);
            let read = db
                .execute_cypher(&format!("MATCH (n:{label}) RETURN n.body AS body"))
                .expect("read")
                .pop()
                .and_then(|mut row| row.remove("body"));
            (outcome, read)
        };
        let unchanged = Some(Value::Document(body(vec![])));
        for (write, at) in [
            ("doc_pull(n.body.qty, 3)", "body.qty"),
            ("doc_pull(n.body.counter, 3)", "body.counter"),
            ("doc_inc(n.body.counter, 1)", "body.counter"),
            ("doc_inc(n.body.tags, 1)", "body.tags"),
            ("doc_push(n.body.counter, 1)", "body.counter"),
            ("doc_add_to_set(n.body.qty, 1)", "body.qty"),
        ] {
            let (outcome, read) = run(write);
            assert!(
                matches!(&outcome, Err(DatabaseError::PathTypeMismatch { path }) if path == at),
                "{label} {write}: {outcome:?}"
            );
            assert_eq!(read, unchanged, "{label} {write}");
        }
        for (write, at) in [
            ("doc_pull(n.body.qty.unit, 3)", "body.qty.unit"),
            ("doc_inc(n.body.counter.step, 1)", "body.counter.step"),
            ("n.body.counter.step = 1", "body.counter.step"),
        ] {
            let (outcome, read) = run(write);
            assert!(
                matches!(&outcome, Err(DatabaseError::PathNotTraversable { path }) if path == at),
                "{label} {write}: {outcome:?}"
            );
            assert_eq!(read, unchanged, "{label} {write}");
        }
        // Nothing stands there: nothing to remove, and a number is made.
        let (outcome, read) = run("doc_pull(n.body.absent, 3)");
        assert!(outcome.is_ok(), "{label}: {outcome:?}");
        assert_eq!(read, unchanged, "{label}");
        let (outcome, read) = run("doc_inc(n.body.fresh, 2)");
        assert!(outcome.is_ok(), "{label}: {outcome:?}");
        assert_eq!(
            read,
            Some(Value::Document(body(vec![("fresh", Doc::from(2))]))),
            "{label}"
        );
        // A set replaces a stored null.
        let (outcome, _) = run("n.body.counter = 5");
        assert!(outcome.is_ok(), "{label}: {outcome:?}");
    }
}

/// A document property that holds a null is not a property without a
/// value: a write below it is refused and the null stays, after a reopen
/// too, for a property the label declares and for one it stores
/// undeclared. Below a property that has no value the same write makes the
/// document. Setting the property itself replaces the null as before.
#[test]
fn a_null_a_property_holds_is_not_its_absence() {
    let dir = tempfile::tempdir().expect("tempdir");
    let labels = ["Declared", "Open"];
    {
        let mut db = Database::open(dir.path()).expect("open");
        let mut declared = LabelSchema::new_node_id("Declared");
        declared.add_property(PropertyDef::new("key", PropertyType::String));
        declared.add_property(PropertyDef::new("body", PropertyType::Document));
        assert!(publish(&db, declared, Intent::Ensure).all_ready());
        let mut open = LabelSchema::new_node_id("Open");
        open.set_mode(SchemaMode::Validated);
        open.add_property(PropertyDef::new("key", PropertyType::String));
        assert!(publish(&db, open, Intent::Ensure).all_ready());
        for label in labels {
            db.execute_cypher_with_params(
                &format!("CREATE (:{label} {{key: 'null', body: $d}})"),
                params(vec![("d", Value::Document(Doc::Nil))]),
            )
            .expect("create with a null");
            db.execute_cypher(&format!("CREATE (:{label} {{key: 'none'}})"))
                .expect("create without");
        }
        db.persist().expect("persist");
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    for label in labels {
        let body = |db: &mut Database, key: &str| {
            db.execute_cypher(&format!(
                "MATCH (n:{label}) WHERE n.key = '{key}' RETURN n.body AS body"
            ))
            .expect("read")
            .pop()
            .and_then(|mut row| row.remove("body"))
        };
        assert_eq!(body(&mut db, "null"), Some(Value::Document(Doc::Nil)));
        for write in [
            "n.body.x = 1",
            "doc_push(n.body.tags, 1)",
            "doc_inc(n.body.count, 1)",
            "doc_pull(n.body.tags, 1)",
        ] {
            let refused = db.execute_cypher(&format!(
                "MATCH (n:{label}) WHERE n.key = 'null' SET {write}"
            ));
            assert!(
                matches!(&refused, Err(DatabaseError::PathNotTraversable { path }) if path.starts_with("body.")),
                "{label} {write}: {refused:?}"
            );
            assert_eq!(
                body(&mut db, "null"),
                Some(Value::Document(Doc::Nil)),
                "{label} {write}"
            );
        }
        // No value at all: the write makes the document.
        db.execute_cypher(&format!(
            "MATCH (n:{label}) WHERE n.key = 'none' SET n.body.x = 1"
        ))
        .expect("a write below a property without a value");
        assert_eq!(
            body(&mut db, "none"),
            Some(Value::Document(map(vec![("x", Doc::from(1))]))),
            "{label}"
        );
        // The property itself is set whatever it held.
        db.execute_cypher_with_params(
            &format!("MATCH (n:{label}) WHERE n.key = 'null' SET n.body = $d"),
            params(vec![("d", Value::Document(map(vec![("y", Doc::from(2))])))]),
        )
        .expect("set the property");
        assert_eq!(
            body(&mut db, "null"),
            Some(Value::Document(map(vec![("y", Doc::from(2))]))),
            "{label}"
        );
    }
}
