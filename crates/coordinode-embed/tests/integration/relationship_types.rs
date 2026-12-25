//! Relationship types known by use and by definition: first uses that
//! overlap, definitions declared over relationships already stored, and what
//! every entry point of a declaration refuses.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::{EdgeTypeSchema, PropertyDef, PropertyType};
use coordinode_embed::Database;
use coordinode_embed::db::{
    DatabaseError, EdgeTypeDeclaration, Intent, LabelDeclaration, SchemaPackage,
};
use coordinode_modality::LocalSchemaStore;

fn open_db() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    (Database::open(dir.path()).expect("open"), dir)
}

/// The integer pairs `query` returns as `a` and `b`, sorted.
fn pairs(db: &mut Database, query: &str) -> Vec<(i64, i64)> {
    let mut read: Vec<(i64, i64)> = db
        .execute_cypher(query)
        .expect(query)
        .iter()
        .map(|row| match (row.get("a"), row.get("b")) {
            (Some(Value::Int(a)), Some(Value::Int(b))) => (*a, *b),
            other => panic!("{query}: {other:?}"),
        })
        .collect();
    read.sort_unstable();
    read
}

/// Every relationship between two `N`, by the ends' `k`.
const ANY: &str = "MATCH (a:N)-[]->(b:N) RETURN a.k AS a, b.k AS b";
const KNOWS: &str = "MATCH (a:N)-[:KNOWS]->(b:N) RETURN a.k AS a, b.k AS b";
const FOUR_NODES: &str = "CREATE (:N {k: 1}), (:N {k: 2}), (:N {k: 3}), (:N {k: 4})";

fn link(from: i64, to: i64) -> String {
    format!("MATCH (a:N {{k: {from}}}), (b:N {{k: {to}}}) CREATE (a)-[:KNOWS]->(b)")
}

/// Two transactions open before either writes each create the first
/// relationship of one new type, between pairs that share no node. Neither
/// depends on the other: both commit as they are, and a read of its own finds
/// exactly both, by the type and by any type.
/// Bug prevented: both wrote the type's name in their own commit, so the
/// second lost to the first over a record that says nothing of either.
#[test]
fn two_first_uses_of_a_type_both_commit() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(FOUR_NODES).expect("nodes");
    let first = db.begin_transaction().expect("begin");
    let second = db.begin_transaction().expect("begin");
    db.execute_in_transaction(first, &link(1, 2), None)
        .expect("the first writes");
    db.execute_in_transaction(second, &link(3, 4), None)
        .expect("the second writes");
    db.commit_transaction(first).expect("the first commits");
    db.commit_transaction(second).expect("the second commits");

    assert_eq!(pairs(&mut db, KNOWS), [(1, 2), (3, 4)]);
    assert_eq!(pairs(&mut db, ANY), [(1, 2), (3, 4)]);
    assert_eq!(db.edge_type_names().expect("names"), ["KNOWS"]);
}

/// The same for a label: two nodes, each the first of the label in its own
/// transaction, and one identity between them.
#[test]
fn two_first_uses_of_a_label_both_commit_under_one_identity() {
    let (mut db, _dir) = open_db();
    let first = db.begin_transaction().expect("begin");
    let second = db.begin_transaction().expect("begin");
    for id in [first, second] {
        db.execute_in_transaction(id, "CREATE (:Fresh)", None)
            .expect("creates");
    }
    db.commit_transaction(first).expect("the first commits");
    db.commit_transaction(second).expect("the second commits");

    let found = db
        .execute_cypher("MATCH (n:Fresh) RETURN count(DISTINCT id(n)) AS n")
        .expect("read");
    assert_eq!(found[0].get("n"), Some(&Value::Int(2)));
    let named: Vec<_> = LocalSchemaStore::new(db.engine())
        .label_names()
        .expect("identities")
        .into_iter()
        .filter(|(_, name)| name == "Fresh")
        .collect();
    assert_eq!(named.len(), 1, "{named:?}");
}

/// A spelling names a label and a relationship type apart: using one makes
/// nothing of the other, and each is declared as if it were alone.
#[test]
fn a_label_and_a_type_of_one_spelling_are_apart() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:Same {k: 1})").expect("label");
    assert!(db.edge_type_names().expect("names").is_empty());
    db.execute_cypher("CREATE EDGE TYPE Same WITH (w: INT NOT NULL) DISCRIMINATED BY (w)")
        .expect("no relationship of that name is stored");
    db.execute_cypher("CREATE NODE TYPE Same WITH (k: INT)")
        .expect("the label keeps its own definition");
    assert_eq!(db.edge_type_schemas().expect("types").len(), 1);
    assert_eq!(db.label_schemas().expect("labels").len(), 1);
}

/// A relationship rolled back leaves nothing stored and nothing in the way:
/// its type is then declared as if never used, whatever identity the
/// definition gives it.
#[test]
fn a_rolled_back_first_use_does_not_reserve_the_type() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(FOUR_NODES).expect("nodes");
    let id = db.begin_transaction().expect("begin");
    db.execute_in_transaction(id, &link(1, 2), None)
        .expect("writes");
    db.rollback_transaction(id).expect("rollback");

    assert_eq!(pairs(&mut db, ANY), []);
    db.execute_cypher("CREATE EDGE TYPE KNOWS WITH (c: STRING NOT NULL) DISCRIMINATED BY (c)")
        .expect("nothing is stored under the type");
    db.execute_cypher(
        "MATCH (a:N {k: 1}), (b:N {k: 2}) \
         CREATE (a)-[:KNOWS {c: 'x'}]->(b), (a)-[:KNOWS {c: 'y'}]->(b)",
    )
    .expect("two of one pair");
    assert_eq!(pairs(&mut db, KNOWS), [(1, 2), (1, 2)]);
}

/// The ways a definition reaches the catalog. Each declares the same schema.
const ENTRY_POINTS: [&str; 4] = ["cypher", "define", "replace", "package"];

/// Declare `schema`, whose Cypher form is `ddl`, through `entry`.
fn declare(
    db: &mut Database,
    entry: &str,
    ddl: &str,
    schema: EdgeTypeSchema,
) -> Result<(), DatabaseError> {
    match entry {
        "cypher" => db.execute_cypher(ddl).map(|_| ()),
        "define" => db.define_edge_type(schema).map(|_| ()),
        "replace" => db.create_edge_type_schema(schema).map(|_| ()),
        "package" => db
            .publish_schema(SchemaPackage {
                edge_types: vec![EdgeTypeDeclaration {
                    schema,
                    intent: Intent::Ensure,
                }],
                ..SchemaPackage::default()
            })
            .map(|_| ()),
        other => panic!("no entry point {other}"),
    }
}

fn knows(property: Option<PropertyDef>, by: Option<&str>, temporal: bool) -> EdgeTypeSchema {
    let mut schema = EdgeTypeSchema::new("KNOWS");
    schema.set_temporal(temporal);
    if let Some(property) = property {
        schema.add_property(property);
    }
    schema.resolve_identity(by).expect("identity");
    schema
}

/// Relationships of a type used without a definition accept their first one
/// through every entry point when they fit it: those with the declared
/// property and one with none at all. They stay the relationships they were.
#[test]
fn a_type_in_use_accepts_a_definition_its_relationships_fit() {
    for entry in ENTRY_POINTS {
        let (mut db, _dir) = open_db();
        db.execute_cypher(FOUR_NODES).expect("nodes");
        db.execute_cypher(
            "MATCH (a:N {k: 1}), (b:N {k: 2}) CREATE (a)-[:KNOWS {w: 5, note: 'n'}]->(b)",
        )
        .expect("with properties");
        db.execute_cypher(&link(3, 4)).expect("without properties");

        declare(
            &mut db,
            entry,
            "CREATE EDGE TYPE KNOWS WITH (w: INT)",
            knows(Some(PropertyDef::new("w", PropertyType::Int)), None, false),
        )
        .unwrap_or_else(|refused| panic!("{entry}: {refused:?}"));

        assert_eq!(pairs(&mut db, KNOWS), [(1, 2), (3, 4)], "{entry}");
        assert_eq!(pairs(&mut db, ANY), [(1, 2), (3, 4)], "{entry}");
        let kept = db
            .execute_cypher("MATCH (:N {k: 1})-[r:KNOWS]->() RETURN r.w AS w, r.note AS note")
            .expect("read");
        assert_eq!(kept[0].get("w"), Some(&Value::Int(5)), "{entry}");
        assert_eq!(
            kept[0].get("note"),
            Some(&Value::String("n".into())),
            "{entry}"
        );
        let defined = db.edge_type_schemas().expect("types");
        assert_eq!(defined.len(), 1, "{entry}");
        assert!(defined[0].properties.contains_key("w"), "{entry}");
    }
}

/// A definition the stored relationships do not fit is refused by every entry
/// point, naming what does not fit, and changes neither the catalog nor the
/// data: one identifying relationships otherwise, over one with properties
/// and over one with none, and one whose rule a stored value or a missing
/// one breaks. A compatible definition is still accepted after the refusal.
/// Bug prevented: a replacement and a package declared an identity over plain
/// relationships, whose keys do not have it, and reads lost them.
#[test]
fn a_definition_stored_relationships_do_not_fit_is_refused_everywhere() {
    let context = || Some(PropertyDef::new("c", PropertyType::String).not_null());
    let bare = "";
    let with_c = " {c: 'x'}";
    let cases = [
        (
            bare,
            "CREATE EDGE TYPE KNOWS WITH (c: STRING NOT NULL) DISCRIMINATED BY (c)",
            knows(context(), Some("c"), false),
            "by 'c'",
        ),
        (
            with_c,
            "CREATE EDGE TYPE KNOWS WITH (c: STRING NOT NULL) DISCRIMINATED BY (c)",
            knows(context(), Some("c"), false),
            "by 'c'",
        ),
        (
            bare,
            "CREATE EDGE TYPE KNOWS TEMPORAL",
            knows(None, None, true),
            "TEMPORAL",
        ),
        (
            bare,
            "CREATE EDGE TYPE KNOWS WITH (c: STRING NOT NULL)",
            knows(context(), None, false),
            "'c'",
        ),
        (
            with_c,
            "CREATE EDGE TYPE KNOWS WITH (c: INT)",
            knows(Some(PropertyDef::new("c", PropertyType::Int)), None, false),
            "'c'",
        ),
    ];
    for (stored, ddl, schema, why) in &cases {
        for entry in ENTRY_POINTS {
            let (mut db, _dir) = open_db();
            db.execute_cypher(FOUR_NODES).expect("nodes");
            db.execute_cypher(&format!(
                "MATCH (a:N {{k: 1}}), (b:N {{k: 2}}) CREATE (a)-[:KNOWS{stored}]->(b)"
            ))
            .expect("stored");

            let refused = declare(&mut db, entry, ddl, schema.clone());
            assert!(
                matches!(&refused, Err(DatabaseError::CatalogRefused(m))
                    if m.contains("KNOWS") && m.contains(why)),
                "{entry} {ddl} over '{stored}': {refused:?}"
            );
            assert!(
                db.edge_type_schemas().expect("types").is_empty(),
                "{entry} {ddl}"
            );
            assert_eq!(pairs(&mut db, KNOWS), [(1, 2)], "{entry} {ddl}");
            assert_eq!(pairs(&mut db, ANY), [(1, 2)], "{entry} {ddl}");

            declare(
                &mut db,
                entry,
                "CREATE EDGE TYPE KNOWS WITH (z: INT)",
                knows(Some(PropertyDef::new("z", PropertyType::Int)), None, false),
            )
            .unwrap_or_else(|refused| panic!("{entry}, one that fits: {refused:?}"));
        }
    }
}

/// A replacement is held to the relationships stored under the definition it
/// replaces: a rule they break refuses it and the one in force stays, one
/// they fit is published at the next revision.
#[test]
fn a_replacement_is_held_to_the_stored_relationships() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(FOUR_NODES).expect("nodes");
    db.execute_cypher("CREATE EDGE TYPE KNOWS WITH (w: INT)")
        .expect("define");
    db.execute_cypher("MATCH (a:N {k: 1}), (b:N {k: 2}) CREATE (a)-[:KNOWS {w: 5}]->(b)")
        .expect("with w");
    db.execute_cypher(&link(3, 4)).expect("without w");
    let with = |property| knows(Some(property), None, false);

    for broken in [
        PropertyDef::new("w", PropertyType::Int).not_null(),
        PropertyDef::new("w", PropertyType::String),
    ] {
        let refused = db.create_edge_type_schema(with(broken.clone()));
        assert!(
            matches!(&refused, Err(DatabaseError::CatalogRefused(m)) if m.contains("'w'")),
            "{broken:?}: {refused:?}"
        );
        let in_force = db.edge_type_schemas().expect("types");
        assert_eq!(in_force[0].schema_revision, 1);
        assert!(!in_force[0].properties["w"].not_null);
    }
    db.execute_cypher("MATCH (:N {k: 3})-[r:KNOWS]->() SET r.w = 6")
        .expect("now both have it");
    let revision = db
        .create_edge_type_schema(with(PropertyDef::new("w", PropertyType::Int).not_null()))
        .expect("every relationship has it");
    assert_eq!(revision, 2);
}

/// A relationship written before a definition of its type was declared, and
/// committed after, is refused: what identifies it changed under it. The
/// transaction run again meets the definition.
/// Bug prevented: it committed as the only one of its pair under a type
/// that identifies them by a property, and no read of the type found it.
#[test]
fn a_relationship_written_before_a_declaration_does_not_commit_after_it() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(FOUR_NODES).expect("nodes");
    let id = db.begin_transaction().expect("begin");
    db.execute_in_transaction(id, &link(1, 2), None)
        .expect("writes");
    db.execute_cypher("CREATE EDGE TYPE KNOWS WITH (c: STRING NOT NULL) DISCRIMINATED BY (c)")
        .expect("nothing is stored under the type");
    let refused = db.commit_transaction(id);
    assert!(
        matches!(&refused, Err(DatabaseError::InvariantRefused { transaction, .. })
            if *transaction == Some(id)),
        "{refused:?}"
    );
    assert_eq!(pairs(&mut db, ANY), []);
    db.execute_cypher("MATCH (a:N {k: 1}), (b:N {k: 2}) CREATE (a)-[:KNOWS {c: 'x'}]->(b)")
        .expect("under the definition");
    assert_eq!(pairs(&mut db, KNOWS), [(1, 2)]);
}

/// The properties of a stored relationship changed beside a declaration are
/// held to it the same way.
#[test]
fn a_property_written_before_a_declaration_does_not_commit_after_it() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(FOUR_NODES).expect("nodes");
    db.execute_cypher(&link(1, 2)).expect("stored");
    let id = db.begin_transaction().expect("begin");
    db.execute_in_transaction(id, "MATCH (:N)-[r:KNOWS]->(:N) SET r.w = 'text'", None)
        .expect("writes");
    db.execute_cypher("CREATE EDGE TYPE KNOWS WITH (w: INT)")
        .expect("what is stored fits");
    let refused = db.commit_transaction(id);
    assert!(
        matches!(&refused, Err(DatabaseError::InvariantRefused { .. })),
        "{refused:?}"
    );
    let read = db
        .execute_cypher("MATCH (:N)-[r:KNOWS]->(:N) RETURN r.w AS w")
        .expect("read");
    assert!(matches!(read[0].get("w"), None | Some(Value::Null)));
}

/// A package with one definition stored relationships do not fit publishes
/// none of its declarations.
#[test]
fn a_package_with_a_definition_that_does_not_fit_publishes_nothing() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(FOUR_NODES).expect("nodes");
    db.execute_cypher(&link(1, 2)).expect("stored");
    let declared = |schema| EdgeTypeDeclaration {
        schema,
        intent: Intent::Ensure,
    };
    let refused = db.publish_schema(SchemaPackage {
        labels: vec![LabelDeclaration {
            schema: coordinode_core::schema::definition::LabelSchema::new_node_id("Beside"),
            intent: Intent::Ensure,
        }],
        edge_types: vec![
            declared(EdgeTypeSchema::new("LIKES")),
            declared(knows(None, None, true)),
        ],
        ..SchemaPackage::default()
    });
    assert!(
        matches!(&refused, Err(DatabaseError::CatalogRefused(_))),
        "{refused:?}"
    );
    assert!(db.edge_type_schemas().expect("types").is_empty());
    assert!(db.label_schemas().expect("labels").is_empty());
    assert_eq!(pairs(&mut db, KNOWS), [(1, 2)]);
}

/// A type known only by use, and a definition, are both there after a
/// restart: reads over any type find the relationship, deleting its node
/// takes it along, and the rules of a declaration hold as before.
#[test]
fn names_and_definitions_survive_a_restart() {
    let (mut db, dir) = open_db();
    db.execute_cypher(FOUR_NODES).expect("nodes");
    db.execute_cypher(&link(1, 2)).expect("used");
    db.execute_cypher("CREATE EDGE TYPE LIKES WITH (c: STRING NOT NULL) DISCRIMINATED BY (c)")
        .expect("defined");
    drop(db);

    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(db.edge_type_names().expect("names"), ["KNOWS", "LIKES"]);
    assert_eq!(db.edge_type_schemas().expect("types").len(), 1);
    assert_eq!(pairs(&mut db, ANY), [(1, 2)]);
    let refused = db.execute_cypher("CREATE EDGE TYPE KNOWS TEMPORAL");
    assert!(
        matches!(&refused, Err(DatabaseError::CatalogRefused(_))),
        "{refused:?}"
    );
    db.execute_cypher("MATCH (n:N {k: 1}) DETACH DELETE n")
        .expect("detach");
    assert_eq!(pairs(&mut db, ANY), []);
    db.execute_cypher("CREATE EDGE TYPE KNOWS TEMPORAL")
        .expect("no relationship is left under it");
}

/// Declaring over relationships with a large property it says nothing of
/// fits a small memory limit. A rule on the large property itself does not:
/// the statement is refused for its memory, and the relationship stays and
/// the type undefined until a statement with room for it declares it.
/// Bug prevented: the check decoded every property of every relationship
/// outside the statement's memory limit.
#[test]
fn a_declaration_checks_stored_relationships_within_its_memory_limit() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_embed::db::StatementOptions;
    const LARGE: usize = 4 << 20;
    let (mut db, _dir) = open_db();
    db.execute_cypher(FOUR_NODES).expect("nodes");
    let params = [("pad".to_string(), Value::String("x".repeat(LARGE)))];
    db.execute_cypher_with_params(
        "MATCH (a:N {k: 1}), (b:N {k: 2}) CREATE (a)-[:KNOWS {w: 1, pad: $pad}]->(b)",
        params.into_iter().collect(),
    )
    .expect("stored");
    let small = StatementOptions {
        query_memory_limit: Some(1 << 20),
        ..StatementOptions::default()
    };
    let run = |db: &Database, ddl: &str| {
        db.execute_cypher_shared_with(ddl, None, None, &small)
            .map(|_| ())
    };

    let on_pad = "CREATE EDGE TYPE KNOWS WITH (pad: STRING)";
    let refused = run(&db, on_pad);
    assert!(
        matches!(
            &refused,
            Err(DatabaseError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert!(db.edge_type_schemas().expect("types").is_empty());
    assert_eq!(pairs(&mut db, KNOWS), [(1, 2)]);

    run(&db, "CREATE EDGE TYPE KNOWS WITH (w: INT NOT NULL)").expect("reads w alone");
    assert_eq!(db.edge_type_schemas().expect("types").len(), 1);
    let (mut db, _dir) = open_db();
    db.execute_cypher(FOUR_NODES).expect("nodes");
    let params = [("pad".to_string(), Value::String("x".repeat(LARGE)))];
    db.execute_cypher_with_params(
        "MATCH (a:N {k: 1}), (b:N {k: 2}) CREATE (a)-[:KNOWS {pad: $pad}]->(b)",
        params.into_iter().collect(),
    )
    .expect("stored");
    db.execute_cypher(on_pad)
        .expect("the default limit has room");
}
